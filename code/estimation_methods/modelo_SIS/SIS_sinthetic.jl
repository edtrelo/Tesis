# ==============================================================================
# Inferencia en el modelo SIS estocástico.
# 
# El modelo SIS considerado en este trabajo es de la forma
#       dI = (βI(1-I))
# donde I es la proporción de Infectados en la población, β es la tasa de 
# infección, μ es la tasa de mortalidad/natalidad, γ es la tasa de recuperación
# 
# ==============================================================================

using Distributions
using Plots
using DifferentialEquations
using QuadGK
using Interpolations
using Statistics
using CSV
using DataFrames
using Optim
using Printf
using Colors
using Random
using RCall
using LinearAlgebra
using Dates
using LaTeXStrings
using Measures

Random.seed!(123)

# ==============================================================================
# Definición de funciones de deriva y difusión del modelo SIS
# ==============================================================================

# Nota: Para usar las versiones 

function f(u, p, t)
    # Versión estándard del modelo SIS
    # Regresa un nuevo objeto
    I = u[1]
    β, γ, μ, σ, N = p
    du = [β * I * (N - I) - (μ + γ) * I]
    return du
end

function sis_sde!(du, u, p, t)
    # Versión estándard del modelo SIS
    # Modifica el objeto du
    I = u[1]
    β, γ, μ, σ, N = p
    du[1] = β * I * (N - I) - (μ + γ) * I
    return nothing
end

function F_inv_lampertti(y, σ, N)
    # Función inversa de la transformación de 
    # Lampertti
    exp_val = σ*N*y
    e_val = exp(exp_val)
    return e_val / (1+e_val)
end

function f_lampertti(u, p, t)

    y = u[1]
    β, γ, μ, σ, N = p
    I = F_inv_lampertti(y, σ, N)
    du = [(β/σ) - (μ+γ)/(σ*N*(1-I)) - (1/2)*(σ*N*(1-2*I))]
    return du
end




# Llamado de funciones que definen el modelo SIS
script_dir = @__DIR__  
include(joinpath(script_dir,  "../utils/SIS_model.jl"))

function neg_log_lik_SSE(obs, obs_times, p_fixed)
    γ, μ, σ, N = p_fixed
    T_len = size(obs, 1) 

    function neg_log_lik(θ::Vector)
        β = θ[1] 
        p = [β, γ, μ, σ, N] 
        l = 0.0

        @inbounds for i in 2:T_len
            X_prev = obs[i-1] 
            t_prev = obs_times[i-1]
            Y_curr = obs[i]
            t_curr = obs_times[i]
            Δt = t_curr - t_prev
            
            # Drift determinista (Alpha=0 para Euler)
            drift = f_lampertti([X_prev], p, 0.0)[1] 
            μ_pred = X_prev + drift * Δt
            
            var = Δt 
            resid = Y_curr - μ_pred
            
            l += -0.5 * log(2 * π * var) - (resid^2 / (2 * var))
        end
        return -l 
    end
    return neg_log_lik
end

function neg_log_lik_SMLE_Bridge(obs, obs_times, M, S, noise_paths, p_fixed)
    γ, μ, σ, N = p_fixed
    T_len = size(obs, 1)
    
    if size(noise_paths, 1) != M-1
        error("Dimensiones de noise_paths incorrectas.")
    end

    function neg_log_lik(θ::Vector)
        β = θ[1]
        p = [β, γ, μ, σ, N] 
        ℓ = 0.0

        @inbounds for i in 2:T_len
            y_start = obs[i-1, :] 
            y_end = obs[i, :]     
            t_start = obs_times[i-1]
            t_end = obs_times[i]
            Δt = t_end - t_start
            h = Δt / M 
            weights = zeros(S) 

            # PARALELISMO
            Base.Threads.@threads for s in 1:S
                u_curr = copy(y_start) 
                log_ratio = 0.0 
                for k in 1:M-1
                    τ = t_start + (k-1)*h
                    time_left = t_end - τ
                    mu_bridge = (y_end - u_curr) ./ time_left
                    mu_model = f_lampertti(u_curr, p, 1.0)
                    drift_diff = mu_model - mu_bridge
                    
                    dW_val = noise_paths[k, s] * sqrt(h)
                    dW_vec = [dW_val] 
                    u_next = u_curr + mu_bridge .* h + dW_vec
                    log_ratio += dot(drift_diff, dW_vec) - 0.5 * dot(drift_diff, drift_diff) * h
                    u_curr = u_next
                end
                
                mu_last = f_lampertti(u_curr, p, 1.0)
                mean_pred = u_curr + mu_last .* h
                resid = y_end - mean_pred
                
                log_pdf_final = -0.5 * log(2 * π * h) - (dot(resid, resid) / (2 * h))
                weights[s] = log_ratio + log_pdf_final
            end
            
            max_w = maximum(weights)
            if max_w == -Inf
                ℓ += -1e12
            else
                sum_exp = sum(exp.(weights .- max_w))
                log_lik_step = max_w + log(sum_exp) - log(S)
                ℓ += log_lik_step
            end
        end
        return -ℓ
    end
    return neg_log_lik
end

function generate_normalized_noise_paths(M, S)
    noise_raw = randn(M-1, S)
    noise_normalized = similar(noise_raw)
    for s in 1:S
        path = view(noise_raw, :, s)
        noise_normalized[:, s] = (path .- mean(path)) ./ std(path)
    end
    return noise_normalized
end

# ==============================================================================
# UNCIÓN DE GENERACIÓN DE DATOS (Cálculo pesado)
# ==============================================================================

function generar_datos_monte_carlo(; J=50, sigma_vals=[1e-5, 1e-6])
    println("=== Iniciando Generación de Datos Monte Carlo (J=$J) ===")
    
    # Parámetros Físicos
    β_real = 2.55504e-6
    μ_real = 1/(40*365.25)
    γ_real = 1/55
    N = 10_000
    I0 = 1000
    
    factor_escala = 365.25 * 10 
    μ_scaled = μ_real * factor_escala
    γ_scaled = γ_real * factor_escala
    
    # Guardamos los parámetros físicos en una tupla para pasarlos a la gráfica
    params_fisicos = (beta=β_real, mu=μ_real, gamma=γ_real, N=N, factor=factor_escala)

    configs = [
        (M=4,   S=10,   Label="SMLE (M=4, S=10)"),
        (M=10,  S=50,   Label="SMLE (M=10, S=50)"),
        (M=50,  S=250,  Label="SMLE (M=50, S=250)") 
    ]
    years_range = 1:1:10
    beta_guess = 0.001 
    
    all_results = Dict()
    all_obs = Dict()
    times_common = []

    for sigma_val in sigma_vals
        println("\n--- Procesando σ = $sigma_val ---")
        
        σ_scaled = sigma_val * sqrt(factor_escala)
        p_fixed_lik = [γ_scaled, μ_scaled, σ_scaled, N]
        
        results_df = DataFrame(Run=Int[], Method=String[], Year=Float64[], Beta_Est=Float64[])
        obs_matrix = []
        
        for j in 1:J
            print("Sim $j/$J | ")
            sol = simulate_sis_sde(β_real, γ_real, μ_real, sigma_val, [I0], N, 365.25*10, saveat=365.25, dt=0.0025)
            Abs_I = [x[1] for x in sol.u]
            
            if j == 1 && isempty(times_common)
                times_common = sol.t ./ 365.25
            end
            if j == 1
                obs_matrix = zeros(length(Abs_I), J)
            end
            if length(Abs_I) == size(obs_matrix, 1)
                obs_matrix[:, j] = Abs_I
            end
            
            I_norm = clamp.(Abs_I/N, 1e-8, 1.0 - 1e-8)
            times_norm = sol.t / factor_escala
            I_lampertti = (1/(σ_scaled*N)) .* log.(I_norm ./ (1 .- I_norm))
            checkpoints = [findfirst(x -> x >= y/10, times_norm) for y in years_range]

            # Estimación SSE
            theta = [beta_guess]
            for (i, idx) in enumerate(checkpoints)
                if isnothing(idx); continue; end
                func = neg_log_lik_SSE(reshape(I_lampertti[1:idx],:,1), reshape(times_norm[1:idx],:,1), p_fixed_lik)
                res = optimize(func, theta)
                est = Optim.minimizer(res)[1]
                theta = [est]
                push!(results_df, (j, "SSE", years_range[i], est))
            end
            
            # Estimación SMLE
            for conf in configs
                theta = [beta_guess]
                noise = generate_normalized_noise_paths(conf.M, conf.S)
                for (i, idx) in enumerate(checkpoints)
                    if isnothing(idx); continue; end
                    func = neg_log_lik_SMLE_Bridge(reshape(I_lampertti[1:idx],:,1), reshape(times_norm[1:idx],:,1), conf.M, conf.S, noise, p_fixed_lik)
                    res = optimize(func, theta)
                    est = Optim.minimizer(res)[1]
                    theta = [est]
                    push!(results_df, (j, conf.Label, years_range[i], est))
                end
            end
        end
        all_results[sigma_val] = results_df
        all_obs[sigma_val] = obs_matrix
    end
    
    println("\nDatos completados con éxito.")
    
    # Retornamos todo lo necesario para graficar
    return all_results, all_obs, times_common, configs, params_fisicos, sigma_vals
end


# ==============================================================================
# 3. FUNCIÓN DE GRAFICACIÓN MODIFICADA (Márgenes corregidos y Retorno Doble)
# ==============================================================================

# ==============================================================================
# 3. FUNCIÓN DE GRAFICACIÓN MODIFICADA (Leyendas externas en ambas figuras)
# ==============================================================================

function graficar_resultados_monte_carlo(all_results, all_obs, times_common, configs, params_fisicos, sigma_vals)
    println("Generando visualización...")
    
    β_real = params_fisicos.beta
    μ_real = params_fisicos.mu
    γ_real = params_fisicos.gamma
    N = params_fisicos.N
    factor_escala = params_fisicos.factor

    # Función local para Xi
    calc_xi(sig) = (1/sig^2)*(sqrt(β_real^2 - (2*(sig^2)*(μ_real+γ_real))) - (β_real-(sig^2)*N))

    # --- LÓGICA DE COLORES ---
    red_palette = range(colorant"lightcoral", stop=colorant"darkred", length=length(configs))
    scores = [(i, (c.M + c.S)/2) for (i, c) in enumerate(configs)]
    sort!(scores, by = x -> x[2])
    
    color_map = Dict{String, Color}()
    color_map["SSE"] = colorant"gray" 
    for (rank, (original_idx, score)) in enumerate(scores)
        label = configs[original_idx].Label
        color_map[label] = red_palette[rank]
    end

    default(fontfamily="Computer Modern", grid=true, gridstyle=:dash, gridalpha=0.3)
    
    # ==========================================================================
    # GRÁFICA 1: DINÁMICA DE LA ENFERMEDAD (Leyenda Externa)
    # ==========================================================================
    p_dinamica = plot(ylabel="Infectados simulados", 
                      xlabel="Tiempo (Años)",
                      title="Dinámica de la enfermedad (50 simulaciones)", 
                      title_location=:left, titlefontsize=12,
                      xticks=0:1:10, 
                      markersize=5,
                      legend=:outertop, legend_columns=2, # <--- LEYENDA AFUERA Y EN 2 COLUMNAS
                      foreground_color_legend=:black, background_color_legend=:white,
                      top_margin=5Plots.mm, bottom_margin=5Plots.mm, size=(850, 450), dpi=300)

    colores_dinamica = [:dodgerblue, :darkorange]
    
    for (idx, sig) in enumerate(sigma_vals)
        obs_matrix = all_obs[sig]
        mu_obs = mean(obs_matrix, dims=2)[:]
        lo_obs = [quantile(obs_matrix[i,:], 0.025) for i in 1:length(mu_obs)]
        up_obs = [quantile(obs_matrix[i,:], 0.975) for i in 1:length(mu_obs)]
        
        plot!(p_dinamica, times_common, mu_obs, ribbon=(mu_obs .- lo_obs, up_obs .- mu_obs),
            fillalpha=0.2, color=colores_dinamica[idx], lw=2, 
            label="Media e IC 95% (σ=$(sig))")
            
        hline!(p_dinamica, [calc_xi(sig)], color=colores_dinamica[idx], ls=:dashdot, lw=1.5, 
               label="ξ (σ=$(sig))")
    end

    # ==========================================================================
    # PRE-CÁLCULO DE LÍMITES GLOBALES (SOLO PARA SESGO)
    # ==========================================================================
    methods = ["SSE"; [c.Label for c in configs]]
    markers = [:rect, :circle, :utriangle, :star5]
    
    margen = 0.05
    upper_limit = β_real * (1 + margen)
    lower_limit = β_real * (1 - margen)

    min_bias, max_bias = lower_limit, upper_limit

    for sig in sigma_vals
        df = all_results[sig]
        for method in methods
            sub = filter(r -> r.Method == method, df)
            gdf = groupby(sub, :Year)
            stats = combine(gdf, :Beta_Est => mean => :Mean)
            
            means = stats.Mean ./ factor_escala
            min_bias = min(min_bias, minimum(means))
            max_bias = max(max_bias, maximum(means))
        end
    end

    ylims_bias = (min_bias * 0.98, max_bias * 1.02)

    # ==========================================================================
    # GRÁFICA 2: RESULTADOS DE ESTIMADORES (Leyenda Global)
    # ==========================================================================
    
    # 1. Gráfica Fantasma para la leyenda
    p_leg = plot(framestyle=:none, showaxis=false, grid=false, bottom_margin=2Plots.mm)
    
    plot!(p_leg, [NaN], [NaN], color=:black, ls=:dash, lw=1.5, label="β real")
    plot!(p_leg, [NaN], [NaN], color=:green, alpha=0.3, lw=4, label="Margen ±5%")
    for (k, method) in enumerate(methods)
        plot!(p_leg, [NaN], [NaN], color=color_map[method], marker=markers[mod1(k,4)], ms=4, lw=1.5, label=method)
    end
    
    plot!(p_leg, legend=:top, legend_columns=3, legendfontsize=8, 
          foreground_color_legend=:black, background_color_legend=:white)

    bias_plots = []
    var_plots = []

    # 2. Construimos los 4 paneles
    for (idx, sig) in enumerate(sigma_vals)
        df = all_results[sig]
        
        # PLOT SESGO 
        pb = plot(title="Estimadores (σ = $sig)", titlefontsize=10,
                  xticks=0:2:10, xformatter=:none,
                  yformatter = y -> @sprintf("%.2e", y),
                  ylims=ylims_bias, 
                  legend=:none, left_margin=15Plots.mm, top_margin=5Plots.mm)
        
        hspan!(pb, [lower_limit, upper_limit], color=:green, alpha=0.15)
        hline!(pb, [lower_limit, upper_limit], color=:green, linestyle=:dash, lw=1)
        hline!(pb, [β_real], color=:black, ls=:dash, lw=1.5)

        # PLOT VARIANZA
        pv = plot(xlabel="Años (T)", xticks=0:2:10,
                  title="Varianza (σ = $sig)", titlefontsize=10,
                  yscale=:log10,
                  legend=:none, left_margin=15Plots.mm)

        for (k, method) in enumerate(methods)
            sub = filter(r -> r.Method == method, df)
            gdf = groupby(sub, :Year)
            stats = combine(gdf, :Beta_Est => mean => :Mean, :Beta_Est => var => :Variance)
            
            stats.Mean ./= factor_escala
            stats.Variance ./= (factor_escala^2)
            
            plot!(pb, stats.Year, stats.Mean, color=color_map[method], marker=markers[mod1(k,4)], ms=3, lw=1.5)
            plot!(pv, stats.Year, stats.Variance, color=color_map[method], marker=markers[mod1(k,4)], ms=3, lw=1.5)
        end
        
        if idx == 1
            ylabel!(pb, "Media de β estimada")
            ylabel!(pv, "Varianza de estimadores (Log)")
        end

        push!(bias_plots, pb)
        push!(var_plots, pv)
    end

    # Ensamblaje: Aumentamos un poco el espacio relativo de la leyenda a 0.12h
    l_resultados = @layout [
        leg{0.12h}
        a b
        c d
    ]
    
    p_resultados = plot(p_leg, bias_plots[1], bias_plots[2], var_plots[1], var_plots[2], 
                        layout=l_resultados, size=(850, 750), link=:x, dpi=300)
                      
    return p_dinamica, p_resultados
end

# ==============================================================================
# 4. EJECUCIÓN MODIFICADA
# ==============================================================================

# (Omito la llamada a generar_datos_monte_carlo si ya la tienes en memoria)
# resultados_mc, observaciones_mc, tiempos_mc, configuraciones, params_fis, sigmas = generar_datos_monte_carlo(...)

# Recuperamos ambas gráficas
p_dinamica, p_resultados = graficar_resultados_monte_carlo(
    resultados_mc, observaciones_mc, tiempos_mc, configuraciones, params_fis, sigmas
)

# Las mostramos por separado
display(p_dinamica)

display(p_resultados)