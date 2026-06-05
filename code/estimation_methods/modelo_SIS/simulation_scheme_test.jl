# Estimación por esquema de simulación
using Distributions
using Plots
using DifferentialEquations
using Distributions
using QuadGK
using Interpolations
using Statistics
using Distributions
using BlackBoxOptim
using CSV
using DataFrames
using Optim
using Printf
using Colors
using Random
using RCall

Random.seed!(1234)

script_dir = @__DIR__  
include(joinpath(script_dir,  "../utils/SIS_model.jl"))


# supone que la enfermedad se detiene 55 días despues de contrarse
# es decir, tau = 55-7 = 48
params = [2.55504e-6, 1e-6]
μ = 6.84463e-5
I0 = 1000
N = 10_000

γ_ajusted(τ) = 1/(7+τ)

sol = simulate_sis_sde(params[1], 1/55, μ, params[2], [I0], N, 365*10, 
    saveat = 1.0, dt = 0.001, normalized = 0.0)

# Mis observaciones en proporciones
I = [x[1] for x in sol.u]
times = sol.t
I = I/N
plot(times, I)

# Simulation-Scheme Estimation
function neg_log_lik_SSE(obs, obs_times)
    
    T, d = size(obs)

    function neg_log_lik(θ::Vector)
        β, σ = θ
        p = [β, γ, μ, σ, N, 1.0] 

        l = 0.0

        @inbounds for i in 2:T
            X_prev = obs[i-1, :]
            t_prev = obs_times[i-1, :]

            Y_curr = obs[i, :]
            t_curr = obs_times[i, :]

            Δt = (t_curr - t_prev)[1]

            try 
                Σ = g(X_prev, p, 0.0) * g(X_prev, p, 0.0)' * Δt
                μ_drift = X_prev + f(X_prev, p, 0.0) * Δt
                D = MvNormal(μ_drift, Σ)
                l += logpdf(D, Y_curr)

            catch e 
                return 1e12 
            end
        end
        
        return -l
    end

    return neg_log_lik
end

function neg_log_lik_SMLE(obs, obs_times, M, S, noise_paths)
    T = size(obs, 1)
    
    if size(noise_paths) != (M - 1, S)
         error("Dimensiones de 'noise_paths' incorrectas. Se espera ($(M-1), $(S)).")
    end

    scaled_noise = noise_paths

    function neg_log_lik(θ::Vector)
        β, σ = θ
        p = [β, γ, μ, σ, N, 1.0] 

        ℓ = 0.0

        @inbounds @simd for i in 2:T
            y_ti = obs[i-1, :]
            ti = obs_times[i-1, :]

            y_ti_plus_1 = obs[i, :] 
            ti_plus_1 = obs_times[i, :] 

            Δt = (ti_plus_1 - ti)[1]
            h = Δt / M # Tamaño de paso interno

            log_q_s_list = zeros(S) # Almacena log(phi)

            for s in 1:S
                X_curr = copy(y_ti) # X^{(s)}_{0} <- y_{t_i}
                
                # 1. M-1 pasos de Euler-Maruyama (Simulación)
                for k in 1:M-1
                    dW = scaled_noise[k, s] .* sqrt(h)
                    X_curr += f(X_curr, p, 0.0) .* h .+ g(X_curr, p, 0.0) .* dW
                end

                # X_curr es ahora z_s (el penúltimo valor simulado)
                z_s = X_curr
                
                # 2. Paso final (Densidad Normal)
                # La media para el último paso (aproximación SLE)
                μ_drift = f(z_s, p, 0.0) .* h
                Σ_drift = g(z_s, p, 0.0)*g(z_s, p, 0.0)' * h
                
                # La media completa: z_s + f(z_s)h
                μ_pred = z_s .+ μ_drift
                
                try
                    D = MvNormal(μ_pred, Σ_drift) 
                    log_q_s_list[s] = logpdf(D, y_ti_plus_1)
                catch
                    # Si logpdf falla (ej. Σ es muy pequeño), penalizamos con un valor seguro.
                    log_q_s_list[s] = -1e12 
                end
            end
            
            # 3. Log-Verosimilitud Simulada Acumulada (LogSumExp trick)
            # log(q_M_S) = log( (1/S) * sum(exp(log(phi))) ) = LogSumExp(log(phi)) - log(S)
            log_q_M_S = logsumexp(log_q_s_list) - log(S)

            ℓ += log_q_M_S
        end
        
        return -ℓ
    end

    return neg_log_lik
end

function get_jacobian_penalty(z::AbstractVector{T}, lower_bounds::Vector{Float64}, upper_bounds::Vector{Float64}) where T <: Real
    
    # Verificar que el número de límites coincida con la dimensión de los parámetros
    if length(lower_bounds) != length(upper_bounds)
        error("Los vectores de límites inferior y superior deben tener la misma longitud.")
    end

    # Sigmoide: 1 / (1 + exp(-z))
    sigmoid(z) = 1.0 / (1.0 + exp(-z))
    
    # Calcular la amplitud (b - a) fuera del bucle de optimización
    amplitude = upper_bounds .- lower_bounds

    # 1. Transformación Logit Inversa (mapea z a (a_i, b_i))
    # θ = a + (b - a) * sigmoid(z)
    s = sigmoid.(z)
    θ = lower_bounds .+ amplitude .* s
    
    # 2. Corrección del Jacobiano 
        
    # log(J_ii) = log(b_i - a_i) + log(sigmoid(z_i)) + log(1 - sigmoid(z_i))
        
    # log(b_i - a_i) se calcula a partir de 'amplitude'
    log_jacobian_term = log.(amplitude) .+ log.(s) .+ log.(1.0 .- s)
        
    # La corrección es la suma de los logaritmos negativos de los términos diagonales
    jacobian_penalty = sum(log_jacobian_term)

    return jacobian_penalty

end
    
sigmoid(z) = 1.0 / (1.0 + exp(-z))

calculate_aic(nll::Float64, k::Int) = 2.0 * k + 2.0 * nll

function logit(θ::Float64, a::Float64, b::Float64)::Float64
    p = (θ - a) / (b - θ)
    return log(p)
end

# obtención de valores iniciales
ruta_r = joinpath(@__DIR__, "../data_processing/modelo_SIS/initial_params_test.r")
R"source($ruta_r)"
μ = 1/(40*365.25)
γ = 1/(55)
times = times

# rcall( :NombreFuncionEnR, argumento1, argumento2 ... )
resultado_r = rcall(:estimate_init_params, I, times, N, μ, γ)

# 4. --- CONVERTIR RESULTADO A JULIA ---
# 'rcopy' convierte el objeto R en un Vector nativo de Julia
θ0 = rcopy(resultado_r)

θ0 = [β0]

upper_limits = [1.0, 1.0]
lower_limits = [0.0, 0.0] 
K = length(θ0)
optim_options = Optim.Options(iterations = 50000, show_trace = false);
z0 = [logit(θ0[k], lower_limits[k], upper_limits[k]) for k in 1:K]

# estimación por SSE
neg_log_lik_SSE_func = neg_log_lik_SSE(reshape(I, (length(I), 1)), reshape(times, (length(times), 1)))
sse_cost_func = z::Vector -> neg_log_lik_SSE_func(lower_limits .+ (upper_limits .- lower_limits) .* sigmoid.(z)) - get_jacobian_penalty(
    z, lower_limits, upper_limits
)

result_sse = optimize(sse_cost_func, z0)
z_sse = Optim.minimizer(result_sse)
nll_sse = Optim.minimum(result_sse) + get_jacobian_penalty(z_sse, lower_limits, upper_limits)
θ_sse = lower_limits .+ (upper_limits .- lower_limits) .* (1.0 ./ (1.0 .+ exp.(-z_sse)))


aic_sse = calculate_aic(nll_sse, K)

sim = simulate_sis_sde(θ_sse[1], γ, μ, θ_sse[2], 
    [I[1]], N, 365*10, saveat = 365, dt = 0.001, normalized = 0.0)
plot(times, [x[1] for x in sim.u])
plot!(times, I*N)


# estimación por SMLE
M = [10, 50, 100, 250, 500] # tamaño de paso
J = 50  # Número de ejecuciones para análisis estadístico

M_max = maximum(M)

all_smle_results = Vector{Dict{String, Any}}(undef, J * length(M) * 2)
idx = Threads.Atomic{Int}(0)

reshaped_I = reshape(I .+ 0.0, (length(I), 1))
reshaped_t = reshape(times, (length(times), 1))

function logsumexp(x)
    isempty(x) && return -Inf
    max_x = maximum(x)
    return max_x + log(sum(exp.(x .- max_x)))
end

Ss(x) = floor(5*x)

S_dict = Dict{Int, Int}()
for m in M
    S_dict[m] = Ss(m)
end

@show S_dict

plot([sqrt(S_dict[m])/m for m in M])


@time Threads.@threads for j in 1:J

    for m in M

        s = S_dict[m]

        noise_subset = randn(m - 1, s)

        neg_log_lik_SMLE_func =
            neg_log_lik_SMLE(reshaped_I, reshaped_t, m, s, noise_subset)

        smle_cost_func = z ->
            neg_log_lik_SMLE_func(
                lower_limits .+ (upper_limits .- lower_limits) .* sigmoid.(z)
            ) - get_jacobian_penalty(z, lower_limits, upper_limits)

        result_smle = optimize(smle_cost_func, z0)
        z_smle = Optim.minimizer(result_smle)

        nll_smle = Optim.minimum(result_smle) +
                   get_jacobian_penalty(z_smle, lower_limits, upper_limits)

        θ_smle = lower_limits .+
                 (upper_limits .- lower_limits) .* sigmoid.(z_smle)

        k = Base.Threads.atomic_add!(idx, 1) + 1
        all_smle_results[k] = Dict(
            "j" => j,
            "M" => m,
            "S" => s,
            "β" => θ_smle[1],
            "σ" => θ_smle[2],
            "NLL" => nll_smle,
            "AIC" => calculate_aic(nll_smle, K)
        )
    end
end


all_smle_results
#clean_results = all_smle_results[isassigned.(Ref(all_smle_results), eachindex(all_smle_results))]

smle_df = DataFrame(all_smle_results)

CSV.write(joinpath(script_dir, "../../data/resultados/modelo_SIS/test_results_smle.csv"), smle_df)

smle_df = CSV.read(joinpath(script_dir, "../../data/resultados/modelo_SIS/test_results_smle.csv"), DataFrame)



smle_summary = combine(
    groupby(smle_df, [:S, :M]),
    # Medias de los estimadores y métricas
    :β => mean => :beta,
    :σ => mean => :sigma,
    :NLL => mean => :NLL,
    :AIC => mean => :AIC,
    # Desviación estándar (Std)
    :β => std => :Std_beta,
    :σ => std => :Std_sigma,
    # NUEVO: Cálculo de la longitud del Intervalo de Confianza (95%)
    :β => (x -> quantile(x, 0.975) - quantile(x, 0.025)) => :CI_Length_beta,
    :σ => (x -> quantile(x, 0.975) - quantile(x, 0.025)) => :CI_Length_sigma,
    # Conteo (debe ser igual a J)
    nrow => :Count
)

# filter(smle_df, smle_df[""])

smle_summary[!, :method] = [@sprintf("SMLE(%d, %d)", row.S, row.M) for row in eachrow(smle_summary)]

# Reordenar las columnas para el formato de salida deseado (con las medias primero)
smle_summary = smle_summary[!, [:method, :beta, :sigma, :AIC, :NLL]]


z_sse = Optim.minimizer(result_sse)
nll_sse = Optim.minimum(result_sse) + get_jacobian_penalty(z_sse, lower_limits, upper_limits)
θ_sse = lower_limits .+ (upper_limits .- lower_limits) .* (1.0 ./ (1.0 .+ exp.(-z_sse)))

aic_sse = calculate_aic(nll_sse, K)


sse_summary = DataFrame(
    method = "SSE",
    beta = θ_sse[1],
    sigma = θ_sse[2],
    NLL = nll_sse,
    AIC = aic_sse,
)

final_summary = vcat(smle_summary, sse_summary, cols=:union)
sort!(final_summary, :AIC)

display(final_summary)



time_points = collect(0.0:0.1:1.0)
nSims = 100

# --- Funciones auxiliares ---
is_smle(method) = occursin("SMLE", method)

function extract_MS(method_str)
    nums = parse.(Int, split(split(method_str, '(')[2][1:end-1], ","))
    return nums[1], nums[2]
end

# Listas de valores
M_values = unique([extract_MS(row.method)[2] for row in eachrow(final_summary) if is_smle(row.method)])
S_values = unique([extract_MS(row.method)[1] for row in eachrow(final_summary) if is_smle(row.method)])
minS, maxS = minimum(S_values), maximum(S_values)

# Asignar markers por M
marker_list = [:square, :diamond, :utriangle, :cross, :diamond, :utriangle, :cross]
marker_map = Dict(M => marker_list[i] for (i, M) in enumerate(sort(M_values)))

# Gradiente azul para S
function color_from_S(S)
    α = (S - minS) / (maxS - minS + 1e-9)
    return RGB((1-α)*0.7, (1-α)*0.85, (1-α)*1.0 + α*0.4) # azul claro→oscuro
end

times

function plot_comparison(final_summary::DataFrame)
    
    # 1. GENERAR EL GRÁFICO PRINCIPAL (t=0 a t=10)
    
    p_main = plot(times, I .* N, label="Datos observados", 
                  lw=2, marker=:circle, color=:orange,
                  title="Ajuste de Estimadores y Convergencia de Modelos",
                  xlabel="Tiempo",
                  ylabel="Prevalencia Absoluta (I)",
                  legend=:topleft,
                  size=(800, 600),
)
    
    M_plotted_main = Set{Int}() 

    time_points = times

    # --- LOOP PRINCIPAL (Genera todas las trayectorias para el main plot) ---
    for row in eachrow(final_summary)

        if !is_smle(row.method) && row.method != "SSE"
            continue
        end

        # REEMPLAZO DE LA LÓGICA DE SIMULACIÓN DIRECTA (nSims=100)
        nSims = 100
        I_paths = zeros(length(time_points), nSims) # (Tiempo x Simulación)
        
        for t_idx in 1:nSims
            # NOTA: Se asume que simulate_sis_sde retorna una estructura sol
            sol = simulate_sis_sde(row.beta, γ, μ, row.sigma,
                                   [I[1]*N], N, 10,
                                   saveat=1.0, dt=0.001, normalized=0.0)
            # Almacenamos el vector de la solución en una columna
            I_paths[:, t_idx] = first.(sol.u) 
        end

        # Cálculo de la media sobre la dimensión de las simulaciones (Dim 2)
        mean_path = mean(I_paths, dims=2)[:] 

        # Configuración de estilo
        if row.method == "SSE"
            plot!(p_main, time_points, mean_path, lw=2, color=:red, label="SSE", marker=:circle)
            continue
        end

        # --- SMLE ---
        S_val, M_val = extract_MS(row.method)
        color = color_from_S(S_val)
        marker = marker_map[M_val]

        # Etiquetado (Solo la primera M)
        if M_val in M_plotted_main
            label = "" 
        else
            label = "SMLE(M=$M_val)"
            push!(M_plotted_main, M_val)
        end
        
        # Ploteo de la línea principal
        plot!(p_main, time_points, mean_path,
              lw=2, color=color,
              marker=marker, markersize = 3, label=label)
    end
    # --- FIN DEL LOOP PRINCIPAL ---
-

    # 3. CREAR EL PLOT PARA LA BARRA DE COLOR (LEYENDA SUPERIOR)
    # ... (código de p_cbar) ...

    S_palette = [color_from_S(s) for s in LinRange(minS, maxS, 100)];

    S_data_range = collect(LinRange(minS, maxS, 100))


    # Creamos un plot ficticio de 1x1 para sostener el colorbar
    heatmap!(p_main, reshape(S_data_range, 100, 1), color=S_palette, alpha=0.0, colorbar=true, cbar_title="S")

    # 4. COMBINAR GRÁFICOS (SOLUCIÓN ESTRUCTURAL DEFINITIVA)
     

    # Definimos el layout usando un macro que nos permita especificar las proporciones
    layout_matrix = @layout [a ; b c]

    p_final = plot(        # a
        p_main,          # b
        size = (1400, 600)
    )

    display(p_final)
end
    
plot_comparison(final_summary)


function plot_histograms_beta!(
    df;
    β_true,
    β_init,
    bins = 20
)
    Ms = sort(unique(df.M))
    Ss = sort(unique(df.S))

    plots = []

    for m in Ms, s in Ss
        df_sub = filter(row -> row.M == m && row.S == s, df)
        βvals = df_sub.β

        μ̂ = mean(βvals)
        σ̂ = std(βvals)

        p = histogram(
            βvals;
            normalize = :pdf,
            legend = true,
            title = "M=$m, S=$s",
            xlabel = "β",
            label = "Muestra"
        )

        # Normal ajustada (solo si hay variabilidad)
        if σ̂ > 0
            xgrid = range(minimum(βvals), maximum(βvals), length = 200)
            pdf_vals = pdf.(Normal(μ̂, σ̂), xgrid)
            plot!(p, xgrid, pdf_vals; linewidth = 2, label = "Normal ajustada")
        end

        # Valor verdadero
        vline!(p, [β_true]; linestyle = :dash, linewidth = 2, label = "Valor real")

        # Valor inicial
        vline!(p, [β_init]; linestyle = :dot, linewidth = 2, label = "Valor inicial")

        push!(plots, p)
    end

    plot(
        plots...;
        layout = (length(Ms), length(Ss)),
        size = (1200, 800)
    )
end


β_true = params[1]        # tu valor verdadero
β_init = θ0[1]           # tu valor inicial

plot_histograms_beta!(
    smle_df;
    β_true = β_true,
    β_init = β_init
)

function plot_normals_beta!(
    df;
    β_true,
    β_init
)
    Ms = sort(unique(df.M))
    Ss = sort(unique(df.S))

    plots = []

    for m in Ms, s in Ss
        df_sub = filter(row -> row.M == m && row.S == s, df)
        βvals = df_sub.β

        μ̂ = mean(βvals)
        σ̂ = std(βvals)

        # Rango de graficación
        if σ̂ > 0
            xmin = μ̂ - 4σ̂
            xmax = μ̂ + 4σ̂
        else
            xmin = μ̂ * 0.999
            xmax = μ̂ * 1.001
        end

        xgrid = range(xmin, xmax, length = 300)

        p = plot(
            xgrid,
            σ̂ > 0 ? pdf.(Normal(μ̂, σ̂), xgrid) : zeros(length(xgrid));
            linewidth = 2,
            label = "Normal ajustada",
            title = "M=$m, S=$s",
            xlabel = "β",
            ylabel = "Densidad",
            legend = true
        )

        # Valor verdadero
        vline!(p, [β_true]; linestyle = :dash, linewidth = 2, label = "Valor real")

        # Valor inicial
        vline!(p, [β_init]; linestyle = :dot, linewidth = 2, label = "Valor inicial")

        push!(plots, p)
    end

    plot(
        plots...;
        layout = (length(Ms), length(Ss)),
        size = (1200, 800)
    )
end

plot_normals_beta!(
    smle_df;
    β_true,
    β_init
)

using Statistics
using Distributions
using StatsPlots
using Plots

function plot_scaled_beta!(
    df;
    β_true,
    N,
    Iβ_inv = nothing
)
    Ms = sort(unique(df.M))
    Ss = sort(unique(df.S))

    plots = []

    for m in Ms, s in Ss
        df_sub = filter(row -> row.M == m && row.S == s, df)

        Z = sqrt(N) .* (df_sub.β .- β_true)

        μ̂ = mean(Z)
        σ̂ = std(Z)

        xmin = μ̂ - 4σ̂
        xmax = μ̂ + 4σ̂
        xgrid = range(xmin, xmax, length = 300)

        p = plot(
            xgrid,
            pdf.(Normal(μ̂, σ̂), xgrid);
            linewidth = 2,
            label = "Normal ajustada",
            title = "Escalada √N — M=$m, S=$s",
            xlabel = "√N (β̂ − β₀)",
            ylabel = "Densidad",
            legend = true
        )

        # Normal teórica (si se da)
        if Iβ_inv !== nothing
            plot!(
                p,
                xgrid,
                pdf.(Normal(0, sqrt(Iβ_inv)), xgrid);
                linestyle = :dash,
                linewidth = 2,
                label = "Normal teórica"
            )
        end

        # Línea en 0
        vline!(p, [0.0]; linewidth = 2, label = "0")

        # Anotación del sesgo escalado
        annotate!(
            p,
            (μ̂, maximum(pdf.(Normal(μ̂, σ̂), xgrid))*0.8,
             text("mean = $(round(μ̂, sigdigits=3))", 8))
        )

        push!(plots, p)
    end

    plot(
        plots...;
        layout = (length(Ms), length(Ss)),
        size = (1200, 800)
    )
end

N = length(I) - 1
plot_scaled_beta!(smle_df; β_true, N)


