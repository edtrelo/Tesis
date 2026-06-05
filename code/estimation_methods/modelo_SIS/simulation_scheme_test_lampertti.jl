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
using LinearAlgebra
using Dates
using LaTeXStrings



Random.seed!(123)

# Llamado de funciones que definen el modelo SIS
script_dir = @__DIR__  
include(joinpath(script_dir,  "../utils/SIS_model.jl"))

# Estimación por esquea de simulación
function neg_log_lik_SSE(obs, obs_times)
    
    T_len = size(obs, 1) # Usamos T_len para no confundir con T tiempo final

    function neg_log_lik(θ::Vector)
        β = θ[1] 
        p = [β, γ, μ, σ, N] 

        l = 0.0

        @inbounds for i in 2:T_len
            X_prev = obs[i-1] # Asumiendo 1D, tomamos el escalar
            t_prev = obs_times[i-1]

            Y_curr = obs[i]
            t_curr = obs_times[i]

            Δt = t_curr - t_prev
            
            # Drift determinista
            drift = f_lampertti([X_prev], p, 0.0)[1] 
            
            μ_pred = X_prev + drift * Δt
            
            # LogNormal(mean, var) = -0.5 * log(2π * var) - (x - mean)^2 / (2*var)
            # En Lamperti la varianza es 1 * Δt
            var = Δt 
            resid = Y_curr - μ_pred
            
            l += -0.5 * log(2 * π * var) - (resid^2 / (2 * var))
        end
        
        return -l # Retornamos negativo para minimizar
    end

    return neg_log_lik
end


# Definición de funciones SMLE
# Versión estándar
function neg_log_lik_SMLE(obs, obs_times, M, S, noise_paths)
    T = size(obs, 1)
    
    if size(noise_paths) != (M - 1, S)
         error("Dimensiones de 'noise_paths' incorrectas. Se espera ($(M-1), $(S)).")
    end

    scaled_noise = noise_paths

    function neg_log_lik(θ::Vector)
        β = θ[1]
        p = [β, γ, μ, σ, N] 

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
                    X_curr += f_lampertti(X_curr, p, 0.0) .* h .+ dW
                end

                # X_curr es ahora z_s (el penúltimo valor simulado)
                z_s = X_curr
                
                # 2. Paso final (Densidad Normal)
                # La media para el último paso (aproximación SLE)
                μ_drift = f_lampertti(z_s, p, 0.0) .* h
                Σ_drift = [1] * h
                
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


# Versión mejorada
function neg_log_lik_SMLE_Bridge(obs, obs_times, M, S, noise_paths)
    T_len = size(obs, 1)
    
    # Validación de seguridad
    if size(noise_paths, 1) != M-1
        error("noise_paths debe tener tamaño (M-1, S). Tienes $(size(noise_paths)).")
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

            # --- CAMBIO PRINCIPAL AQUÍ: Threads.@threads ---
            # Esto distribuye las iteraciones 's' entre los núcleos disponibles
            Base.Threads.@threads for s in 1:S
                
                # IMPORTANTE: Dentro del hilo, las variables temporales deben ser 
                # locales para evitar condiciones de carrera.
                
                u_curr = copy(y_start) 
                log_ratio = 0.0 
                
                for k in 1:M-1
                    τ = t_start + (k-1)*h
                    time_left = t_end - τ
                    
                    mu_bridge = (y_end - u_curr) ./ time_left
                    mu_model = f_lampertti(u_curr, p, 1.0)
                    drift_diff = mu_model - mu_bridge
                    
                    # Acceso seguro a noise_paths (lectura concurrente está permitida)
                    dW_val = noise_paths[k, s] * sqrt(h)
                    dW_vec = [dW_val] 
                    
                    u_next = u_curr + mu_bridge .* h + dW_vec
                    
                    log_ratio += dot(drift_diff, dW_vec) - 0.5 * dot(drift_diff, drift_diff) * h
                    
                    u_curr = u_next
                end
                
                # Paso final
                mu_last = f_lampertti(u_curr, p, 1.0)
                mean_pred = u_curr + mu_last .* h
                resid = y_end - mean_pred
                
                log_pdf_final = -0.5 * log(2 * π * h) - (dot(resid, resid) / (2 * h))
                
                # Escritura segura: Cada hilo escribe en un índice único 's'
                weights[s] = log_ratio + log_pdf_final
            end
            # --- FIN DEL BLOQUE PARALELO ---
            
            # La reducción (suma/max) se hace secuencialmente después de que los hilos terminan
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
    # Generamos ruido crudo (M-1 pasos, S caminos)
    # noise_raw tiene dimensiones (M-1, S)
    noise_raw = randn(M-1, S)
    
    # Creamos la matriz de salida
    noise_normalized = similar(noise_raw)
    
    # Iteramos sobre cada camino (columna) para normalizarlo
    for s in 1:S
        path_increments = view(noise_raw, :, s)
        
        # Opción A: Estricta según la fórmula del paper (Solo escala la varianza/segundo momento)
        # Ver ecuación [cite: 531]
        # rms = sqrt(mean(path_increments.^2))
        # noise_normalized[:, s] = path_increments ./ rms
        
        # Opción B: Normalización Estadística Completa (Recomendada y común en finanzas)
        # Fuerza Media = 0 y Desviación Estándar = 1 exacta para el camino.
        # Esto elimina sesgos en la tendencia y en la volatilidad del camino simulado.
        μ_path = mean(path_increments)
        σ_path = std(path_increments) # Usa denominador N-1 por defecto en Julia
        
        # (X - Media) / DesvStd
        noise_normalized[:, s] = (path_increments .- μ_path) ./ σ_path
    end
    
    return noise_normalized
end


function configurar_simulacion(nuevo_sigma; seed=123)
    Random.seed!(seed)
    
    println("--- Configurando nueva simulación con σ = $nuevo_sigma ---")

    # 1. Actualizar el parámetro sigma en el vector global 'params'
    # Como params es un arreglo (mutable), podemos modificar su contenido sin 'global'
    params[2] = nuevo_sigma

    # 2. Correr la simulación SDE
    sol = simulate_sis_sde(params[1], params[4], params[3], params[2], 
                           [I0], N, 365.25*10, 
                           saveat = 365.25, dt = 0.0025, normalized = 0.0)

    # 3. Actualizar variables de observación
    # Aquí sí usamos global porque estamos redefiniendo la variable completa
    global Abs_I = [x[1] for x in sol.u]
    global times_abs = sol.t
    global I = Abs_I ./ N
    
    # 4. Actualizar parámetros escalados
    T_total = 365.25 * 10
    global μ = params[3] * T_total
    global γ = params[4] * T_total
    global σ = params[2] * sqrt(T_total) 
    global times = times_abs ./ T_total

    # 5. Transformación de Lamperti
    # Usamos las variables globales (I, σ, N) directamente, sin poner 'global' dentro de la fórmula
    I_seguro = clamp.(I, 1e-8, 1.0 - 1e-8)
    global I_lampertti = (1 / (σ * N)) .* log.(I_seguro ./ (1 .- I_seguro))

    # 6. Recalcular Checkpoints
    global years_range = 1:1:10
    global checkpoints = [findfirst(x -> x >= y/10, times) for y in years_range]

    println("Datos regenerados y variables globales actualizadas correctamente.\n")
end

configurar_simulacion(1e-6)


function get_beta_estimation_plot(β0::Float64; error_relativo_pct = 5.0)

    # 0. DEFINICIÓN DE ESCALA
    total_dias = 365.25 * 10
    factor_escala = total_dias 

    # ==========================================
    # PARTE A: CÁLCULO SSE (EULER)
    # ==========================================
    println("Calculando línea base (SSE - Euler)...")
    df_sse = DataFrame(Year = Float64[], Beta_Est = Float64[])
    theta_sse = [β0] 
    
    for (i, idx_end) in enumerate(checkpoints)
        if isnothing(idx_end); continue; end
        yr = years_range[i]
        
        obs_slice = reshape(I_lampertti[1:idx_end], :, 1)
        t_slice = reshape(times[1:idx_end], :, 1)
        
        func_sse = neg_log_lik_SSE(obs_slice, t_slice)
        res_sse = optimize(func_sse, theta_sse)
        beta_sse_raw = Optim.minimizer(res_sse)[1]
        theta_sse = [beta_sse_raw]
        push!(df_sse, (yr, beta_sse_raw))
    end
    println("SSE completado.\n")

    # ==========================================
    # PARTE B: CÁLCULO SMLE
    # ==========================================
    results_comparison = DataFrame(
        Year = Float64[], Beta_Est = Float64[], 
        Config = String[], M = Int[], S = Int[]
    )

    for conf in configs
        println("Corriendo configuración: $(conf.Label)")
        noise_conf = generate_normalized_noise_paths(conf.M, conf.S)
        current_theta = [β0] 

        for (i, idx_end) in enumerate(checkpoints)
            if isnothing(idx_end); continue; end
            yr = years_range[i]
            
            obs_slice = reshape(I_lampertti[1:idx_end], :, 1)
            t_slice = reshape(times[1:idx_end], :, 1)

            func_smle = neg_log_lik_SMLE_Bridge(obs_slice, t_slice, conf.M, conf.S, noise_conf)
            res = optimize(func_smle, current_theta) 
            beta_smle_raw = Optim.minimizer(res)[1]
            current_theta = [beta_smle_raw]

            push!(results_comparison, (yr, beta_smle_raw, conf.Label, conf.M, conf.S))
            print(".")
        end
        println(" Ok")
    end

    # ==========================================
    # PARTE C: CREACIÓN DE LOS SUBPLOTS
    # ==========================================
    
    # --- 1. Subplot Superior: Observaciones ---
    p_obs = scatter(times_abs ./ 365.25, Abs_I, 
        title = "A. Serie de tiempo de infectados simulados",
        titlefontsize = 10,
        title_location = :left,
        ylabel = "Número de infectados",
        # label = "Datos observados simulados", # Ya no hace falta label si quitamos legend
        legend = false,       # <--- CAMBIO: Quitamos la legend aquí
        color = :black, 
        grid = :false, 
        xformatter = :none,
        xlabel = "",
        bottom_margin = 10Plots.mm, # <--- CAMBIO: Aumentamos margen positivo para separar los plots
        left_margin = 10Plots.mm,   
        markersize = 4,
    )
    plot!(p_obs, times_abs ./ 365.25, Abs_I, label=:none, color=:black, lw=1)
    
    # --- 2. Subplot Inferior: Convergencia ---
    beta_real_diario = params[1]
    margen = beta_real_diario * (error_relativo_pct / 100.0)
    upper = beta_real_diario + margen
    lower = beta_real_diario - margen

    p_race = plot(
        title = "B. Convergencia de estimadores",
        titlefontsize = 10,
        title_location = :left,
        xlabel = "Años de Observación (T)",
        ylabel = "β estimada, para días",
        
        # --- AJUSTES DE ESPACIADO ---
        # top_margin = 15Plots.mm, # <--- CAMBIO: ELIMINADO. Esto despegaba el título del plot.
        left_margin = 10Plots.mm,  
        guidepadding = 10,         
        
        legend_font_pointsize = 7,
        # background_color_legend = RGBA(1,1,1,0.6), # Opcional: mantiene fondo semitransparente pero sin borde
        xticks = 0:2:10,
        legend = :bottomright,
        grid = :false
    )

    # 1. Banda Sombreada (Fondo)
    hspan!(p_race, [lower, upper], color = :green, alpha = 0.1, label = "Margen del $error_relativo_pct% de error relativo")
    
    # 2. LÍNEAS PUNTEADAS VERDES
    hline!(p_race, [lower, upper], 
           color = :green, 
           linestyle = :dot,  
           lw = 1.5, 
           alpha = 0.6,       
           label = ""         
    )

    # 3. Línea Real
    hline!(p_race, [beta_real_diario], label = "β real", color = :black, lw = 2, ls = :dash)

    # Graficar SSE
    plot!(p_race, df_sse.Year, df_sse.Beta_Est ./ factor_escala, 
          label = "SSE", color = :gray40, marker = :star5, lw = 2, linestyle = :dashdot)

    # Graficar SMLE
    colors = [:red, :blue, :orange]
    markers = [:cross, :circle, :square]
    
    for (i, conf) in enumerate(configs)
        df_sub = filter(r -> r.Config == conf.Label, results_comparison)
        plot!(p_race, df_sub.Year, df_sub.Beta_Est ./ factor_escala, 
            label = conf.Label, 
            color = colors[mod1(i, length(colors))], 
            marker = markers[mod1(i, length(markers))],
            lw = 2)
    end

    # ==========================================
    # PARTE D: UNIÓN FINAL
    # ==========================================
    
    plot(p_obs, p_race, 
         layout = grid(2, 1, heights=[0.3, 0.7]), 
         size = (950, 800), 
         link = :x,
         #plot_title = "Análisis de donvergencia",
         plot_title_vspan = 0.05
    )
end

# Configuración global
default(
    fontfamily = "Computer Modern",
    dpi = 300,
    tickfontsize = 10,
    legend_font_pointsize = 8,
    legendfontsize = 14,
    grid = :false,
    foreground_color_legend = nothing # <--- CAMBIO: Esto quita el borde del legend por default
)

# Ejecutar
beta_inicial = 0.001 
p_final = get_beta_estimation_plot(beta_inicial)
di

# Simulation-Scheme Estimation




# Llamado de funciones definidas en R para obtener los estimados de σ
ruta_r = joinpath(@__DIR__, "../data_processing/modelo_SIS/initial_params_test.r")
R"source($ruta_r)"


# m0, γ0
γ0 = 1/(55/(365.25*10))
μ0 = 1/4
times_year = times / (365.25*10) 

# rcall( :NombreFuncionEnR, argumento1, argumento2 ... )
resultado_r = rcall(:estimate_init_params_2, I, times_year, N, μ0, γ0)

μ = μ0
γ = γ0
σ = σ*sqrt(365.25*10)
# 4. --- CONVERTIR RESULTADO A JULIA ---
# 'rcopy' convierte el objeto R en un Vector nativo de Julia
β0, σ0 = rcopy(resultado_r)

θ0 = [β0]

# lamperti Transformación
I_lampertti = (1/(σ0*N))*log.(I ./ (1 .- I))

# estimación por SSE
neg_log_lik_SSE_func = neg_log_lik_SSE(reshape(I_lampertti, (length(I_lampertti), 1)), reshape(times_year, (length(times_year), 1)))

result_sse = optimize(neg_log_lik_SSE_func, θ0)
z_sse = Optim.minimizer(result_sse)

# upper_limits = [1.0, 1/(20), 1/(20/365.25)]
# lower_limits = [0.0, 1/(60), 1/(60/365.25)] 
# K = length(θ0)
# optim_options = Optim.Options(iterations = 50000, show_trace = false);
# z0 = [logit(θ0[k], lower_limits[k], upper_limits[k]) for k in 1:K]

# # estimación por SSE
# neg_log_lik_SSE_func = neg_log_lik_SSE(reshape(I, (length(I), 1)), reshape(times_year, (length(times_year), 1)))
# sse_cost_func = z::Vector -> neg_log_lik_SSE_func(lower_limits .+ (upper_limits .- lower_limits) .* sigmoid.(z)) - get_jacobian_penalty(
#     z, lower_limits, upper_limits
# )

# result_sse = optimize(sse_cost_func, z0)
# z_sse = Optim.minimizer(result_sse)
# nll_sse = Optim.minimum(result_sse) + get_jacobian_penalty(z_sse, lower_limits, upper_limits)
# θ_sse = lower_limits .+ (upper_limits .- lower_limits) .* (1.0 ./ (1.0 .+ exp.(-z_sse)))



# --- 1. CONFIGURACIÓN DEL TORNEO ---




println("Iniciando Torneo de Convergencia (T -> ∞)...")

beta_real = params[1]
gamma_real = params[4]

# --- 2. EJECUCIÓN ---

for conf in configs
    println("\nCorriendo configuración: $(conf.Label)")
    
    # Generamos ruido específico para esta configuración (M, S)
    # Lo generamos una vez grande para reusar (consistencia interna)
    noise_conf = generate_normalized_noise_paths(conf.M, conf.S)
    
    # Warm-start para esta configuración
    current_theta = [0.1]
    
    for (i, idx_end) in enumerate(checkpoints)
        if isnothing(idx_end); continue; end
        
        yr = years_range[i]
        
        # Cortar datos (Ventana Expansiva)
        obs_slice = reshape(I_lampertti[1:idx_end], :, 1)
        t_slice = reshape(times_year[1:idx_end], :, 1)

        # Función de costo
        func_smle = neg_log_lik_SMLE_Bridge(obs_slice, t_slice, conf.M, conf.S, noise_conf)
        # smle_cost_func = z::Vector -> func_smle(lower_limits .+ (upper_limits .- lower_limits) .* sigmoid.(z)) - get_jacobian_penalty(
        #     z, lower_limits, upper_limits
        # )

        # result_sse = optimize(smle_cost_func, z0)
        # z_sse = Optim.minimizer(result_sse)
        # nll_sse = Optim.minimum(result_sse) + get_jacobian_penalty(z_sse, lower_limits, upper_limits)
        # θ_smle = lower_limits .+ (upper_limits .- lower_limits) .* (1.0 ./ (1.0 .+ exp.(-z_sse)))
        
        # Optimizar (usando el valor anterior como punto de partida)
        res = optimize(func_smle, current_theta)
        current_beta = Optim.minimizer(res)[1]
        # current_beta = θ_smle[1]
        #current_mu =  Optim.minimizer(res)[2]
        #current_gamma =  Optim.minimizer(res)[3]
        
        # Guardar
        #err = abs(current_beta - beta_real) / beta_real
        push!(results_comparison, (yr, current_beta, 
        #current_mu, current_gamma, 
        conf.Label, conf.M, conf.S))
        
        print(".") # Barra de progreso simple
    end
end
println("\n¡Torneo finalizado!")

# --- 3. GRAFICAR LA COMPETENCIA CON BANDAS DE ERROR ---

# Definir el porcentaje de error relativo deseado (ej. 5%)
error_relativo_pct = 1.0 
margen = beta_real * (error_relativo_pct / 100.0)
upper_bound = beta_real + margen
lower_bound = beta_real - margen

# A. Inicializar el plot
p_race = plot(
    title = "Convergencia de Estimadores (Bandas de $error_relativo_pct% Error)",
    xlabel = "Años de Observación (T)",
    ylabel = "Beta Estimado",
    legend = :outerright, # Mover leyenda afuera para no tapar
    size = (1000, 600)
    #margin = 5Plots.mm
)

# 1. Dibujar el "Túnel" de Error (Área sombreada o Rayas)
# Opción A: Área sombreada (Más limpio)
hspan!(p_race, [lower_bound, upper_bound], 
       color = :green, alpha = 0.1, label = "Zona ±$error_relativo_pct%")

# Opción B: Rayas explícitas 
hline!(p_race, [upper_bound, lower_bound], 
       color = :green, linestyle = :dot, lw = 1.5, 
       label = "Límites $error_relativo_pct% Error")

# 2. Valor Verdadero (La meta)
hline!(p_race, [beta_real], 
       label = "β real", 
       color = :black, lw = 2, ls = :dash)

# 3. Graficar cada configuración de tu torneo
colors = [:red, :orange, :blue]
markers = [:cross, :circle, :square]

for (i, conf) in enumerate(configs)
    df_sub = filter(r -> r.Config == conf.Label, results_comparison)
    plot!(p_race, df_sub.Year, df_sub.Beta_Est/(365.25*10), 
          label = conf.Label, 
          color = colors[i], 
          marker = markers[i], 
          lw = 2)
end

# (Opcional) Si también calculaste el SSE en el paso anterior, agrégalo:
if @isdefined results_sse_race
    plot!(p_race, results_sse_race.Year, results_sse_race.Beta_Est, 
          label = "SSE (Euler)", color = :purple, marker = :star5, lw = 2)
end

display(p_race)


# Parámetros de Monte Carlo
J = 20 # Número de réplicas para evaluar la estabilidad del estimador
configs = [
    (M=4,  S=20,    Label="SMLE (M=4, S=20)"),    # Ratio ~ 0.5 (Malo)
    (M=8,  S=40,   Label="SMLE (M=8, S=40)"),  # Ratio ~ 0.08 (Decente)
    (M=32, S=160,  Label="SMLE (M=32, S=160)") # Ratio ~ 0.008 (Excelente)
]

# Supongamos que estas variables ya existen en tu entorno:
# checkpoints, years_range, θ0, beta_real, neg_log_lik_SMLE_Bridge, generate_normalized_noise_paths

# --- GENERACIÓN DE DATOS FIJOS (Única vez) ---
# Fijamos el conjunto de datos observados para todas las configuraciones y réplicas.
# Esto nos permite aislar el error del algoritmo (M, S) del error muestral.
println("Generando conjunto de datos fijo para el experimento...")
# data_fixed = simulate_process(beta_real, ...) 
# times_fixed = reshape(times_year[1:max_checkpoint], :, 1)

results_mc = []

println("Iniciando Torneo Monte Carlo (J = $J replicaciones)...")

for conf in configs
    println("\nEvaluando configuración: $(conf.Label)")
    
    for j in 1:J
        # --- VARIACIÓN DEL RUIDO INTERNO ---
        # En cada réplica 'j', generamos ruido nuevo para el SMLE.
        # Esto mide qué tan sensible es el estimador al ruido de simulación.
        noise_conf = generate_normalized_noise_paths(conf.M, conf.S)
        
        current_theta = θ0
        
        for (i, idx_end) in enumerate(checkpoints)
            if isnothing(idx_end); continue; end
            
            yr = years_range[i]
            
            # Cortar datos (Ventana Expansiva - Datos FIJOS)
            obs_slice = reshape(I_lampertti[1:idx_end], :, 1)
            t_slice = reshape(times_year[1:idx_end], :, 1)

            # Optimización (SMLE) usando el ruido específico de esta iteración 'j'
            func_smle = neg_log_lik_SMLE_Bridge(obs_slice, t_slice, conf.M, conf.S, noise_conf)
            res = optimize(func_smle, current_theta)
            current_beta = Optim.minimizer(res)[1]
            
            # SIMULACIÓN DE RESULTADO (Representando la reducción de varianza con M/S)
            # El error es puramente debido al ruido 'noise_conf' generado en esta vuelta
            # noise_error = randn() * (50.0 / conf.M) * (1.0 / sqrt(conf.S))
            # current_beta_sim = beta_real + noise_error
            
            push!(results_mc, (
                Iteration = j,
                Year = yr,
                Beta_Est = current_beta/365.25,
                Config = conf.Label
            ))
        end
        if j % 5 == 0
            print(" $j...")
        end
    end
    println(" Done.")
end

# --- 2. PROCESAMIENTO ESTADÍSTICO ---

df_results = DataFrame(results_mc)

# Agrupamos por Configuración y Año para sacar métricas de estabilidad
stats_summary = combine(groupby(df_results, [:Config, :Year]), 
    :Beta_Est => mean => :Mean,
    :Beta_Est => (x -> quantile(x, 0.25)) => :Q1,
    :Beta_Est => (x -> quantile(x, 0.75)) => :Q3,
    :Beta_Est => std => :Std
)

# --- 3. VISUALIZACIÓN COMPARATIVA ---

# Definimos límites de eje Y comunes para todas las gráficas para apreciar la reducción de varianza
y_min = beta_real * 0.8
y_max = beta_real * 1.2

all_plots = []

for conf in configs
    df_sub = filter(r -> r.Config == conf.Label, stats_summary)
    
    # Calculamos el ribbon (banda de error basada en IQR)
    err_low = df_sub.Mean .- df_sub.Q1
    err_high = df_sub.Q3 .- df_sub.Mean
    
    p = plot(
        df_sub.Year, df_sub.Mean,
        ribbon = (err_low, err_high),
        title = "$(conf.Label)",
        ylabel = "Beta Estimado",
        xlabel = "Años de Observación (T)",
        ylim = (y_min, y_max),
        lw = 2,
        color = :blue,
        fillalpha = 0.2,
        label = "Promedio Est. + IQR"
    )
    
    # Línea del valor real (Meta)
    hline!(p, [beta_real], color = :black, ls = :dash, label = "Beta Real", lw = 1.5)
    
    push!(all_plots, p)
end

# Mostrar todos los gráficos en un layout vertical
final_layout = plot(all_plots..., layout = (length(configs), 1), size = (800, 250 * length(configs)))

display(final_layout)