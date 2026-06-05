# ==============================================================================
# 1. SETUP
# ==============================================================================
using CSV, DataFrames, Distributions, DifferentialEquations
using Plots, Statistics, LinearAlgebra, Random, Dates
using Optim, BlackBoxOptim, QuadGK, Interpolations, Printf
using RCall

Random.seed!(123)
script_dir = @__DIR__
include(joinpath(script_dir, "../utils/SIS_model.jl")) 

# ==============================================================================
# 2. DATOS Y CONSTRAINTS FÍSICOS
# ==============================================================================
println("--- Configuración Física ---")
data = CSV.read(joinpath(script_dir, "../../data/datos_limpios/modelo_SIS/espanadata.csv"), DataFrame)
data.incidence


I_obs = data.prevalence ./ mean(data.population)
N = mean(data.population)

# Escala Temporal
T_final = 1.0
times = collect(range(0.0, T_final, length=length(I_obs)))
factor_escala = 10 * 365.25 # 3652.5 días totales en T=1.0

# --- CÁLCULO DE LÍMITES PARA GAMMA ---
# Regla: Días >= 7. Por tanto Gamma <= Factor / 7
min_dias_recup = 14.0   # Restricción dura del usuario
max_dias_recup = 60.0  # Asumimos que nadie tarda más de 2 meses (para evitar gamma=0)

gamma_max_limit = factor_escala / min_dias_recup
gamma_min_limit = factor_escala / max_dias_recup

println("Restricción de Días: [$min_dias_recup, $max_dias_recup]")
println("Restricción de Gamma: [$gamma_min_limit, $gamma_max_limit]")

# Parametros fijos (Mu se queda fijo, Gamma ahora se estima)
μ_ref = (1.0 / (8.267 - 1.5)) 

# ==============================================================================
# 3. INICIALIZACIÓN
# ==============================================================================
ruta_r = joinpath(@__DIR__, "../data_processing/modelo_SIS/initial_params_test.r")
R"source($ruta_r)"

# Iniciales desde R (usamos 21 días como punto de partida suave, no fijo)
gamma_start_guess = factor_escala / 21.0 
res_r = rcall(:estimate_init_params, I_obs, times, N, μ_ref, gamma_start_guess)
β0, σ0 = rcopy(res_r)

# Vector a optimizar: [Beta, Gamma]
θ0 = [β0, gamma_start_guess]
# Parametros constantes: [Mu, Sigma, N]
p_fixed = [μ_ref, σ0, N] 

println("Punto de partida: β=$β0, γ=$gamma_start_guess (21 días)")

# ==============================================================================
# 4. FUNCIONES OBJETIVO (Adaptadas para optimizar Gamma)
# ==============================================================================

# Transformación de datos
I_lampertti = (1/(σ0*N)) .* log.(clamp.(I_obs, 1e-9, 1-1e-9) ./ (1 .- clamp.(I_obs, 1e-9, 1-1e-9)))
obs_slice = reshape(I_lampertti, :, 1)
t_slice = reshape(times, :, 1)

function neg_log_lik_SSE(obs, obs_times, p_fixed)
    μ, σ, N = p_fixed
    T_len = size(obs, 1)
    function neg_log_lik(θ::Vector)
        β, γ = θ
        p = [β, γ, μ, σ, N]
        l = 0.0
        @inbounds for i in 2:T_len
            X_prev = obs[i-1]; t_prev = obs_times[i-1]
            Y_curr = obs[i];   t_curr = obs_times[i]
            Δt = t_curr - t_prev
            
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
    μ, σ, N = p_fixed
    T_len = size(obs, 1)
    function neg_log_lik(θ::Vector)
        β, γ = θ
        p = [β, γ, μ, σ, N]
        ℓ = 0.0
        @inbounds for i in 2:T_len
            y_start = obs[i-1, :]; t_start = obs_times[i-1]
            y_end = obs[i, :];     t_end = obs_times[i]
            h = (t_end - t_start) / M
            weights = zeros(S)
            Base.Threads.@threads for s in 1:S
                u_curr = copy(y_start)
                log_ratio = 0.0
                for k in 1:M-1
                    τ = t_start + (k-1)*h
                    time_left = t_end - τ
                    mu_bridge = (y_end - u_curr) ./ time_left
                    mu_model = f_lampertti(u_curr, p, 1.0)
                    drift_diff = mu_model - mu_bridge
                    dW = [noise_paths[k, s] * sqrt(h)]
                    u_curr += mu_bridge .* h + dW
                    log_ratio += dot(drift_diff, dW) - 0.5 * dot(drift_diff, drift_diff) * h
                end
                mu_last = f_lampertti(u_curr, p, 1.0)
                mean_pred = u_curr + mu_last .* h
                resid = y_end - mean_pred
                log_pdf = -0.5 * log(2 * π * h) - (dot(resid, resid) / (2 * h))
                weights[s] = log_ratio + log_pdf
            end
            max_w = maximum(weights)
            if max_w == -Inf; ℓ += -1e12; else; ℓ += max_w + log(sum(exp.(weights .- max_w))) - log(S); end
        end
        return -ℓ
    end
    return neg_log_lik
end

function generate_normalized_noise_paths(M, S)
    noise_raw = randn(M-1, S)
    noise_norm = similar(noise_raw)
    for s in 1:S
        col = view(noise_raw, :, s)
        noise_norm[:, s] = (col .- mean(col)) ./ std(col)
    end
    return noise_norm
end

# Función auxiliar de proyección
function proyectar_modelo(β, γ, μ, σ, I0_val, N, times_vec; nSims=50)
    I_matrix = zeros(length(times_vec), nSims)
    T_max = maximum(times_vec)
    for k in 1:nSims
        sol = simulate_sis_sde(β, γ, μ, σ, [I0_val], N, T_max, saveat=0.1, dt=0.001, normalized=0.0)
        if length(sol.t) == length(times_vec)
             I_matrix[:, k] = [u[1] for u in sol.u]
        else
            I_matrix[:, k] .= I_matrix[:, max(1, k-1)]
        end
    end
    return mean(I_matrix, dims=2)[:]
end

# ==============================================================================
# 5. OPTIMIZACIÓN CON BOX CONSTRAINTS
# ==============================================================================
Random.seed!(0) # Reiniciar semilla

# Definimos la "Caja" de búsqueda
# Beta: > 0 (ponemos 1e-9) hasta Infinito
# Gamma: > gamma_min_limit hasta gamma_max_limit (determinado por tus 7 días)
lower = [1e-9, gamma_min_limit]
upper = [Inf,  gamma_max_limit]
inner_opt = Optim.NelderMead()

println("\n--- Optimizando SSE ---")
func_sse = neg_log_lik_SSE(obs_slice, t_slice, p_fixed)
res_sse = optimize(func_sse, lower, upper, θ0, Fminbox(inner_opt))
est_sse = Optim.minimizer(res_sse)
println("SSE Optimizado: β=$(est_sse[1]), γ=$(est_sse[2])")

println("\n--- Optimizando SMLE ---")
M_smle, S_smle = 10, 2500
noise_smle = generate_normalized_noise_paths(M_smle, S_smle)
func_smle = neg_log_lik_SMLE_Bridge(obs_slice, t_slice, M_smle, S_smle, noise_smle, p_fixed)

# Warm start desde el resultado de SSE (que ya cumple las restricciones)
res_smle = optimize(func_smle, lower, upper, θ0, Fminbox(inner_opt))
est_smle = Optim.minimizer(res_smle)
println("SMLE Optimizado: β=$(est_smle[1]), γ=$(est_smle[2])")

# ==============================================================================
# 6. GRÁFICA Y CSV
# ==============================================================================
mean_path_init = proyectar_modelo(θ0[1], θ0[2], μ_ref, σ0, I_obs[1]*N, N, times)
mean_path_sse  = proyectar_modelo(est_sse[1], est_sse[2], μ_ref, σ0, I_obs[1]*N, N, times)
mean_path_smle = proyectar_modelo(est_smle[1], est_smle[2], μ_ref, σ0, I_obs[1]*N, N, times)

default(fontfamily="Computer Modern", grid=true, gridstyle=:dash, gridalpha=0.3, 
            legend_font_pointsize=8, foreground_color_legend=nothing)

years_plot = collect(range(2009, 2019, length=length(I_obs)))

# 2. Generar el Plot usando 'years_plot' en lugar de 'times'
p_final = scatter(years_plot, I_obs.*N, 
    label="Datos reales", 
    color=:black, 
    ms=4, 
    title="Ajuste de modelo contra datos observados", 
    xlabel="Año",          # Agregué etiqueta al eje X
    ylabel="Infectados", 
    xticks=2009:1:2019,    # Ticks solicitados
    legend=:bottomright,   # Ubicación sugerida
    grid=true,
    gridstyle=:dash,
    gridalpha=0.3
)

# 3. Añadir las proyecciones (usando el mismo eje X de años)
plot!(p_final, years_plot, mean_path_init, label="Regresión", color=:green, ls=:dot, lw=2)
plot!(p_final, years_plot, mean_path_sse,  label="SSE",       color=:blue,  ls=:dash, lw=2)
plot!(p_final, years_plot, mean_path_smle, label="SMLE",      color=:red,   lw=2)

display(p_final)

# --- CSV FINAL CON MÉTRICAS ---
calc_dias(g) = factor_escala / g - 7

df_results = DataFrame(
    Estimador = ["Inicial_R", "SSE", "SMLE"],
    Beta_Model = [θ0[1], est_sse[1], est_smle[1]],
    Gamma_Model = [θ0[2], est_sse[2], est_smle[2]],
    Dias_Recuperacion_Estimados = calc_dias.([θ0[2], est_sse[2], est_smle[2]]), # Para ver si respeta los 7 dias
)

output_path = joinpath(script_dir, "resultados_con_restricciones.csv")
CSV.write(output_path, df_results)
println("\nResultados guardados:")
println(df_results)


# ==============================================================================
# 7. VALIDACIÓN DE SUPUESTOS (QQ-Plots de Residuos)
# ==============================================================================
# ==============================================================================
# 7. VALIDACIÓN DE SUPUESTOS (QQ-Plots de Residuos)
# ==============================================================================
# ==============================================================================
# 7. VALIDACIÓN DE SUPUESTOS (QQ-Plots Manuales con Recta Identidad)
# ==============================================================================
using Distributions

println("\n--- Generando QQ-Plots con Recta Identidad y=x ---")

function residuos_estandarizados(obs, obs_times, p_fixed, theta)
    β, γ = theta
    μ, σ, N = p_fixed
    p = [β, γ, μ, σ, N]
    
    T_len = length(obs)
    Z = zeros(T_len - 1)
    
    @inbounds for i in 2:T_len
        X_prev = obs[i-1]
        t_prev = obs_times[i-1]
        Y_curr = obs[i]
        t_curr = obs_times[i]
        
        Δt = t_curr - t_prev
        
        drift = f_lampertti([X_prev], p, 0.0)[1]
        μ_pred = X_prev + drift * Δt
        
        delta_W = Y_curr - μ_pred
        Z[i-1] = delta_W 
    end
    return Z
end


# 1. Calcular y ORDENAR residuos para cada método
Z_init = sort(residuos_estandarizados(obs_slice, t_slice, p_fixed, θ0))
Z_sse  = sort(residuos_estandarizados(obs_slice, t_slice, p_fixed, est_sse[1:2]))
Z_smle = sort(residuos_estandarizados(obs_slice, t_slice, p_fixed, est_smle[1:2]))

histogram(Z_smle)
# 2. Calcular cuantiles teóricos exactos de N(0,1)
n = length(Z_init)
q_teoricos = quantile.(Normal(0,1), (1:n .- 0.5) ./ n)

# Límites globales
min_Z = min(minimum(Z_init), minimum(Z_sse))
max_Z = max(maximum(Z_init), maximum(Z_sse))
rango = max_Z - min_Z
ylims_global = (min_Z - rango*0.1, max_Z + rango*0.1)

# 3. Generar gráficas Scatter manuales
p_qq_init = scatter(q_teoricos, Z_init, title="QQ-Plot (Inicial)", color=:green, 
                    xlabel="Cuantiles teóricos N(0,1)", ylabel="Cuantiles Empíricos Z", 
                    marker=:circle, ms=5, legend=:none, ylims=ylims_global)
# RECTA IDENTIDAD Y=X
plot!(p_qq_init, q_teoricos, q_teoricos, color=:black, lw=2, ls=:dash) 

p_qq_sse = scatter(q_teoricos, Z_sse, title="QQ-Plot (SSE)", color=:blue, 
                   xlabel="Cuantiles teóricos N(0,1)", 
                   marker=:circle, ms=5, legend=:none, ylims=ylims_global)
plot!(p_qq_sse, q_teoricos, q_teoricos, color=:black, lw=2, ls=:dash)

p_qq_smle = scatter(q_teoricos, Z_smle, title="QQ-Plot (SMLE)", color=:red, 
                    xlabel="Cuantiles teóricos N(0,1)", 
                    marker=:circle, ms=5, legend=:none, ylims=ylims_global)
plot!(p_qq_smle, q_teoricos, q_teoricos, color=:black, lw=2, ls=:dash)

# 4. Ensamblar
p_validacion_qq = plot(p_qq_init, p_qq_sse, p_qq_smle, 
                       layout=(1,3), size=(900, 350), 
                       plot_title="QQ-Plots: Residuos vs Identidad N(0,1)",
                       left_margin=5Plots.mm)

display(p_validacion_qq)



(factor_escala) /  est_smle[2]-7

σ0 <= est_sse[1]/N
μ_ref
(est_sse[1]*N)/(μ_ref + est_sse[2]) - (σ0*N)^2/(2*(μ_ref + est_sse[2]))

1/(σ0^2)*(sqrt(est_sse[1]^2 - 2*(σ0^2)*(μ_ref + est_sse[2]) - (est_sse[1]-(σ0^2) * N)))