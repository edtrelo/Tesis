# Estimación de parámetros de en un modelo SIR estocástico
# Condiciones: R₀ = β / (γ + μ) > 1

using Random
using LinearAlgebra
using Plots
using Statistics
using StatsBase

function _assert_R0(beta, gamma, mu)
    @assert beta / (gamma + mu) > 1 
end

function estimar_parametros_SIR_estocastico(θ, ϕ, X0, T_max, dt=1e-4)
    """
    θ: vector. Parámetros a estimar. Debe contener a los valores reales de beta y gamma.
    ϕ: vector. Parámetros fijos. Debe contener a mu, sigma_beta y sigma_mu.
    T_max: Float. # Ventana de tiempo fija donde ocurre el brote
    """
    # 1. Parámetros reales (R0 > 1) 
    beta_true, gamma_true = θ 
    mu, sigma_beta, sigma_mu = ϕ
    _assert_R0(beta_true, gamma_true, mu)

    N_steps = round(Int, T_max / dt)
    
    S = zeros(N_steps)
    I = zeros(N_steps)
    R = zeros(N_steps)
    
    trayectoria_valida = false
    
    # Generamos una trayectoria que esté dentro de Omega
    # 2. Muestreo de Aceptación-Rechazo para garantizar pertenencia a Omega
    while !trayectoria_valida
        S[1] = X0[1]
        I[1] = X0[2]
        R[1] = X0[3]  # Acotado lejos del cero para no indefinir R
        
        valida = true
        for k in 1:(N_steps - 1)
            dW1 = sqrt(dt) * randn()
            dW2 = sqrt(dt) * randn()
            
            dS = (mu - beta_true * S[k] * I[k] - mu * S[k]) * dt + 
                 sigma_mu * (1 - S[k]) * dW1 - sigma_beta * S[k] * I[k] * dW2
                 
            dI = (beta_true * S[k] * I[k] - gamma_true * I[k] - mu * I[k]) * dt - 
                 sigma_mu * I[k] * dW1 + sigma_beta * S[k] * I[k] * dW2
                 
            S[k+1] = S[k] + dS
            I[k+1] = I[k] + dI
            R[k+1] = 1.0 - S[k+1] - I[k+1] 
            
            # Condición global del conjunto Omega:
            # Las variables deben mantenerse acotadas y lejos del cero.
            if S[k+1] < 0.1 || I[k+1] < 0.01 || R[k+1] < 1e-4
                valida = false
                break
            end
        end
        trayectoria_valida = valida
    end
    
    # 3. Construcción del estimador 
    A11, A12, A22 = 0.0, 0.0, 0.0
    B1, B2 = 0.0, 0.0
    
    T_obs = (N_steps - 1) * dt
    A11 = T_obs / (sigma_beta^2)
    
    for k in 1:(N_steps - 1)
        Sk, Ik, Rk = S[k], I[k], R[k]
        
        del_S = S[k+1] - Sk
        del_I = I[k+1] - Ik
        
        term_A12 = (1 - Sk) / (sigma_beta^2 * Sk * Rk)
        A12 -= term_A12 * dt
        
        A22 += ( ((1 - Sk)^2) / (sigma_beta^2 * Sk^2 * Rk^2) + (Ik^2) / (sigma_mu^2 * Rk^2) ) * dt
        
        diff_mix = Ik * del_S + (1 - Sk) * del_I
        
        B1 += (1 / (sigma_beta^2 * Sk * Ik * Rk)) * diff_mix
        
        B2 += - ((1 - Sk) / (sigma_beta^2 * Sk^2 * Ik * Rk^2)) * diff_mix - 
              (Ik / (sigma_mu^2 * Rk^2)) * (del_S + del_I) + 
              ((mu * Ik) / (sigma_mu^2 * Rk)) * dt
    end
    
    A = [A11 A12; 
         A12 A22]
    
    B = [B1, B2]
    
    # 4. Inversión y estimación conjunta
    theta_hat = A \ B
    
    # println("Parámetros Reales: beta = $beta_true, gamma = $gamma_true")
    # println("Estimaciones: beta_hat = $(round(theta_hat[1], digits=4)), gamma_hat = $(round(theta_hat[2], digits=4))")
    # println("Observaciones: $N_steps iteraciones en la ventana fija T = $T_max")
    
    return theta_hat, I
end

# Parámetros reales
beta_true = 0.6
gamma_true = 0.15
mu = 0.02
sigma_beta = 0.05
sigma_mu = 0.02
# Parámetros a estimar
θ = [beta_true, gamma_true]
# Parámetros fijos
ϕ = [mu, sigma_beta, sigma_mu]
# Valores iniciales
X0 = [0.95, 0.04, 0.01]
T_max = 20.0
dt = 1e-4
N_steps = round(Int, T_max / dt)

# Número de simulaciones
N_sim = 1000
I_tray = zeros(N_sim, N_steps);
# Estimadores
Θ = zeros(N_sim, 2);

for i in 1:N_sim
    estimadores, trayectoria = estimar_parametros_SIR_estocastico(θ, ϕ, X0, T_max, dt)
    I_tray[i, :] = trayectoria
    Θ[i, :] = estimadores
end

t = LinRange(0.0, T_max, N_steps);
# Plot de todas las trayectorias
# plot(t, I_tray', xlabel = "Tiempo", ylabel = "I(t)",
#     legend = false, alpha = 0.3, lw = 1)

# Media en cada tiempo
μ = vec(mean(I_tray, dims=1));

# Cuantiles en cada tiempo
q05 = [quantile(I_tray[:, j], 0.05) for j in axes(I_tray, 2)];
q95 = [quantile(I_tray[:, j], 0.95) for j in axes(I_tray, 2)];

# Banda de 5% al 95%
plot(t, q05, fillrange = q95, fillalpha = 0.3,
    linealpha = 0, color = :blue, label = "Intervalo 5%-95%")

# Valor medio de la trayectoria
plot!(t, μ, color = :blue, lw = 3, label = "Media")

plot!(
    legend = :bottomright,
    xlabel = "Tiempo",
    ylabel = "I(t)",
    title = "Simulación de 100 trayectorias"
)

# Distribución de los estimadores
histogram(Θ, layout=(2, 1), label=:none, ylabel="Frecuencia",
title=["Distribución del estimador de β" "Distribución del estimador de γ"],
titlefont=font(12),
linecolor=:transparent)

vline!([beta_true], label="β real", color=:red, 
linestyle=:dash, subplot=1)

vline!([gamma_true], label="γ real", color=:red, 
linestyle=:dash, subplot=2)
