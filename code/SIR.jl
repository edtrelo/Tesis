using Random, LinearAlgebra

function simulate_SIS(T, dt, θ, X0)
    μ, β, γ, σμ, σβ = θ
    N = Int(T/dt)
    
    X = zeros(2, N+1)
    X[:,1] = X0
    
    for t in 1:N
        S, I = X[:,t]
        R = 1 - S - I
        
        # Drift
        f1 = μ - β*S*I - μ*S
        f2 = β*S*I - (μ + γ)*I
        
        # Diffusion matrix G
        G = [
            σμ*(1-S)      -σβ*S*I;
            -σμ*I          σβ*S*I
        ]
        
        # Brownian increment
        dW = sqrt(dt) * randn(2)
        
        X[:,t+1] = X[:,t] + dt*[f1, f2] + G*dW
        
        # Evitar salir del dominio (opcional pero útil)
        X[1,t+1] = max(min(X[1,t+1], 1.0), 1e-6)
        X[2,t+1] = max(min(X[2,t+1], 1.0), 1e-6)
    end
    
    return X
end

function loglikelihood(X, dt, params, fixed)
    β, γ = params
    μ, σμ, σβ = fixed
    
    N = size(X, 2) - 1
    logL = 0.0
    
    for t in 1:N
        S, Infec = X[:,t] # Cambiamos I por Infec para evitar conflicto con la Identidad
        dX = X[:,t+1] - X[:,t]
        
        # Drift
        f = [
            μ - β*S*Infec - μ*S,
            β*S*Infec - (μ + γ)*Infec
        ]
        
        # Diffusion matrix
        G = [
            σμ*(1-S)      -σβ*S*Infec;
            -σμ*Infec      σβ*S*Infec
        ]
        
        # Difusión corregida y regularizada
        Σ = (G * G') + (1e-8)I 
        
        resid = dX - f*dt
        
        # Usamos Σ*dt porque la varianza del incremento es proporcional al tiempo
        V = Σ * dt
        logL += -0.5 * (logdet(V) + dot(resid, V \ resid))
    end
    return logL
end

using Optim

function estimate_params(X, dt, fixed, initial_guess)
    
    obj(p) = -loglikelihood(X, dt, p, fixed)  # minimizar
    
    result = optimize(obj, initial_guess, NelderMead())
    
    return Optim.minimizer(result), result
end

function experiment(β_true=1.2, γ_true=0.7, Ts=[50.0, 100.0, 200.0, 500.0], dt=1e-3)
    Random.seed!(123)
    μ, σμ, σβ = 0.1, 0.02, 0.02
    θ = (μ, β_true, γ_true, σμ, σβ)
    fixed = (μ, σμ, σβ)
    I0 = 0.2
    S0 = 1 - I0
    X0 = [S0, I0]
    
    # 1. Simular la trayectoria más larga posible
    T_max = maximum(Ts)
    println("Simulando trayectoria completa hasta T = $T_max...")
    X_full = simulate_SIS(T_max, dt, θ, X0)
    
    estimates = []
    
    # 2. Estimar usando solo los primeros subconjuntos de X_full
    for T in Ts
        idx_end = Int(T/dt) + 1
        X_sub = X_full[:, 1:idx_end]
        
        println("Estimando para T = $T (N = $(size(X_sub, 2)) puntos)")
        est, res = estimate_params(X_sub, dt, fixed, [1.0, 1.0])
        push!(estimates, est)
    end
    
    return X_full, estimates
end

β_true = 1.5
γ_true = 0.2
dt = 1e-2
# 1000 se tarda bastante
Ts = [10.0, 50.0, 100.0, 200.0,350.0, 500.0, 1000.0]

X_full, estimates = experiment(β_true, γ_true, Ts, dt)


using Plots
# --- Visualización ---

# Gráfica de la Trayectoria
p_path = plot(0:0.01:maximum(Ts), X_full', 
             title="Trayectoria del Proceso SIS (T_max)",
             label=["Susceptibles (S)" "Infectados (I)"],
             xlabel="Tiempo", ylabel="Proporción", lw=1.5)

# Gráfica de Convergencia de Parámetros
β_ests = [e[1] for e in estimates]
γ_ests = [e[2] for e in estimates]

p_beta = plot(Ts, β_ests, marker=:circle, title="Convergencia de β", 
              xlabel="T", ylabel="Valor", label="Estimado")
hline!(p_beta, [β_true], linestyle=:dash, color=:red, label="Real")

p_gamma = plot(Ts, γ_ests, marker=:square, title="Convergencia de γ", 
               xlabel="T", ylabel="Valor", color=:green, label="Estimado")
hline!(p_gamma, [γ_true], linestyle=:dash, color=:red, label="Real")

# Layout final: Trayectoria arriba, estimadores abajo
layout = @layout [a; [b c]]
plot(p_path, p_beta, p_gamma, layout=layout, size=(900, 700), margin=5Plots.mm)