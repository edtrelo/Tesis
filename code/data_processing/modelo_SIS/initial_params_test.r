estimate_init_params <- function(I, times, N, mu, gamma){

  i <- I
  dt <- times[2] - times[1]

  # Y = diff(i) + (mu+gamma)*i en t (del 1 al penúltimo)
  len <- length(i)
  normalizer <- (N * (1 - i[1:(len-1)]) * sqrt(dt))
  Y <- (diff(i) + (mu + gamma) * i[1:(len - 1)] * dt) / normalizer
  X <- i[1:(len-1)] * sqrt(dt)
    
  df <- data.frame(y = Y, x = X)
  fit <- lm(y ~ x + 0, data = df)
  beta_est <- coef(fit)[[1]] # Doble corchete para sacar el numero
    
  # 2. Sigma calculation
  x_seq <- times
  y_seq <- (i * (1 - i))^2
  f <- approxfun(x_seq, y_seq, rule = 1, method = "linear")
  integral <- integrate(f, lower = min(x_seq), upper = max(x_seq))
    
  s_est <- sqrt(sum(diff(i)^2) / ((N^2) * integral$value))
    
  return(c(beta_est, s_est))
}

estimate_init_params_2 <- function(I, times, N, mu, gamma){
  i <- I
  dt <- times[2] - times[1]
  len <- length(i)
  
  normalizer <- (N * (1 - i[1:(len-1)]) * sqrt(dt))
  Y <- (diff(i) + (mu + gamma) * i[1:(len - 1)] * dt) / normalizer
  X <- i[1:(len-1)] * sqrt(dt)
    
  df <- data.frame(y = Y, x = X)
  fit <- lm(y ~ x + 0, data = df)
  beta_est <- coef(fit)[[1]]
  
  residuals <- resid(fit)
  
  # CORRECCIÓN AQUÍ: Los residuos son e_t = sigma * i_t * Z_t
  i_prev <- i[1:(len-1)]
  scale_factor <- i_prev 
  
  scale_factor <- pmax(scale_factor, 1e-9)
  normalized_residuals <- residuals / scale_factor
  
  s_est <- sqrt(var(normalized_residuals))
  
  return(c(beta = beta_est, sigma = s_est))
}