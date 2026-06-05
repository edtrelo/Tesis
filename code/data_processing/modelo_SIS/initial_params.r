setwd("~/Documentos/Universidad/Tesis/code")

data <- read.csv("../data/datos_limpios/modelo_SIS/espanadata.csv")

i <- data
# estimación de beta0
N = mean(data$population)
gamma_i = (7/(365.25*10))
gamma_t = (7/(365.25*10))
gamma = 1/(gamma_i + gamma_t)
mu = 1/(8.267-1.5)

i$prev <- i$prev / N

Y = diff(i$prev) + (mu+gamma)*i$prev[1:10]
X = i$prev[1:10]*(1 - i$prev[1:10])*N

plot(X, Y)
df <- data.frame(y = Y, x=X)

fit <- lm(y ~ x+0, data = df)
summary(fit)

# estimación de sigma0

x <- seq(0,1,by=0.1)
y <- (i$prev*(1-i$prev))^2

f <- approxfun(x, y, rule = 1, method = "linear")

integral <- integrate(f, lower = min(x), upper = max(x))

sqrt(sum(diff(i$prev^2))/((N^2)*integral$value))