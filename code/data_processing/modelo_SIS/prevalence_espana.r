library(dplyr)

setwd("~/Documentos/Universidad/Tesis/code")

# year,population
pob.adultos <- read.csv("../data/datos_crudos/modelo_SIS/poblacion_mayor_15_espana.csv")
pob.adultos
# year,gonorhea_incidence
incidence <- read.csv("../data/datos_crudos/modelo_SIS/gonorrea_casos_espana.csv")
incidence <- incidence %>% rename(incidence = gonorhea_incidence)
# 
mortalidad <- read.csv("../data/datos_crudos/modelo_SIS/espana_mortalidad.csv", sep=";", dec=",")

mortalidad <- mortalidad %>% 
                filter(Sexo == "Ambos sexos") %>%
                select(Periodo, Total) %>%
                rename(year= Periodo, lifeExpectancy = Total)

df <- pob.adultos %>%
                inner_join(incidence, by = "year") %>%
                inner_join(mortalidad, by = "year")

gamma_i = (7/(365.25))
gamma_t = (7/(365.25))
gamma_tiempo = (gamma_i + gamma_t)

df$prevalence = gamma_tiempo*df$incidence
df <- df %>% select(year, population, lifeExpectancy, incidence, prevalence)
df <- df[order(df$year), ]

write.csv(df, "../data/datos_limpios/modelo_SIS/espanadata.csv",
          row.names = FALSE,
          fileEncoding = "UTF-8",
          quote = FALSE)
