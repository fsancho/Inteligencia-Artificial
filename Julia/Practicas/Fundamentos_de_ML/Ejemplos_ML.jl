#============================================================================

Ejemplos_ML.jl — 

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots; las tablas, en el REPL.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.
  - Los comentarios son la explicación; las líneas `# EJERCICIO` son enunciados.

IDEA CENTRAL: todos los modelos (y los que veréis después: KNN, ID3, redes...)
comparten la misma "interfaz": datos en matrices X, y; una función que entrena y
una que predice; y las mismas métricas, gráficos y validación cruzada. Eso permite
TOMAR DECISIONES DE MODELADO con una tabla en vez de a ojo. Las celdas marcadas
con ★ DECISIÓN muestran ese flujo.

ÍNDICE
  0. Preparación
  1. Datos: explorar, limpiar, codificar, normalizar, dividir
  2. Regresión: ajustar, evaluar, comparar modelos y variables
  3. Pérdidas y descenso de gradiente (qué pasa al cambiar lr, escala, lote)
  4. Clasificación: modelos, evaluación, umbrales, ROC, validación cruzada
  5. Sobreajuste: complejidad, curvas de aprendizaje, regularización, sesgo-varianza
  6. Cierre: flujo de trabajo y ejercicios
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

# Cargamos nuestro mini-framework. Ejecuta VS Code con la carpeta de este fichero
# como directorio de trabajo (o ajusta la ruta del include).
# ML.jl carga a su vez ML_Utils.jl, la caja de herramientas común a todas las
# prácticas de ML (leer_dataset, train_test_split, normalizar, codificar_etiquetas,
# mse, accuracy, matriz_confusion...).
include("../../IALib/ML.jl")

# Fijamos la semilla: así todos los resultados aleatorios son reproducibles.
Random.seed!(2026)


#============================================================================
1. DATOS
============================================================================#

## ─── 1.1 Un dataset con "problemas reales" ────────────────────────────────

# En la práctica lo más común es leer un CSV. Los de Julia/Practicas/datasets se leen
# por su nombre con `leer_dataset` (ML_Utils.jl):

#     df = leer_dataset("iris")          # = CSV.read("<ruta>/iris.csv", DataFrame)
#     X, y, nombres = cargar_datos("iris")   # o directamente como matriz X y vector y

# Para controlar los datos y hacerlo sencillo, generamos un dataset  sintético 
# (clientes de una tienda) con los problemas típicos: columnas de distinta 
# escala, una columna de texto y valores faltantes.
# Objetivo: predecir si el cliente compró (:compro) o cuánto gana (:salario).

n = 300
edad = rand(18:65, n)
salario = round.(Int, 18000 .+ 700 .* edad .+ 6000 .* randn(n))
ciudad = rand(["Madrid", "Barcelona", "Valencia", "Sevilla"], n)
antiguedad = round.(10 .* rand(n), digits=1)
z = 0.00015 .* (salario .- 40000) .+ 0.25 .* (antiguedad .- 5) .+ 0.8 .* (ciudad .== "Madrid") .- 0.2
compro = [rand() < 1 / (1 + exp(-zi)) ? 1 : 0 for zi in z]

df = DataFrame(edad=edad, salario=salario, ciudad=ciudad, antiguedad=antiguedad, compro=compro)

# Estropeamos el dataset a propósito: introducimos valores faltantes
allowmissing!(df, [:salario, :antiguedad])
df.salario[randperm(n)[1:15]] .= missing
df.antiguedad[randperm(n)[1:10]] .= missing

display(first(df, 6))
display(df)

## ─── 1.2 Explorar: resumen, histogramas, correlaciones ────────────────────

# `resumen` da dimensiones, tipos, nº de faltantes y estadísticos descriptivos.
resumen(df)

# Distribución de cada variable numérica
display(dibujar_histogramas(df))

# Correlaciones: ¿qué variables se parecen entre sí o con el objetivo?
display(dibujar_correlaciones(df))

# DataFrames sigue disponible para análisis rápidos. Por ejemplo, la tasa de
# compra por ciudad (la ciudad parece importar: lo usaremos luego en el modelo).
display(combine(groupby(df, :ciudad), :compro => mean => :tasa_compra, nrow => :n))

# EJERCICIO 1.2: ¿qué variable tiene mayor correlación con :compro? ¿y con 
# :salario?


## ─── 1.3 Valores faltantes: eliminar o imputar ────────────────────────────

println("Filas originales: ", nrow(df))

d_rem  = tratar_faltantes(df, :remove)   # elimina filas con algún faltante
d_mean = tratar_faltantes(df, :mean)     # sustituye por la media de la columna

println("Filas tras :remove = ", nrow(d_rem), "  | tras :mean = ", nrow(d_mean))

# Ojo: imputar con la media conserva filas pero REDUCE la variabilidad
println("std(salario) original  = ", round(std(skipmissing(df.salario)), digits=1))
println("std(salario) imputado  = ", round(std(d_mean.salario), digits=1))

# También se puede tratar solo una columna:
d_sal = tratar_faltantes(df, :mean, :salario)
println("Faltantes restantes en antiguedad: ", count(ismissing, d_sal.antiguedad))

# ★ DECISIÓN: ¿:remove o :mean? No hay respuesta universal. Más abajo (4.11)
# comprobaremos con validación cruzada si cambia algo para este problema.


## ─── 1.4 Variables categóricas: label vs one-hot ──────────────────────────

# :label  → ciudad pasa a 0,1,2,3 (impone un ORDEN que no existe)
# :one_hot → una columna 0/1 por ciudad (sin orden; la opción habitual)
display(first(codificar_categorica(df, :label, :ciudad), 5))
display(first(codificar_categorica(df, :one_hot, :ciudad), 5))

# `codificar_todas` aplica la codificación a todas las columnas de texto a la 
#  vez.
display(first(codificar_todas(df, :one_hot), 3))


## ─── 1.5 Normalización: por qué y cómo ────────────────────────────────────

d_ok = dropmissing(df)

# (a) Versión para EXPLORAR: normaliza todo el DataFrame
display(describe(normalizar_df(d_ok, :z_score; excluir=[:compro]), :mean, :std, :min, :max))

# (b) Versión para MODELAR: los estadísticos se calculan SOLO con el train
#     y se reutilizan en el test (ver 1.6). Si usáramos también el test para 
#     calcular la media y la desviación, "filtraríamos" información del test 
#     (fuga de datos).  
Xnum = Matrix{Float64}(select(d_ok, [:edad, :salario, :antiguedad]))
ynum = d_ok.compro

Xtr, ytr, Xte, yte = train_test_split(Xnum, ynum, 0.8)

nz = ajustar_normalizador(Xtr, :z_score)
Xtr_n = normalizar(Xtr, nz)
Xte_n = normalizar(Xte, nz)

println("Medias de train normalizado (≈ 0):       ", round.(vec(mean(Xtr_n, dims=1)), digits=3))
println("Medias de test  normalizado (no son 0):  ", round.(vec(mean(Xte_n, dims=1)), digits=3))
# Es lo correcto: el test se transforma con las reglas aprendidas en train.

# Atajo que ajusta y aplica de una vez (devuelve la matriz y el normalizador):
X_mm, nz_mm = normalizar(Xtr, :min_max)
println("Rango tras min-max: ", extrema(X_mm))


## ─── 1.6 Partición train/test y reproducibilidad ──────────────────────────

# Con la misma semilla se obtiene exactamente la misma partición (`semilla = 5`
# equivale a llamar antes a Random.seed!(5)):
t1 = train_test_split(Xnum, ynum, 0.8; semilla = 5)
t2 = train_test_split(Xnum, ynum, 0.8; semilla = 5)
println("¿Misma partición? ", t1[2] == t2[2])

# También funciona directamente sobre un DataFrame indicando la columna objetivo:
Xtr_df, ytr_s, Xte_df, yte_s = train_test_split(d_ok, :compro, 0.7)
println("train: ", size(Xtr_df), "   test: ", size(Xte_df))


## ─── 1.7 Pipeline completo: de DataFrame a matrices listas para modelar ───

# `preparar_datos` encadena: quitar filas sin objetivo → faltantes → categóricas
# → partición → normalización con estadísticos de train.
Random.seed!(1)
datos = preparar_datos(df, :compro; faltantes=:mean, categoricas=:one_hot,
                       normalizacion=:z_score, train_ratio=0.8)

println("Características: ", datos.columnas)
println("Xtrain: ", size(datos.Xtrain), "  Xtest: ", size(datos.Xtest))

# Se puede desempaquetar en 4 variables (los demás campos quedan accesibles
# en `datos.columnas` y `datos.normalizador`):
Xtr, ytr, Xte, yte = preparar_datos(df, :compro; faltantes=:mean, categoricas=:one_hot)

# Ventaja: UNA línea cambia una decisión de preprocesado. Pruébalo:
#   preparar_datos(df, :compro; faltantes=:remove, categoricas=:label, normalizacion=:min_max)


## ─── 1.8 Etiquetas: texto → números, y formato -1/+1 ──────────────────────

etiquetas = ["gato", "perro", "gato", "pájaro", "perro"]
codigos, clases = codificar_etiquetas(etiquetas)
println(codigos, "  ←  ", clases)

# Para clasificación binaria los modelos trabajan con -1/+1.
# Con números 0/1 o -1/1 la conversión es automática:
println(a_pm1([0, 1, 1, 0]))
# Con texto, indica cuál es la clase positiva:
println(a_pm1(["no", "si", "si", "no"]; positivo="si"))


## ─── 1.9 Datasets sintéticos para practicar ───────────────────────────────

# Regresión: y = f(x) + ruido   (x ordenado, en [-1, 1] por defecto)
x, y = generar_datos(t -> sin(3t), 60; ruido=0.2, seed=1)
display(dibujar_ajuste(x, y, t -> sin.(3 .* t); nombres=["Función real"], titulo="Regresión sintética"))

# Clasificación con dos nubes: cuanto menor la separación, más solapamiento
X2, y2 = generar_clasificacion_2d(200; separacion=2.0, seed=1)
display(dibujar_puntos(X2, y2; titulo="Dos nubes gaussianas"))

# XOR: clases NO separables con una línea (lo retomamos en 4.10)
Xx, yx = generar_xor(300; seed=1)
display(dibujar_puntos(Xx, yx; titulo="XOR"))

# `dibujar_puntos` colorea por clase o, si y es continua, por valor de y:
display(dibujar_puntos(X2, X2[:, 1] .* X2[:, 2]; titulo="y continua: se colorea por valor"))


#============================================================================
2. REGRESIÓN
============================================================================#

## ─── 2.1 Ajuste lineal y no lineal con la misma interfaz ──────────────────

# Enunciado: los datos siguen una función cúbica con ruido. ¿Cuánto pierde
# un modelo lineal frente a uno cúbico?
f_real(t) = 0.5t^3 - 0.3t + 0.2

Random.seed!(3)
x, y = generar_datos(f_real, 80; ruido=0.1)
xtr, ytr, xte, yte = train_test_split(x, y, 0.75)

W_lin = regresion_lineal(xtr, ytr)                 # y ≈ w0 + w1·x
W_cub = ajustar_polinomio(xtr, ytr, 3)             # y ≈ w0 + w1·x + w2·x² + w3·x³

println("W lineal = ", round.(W_lin, digits=3))
println("W cúbico = ", round.(W_cub, digits=3))

display(dibujar_ajuste(xtr, ytr,
        t -> predecir(t, W_lin),
        t -> predecir_polinomio(t, W_cub),
        t -> f_real.(t);
        nombres=["Lineal", "Cúbico", "Función real"], titulo="Lineal vs cúbico"))

# ★ DECISIÓN: tabla comparativa con las MISMAS métricas sobre el TEST
evaluar_regresion(nombre, y_real, y_pred) =
    (Modelo=nombre, MSE=mse(y_real, y_pred), MAE=mae(y_real, y_pred), R2=r2_score(y_real, y_pred))

tabla = DataFrame([
    evaluar_regresion("Lineal", yte, predecir(xte, W_lin)),
    evaluar_regresion("Cúbico", yte, predecir_polinomio(xte, W_cub)),
])
display(tabla)

# Predicciones frente a valores reales: cuanto más cerca de la diagonal, mejor
display(dibujar_predicciones(yte, predecir_polinomio(xte, W_cub); titulo="Modelo cúbico (test)"))

# EJERCICIO 2.1: cambia `ruido` a 0.5. ¿Se reduce la ventaja del modelo cúbico? 
# ¿Y el R²?


## ─── 2.2 Ridge: domar un modelo demasiado flexible ────────────────────────

# Pocos datos + modelo muy flexible (grado 10) = sobreajuste. 
# Ridge penaliza pesos grandes: `λ` controla cuánto.
Random.seed!(8)
xs, ys = generar_datos(f_real, 25; ruido=0.15)

lambdas = [0.0, 1e-3, 1e-1]
Ws = [ajustar_polinomio(xs, ys, 10; λ=l) for l in lambdas]
modelos = [t -> predecir_polinomio(t, W) for W in Ws]

display(dibujar_ajuste(xs, ys, modelos..., t -> f_real.(t);
        nombres=["λ=0", "λ=0.001", "λ=0.1", "Función real"], titulo="Efecto de la regularización (grado 10)"))

# La regresión Ridge sobre matrices con varias características funciona igual:
#   W = regresion_ridge(X, y, λ)


## ─── 2.3 Regresión con varias variables sobre un DataFrame ────────────────

# Enunciado: predecir el :salario a partir del resto de variables del DataFrame.
Random.seed!(11)
d = preparar_datos(df, :salario; faltantes=:remove, categoricas=:one_hot, normalizacion=:z_score)
Xtr, ytr, Xte, yte = d.Xtrain, d.ytrain, d.Xtest, d.ytest

W = regresion_lineal(Xtr, ytr)
y_pred = predecir(Xte, W)

# Como las características están normalizadas, los pesos son COMPARABLES entre sí:
# indican cuánto cambia el salario por cada desviación típica de cada variable.
display(DataFrame(variable=["(bias)"; d.columnas], peso=round.(W, digits=1)))

println("Test → R² = ", round(r2_score(yte, y_pred), digits=3),
        " | MAE = ", round(mae(yte, y_pred), digits=0), " €")
display(dibujar_predicciones(yte, y_pred; titulo="Predicción de salario (test)"))


## ─── 2.4 ★ DECISIÓN: ¿qué variables merece la pena incluir? ───────────────

# Probamos subconjuntos de variables y comparamos el R² en test.
resultados = DataFrame(variables=String[], R2_test=Float64[])
for vars in (["edad"], ["edad", "antiguedad"], d.columnas)
    idx = [findfirst(==(v), d.columnas) for v in vars]
    Wv = regresion_lineal(Xtr[:, idx], ytr)
    push!(resultados, (join(vars, ", "), r2_score(yte, predecir(Xte[:, idx], Wv))))
end
display(resultados)
# Interpretación: si añadir variables apenas mejora el R², el modelo simple es 
#     preferible.


#============================================================================
3. PÉRDIDAS Y DESCENSO DE GRADIENTE
============================================================================#

## ─── 3.1 Funciones de pérdida: forma y comportamiento ─────────────────────

# Regresión: la cuadrática castiga mucho los errores grandes; la absoluta, 
# linealmente.
display(dibujar_perdidas_regresion())

# Clasificación: en función del margen y·h(x) (positivo = bien clasificado).
# La 0/1 no es derivable; bisagra y logística son sus "sustitutas" suaves.
display(dibujar_perdidas_clasificacion())


## ─── 3.2 Riesgo empírico y sensibilidad a valores atípicos ────────────────

# Las pérdidas son funciones de UN ejemplo; con el punto (.) se aplican a vectores.
# `riesgo_empirico` las promedia.
y_ver = [1.0, 1.2, 0.9, 1.1, 1.0]
y_hat = [1.1, 1.1, 1.0, 1.0, 1.1]

println("Sin atípico → cuadrática: ", round(riesgo_empirico(perdida_cuadratica, y_ver, y_hat), digits=4),
        " | absoluta: ", round(riesgo_empirico(perdida_absoluta, y_ver, y_hat), digits=4))

# Añadimos UN dato atípico (real = 10, predicho = 1)
y_ver2 = vcat(y_ver, 10.0)
y_hat2 = vcat(y_hat, 1.0)
println("Con atípico → cuadrática: ", round(riesgo_empirico(perdida_cuadratica, y_ver2, y_hat2), digits=4),
        " | absoluta: ", round(riesgo_empirico(perdida_absoluta, y_ver2, y_hat2), digits=4))

# ★ DECISIÓN: con datos ruidosos o con atípicos, elegir MSE o MAE como criterio
# cambia mucho qué modelo parece "mejor".


## ─── 3.3 Pérdidas de clasificación sobre ejemplos concretos ───────────────

y_c = [1, 1, 1, -1, -1]
scores = [2.0, 0.5, -0.3, -2.0, 0.4]     # h(x) = w·x de cada ejemplo

display(DataFrame(
    y = y_c, score = scores, margen = y_c .* scores,
    pérdida_01 = perdida_01.(y_c, scores),
    bisagra = perdida_bisagra.(y_c, scores),
    logística = round.(perdida_logistica.(y_c, scores), digits=3)))

println("Tasa de error (0/1): ", riesgo_empirico(perdida_01, y_c, scores))
println("Riesgo logístico:    ", round(riesgo_empirico(perdida_logistica, y_c, scores), digits=3))

# Entropía cruzada: la pérdida cuando el modelo da PROBABILIDADES (y ∈ {0,1})
println(round.(perdida_entropia_cruzada.([1, 0, 1], [0.9, 0.2, 0.4]), digits=3))
# Un acierto "seguro" cuesta poco; un fallo "seguro" cuesta muchísimo:
println(round.(perdida_entropia_cruzada.([1, 1], [0.99, 0.01]), digits=3))


## ─── 3.4 Descenso de gradiente: el efecto de la tasa de aprendizaje ───────

# Datos de una recta y = 2x + 1 con ruido
x2, y2 = generar_datos(t -> 2t + 1, 100; ruido=0.3, seed=5)
X1 = reshape(x2, :, 1)

println("Solución analítica:  ", round.(regresion_lineal(X1, y2), digits=3))

lrs = (0.01, 0.1, 0.5)
historiales = [bgd_mse(X1, y2; lr=lr, max_iter=200)[2] for lr in lrs]
display(dibujar_convergencia(historiales...; nombres=["lr=$lr" for lr in lrs],
                              titulo="Descenso por lotes: efecto de lr"))
# lr pequeño → lento; lr grande (sin pasarse) → rápido.

# Con un lr demasiado grande la pérdida CRECE en lugar de bajar:
_, h_div = bgd_mse(X1, y2; lr=1.2, max_iter=100)
println("lr=1.2 → pérdida inicial ", round(h_div.perdidas[1], digits=3),
        " y tras 100 iteraciones ", h_div.perdidas[end])

# EJERCICIO 3.4: encuentra el lr más grande que todavía converge (entre 0.5 y 1.2).


## ─── 3.5 ★ DECISIÓN: la escala de las variables decide si el GD funciona ──

# Dos variables en escalas muy distintas: edad (~40) y salario (~40000)
Random.seed!(9)
Xcrudo = [rand(18:65, 200) 20000 .+ 40000 .* rand(200)]
ycrudo = 0.1 .* Xcrudo[:, 1] .+ 0.0001 .* Xcrudo[:, 2] .+ 0.3 .* randn(200)

# Sin normalizar, solo cabe un lr diminuto y el aprendizaje es lentísimo...
_, h_crudo = bgd_mse(Xcrudo, ycrudo; lr=1e-10, max_iter=500, tol=0.0)   # tol=0: sin parada anticipada
# ...normalizado, un lr "normal" converge enseguida.
Xn, _ = normalizar(Xcrudo, :z_score)
_, h_norm = bgd_mse(Xn, ycrudo; lr=0.1, max_iter=500, tol=0.0)

display(dibujar_convergencia(h_crudo, h_norm; nombres=["Sin normalizar", "Normalizado"],
                              titulo="Efecto de normalizar en el descenso de gradiente"))
println("Pérdida final → sin normalizar: ", round(h_crudo.perdidas[end], digits=3),
        " | normalizado: ", round(h_norm.perdidas[end], digits=3))
# Nota: la solución analítica (`regresion_lineal`) NO necesita normalizar;
# el descenso de gradiente SÍ.


## ─── 3.6 Batch, mini-batch y estocástico ──────────────────────────────────

# Una "época" recorre todos los datos una vez, así que los tres son comparables.
Random.seed!(12)
_, h_b = bgd_mse(X1, y2; lr=0.1, max_iter=100)                     # lote completo
_, h_s = sgd_mse(X1, y2; lr=0.01, epochs=100)                      # 1 muestra/paso
_, h_m = sgd_mse(X1, y2; lr=0.05, epochs=100, batch_size=16)       # mini-batch

display(dibujar_convergencia(h_b, h_s, h_m; nombres=["Batch", "SGD (1)", "Mini-batch (16)"],
                              titulo="Variantes del descenso de gradiente"))

# Trayectoria de los pesos sobre la superficie de pérdida (1 característica = 2 pesos)
display(dibujar_superficie_perdida(X1, y2, h_b))
display(dibujar_superficie_perdida(X1, y2, h_s))   # más "nerviosa"


## ─── 3.7 Regresión logística: pérdida y tasa de aprendizaje ───────────────

Xc, yc = generar_clasificacion_2d(200; separacion=2.5, seed=6)

lrs = (0.01, 0.1, 1.0)
hl = [regresion_logistica_gd(Xc, yc; lr=lr, max_iter=300)[2] for lr in lrs]
display(dibujar_convergencia(hl...; nombres=["lr=$lr" for lr in lrs], escala_log=false,
                              titulo="Regresión logística: pérdida logística"))


#============================================================================
4. CLASIFICACIÓN Y EVALUACIÓN
============================================================================#

## ─── 4.1 Datos de clasificación y partición ───────────────────────────────

Random.seed!(4)
X, y = generar_clasificacion_2d(300; separacion=2.5)
Xtr, ytr, Xte, yte = train_test_split(X, y, 0.75)
display(dibujar_puntos(Xtr, ytr; titulo="Entrenamiento"))


## ─── 4.2 Perceptrón y regresión logística ─────────────────────────────────

W_p, errores = perceptron(Xtr, ytr; max_iter=100)
W_l, hist_l  = regresion_logistica_gd(Xtr, ytr; lr=0.1, max_iter=500)

# El perceptrón solo converge a 0 errores si los datos son linealmente separables.
# Con nubes solapadas oscila:
display(plot(errores, marker=:circle, legend=false, xlabel="Época",
             ylabel="Muestras mal clasificadas", title="Perceptrón: errores por época"))

# Frontera de decisión de cada modelo, sobre el TEST
display(dibujar_frontera(Xm -> clasificar(Xm, W_p), Xte, yte; titulo="Perceptrón"))
display(dibujar_frontera(Xm -> clasificar(Xm, W_l), Xte, yte; titulo="Regresión logística"))

# La logística además da probabilidades: la frontera es donde p = 0.5
display(dibujar_frontera(Xm -> probabilidad(Xm, W_l), Xte, yte; titulo="P(clase +1)"))


## ─── 4.3 Matriz de confusión y métricas por clase ─────────────────────────

pred = clasificar(Xte, W_l)
matriz = matriz_confusion(yte, pred)
println(matriz)                            # filas = real, columnas = predicho

# Una fila por clase (se trata cada clase como "positiva" frente al resto)
display(metricas_por_clase(matriz))
display(dibujar_matriz_confusion(matriz))

# Precision = de lo que predigo positivo, ¿cuánto lo es?      TP / (TP + FP)
# Recall    = de los positivos reales, ¿cuántos detecto?       TP / (TP + FN)
# F1        = media armónica de ambos.


## ─── 4.4 Multiclase y etiquetas de texto ──────────────────────────────────

# La misma función sirve para cualquier número de clases y cualquier tipo de etiqueta.
y_real = ["gato", "gato", "gato", "perro", "perro", "perro", "pájaro", "pájaro", "pájaro", "gato"]
y_pred = ["gato", "gato", "perro", "perro", "perro", "gato", "pájaro", "pájaro", "gato", "gato"]

m3 = matriz_confusion(y_real, y_pred; clases=["gato", "perro", "pájaro"])
println(m3)
display(metricas_por_clase(m3))
display(dibujar_matriz_confusion(m3))


## ─── 4.5 ★ DECISIÓN: el umbral de clasificación ───────────────────────────

# Un modelo probabilístico clasifica como +1 si p ≥ umbral. Cambiar el umbral
# intercambia precision por recall. ¿Cuál importa más? Depende del problema
# (detectar una enfermedad ≠ recomendar una película).
probs = probabilidad(Xte, W_l)

tabla_umbral = DataFrame(umbral=Float64[], accuracy=Float64[],
                         precision=Float64[], recall=Float64[], F1=Float64[])
for u in 0.2:0.1:0.8
    p_u = [p >= u ? 1 : -1 for p in probs]
    m = metricas_por_clase(matriz_confusion(yte, p_u; clases=[-1, 1]))
    push!(tabla_umbral, (u, accuracy(yte, p_u), m.Precision[2], m.Recall[2], m.F1[2]))
end
display(tabla_umbral)


## ─── 4.6 Cuidado con la accuracy: el problema del desbalanceo ─────────────

# 95 negativos y 5 positivos. Un "modelo" que siempre dice -1 acierta el 95 %...
y_desb = vcat(fill(-1, 95), fill(1, 5))
pred_trivial = fill(-1, 100)

m_desb = matriz_confusion(y_desb, pred_trivial; clases=[-1, 1])
println(m_desb)
display(metricas_por_clase(m_desb))
# ...pero su recall para la clase positiva es 0: no detecta nada. Por eso
# conviene mirar siempre la matriz de confusión, no solo la accuracy.


## ─── 4.7 Curva ROC y AUC ──────────────────────────────────────────────────

# La ROC recorre TODOS los umbrales a la vez (necesita scores, no clases).
r_log = roc_auc(yte, predecir(Xte, W_l))
r_per = roc_auc(yte, predecir(Xte, W_p))

println("AUC logística = ", round(r_log.auc, digits=3),
        " | AUC perceptrón = ", round(r_per.auc, digits=3))
display(dibujar_roc(r_log, r_per; nombres=["Logística", "Perceptrón"]))
# AUC = 0.5 → azar; AUC = 1 → separación perfecta.


## ─── 4.8 Un "catálogo" de modelos con la misma interfaz ──────────────────

# Convención: `entrenar_xxx(Xtrain, ytrain)` devuelve una FUNCIÓN que, dada una
# matriz de muestras, devuelve sus predicciones (-1/+1). Con eso, cualquier modelo
# se puede evaluar, dibujar y comparar igual.

function entrenar_perceptron(Xt, yt)
    W = perceptron(Xt, yt; max_iter=50)[1]
    return Xv -> clasificar(Xv, W)
end

function entrenar_logistica(Xt, yt)
    W = regresion_logistica_gd(Xt, yt; max_iter=300)[1]
    return Xv -> clasificar(Xv, W)
end

# Regresión lineal "forzada" a clasificar: ajusta -1/+1 y toma el signo
function entrenar_lineal(Xt, yt)
    W = regresion_lineal(Xt, Float64.(a_pm1(yt)))
    return Xv -> clasificar(Xv, W)
end

# AVANCE de lo que veréis más adelante: el vecino más cercano (1-NN) en 6 líneas.
# Es un modelo NO lineal, pero encaja en exactamente la misma interfaz.
function entrenar_1nn(Xt, yt)
    ypm = a_pm1(yt)
    return function (Xv)
        return [ypm[argmin(vec(sum((Xt .- Xv[i:i, :]) .^ 2, dims=2)))] for i in 1:size(Xv, 1)]
    end
end

evaluar_acc(f, Xv, yv) = accuracy(a_pm1(yv), f(Xv))

# Como el modelo es una función, la frontera de decisión se dibuja igual:
display(dibujar_frontera(entrenar_1nn(Xtr, ytr), Xte, yte; titulo="1-NN (avance)", resolucion=80))


## ─── 4.9 ★ DECISIÓN: validación cruzada para comparar modelos ─────────────

# Una sola partición train/test es una muestra ruidosa. K-fold repite el proceso
# k veces y da media Y desviación: así se ve si una diferencia es real o ruido.
candidatos = [
    ("Perceptrón",           entrenar_perceptron),
    ("Regresión logística",  entrenar_logistica),
    ("Regresión lineal",     entrenar_lineal),
    ("1-NN",                 entrenar_1nn),
]

function comparar_modelos(candidatos, X, y; k=5)
    tabla = DataFrame(modelo=String[], accuracy_media=Float64[], accuracy_std=Float64[])
    for (nombre, entrenar) in candidatos
        r = validacion_cruzada_kfold(X, y, entrenar, evaluar_acc; k=k)
        push!(tabla, (nombre, r.media, r.std))
    end
    return sort(tabla, :accuracy_media, rev=true)
end

Random.seed!(10)
display(comparar_modelos(candidatos, X, y))
# Si la diferencia entre dos modelos es menor que su desviación típica, no hay
# evidencia de que uno sea mejor que el otro.


## ─── 4.10 Cuando un modelo lineal no basta: XOR ───────────────────────────

Random.seed!(13)
Xx, yx = generar_xor(300)
display(dibujar_puntos(Xx, yx; titulo="XOR"))

# Ninguna recta separa estas clases: los modelos lineales rondan el 50 %
display(comparar_modelos(candidatos, Xx, yx))

# Opción A: un modelo NO lineal (1-NN) lo resuelve.
Xtr_x, ytr_x, Xte_x, yte_x = train_test_split(Xx, yx, 0.75)
display(dibujar_frontera(entrenar_1nn(Xtr_x, ytr_x), Xte_x, yte_x; titulo="1-NN sobre XOR", resolucion=80))

# Opción B: ingeniería de características. Añadimos x₁·x₂ como tercera variable
# y el MISMO modelo lineal pasa a funcionar.
X_aug = hcat(Xx, Xx[:, 1] .* Xx[:, 2])
display(comparar_modelos(candidatos[1:3], X_aug, yx))

# EJERCICIO 4.10: ¿por qué funciona la característica x₁·x₂? Dibuja y frente a ella.


## ─── 4.11 ★ DECISIÓN: ¿importa el preprocesado? Pruébalo con una tabla ────

# Sobre el DataFrame de clientes, probamos las combinaciones de decisiones de
# preprocesado y evaluamos cada una con validación cruzada (solo sobre el train).
tabla_prep = DataFrame(faltantes=Symbol[], categoricas=Symbol[], normalizacion=Symbol[],
                       accuracy_cv=Float64[], std=Float64[])

for fal in (:remove, :mean), cod in (:label, :one_hot), nor in (:z_score, :min_max)
    Random.seed!(7)
    dd = preparar_datos(df, :compro; faltantes=fal, categoricas=cod, normalizacion=nor)
    r = validacion_cruzada_kfold(dd.Xtrain, dd.ytrain, entrenar_logistica, evaluar_acc; k=5)
    push!(tabla_prep, (fal, cod, nor, r.media, r.std))
end
display(sort(tabla_prep, :accuracy_cv, rev=true))

# Lectura: ocho configuraciones evaluadas con 3 líneas de código. Si las
# diferencias son menores que `std`, la decisión no es relevante para este problema.


#============================================================================
5. SOBREAJUSTE E INFRAAJUSTE
============================================================================#

## ─── 5.1 Montaje experimental: train / validación / test ─────────────────

# Regla de oro: el TEST se mira UNA sola vez, al final. Para elegir el modelo se
# usa un conjunto de validación (o validación cruzada) sacado del resto.
f_s(t) = sin(3t)
x, y = generar_datos(f_s, 80; ruido=0.3, seed=21)

# Con `semilla`, las particiones (y las cifras de esta sección) son siempre las
# mismas, aunque se ejecuten solo las celdas 5.x.
x_dev, y_dev, x_test, y_test = train_test_split(x, y, 0.8; semilla=1)          # desarrollo / test
x_tr, y_tr, x_val, y_val     = train_test_split(x_dev, y_dev, 0.75; semilla=1)  # train / validación

println("train=", length(x_tr), "  val=", length(x_val), "  test=", length(x_test))


## ─── 5.2 Infraajuste, buen ajuste, sobreajuste ────────────────────────────

grados = [1, 3, 5, 12]
Ws = [ajustar_polinomio(x_tr, y_tr, g) for g in grados]
modelos = [t -> predecir_polinomio(t, W) for W in Ws]

display(dibujar_ajuste(x_tr, y_tr, modelos..., t -> f_s.(t);
        nombres=vcat(["grado $g" for g in grados], "Función real"),
        titulo="Polinomios de distinto grado"))
# grado 1 = infraajuste (no captura la curva); grado 12 = se pega al ruido.


## ─── 5.3 ★ DECISIÓN: elegir el grado con la curva de complejidad ──────────

cc = curva_complejidad(x_tr, y_tr, x_val, y_val; grados=1:12)
display(dibujar_curva_complejidad(cc))
# El error de entrenamiento siempre baja; el de validación hace una "U".

mejor = seleccionar_mejor_grado(x_tr, y_tr, x_val, y_val; grados=1:12)
println("Mejor grado según validación: ", mejor.mejor_grado,
        "  (MSE = ", round(mejor.mejor_error, digits=4), ")")
println("Varianza del ruido (error irreducible) ≈ ", 0.3^2)

# Diagnóstico orientativo (los umbrales dependen de la escala de los datos)
for g in (1, 3, 12)
    i = findfirst(==(g), cc.grados)
    println("grado $g → ", diagnosticar_ajuste(cc.errores_train[i], cc.errores_val[i];
                                              umbral_alto=0.12, umbral_gap=0.05))
end


## ─── 5.4 Curvas de aprendizaje: ¿necesito más datos? ──────────────────────

Random.seed!(14)
# Modelo simple: ambos errores convergen a un valor ALTO → más datos no ayudan
display(dibujar_curva_aprendizaje(curva_aprendizaje(x_tr, y_tr, x_val, y_val, 1)))

# Modelo complejo: gran distancia entre train y validación → más datos SÍ ayudan
display(dibujar_curva_aprendizaje(curva_aprendizaje(x_tr, y_tr, x_val, y_val, 12)))


## ─── 5.5 Regularización: mantener un modelo complejo bajo control ─────────

rc = curva_regularizacion(x_tr, y_tr, x_val, y_val, 12)
display(dibujar_curva_regularizacion(rc))

reg = seleccionar_mejor_lambda(x_tr, y_tr, x_val, y_val, 12)
println("Mejor λ para grado 12: ", reg.mejor_lambda,
        "  (MSE validación = ", round(reg.mejor_error, digits=4), ")")

W_sin = ajustar_polinomio(x_tr, y_tr, 12)
W_con = ajustar_polinomio(x_tr, y_tr, 12; λ=reg.mejor_lambda)
display(dibujar_ajuste(x_tr, y_tr,
        t -> predecir_polinomio(t, W_sin),
        t -> predecir_polinomio(t, W_con),
        t -> f_s.(t);
        nombres=["Sin regularizar", "Con λ óptimo", "Función real"],
        titulo="Grado 12 con y sin Ridge"))


## ─── 5.6 Sesgo y varianza ─────────────────────────────────────────────────

# Repetimos el experimento 100 veces con conjuntos de entrenamiento distintos.
# Sesgo²   = cuánto se aleja la predicción MEDIA de la función real
# Varianza = cuánto cambian las predicciones de un entrenamiento a otro
Random.seed!(15)
sv = DataFrame(grado=Int[], sesgo2=Float64[], varianza=Float64[])
for g in 1:10
    r = analisis_sesgo_varianza(f_s, g; n_train=40, n_experimentos=100, ruido=0.3)
    push!(sv, (g, r.sesgo2, r.varianza))
end
display(sv)

display(plot(sv.grado, [sv.sesgo2 sv.varianza], label=["Sesgo²" "Varianza"],
             linewidth=2, marker=:circle, yscale=:log10,
             xlabel="Grado del polinomio", ylabel="Error", title="Compromiso sesgo-varianza"))

# Visualmente: muchas curvas ajustadas con datos distintos
display(dibujar_sesgo_varianza(analisis_sesgo_varianza(f_s, 1; n_train=40); titulo="Grado 1: alto sesgo"))
display(dibujar_sesgo_varianza(analisis_sesgo_varianza(f_s, 10; n_train=40); titulo="Grado 10: alta varianza"))


## ─── 5.7 ★ DECISIÓN FINAL: validación cruzada + test una sola vez ─────────

# Elegimos el grado con K-fold sobre el conjunto de desarrollo (no toca el test)...
Random.seed!(16)
cv_grados = DataFrame(grado=Int[], mse_cv=Float64[], std=Float64[])
for g in 1:10
    r = validacion_cruzada_kfold(x_dev, y_dev,
            (xt, yt) -> ajustar_polinomio(xt, yt, g),
            (W, xv, yv) -> mse(yv, predecir_polinomio(xv, W)); k=5)
    push!(cv_grados, (g, r.media, r.std))
end
display(cv_grados)

g_best = cv_grados.grado[argmin(cv_grados.mse_cv)]
println("Grado elegido por validación cruzada: ", g_best)

# ...reentrenamos con todo el desarrollo y miramos el test UNA vez.
W_final = ajustar_polinomio(x_dev, y_dev, g_best)
println("MSE en test = ", round(mse(y_test, predecir_polinomio(x_test, W_final)), digits=4),
        "   (mejor posible ≈ ", 0.3^2, ")")


#============================================================================
6. CIERRE
============================================================================#

## ─── 6.1 El flujo de trabajo, resumido ────────────────────────────────────

#   1. EXPLORAR     resumen + dibujar_histogramas + dibujar_correlaciones
#   2. PREPARAR     preparar_datos (faltantes, categóricas, normalización, split)
#   3. MODELAR      cualquier modelo = función que entrena + función que predice
#   4. EVALUAR      matriz_confusion + metricas_por_clase + roc_auc + mse/r2
#   5. DECIDIR      validacion_cruzada_kfold + tablas comparativas (★ DECISIÓN)
#   6. DIAGNOSTICAR curvas de aprendizaje/complejidad + sesgo-varianza
#   7. INFORMAR     el test se mira una única vez, al final
#
# Ventajas de tener todo bajo la misma interfaz:
#   · Cambiar una decisión (preprocesado, modelo, hiperparámetro) es cambiar UNA línea.
#   · Las comparaciones usan siempre las mismas métricas y los mismos datos.
#   · Los gráficos y la validación cruzada sirven para cualquier modelo nuevo
#     (KNN, K-medias, ID3, redes) sin reescribir nada: solo hay que respetar
#     la convención entrenar(X, y) → función de predicción.


## ─── 6.2 Ejercicios propuestos ────────────────────────────────────────────

# EJERCICIO A. Carga iris.csv (`leer_dataset("iris")`). Usa `preparar_datos` con :class como
#   objetivo y `codificar_etiquetas`. ¿Qué dos características separan mejor las
#   especies? (pista: dibujar_puntos con distintas parejas de columnas).
#
# EJERCICIO B. En 3.5, reproduce el experimento con :min_max en lugar de :z_score.
#   ¿Cambia el lr máximo estable?
#
# EJERCICIO C. En 4.5, elige el umbral que maximice el F1. Después, el que
#   garantice un recall ≥ 0.95. ¿Cuánta precision pierdes?
#
# EJERCICIO D. Implementa `entrenar_knn(Xt, yt; k=5)` (votación de los k vecinos
#   más cercanos) siguiendo el esquema de `entrenar_1nn`, y añádelo a `candidatos`.
#   ¿Qué valor de k da la mejor accuracy en validación cruzada para XOR?
#
# EJERCICIO E. En 5.6, aumenta `n_train` a 200. ¿Qué pasa con la varianza de los
#   grados altos? ¿Y con el sesgo?
#
# EJERCICIO F. Repite 4.11 con :compro y una regresión logística SIN normalizar
#   (normalizacion no admite "ninguna": añade esa opción a `ajustar_normalizador`).
