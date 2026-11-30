#============================================================================

ML.jl — FUNDAMENTOS DE ML EN JULIA

Uso:   include("../../IALib/ML.jl")
Paquetes necesarios:   ] add DataFrames CSV Plots

Convenciones:
  · X es una matriz m×n (m muestras, n características) 
  . y un vector de m etiquetas.
  · Un modelo lineal es simplemente un vector de pesos W. W[1] es SIEMPRE el
    término independiente (bias) y W[2:end] los pesos de las características.
  · En clasificación binaria las etiquetas se usan como -1 / +1 (las funciones
    aceptan también 0 / 1 y las convierten con `a_pm1`).
  · Las funciones `dibujar_*` devuelven un gráfico: usa `display(p)` si las
    llamas dentro de una función o de un script. Los dibujos generales (puntos,
    frontera de decisión, matriz de confusión, curvas) son los de la librería de
    visualización del libro, `Vis.jl`, que este fichero también carga;
    aquí solo están los dibujos propios del tema.

HERRAMIENTAS COMUNES (vienen de `ML_Utils.jl`, que este fichero carga solo)
  Son las mismas en todas las prácticas de ML, así que no se repiten aquí:
     Datos                                           datasets, leer_dataset, cargar_datos, train_test_split, filas
     Preparación                                     ajustar_normalizador, normalizar, codificar_etiquetas, onehot
     Distancias                                      eucl, eucl2, manh
     Métricas                                        mse, mae, r2_score, accuracy,
                                                     matriz_confusion, metricas_por_clase

CONTENIDO PROPIO DE ESTE FICHERO

  1. DATOS
     1.1 Exploración y estudio de un DataFrame       resumen, dibujar_histogramas, dibujar_correlaciones
     1.2 Limpieza y transformación                   tratar_faltantes, codificar_categorica, normalizar_df
     1.3 Normalización con estadísticos de train     (ajustar_normalizador, normalizar → ML_Utils.jl)
     1.4 Pipeline completo                           preparar_datos   (train_test_split → ML_Utils.jl)
     1.5 Etiquetas                                   a_pm1            (codificar_etiquetas → ML_Utils.jl)
     1.6 Datasets sintéticos                         generar_datos, generar_clasificacion_2d, generar_xor
     1.7 Visualización de datos                      (dibujar_puntos → Vis.jl)

  2. MODELOS LINEALES
     2.1 Predicción                                  predecir, clasificar, probabilidad
     2.2 Regresión lineal y Ridge (analítica)        regresion_lineal, regresion_ridge
     2.3 Perceptrón                                  perceptron
     2.4 Métricas                                    (mse, mae, r2_score, accuracy → ML_Utils.jl)
     2.5 Visualización de modelos                    dibujar_ajuste, dibujar_predicciones
                                                     (dibujar_frontera → Vis.jl)

  3. PÉRDIDAS Y OPTIMIZACIÓN
     3.1 Funciones de pérdida y riesgo empírico      perdida_*, riesgo_empirico
     3.2 Descenso de gradiente                       bgd_mse, sgd_mse
     3.3 Regresión logística                         regresion_logistica_gd
     3.4 Visualización                               dibujar_perdidas_*, dibujar_convergencia, dibujar_superficie_perdida

  4. EVALUACIÓN
     4.1 Matriz de confusión                         (matriz_confusion, metricas_por_clase → ML_Utils.jl;
                                                      dibujar_matriz_confusion → Vis.jl)
     4.2 Curva ROC y AUC                             roc_auc, dibujar_roc
     4.3 Validación cruzada K-fold                   validacion_cruzada_kfold

  5. SOBREAJUSTE E INFRAAJUSTE
     5.1 Polinomios                                  ajustar_polinomio, predecir_polinomio
     5.2 Curvas de aprendizaje, complejidad, λ       curva_aprendizaje, curva_complejidad, curva_regularizacion
     5.3 Diagnóstico y selección de modelo           diagnosticar_ajuste, seleccionar_mejor_grado, seleccionar_mejor_lambda
     5.4 Sesgo-varianza                              analisis_sesgo_varianza, dibujar_sesgo_varianza

  Los ejemplos de uso están en `Tutorial_Fundamentos_ML.jl` y `Ejemplos_ML.jl`.
============================================================================#

using DataFrames
using CSV
using Statistics
using LinearAlgebra
using Random
using Plots

# Herramientas comunes a todas las prácticas de ML (carga de datos, partición
# train/test, normalización, codificación de etiquetas, distancias y métricas).
# Están en ML_Utils.jl para no repetirlas en cada librería; aquí solo se usan.
include("ML_Utils.jl")

# Librería de visualización del libro (puntos, fronteras, matrices de
# confusión, curvas...). Carga también Plots.
include("Vis.jl")


#============================================================================
1. DATOS
============================================================================#

# ----------------------------------------------------------------------------
# 1.1 EXPLORACIÓN Y ESTUDIO DE UN DATAFRAME
# ----------------------------------------------------------------------------
# Para cargar un CSV de Julia/Practicas/datasets:   df = leer_dataset("iris")   (ML_Utils.jl)
# (equivale a CSV.read("ruta/iris.csv", DataFrame))

# Nombres (Symbol) de las columnas numéricas (se excluyen Bool y texto)
function _columnas_numericas(df::DataFrame)
    return [c for c in propertynames(df)
            if nonmissingtype(eltype(df[!, c])) <: Real && !(nonmissingtype(eltype(df[!, c])) <: Bool)]
end

"""
Muestra dimensiones, tipo y nº de valores faltantes de cada columna, y
estadísticas descriptivas.
"""
function resumen(df::DataFrame)
    println("Dimensiones: ", nrow(df), " filas × ", ncol(df), " columnas\n")
    info = DataFrame(columna = names(df),
                     tipo = string.(eltype.(eachcol(df))),
                     faltantes = [count(ismissing, c) for c in eachcol(df)])
    println(info)
    println("\nEstadísticas descriptivas:")
    println(describe(df, :mean, :std, :min, :median, :max))
end

"""
Histogramas de todas las columnas numéricas de un DataFrame.
"""
function dibujar_histogramas(df::DataFrame; bins=20)
    cols = _columnas_numericas(df)
    ps = [histogram(collect(skipmissing(df[!, c])), bins=bins, title=string(c),
                    legend=false, titlefontsize=9, color=:skyblue, alpha=0.8)
          for c in cols]
    return plot(ps..., size=(900, 260 * ceil(Int, length(ps) / 3)))
end

"""
Matriz de correlaciones (Pearson) entre las columnas numéricas, como mapa de calor.
"""
function dibujar_correlaciones(df::DataFrame)
    cols = _columnas_numericas(df)
    d = dropmissing(select(df, cols))
    C = cor(Matrix{Float64}(d))
    n = length(cols)
    nombres = string.(cols)
    p = heatmap(1:n, 1:n, C, yflip=true, c=:RdBu, clims=(-1, 1),
                xticks=(1:n, nombres), yticks=(1:n, nombres),
                title="Correlaciones", xrotation=30)
    for i in 1:n, j in 1:n
        annotate!(p, j, i, text(string(round(C[i, j], digits=2)), 8, :black))
    end
    return p
end

# ----------------------------------------------------------------------------
# 1.2 LIMPIEZA Y TRANSFORMACIÓN DE DATAFRAMES
# ----------------------------------------------------------------------------

"""
    tratar_faltantes(df, metodo, cols=todas)

Devuelve un nuevo DataFrame donde los valores faltantes de `cols` (un símbolo o
una lista de símbolos; por defecto todas las columnas) se tratan con uno de los
siguientes métodos (`metodo`):
  * `:remove` → se eliminan las filas con algún valor faltante en `cols`
  * `:mean`   → se sustituyen por la media de la columna (solo columnas numéricas)
"""
function tratar_faltantes(df::DataFrame, metodo::Symbol, cols=propertynames(df))
    metodo in (:remove, :mean) || error("metodo debe ser :remove o :mean")
    cols = cols isa Symbol ? [cols] : Symbol.(cols)
    out = copy(df)

    if metodo == :remove
        dropmissing!(out, cols)
    else
        for c in cols
            v = out[!, c]
            any(ismissing, v) || continue
            sin_faltantes = collect(skipmissing(v))
            eltype(sin_faltantes) <: Real ||
                error("La columna $c no es numérica: no se puede usar :mean (usa :remove)")
            m = mean(sin_faltantes)
            out[!, c] = [ismissing(x) ? m : float(x) for x in v]
        end
    end
    return out
end

"""
    codificar_categorica(df, metodo, col)

Convierte la columna categórica `col` en numérica según el `metodo`:
  * `:label`   → cada categoría se sustituye por un entero (0, 1, 2...) por orden alfabético
  * `:one_hot` → se crea una columna 0/1 por categoría (`col_valor`) y se elimina la original
"""
function codificar_categorica(df::DataFrame, metodo::Symbol, col::Symbol)
    metodo in (:label, :one_hot) || error("metodo debe ser :label o :one_hot")
    col in propertynames(df) || error("La columna $col no existe en el dataframe")

    out = copy(df)
    valores = sort(unique(df[!, col]))

    if metodo == :label
        mapa = Dict(v => i - 1 for (i, v) in enumerate(valores))
        out[!, col] = [mapa[v] for v in df[!, col]]
    else
        select!(out, Not(col))
        for v in valores
            out[!, Symbol("$(col)_$(v)")] = Int.(df[!, col] .== v)
        end
    end
    return out
end

"""
Aplica `codificar_categorica` a todas las columnas de texto (excepto las de `excluir`).
"""
function codificar_todas(df::DataFrame, metodo::Symbol; excluir=Symbol[])
    out = df
    for c in propertynames(df)
        c in excluir && continue
        T = nonmissingtype(eltype(df[!, c]))
        if T <: AbstractString || T <: Symbol
            out = codificar_categorica(out, metodo, c)
        end
    end
    return out
end

"""
    normalizar_df(df, metodo=:z_score; excluir=Symbol[])

Devuelve un nuevo DataFrame con las columnas numéricas normalizadas
(`:z_score` → media 0 y desviación 1; `:min_max` → rango [0, 1]).

Útil para EXPLORAR datos. Para entrenar modelos usa `preparar_datos` (o
`ajustar_normalizador`), que calcula los estadísticos solo con el conjunto de
entrenamiento y evita filtrar información del test.
"""
function normalizar_df(df::DataFrame, metodo::Symbol=:z_score; excluir=Symbol[])
    metodo in (:min_max, :z_score) || error("metodo debe ser :min_max o :z_score")
    out = copy(df)
    for c in _columnas_numericas(df)
        c in excluir && continue
        v = df[!, c]
        any(ismissing, v) && error("La columna $c tiene valores faltantes: usa tratar_faltantes antes")
        v = Float64.(v)
        a, b = metodo == :z_score ? (mean(v), std(v)) : (minimum(v), maximum(v) - minimum(v))
        b == 0 && (b = 1.0)
        out[!, c] = (v .- a) ./ b
    end
    return out
end

# ----------------------------------------------------------------------------
# 1.3 NORMALIZACIÓN CON ESTADÍSTICOS DE ENTRENAMIENTO (sobre matrices)
# ----------------------------------------------------------------------------
# Está en ML_Utils.jl:
#     norm = ajustar_normalizador(Xtrain, :z_score)   # parámetros, SOLO con train
#     Xtrain_n = normalizar(Xtrain, norm)
#     Xtest_n  = normalizar(Xtest, norm)              # mismos parámetros en test

# ----------------------------------------------------------------------------
# 1.4 PARTICIÓN TRAIN/TEST Y PIPELINE COMPLETO
# ----------------------------------------------------------------------------
# La partición está en ML_Utils.jl:
#     Xtr, ytr, Xte, yte = train_test_split(X, y, 0.8; semilla = 1)
#     Xtr, ytr, Xte, yte = train_test_split(df, :objetivo, 0.8)
# Aquí se añade el pipeline completo que parte de un DataFrame "sucio".

"""
    preparar_datos(df, objetivo; faltantes=:remove, categoricas=:label,
                   normalizacion=:z_score, train_ratio=0.8, semilla=nothing)

Pipeline completo. A partir de un DataFrame devuelve matrices listas para entrenar:
  1. Elimina las filas sin valor en la columna objetivo.
  2. Trata los faltantes del resto de columnas (`:remove` o `:mean`).
  3. Codifica las columnas de texto (`:label` o `:one_hot`).
  4. Divide en train/test.
  5. Normaliza las características (`:z_score` o `:min_max`) usando SOLO los
     estadísticos de train.

Devuelve una tupla con nombre; se puede desempaquetar directamente:

    Xtrain, ytrain, Xtest, ytest = preparar_datos(df, :Especie)

y además contiene `.columnas` (nombres de las características) y `.normalizador`.
La variable objetivo NO se modifica (usa `codificar_etiquetas` o `a_pm1` si hace falta).
"""
function preparar_datos(df::DataFrame, objetivo::Symbol;
                        faltantes::Symbol=:remove, categoricas::Symbol=:label,
                        normalizacion::Symbol=:z_score, train_ratio::Real=0.8, semilla=nothing)
    objetivo in propertynames(df) || error("La columna $objetivo no existe en el dataframe")

    d = dropmissing(df, objetivo)
    d = tratar_faltantes(d, faltantes, filter(!=(objetivo), propertynames(d)))
    d = codificar_todas(d, categoricas; excluir=[objetivo])

    Xtr_df, ytr, Xte_df, yte = train_test_split(d, objetivo, train_ratio; semilla = semilla)
    Xtr = Matrix{Float64}(Xtr_df)
    Xte = Matrix{Float64}(Xte_df)

    nrm = ajustar_normalizador(Xtr, normalizacion)
    return (Xtrain = normalizar(Xtr, nrm), ytrain = ytr,
            Xtest = normalizar(Xte, nrm), ytest = yte,
            columnas = names(Xtr_df), normalizador = nrm)
end

# ----------------------------------------------------------------------------
# 1.5 ETIQUETAS
# ----------------------------------------------------------------------------

# `codificar_etiquetas(y)` (etiquetas → enteros 1..k) está en ML_Utils.jl.

"""
Convierte etiquetas binarias a -1/+1. Si `y` es numérica, el positivo es 1
(sirve para {0,1} y {-1,1}); si es texto, indica la clase positiva con `positivo`.
"""
function a_pm1(y::AbstractVector; positivo = eltype(y) <: Real ? 1 : maximum(y))
    return [v == positivo ? 1 : -1 for v in y]
end

# ----------------------------------------------------------------------------
# 1.6 DATASETS SINTÉTICOS
# ----------------------------------------------------------------------------

"""
Genera `n` puntos (x, y) con y = f(x) + ruido gaussiano, con x uniforme en `intervalo`.
Devuelve (x, y) con x ordenado.
"""
function generar_datos(f::Function, n::Int=100; ruido::Real=0.3, intervalo=(-1.0, 1.0), seed=nothing)
    isnothing(seed) || Random.seed!(seed)
    a, b = intervalo
    x = sort(a .+ (b - a) .* rand(n))
    y = f.(x) .+ ruido .* randn(n)
    return x, y
end

"""
Dos nubes gaussianas en 2D (clases -1 y +1). Cuanto menor `separacion`, más solapadas.
Devuelve (X, y).
"""
function generar_clasificacion_2d(m::Int=100; separacion::Real=2.0, seed=nothing)
    isnothing(seed) || Random.seed!(seed)
    m1 = m ÷ 2
    m2 = m - m1
    X = vcat(randn(m1, 2) .+ [-separacion/2 0.0], randn(m2, 2) .+ [separacion/2 0.0])
    y = vcat(fill(-1, m1), fill(1, m2))
    p = randperm(m)
    return X[p, :], y[p]
end

"""
Problema XOR: puntos en [-1,1]², clase +1 si x₁·x₂ ≥ 0. NO es linealmente separable.
"""
function generar_xor(m::Int=200; seed=nothing)
    isnothing(seed) || Random.seed!(seed)
    X = 2 .* rand(m, 2) .- 1
    y = [X[i, 1] * X[i, 2] >= 0 ? 1 : -1 for i in 1:m]
    return X, y
end

# ----------------------------------------------------------------------------
# 1.7 VISUALIZACIÓN DE DATOS
# ----------------------------------------------------------------------------

# Para dibujar un dataset de 2 características se usa `dibujar_puntos` de Vis.jl
# (colorea por clase o, si y es continua, con un degradado):
#     dibujar_puntos(X, y; titulo = "Datos")


#============================================================================
2. MODELOS LINEALES
============================================================================#

# ----------------------------------------------------------------------------
# 2.1 PREDICCIÓN
# ----------------------------------------------------------------------------

"Añade una columna de unos (término independiente) a la izquierda de X."
añadir_bias(X::AbstractMatrix) = hcat(ones(size(X, 1)), X)

"""
    predecir(X, W)

Hipótesis lineal h(x) = W₁ + W₂x₁ + ... + Wₙ₊₁xₙ para todas las filas de X.
Si `X` es un VECTOR se interpreta como una única característica con m muestras.
"""
predecir(X::AbstractMatrix, W::AbstractVector) = añadir_bias(X) * W
predecir(x::AbstractVector, W::AbstractVector) = predecir(reshape(x, :, 1), W)

"Clasificación binaria: devuelve +1 si h(x) ≥ 0 y -1 en caso contrario."
clasificar(X, W::AbstractVector) = [s >= 0 ? 1 : -1 for s in predecir(X, W)]

"Probabilidad de la clase +1 según el modelo logístico: σ(h(x))."
probabilidad(X, W::AbstractVector) = 1 ./ (1 .+ exp.(-predecir(X, W)))

# ----------------------------------------------------------------------------
# 2.2 REGRESIÓN LINEAL Y RIDGE (SOLUCIÓN ANALÍTICA)
# ----------------------------------------------------------------------------

# Mínimos cuadrados (con regularización L2 opcional). La primera columna de Φ
# es el bias y NO se penaliza.
function _minimos_cuadrados(Φ::AbstractMatrix, y::AbstractVector, λ::Real=0.0)
    if λ == 0
        return Φ \ y                       # equivale a W = (ΦᵀΦ)⁻¹Φᵀy, pero más estable
    end
    n = size(Φ, 2)
    Λ = λ * Matrix(1.0I, n, n)
    Λ[1, 1] = 0.0
    return (Φ' * Φ + Λ) \ (Φ' * y)
end

"""
Regresión lineal por mínimos cuadrados: W = argmin Σ (yⁱ - W·xⁱ)².
Devuelve el vector de pesos W (con el bias en W[1]).
"""
regresion_lineal(X::AbstractMatrix, y::AbstractVector) = _minimos_cuadrados(añadir_bias(X), y)
regresion_lineal(x::AbstractVector, y::AbstractVector) = regresion_lineal(reshape(x, :, 1), y)

"""
Regresión Ridge: W = argmin Σ (yⁱ - W·xⁱ)² + λ‖W‖²  (el bias no se penaliza).
"""
regresion_ridge(X::AbstractMatrix, y::AbstractVector, λ::Real=1.0) = _minimos_cuadrados(añadir_bias(X), y, λ)
regresion_ridge(x::AbstractVector, y::AbstractVector, λ::Real=1.0) = regresion_ridge(reshape(x, :, 1), y, λ)

# ----------------------------------------------------------------------------
# 2.3 PERCEPTRÓN
# ----------------------------------------------------------------------------

"""
    perceptron(X, y; max_iter=100, lr=1.0)

Algoritmo del perceptrón. Devuelve `(W, errores)` donde `errores[k]` es el número
de muestras mal clasificadas durante la época k. Converge solo si los datos son
linealmente separables.
"""
function perceptron(X::AbstractMatrix, y::AbstractVector; max_iter::Int=100, lr::Real=1.0)
    ypm = a_pm1(y)
    Xa = añadir_bias(X)
    m, n = size(Xa)
    W = zeros(n)
    errores = Int[]

    for _ in 1:max_iter
        fallos = 0
        for i in 1:m
            if ypm[i] * dot(W, Xa[i, :]) <= 0
                W .+= lr * ypm[i] .* Xa[i, :]
                fallos += 1
            end
        end
        push!(errores, fallos)
        fallos == 0 && break
    end
    return W, errores
end

# ----------------------------------------------------------------------------
# 2.4 MÉTRICAS DE REGRESIÓN Y CLASIFICACIÓN
# ----------------------------------------------------------------------------
# Están en ML_Utils.jl (comunes a todas las prácticas):
#   mse(y_real, y_pred)       error cuadrático medio: media de (yᵢ - ŷᵢ)²
#   mae(y_real, y_pred)       error absoluto medio:   media de |yᵢ - ŷᵢ|
#   r2_score(y_real, y_pred)  R² = 1 - SS_res / SS_tot (1 = ajuste perfecto)
#   accuracy(y_real, y_pred)  proporción de predicciones correctas

# ----------------------------------------------------------------------------
# 2.5 VISUALIZACIÓN DE MODELOS Y PREDICCIONES
# ----------------------------------------------------------------------------

"""
    dibujar_ajuste(x, y, modelos...; nombres=nothing, titulo="Ajuste")

Dibuja los datos (x, y) y una curva por cada modelo. Cada modelo es una función
que recibe un VECTOR de x y devuelve el vector de predicciones, por ejemplo:

    dibujar_ajuste(x, y, t -> predecir(t, W); nombres=["Lineal"])
"""
function dibujar_ajuste(x::AbstractVector, y::AbstractVector, modelos...;
                         nombres=nothing, titulo="Ajuste")
    xs = collect(range(minimum(x), maximum(x), length=300))
    p = scatter(x, y, label="Datos", xlabel="x", ylabel="y", title=titulo,
                markersize=4, alpha=0.6, legend=:best)
    for (i, f) in enumerate(modelos)
        nombre = isnothing(nombres) ? "Modelo $i" : nombres[i]
        plot!(p, xs, f(xs), label=nombre, linewidth=2)
    end
    return p
end

"Predicciones frente a valores reales (los puntos deberían estar sobre la diagonal)."
function dibujar_predicciones(y_true, y_pred; titulo="Predicciones vs valores reales")
    lo = min(minimum(y_true), minimum(y_pred))
    hi = max(maximum(y_true), maximum(y_pred))
    p = scatter(y_true, y_pred, xlabel="Valores reales", ylabel="Predicciones",
                title=titulo, label="Predicciones", markersize=4, alpha=0.6,
                legend=:bottomright)
    plot!(p, [lo, hi], [lo, hi], label="Predicción perfecta", linestyle=:dash,
          linewidth=2, color=:red)
    return p
end

# La frontera de decisión de un clasificador se dibuja con `dibujar_frontera` de
# Vis.jl: el fondo muestra lo que predice el modelo en cada punto del plano.
# Recibe primero el modelo, como una función que va de una matriz de puntos a
# sus predicciones (clases, o probabilidades → degradado):
#     dibujar_frontera(Xm -> clasificar(Xm, W), X, y)
#     dibujar_frontera(Xm -> probabilidad(Xm, W), X, y)


#============================================================================
3. FUNCIONES DE PÉRDIDA Y OPTIMIZACIÓN
============================================================================#

# ----------------------------------------------------------------------------
# 3.1 FUNCIONES DE PÉRDIDA Y RIESGO EMPÍRICO
# ----------------------------------------------------------------------------
# Están definidas para UN ejemplo; para un vector se usa el punto (broadcast):
#     perdida_cuadratica.(y, y_pred)

# --- Regresión: (y, y_pred) ---
"""
    perdida_cuadratica(y, y_pred) -> número

Pérdida cuadrática de UN ejemplo de regresión: (y - ŷ)². Penaliza mucho los
errores grandes; su media es el MSE (`riesgo_empirico`). Para un vector, con
el punto: `perdida_cuadratica.(y, y_pred)`.
"""
perdida_cuadratica(y, y_pred) = (y - y_pred)^2
"""
    perdida_absoluta(y, y_pred) -> número

Pérdida absoluta de UN ejemplo de regresión: |y - ŷ|. Es más robusta que la
cuadrática frente a valores atípicos; su media es el MAE.
"""
perdida_absoluta(y, y_pred) = abs(y - y_pred)

# --- Clasificación binaria con y ∈ {-1,+1} y score = h(x) ---
# (el "margen" es y·score: positivo = bien clasificado)
"""
    perdida_01(y, score) -> 0.0 o 1.0

Pérdida 0-1 de UN ejemplo de clasificación binaria con `y` ∈ {-1, +1} y
`score` = h(x): 0 si la clase predicha (+1 si score ≥ 0, -1 si no) coincide con
la real (acierto) y 1 si no (con score 0 se predice la clase +1, como en
`clasificar`). Su media es la tasa de error. No es derivable, por eso se
optimizan sustitutas como `perdida_bisagra` o `perdida_logistica`.
"""
perdida_01(y, score) = (score >= 0 ? 1 : -1) == y ? 0.0 : 1.0
"""
    perdida_bisagra(y, score) -> número

Pérdida bisagra (hinge) de UN ejemplo, con `y` ∈ {-1, +1}: max(0, 1 - y·score).
Es 0 solo si el ejemplo está bien clasificado con margen y·score ≥ 1, y crece
linealmente si no. Es la de las máquinas de vectores soporte.
"""
perdida_bisagra(y, score) = max(0.0, 1 - y * score)
"""
    perdida_logistica(y, score) -> número

Pérdida logística de UN ejemplo, con `y` ∈ {-1, +1}: log(1 + e^(-y·score)),
calculada de forma numéricamente estable. Es una versión suave (derivable)
de la 0-1 y la que minimiza la regresión logística.
"""
perdida_logistica(y, score) = (mg = y * score; mg > 0 ? log1p(exp(-mg)) : -mg + log1p(exp(mg)))

# --- Entropía cruzada binaria con y ∈ {0,1} y p = probabilidad de la clase 1 ---
"""
    perdida_entropia_cruzada(y, p) -> número

Entropía cruzada binaria de UN ejemplo, con `y` ∈ {0, 1} y `p` la probabilidad
predicha de la clase 1: -y·log(p) - (1 - y)·log(1 - p). Castiga mucho estar
muy seguro y equivocarse. `p` se recorta a [1e-12, 1 - 1e-12] para no
calcular log(0).
"""
function perdida_entropia_cruzada(y, p)
    q = clamp(p, 1e-12, 1 - 1e-12)
    return -y * log(q) - (1 - y) * log(1 - q)
end

"""
Riesgo empírico: promedio de la pérdida sobre los datos.

    riesgo_empirico(perdida_cuadratica, y, y_pred)      # = MSE
    riesgo_empirico(perdida_01, y, scores)              # = tasa de error
"""
riesgo_empirico(perdida::Function, y, pred) = mean(perdida.(y, pred))

# ----------------------------------------------------------------------------
# 3.2 DESCENSO DE GRADIENTE
# ----------------------------------------------------------------------------
# Todas devuelven (W, historial) con historial = (perdidas = ..., pesos = ...):
# la pérdida y los pesos al inicio de cada iteración (o época).

"""
    bgd_mse(X, y; lr=0.01, max_iter=1000, tol=1e-8)

Descenso de gradiente por lotes (batch) para regresión lineal con pérdida MSE.
Gradiente: ∇L(W) = (2/m)·Xᵀ(XW - y).  Actualización: W ← W - lr·∇L(W).
Para cuando el cambio en W es menor que `tol` (o si el descenso diverge).
"""
function bgd_mse(X::AbstractMatrix, y::AbstractVector; lr::Real=0.01, max_iter::Int=1000, tol::Real=1e-8)
    Xa = añadir_bias(X)
    m, n = size(Xa)
    W = zeros(n)
    perdidas = Float64[]
    pesos = Vector{Float64}[]

    for _ in 1:max_iter
        err = Xa * W .- y
        push!(perdidas, mean(err .^ 2))
        push!(pesos, copy(W))
        if !isfinite(perdidas[end])
            @warn "El descenso de gradiente diverge: prueba con un lr más pequeño o normaliza los datos"
            break
        end
        W_nuevo = W .- lr .* ((2 / m) .* (Xa' * err))
        parar = norm(W_nuevo - W) < tol
        W = W_nuevo
        parar && break
    end
    return W, (perdidas = perdidas, pesos = pesos)
end

"""
    sgd_mse(X, y; lr=0.01, epochs=100, batch_size=1)

Descenso de gradiente estocástico para regresión lineal con pérdida MSE.
Con `batch_size=1` actualiza con una muestra cada vez (SGD puro); con un valor
intermedio es mini-batch; con `batch_size=m` coincide con el descenso por lotes.
El historial guarda un punto por época.
"""
function sgd_mse(X::AbstractMatrix, y::AbstractVector; lr::Real=0.01, epochs::Int=100, batch_size::Int=1)
    Xa = añadir_bias(X)
    m, n = size(Xa)
    W = zeros(n)
    perdidas = Float64[]
    pesos = Vector{Float64}[]

    for _ in 1:epochs
        idx = shuffle(1:m)
        for inicio in 1:batch_size:m
            lote = idx[inicio:min(inicio + batch_size - 1, m)]
            Xl = Xa[lote, :]
            err = Xl * W .- y[lote]
            W = W .- lr .* ((2 / length(lote)) .* (Xl' * err))
        end
        push!(perdidas, mean((Xa * W .- y) .^ 2))
        push!(pesos, copy(W))
    end
    return W, (perdidas = perdidas, pesos = pesos)
end

# ----------------------------------------------------------------------------
# 3.3 REGRESIÓN LOGÍSTICA
# ----------------------------------------------------------------------------

"""
    regresion_logistica_gd(X, y; lr=0.1, max_iter=1000)

Clasificación binaria minimizando la pérdida logística con descenso de gradiente.
`y` puede ser {0,1} o {-1,+1}. Devuelve (W, historial). Para clasificar:
`clasificar(X, W)`; para obtener probabilidades: `probabilidad(X, W)`.
"""
function regresion_logistica_gd(X::AbstractMatrix, y::AbstractVector; lr::Real=0.1, max_iter::Int=1000)
    ypm = a_pm1(y)
    Xa = añadir_bias(X)
    m, n = size(Xa)
    W = zeros(n)
    perdidas = Float64[]
    pesos = Vector{Float64}[]

    for _ in 1:max_iter
        scores = Xa * W
        push!(perdidas, mean(perdida_logistica.(ypm, scores)))
        push!(pesos, copy(W))
        σ = 1 ./ (1 .+ exp.(ypm .* scores))              # σ(-y·score)
        W = W .+ lr .* ((1 / m) .* (Xa' * (ypm .* σ)))   # W ← W - lr·∇L
    end
    return W, (perdidas = perdidas, pesos = pesos)
end

# ----------------------------------------------------------------------------
# 3.4 VISUALIZACIÓN DE PÉRDIDAS Y CONVERGENCIA
# ----------------------------------------------------------------------------

"Compara las pérdidas cuadrática y absoluta en función del error (y - ŷ)."
function dibujar_perdidas_regresion()
    e = range(-3, 3, length=300)
    p = plot(e, perdida_cuadratica.(0.0, e), label="Cuadrática", linewidth=2,
             xlabel="Error (y - ŷ)", ylabel="Pérdida",
             title="Pérdidas para regresión", legend=:top)
    plot!(p, e, perdida_absoluta.(0.0, e), label="Absoluta", linewidth=2)
    return p
end

"Compara las pérdidas 0/1, bisagra y logística en función del margen y·h(x)."
function dibujar_perdidas_clasificacion()
    mg = range(-2, 3, length=300)
    p = plot(mg, perdida_01.(1, mg), label="0/1", linewidth=2,
             xlabel="Margen y·h(x)", ylabel="Pérdida",
             title="Pérdidas para clasificación", ylims=(0, 3.5))
    plot!(p, mg, perdida_bisagra.(1, mg), label="Bisagra", linewidth=2)
    plot!(p, mg, perdida_logistica.(1, mg), label="Logística", linewidth=2, linestyle=:dash)
    vline!(p, [0], label="", color=:gray, linestyle=:dot)
    return p
end

"""
Curvas de pérdida de uno o varios historiales (los que devuelven bgd_mse, sgd_mse
y regresion_logistica_gd):

    dibujar_convergencia(h_bgd, h_sgd; nombres=["Batch", "SGD"])
"""
function dibujar_convergencia(historiales...; nombres=nothing, escala_log::Bool=true,
                               titulo="Convergencia del descenso de gradiente")
    series = [(isnothing(nombres) ? "Modelo $i" : nombres[i]) => h.perdidas
              for (i, h) in enumerate(historiales)]
    return dibujar_curvas(series; titulo=titulo, xlabel="Iteración / época",
                          ylabel="Pérdida", escala_log=escala_log)
end

"""
Mapa de contorno de la superficie de pérdida MSE (para 1 característica, es decir
2 pesos w₀ y w₁) con la trayectoria que sigue el descenso de gradiente encima.
"""
function dibujar_superficie_perdida(X::AbstractMatrix, y::AbstractVector, historial; niveles::Int=25)
    size(X, 2) == 1 || error("Requiere 1 característica (2 pesos: w₀ y w₁)")
    x = vec(X)
    w0 = [w[1] for w in historial.pesos]
    w1 = [w[2] for w in historial.pesos]

    pad0 = 0.2 * (maximum(w0) - minimum(w0)) + 0.5
    pad1 = 0.2 * (maximum(w1) - minimum(w1)) + 0.5
    r0 = range(minimum(w0) - pad0, maximum(w0) + pad0, length=80)
    r1 = range(minimum(w1) - pad1, maximum(w1) + pad1, length=80)
    Z = [mean((y .- (a .+ b .* x)) .^ 2) for b in r1, a in r0]     # filas: w₁, columnas: w₀

    p = contour(r0, r1, Z, fill=true, levels=niveles, xlabel="w₀ (bias)", ylabel="w₁",
                title="Superficie de pérdida MSE")
    plot!(p, w0, w1, label="Trayectoria", linewidth=2, color=:white, marker=:circle, markersize=2)
    scatter!(p, [w0[1]], [w1[1]], label="Inicio", markersize=7, color=:lime, markershape=:star5)
    scatter!(p, [w0[end]], [w1[end]], label="Final", markersize=7, color=:red, markershape=:star5)
    return p
end


#============================================================================
4. EVALUACIÓN Y MÉTRICAS
============================================================================#

# ----------------------------------------------------------------------------
# 4.1 MATRIZ DE CONFUSIÓN (BINARIA Y MULTICLASE)
# ----------------------------------------------------------------------------

# La matriz de confusión (`MatrizConfusion`, `matriz_confusion`) y las métricas
# de cada clase (`metricas_por_clase`: TP, FP, FN, TN, Precision, Recall,
# Especificidad, F1) están en ML_Utils.jl. Ejemplo:
#     cm = matriz_confusion(y_real, y_pred)   # se muestra como tabla
#     metricas_por_clase(cm)                  # DataFrame, una fila por clase
#     accuracy(cm)                            # aciertos (diagonal) / total
# Para dibujarla: `dibujar_matriz_confusion(cm)` de Vis.jl.

# ----------------------------------------------------------------------------
# 4.2 CURVA ROC Y AUC
# ----------------------------------------------------------------------------

"""
Curva ROC variando el umbral sobre los `scores` (valores continuos, p. ej.
`predecir(X, W)` o `probabilidad(X, W)`). Devuelve (fpr, tpr).
"""
function curva_roc(y_true::AbstractVector, scores::AbstractVector)
    y = a_pm1(y_true)
    orden = sortperm(scores, rev=true)
    ys = y[orden]
    ss = scores[orden]
    npos = count(==(1), ys)
    nneg = length(ys) - npos
    (npos > 0 && nneg > 0) || error("Se necesitan ejemplos de las dos clases")

    fpr = [0.0]
    tpr = [0.0]
    tp = 0
    fp = 0
    for i in eachindex(ys)
        ys[i] == 1 ? (tp += 1) : (fp += 1)
        # solo se añade un punto cuando cambia el umbral (maneja scores empatados)
        if i == length(ys) || ss[i+1] != ss[i]
            push!(tpr, tp / npos)
            push!(fpr, fp / nneg)
        end
    end
    return fpr, tpr
end

"Área bajo la curva (regla del trapecio)."
auc(fpr, tpr) = sum((fpr[2:end] .- fpr[1:end-1]) .* (tpr[2:end] .+ tpr[1:end-1]) ./ 2)

"Calcula la curva ROC y el AUC. Devuelve (fpr, tpr, auc)."
function roc_auc(y_true::AbstractVector, scores::AbstractVector)
    fpr, tpr = curva_roc(y_true, scores)
    return (fpr = fpr, tpr = tpr, auc = auc(fpr, tpr))
end

"Dibuja una o varias curvas ROC (los resultados de `roc_auc`)."
function dibujar_roc(rocs...; nombres=nothing, titulo="Curva ROC")
    p = plot([0, 1], [0, 1], label="Azar", linestyle=:dash, color=:gray,
             xlabel="FPR (1 - especificidad)", ylabel="TPR (recall)", title=titulo,
             xlims=(0, 1), ylims=(0, 1), legend=:bottomright)
    for (i, r) in enumerate(rocs)
        nombre = isnothing(nombres) ? "Modelo $i" : nombres[i]
        plot!(p, r.fpr, r.tpr, label="$nombre (AUC = $(round(r.auc, digits=3)))", linewidth=2)
    end
    return p
end

# ----------------------------------------------------------------------------
# 4.3 VALIDACIÓN CRUZADA K-FOLD
# ----------------------------------------------------------------------------

"Reparte los índices 1:n en k grupos (folds) aleatorios de tamaño similar."
function crear_folds(n::Int, k::Int)
    idx = shuffle(1:n)
    return [idx[i:k:n] for i in 1:k]
end

"""
    validacion_cruzada_kfold(X, y, entrenar, evaluar; k=5)

  * `entrenar(Xtrain, ytrain)` devuelve el modelo entrenado.
  * `evaluar(modelo, Xtest, ytest)` devuelve un número (error, accuracy...).

Devuelve (media, std, resultados) de la métrica en los k folds. Ejemplo:

    validacion_cruzada_kfold(X, y,
        (Xt, yt) -> regresion_lineal(Xt, yt),
        (W, Xv, yv) -> mse(yv, predecir(Xv, W)); k=5)
"""
function validacion_cruzada_kfold(X, y, entrenar::Function, evaluar::Function; k::Int=5)
    n = length(y)
    folds = crear_folds(n, k)
    resultados = Float64[]
    for fold in folds
        tr = setdiff(1:n, fold)
        modelo = entrenar(filas(X, tr), y[tr])
        push!(resultados, evaluar(modelo, filas(X, fold), y[fold]))
    end
    return (media = mean(resultados), std = std(resultados), resultados = resultados)
end


#============================================================================
5. SOBREAJUSTE E INFRAAJUSTE
============================================================================#
# Aquí x es un VECTOR (una sola característica) y se amplía con potencias de x.
# Para generar datos y partirlos:
#     x, y = generar_datos(f, 80; ruido=0.3)
#     xtr, ytr, xval, yval = train_test_split(x, y, 0.7)

# ----------------------------------------------------------------------------
# 5.1 POLINOMIOS Y COMPLEJIDAD DEL MODELO
# ----------------------------------------------------------------------------

"Matriz de características polinómicas Φ = [1 x x² ... xᵈ]."
function crear_polinomio(x::AbstractVector, d::Int)
    Φ = ones(length(x), d + 1)
    for j in 1:d
        Φ[:, j+1] = x .^ j
    end
    return Φ
end

"Ajusta un polinomio de grado `d` por mínimos cuadrados (con Ridge si λ > 0). Devuelve W."
ajustar_polinomio(x::AbstractVector, y::AbstractVector, d::Int; λ::Real=0.0) =
    _minimos_cuadrados(crear_polinomio(x, d), y, λ)

"Evalúa el polinomio de coeficientes W en los puntos x."
predecir_polinomio(x::AbstractVector, W::AbstractVector) = crear_polinomio(x, length(W) - 1) * W

# ----------------------------------------------------------------------------
# 5.2 CURVAS DE APRENDIZAJE, COMPLEJIDAD Y REGULARIZACIÓN
# ----------------------------------------------------------------------------
# Todas devuelven errores MSE de entrenamiento y de validación.

function _errores_polinomio(x_tr, y_tr, x_val, y_val, d; λ=0.0)
    W = ajustar_polinomio(x_tr, y_tr, d; λ=λ)
    return mse(y_tr, predecir_polinomio(x_tr, W)), mse(y_val, predecir_polinomio(x_val, W))
end

"""
Error en función del tamaño del conjunto de entrenamiento (grado `d` fijo).
Se entrena con subconjuntos aleatorios de x_train de los tamaños indicados.
"""
function curva_aprendizaje(x_train, y_train, x_val, y_val, d::Int; tamaños=nothing, λ::Real=0.0)
    n = length(x_train)
    if isnothing(tamaños)
        tamaños = unique(clamp.(ceil.(Int, n .* (0.1:0.1:1.0)), 2, n))
    end
    orden = randperm(n)
    et = Float64[]
    ev = Float64[]
    for m in tamaños
        idx = orden[1:m]
        e_tr, e_val = _errores_polinomio(x_train[idx], y_train[idx], x_val, y_val, d; λ=λ)
        push!(et, e_tr)
        push!(ev, e_val)
    end
    return (tamaños = collect(tamaños), errores_train = et, errores_val = ev)
end

"Error en función del grado del polinomio (complejidad del modelo)."
function curva_complejidad(x_train, y_train, x_val, y_val; grados=1:12)
    et = Float64[]
    ev = Float64[]
    for d in grados
        e_tr, e_val = _errores_polinomio(x_train, y_train, x_val, y_val, d)
        push!(et, e_tr)
        push!(ev, e_val)
    end
    return (grados = collect(grados), errores_train = et, errores_val = ev)
end

"Error en función de la regularización λ (grado `d` fijo)."
function curva_regularizacion(x_train, y_train, x_val, y_val, d::Int; lambdas=10.0 .^ (-6:0.5:2))
    et = Float64[]
    ev = Float64[]
    for λ in lambdas
        e_tr, e_val = _errores_polinomio(x_train, y_train, x_val, y_val, d; λ=λ)
        push!(et, e_tr)
        push!(ev, e_val)
    end
    return (lambdas = collect(lambdas), errores_train = et, errores_val = ev)
end

"""
Dibuja error de entrenamiento y de validación frente a `x`, marcando el mínimo
del error de validación. Las funciones `dibujar_curva_*` son atajos para
los resultados de las funciones anteriores.
"""
function dibujar_errores(x, err_train, err_val; xlabel="", titulo="Errores",
                          xscale::Symbol=:identity)
    p = plot(x, err_train, label="Entrenamiento", linewidth=2, marker=:circle, markersize=3,
             xlabel=xlabel, ylabel="MSE", title=titulo, xscale=xscale, legend=:topright)
    plot!(p, x, err_val, label="Validación", linewidth=2, marker=:square, markersize=3)
    vline!(p, [x[argmin(err_val)]], label="Mínimo validación", color=:gray, linestyle=:dot)
    return p
end

"""
    dibujar_curva_aprendizaje(r) -> gráfica

Dibuja la CURVA DE APRENDIZAJE que devuelve `curva_aprendizaje`: el error de
entrenamiento y el de validación frente al tamaño del conjunto de
entrenamiento (con `dibujar_errores`). Si las dos curvas se juntan en un error
alto, hay sesgo; si queda mucha separación, varianza.
"""
dibujar_curva_aprendizaje(r) = dibujar_errores(r.tamaños, r.errores_train, r.errores_val;
    xlabel="Tamaño del conjunto de entrenamiento", titulo="Curva de aprendizaje")
"""
    dibujar_curva_complejidad(r) -> gráfica

Dibuja el resultado de `curva_complejidad`: el error de entrenamiento y el de
validación frente al grado del polinomio, marcando el mínimo de validación.
A la izquierda del mínimo hay subajuste; a la derecha, sobreajuste.
"""
dibujar_curva_complejidad(r) = dibujar_errores(r.grados, r.errores_train, r.errores_val;
    xlabel="Grado del polinomio", titulo="Complejidad del modelo")
"""
    dibujar_curva_regularizacion(r) -> gráfica

Dibuja el resultado de `curva_regularizacion`: el error de entrenamiento y el
de validación frente a λ (en escala logarítmica), marcando el mínimo de
validación. Con λ pequeño el modelo puede sobreajustar; con λ grande, subajustar.
"""
dibujar_curva_regularizacion(r) =dibujar_errores(r.lambdas, r.errores_train, r.errores_val;
    xlabel="λ", titulo="Regularización (Ridge)", xscale=:log10)

# ----------------------------------------------------------------------------
# 5.3 DIAGNÓSTICO Y SELECCIÓN DE MODELO
# ----------------------------------------------------------------------------

"""
Diagnóstico orientativo a partir de los errores de train y validación:
  * ambos por encima de `umbral_alto`             → :infraajuste
  * validación - train > `umbral_gap` (y alto)    → :sobreajuste
  * en otro caso                                  → :buen_ajuste
Los umbrales dependen de la escala de los datos: ajústalos a cada problema.
"""
function diagnosticar_ajuste(err_train::Real, err_val::Real; umbral_alto::Real=0.1, umbral_gap::Real=0.05)
    if err_train > umbral_alto && err_val > umbral_alto
        return :infraajuste, "Error alto en entrenamiento y validación"
    elseif err_val - err_train > umbral_gap && err_val > umbral_alto
        return :sobreajuste, "Gran diferencia entre entrenamiento y validación"
    else
        return :buen_ajuste, "Errores razonables y similares"
    end
end

"Grado de polinomio con menor error de validación."
function seleccionar_mejor_grado(x_train, y_train, x_val, y_val; grados=1:12)
    r = curva_complejidad(x_train, y_train, x_val, y_val; grados=grados)
    i = argmin(r.errores_val)
    return (mejor_grado = r.grados[i], mejor_error = r.errores_val[i], resultado = r)
end

"Valor de λ con menor error de validación (para un grado `d` dado)."
function seleccionar_mejor_lambda(x_train, y_train, x_val, y_val, d::Int; lambdas=10.0 .^ (-6:0.5:2))
    r = curva_regularizacion(x_train, y_train, x_val, y_val, d; lambdas=lambdas)
    i = argmin(r.errores_val)
    return (mejor_lambda = r.lambdas[i], mejor_error = r.errores_val[i], resultado = r)
end

# ----------------------------------------------------------------------------
# 5.4 SESGO Y VARIANZA
# ----------------------------------------------------------------------------

"""
    analisis_sesgo_varianza(f, d; n_train=30, n_experimentos=100, ruido=0.3, λ=0.0)

Repite `n_experimentos` veces: genera un conjunto de entrenamiento nuevo a partir
de la función verdadera `f`, ajusta un polinomio de grado `d` y lo evalúa en una
rejilla de puntos. Devuelve el sesgo², la varianza, el ruido² (error irreducible)
y las predicciones de todos los experimentos (para `dibujar_sesgo_varianza`).
"""
function analisis_sesgo_varianza(f::Function, d::Int; n_train::Int=30, n_experimentos::Int=100,
                                 ruido::Real=0.3, λ::Real=0.0, intervalo=(-1.0, 1.0))
    x_test = collect(range(intervalo[1], intervalo[2], length=100))
    y_real = f.(x_test)
    P = zeros(n_experimentos, length(x_test))

    for e in 1:n_experimentos
        x, y = generar_datos(f, n_train; ruido=ruido, intervalo=intervalo)
        W = ajustar_polinomio(x, y, d; λ=λ)
        P[e, :] = predecir_polinomio(x_test, W)
    end

    pred_media = vec(mean(P, dims=1))
    return (sesgo2 = mean((pred_media .- y_real) .^ 2),
            varianza = mean(var(P, dims=1)),
            ruido2 = float(ruido)^2,
            predicciones = P, x_test = x_test, y_real = y_real, pred_media = pred_media)
end

"Dibuja las predicciones de todos los experimentos, su media y la función real."
function dibujar_sesgo_varianza(r; titulo="Sesgo y varianza")
    p = plot(xlabel="x", ylabel="y", title=titulo, legend=:topright)
    for e in 1:size(r.predicciones, 1)
        plot!(p, r.x_test, r.predicciones[e, :], color=:lightblue, alpha=0.3, label="")
    end
    plot!(p, r.x_test, r.pred_media, label="Predicción media", color=:red, linewidth=2)
    plot!(p, r.x_test, r.y_real, label="Función real", color=:black, linewidth=2, linestyle=:dash)
    return p
end


println("ML.jl cargado.")