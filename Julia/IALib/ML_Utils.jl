#============================================================================

ML_Utils.jl — Caja de herramientas común para TODAS las prácticas de ML

Lo mínimo que necesita cualquier práctica de aprendizaje automático, para que
el alumno pueda ir directo al algoritmo que estudia (kNN, árboles, modelos
lineales...) sin tener que preparar antes nada:

    include("../../IALib/ML_Utils.jl")         # (o "ML_Utils.jl" desde la propia IALib)

    X, y, nombres = cargar_datos("iris")     # datos listos para usar
    Xtr, ytr, Xte, yte = train_test_split(X, y, 0.8)
    ...                                      # entrenar y predecir con el modelo
    accuracy(yte, predicciones)
    matriz_confusion(yte, predicciones)

CONVENIO DE DATOS (el mismo en todas las prácticas de ML):
  · X es una MATRIZ con un ejemplo por FILA y una característica por columna
    (m ejemplos × n características). El ejemplo i es la fila X[i, :].
  · y es un VECTOR con la etiqueta (o el valor, en regresión) de cada ejemplo.

CONTENIDO
  1. Datos ........ datasets, leer_dataset, cargar_datos, cargar_mnist, train_test_split
  2. Preparación .. ajustar_normalizador, normalizar, codificar_etiquetas, onehot
  3. Distancias ... eucl, eucl2, manh
  4. Métricas ..... accuracy, matriz_confusion, metricas_por_clase, mse, mae, r2_score

No dibuja nada: los dibujos están en la librería de visualización
(`include("../../IALib/Vis.jl")`: dibujar_puntos, dibujar_frontera,
dibujar_matriz_confusion, dibujar_curvas...).

La limpieza de tablas con datos reales (valores faltantes, columnas de texto,
exploración) es contenido del tema de Fundamentos de ML y está en `ML.jl`.
============================================================================#

using DataFrames
using CSV
using Random
using Statistics
using LinearAlgebra


#============================================================================
1. DATOS
============================================================================#

# Carpeta con los ficheros de datos del libro (Julia/Practicas/datasets)
const CARPETA_DATASETS = normpath(joinpath(@__DIR__, "..", "Practicas", "datasets"))

"""
    datasets()

Lista los ficheros de datos disponibles en `Julia/Practicas/datasets`.
"""
datasets() = sort(filter(f -> endswith(f, ".csv") || endswith(f, ".data") || endswith(f, ".txt"),
                         readdir(CARPETA_DATASETS)))

"""
    leer_dataset(nombre; opciones_de_CSV...) -> DataFrame

Lee un fichero de `Julia/Practicas/datasets` como tabla (DataFrame). Basta con el
nombre, con o sin extensión: `leer_dataset("iris")`, `leer_dataset("Golf.csv")`.
También acepta una ruta completa a cualquier otro fichero.
Las opciones extra se pasan a `CSV.read` (p. ej. `header = false`, `delim = ' '`).
"""
function leer_dataset(nombre::AbstractString; opciones...)
    ruta = isfile(nombre) ? nombre : joinpath(CARPETA_DATASETS, nombre)
    if !isfile(ruta) && isfile(ruta * ".csv")
        ruta = ruta * ".csv"
    end
    isfile(ruta) || error("No encuentro el fichero '$nombre'. Disponibles: $(join(datasets(), ", "))")
    return CSV.read(ruta, DataFrame; opciones...)
end

"""
    cargar_datos(nombre; objetivo = última columna, opciones_de_CSV...) -> (X, y, nombres)
    cargar_datos(df::DataFrame; objetivo = última columna)              -> (X, y, nombres)

Carga un dataset y lo separa en:
  · `X`: matriz de características (un ejemplo por fila). Si todas las
    columnas son numéricas, es una matriz de números (Float64).
  · `y`: vector con la columna `objetivo` (por defecto, la última).
  · `nombres`: nombres de las características (columnas de X).

    X, y, nombres = cargar_datos("iris")
    X, y, nombres = cargar_datos("wine"; objetivo = :Class)

Las filas con algún valor faltante se eliminan (avisando de cuántas).
"""
function cargar_datos(nombre::AbstractString; objetivo = nothing, opciones...)
    return cargar_datos(leer_dataset(nombre; opciones...); objetivo = objetivo)
end

function cargar_datos(df::DataFrame; objetivo = nothing)
    objetivo = isnothing(objetivo) ? propertynames(df)[end] : Symbol(objetivo)
    objetivo in propertynames(df) || error("La columna $objetivo no existe. Columnas: $(names(df))")

    # 1. Quitar las filas incompletas (avisando)
    completo = dropmissing(df)
    quitadas = nrow(df) - nrow(completo)
    quitadas > 0 && println("cargar_datos: se han eliminado $quitadas filas con valores faltantes")

    # 2. Separar las características (X) del objetivo (y)
    caracteristicas = [c for c in propertynames(completo) if c != objetivo]
    X = Matrix(completo[:, caracteristicas])
    if all(T -> T <: Real, eltype.(eachcol(completo[:, caracteristicas])))
        X = Float64.(X)                   # todo numérico: matriz de números
    else
        X = [v isa AbstractString ? String(v) : v for v in X]   # texto: String normal
    end
    y = [v isa AbstractString ? String(v) : v for v in completo[!, objetivo]]
    return X, y, string.(caracteristicas)
end

"""
    cargar_mnist(n = todas; conjunto = :test) -> (X, y)

Imágenes de dígitos manuscritos MNIST (28×28 píxeles en escala de grises):
  · `X`: matriz n × 784, una imagen por fila (píxeles por filas de la imagen),
    con valores entre 0 y 1;
  · `y`: el dígito de cada imagen (0, ..., 9).
`conjunto = :test` (10 000 imágenes) o `:train` (60 000, tarda más en leerse).
Para ver la imagen i como matriz: `reshape(X[i, :], 28, 28)'`.
"""
function cargar_mnist(n::Union{Int, Nothing} = nothing; conjunto::Symbol = :test)
    conjunto in (:test, :train) || error("conjunto debe ser :test o :train")
    # Si se piden n ejemplos, solo se leen n filas del fichero (leerlo entero tarda varios segundos)
    df = isnothing(n) ? leer_dataset("mnist_$(conjunto).csv"; header = false) :
                        leer_dataset("mnist_$(conjunto).csv"; header = false, limit = n)
    filas_leidas = isnothing(n) ? nrow(df) : min(n, nrow(df))
    y = Vector{Int}(df[1:filas_leidas, 1])                  # 1ª columna: el dígito
    X = Matrix{Float64}(df[1:filas_leidas, 2:end]) ./ 255    # resto: los 784 píxeles
    return X, y
end

# Índices aleatorios de entrenamiento y test para n ejemplos
function _indices_train_test(n::Int, proporcion::Real, semilla)
    0 < proporcion < 1 || error("La proporción de entrenamiento debe estar entre 0 y 1")
    isnothing(semilla) || Random.seed!(semilla)
    n_train = clamp(round(Int, n * proporcion), 1, n - 1)
    idx = randperm(n)
    return idx[1:n_train], idx[n_train+1:end]
end

"""
    filas(X, indices)

Las filas `indices` de una matriz (o los elementos, si es un vector).
"""
filas(X::AbstractMatrix, idx) = X[idx, :]
filas(X::AbstractVector, idx) = X[idx]

"""
    train_test_split(X, y, proporcion = 0.8; semilla) -> Xtrain, ytrain, Xtest, ytest
    train_test_split(df, objetivo, proporcion = 0.8; semilla) -> Xtrain, ytrain, Xtest, ytest
    train_test_split(df, proporcion = 0.8; semilla) -> df_train, df_test

División aleatoria de los ejemplos en entrenamiento (la `proporcion` indicada)
y test (el resto):
  · con una matriz X y un vector y: devuelve las cuatro partes;
  · con una tabla y el nombre de la columna objetivo: igual, con tablas;
  · con una tabla sola: devuelve las dos tablas completas (lo que necesita,
    por ejemplo, ID3, que trabaja con la tabla entera).
Con `semilla = n` la división es siempre la misma (resultados reproducibles).
"""
function train_test_split(X::AbstractVecOrMat, y::AbstractVector, proporcion::Real = 0.8; semilla = nothing)
    size(X, 1) == length(y) || error("X e y deben tener el mismo número de ejemplos")
    tr, te = _indices_train_test(length(y), proporcion, semilla)
    return filas(X, tr), y[tr], filas(X, te), y[te]
end

function train_test_split(df::DataFrame, objetivo::Symbol, proporcion::Real = 0.8; semilla = nothing)
    objetivo in propertynames(df) || error("La columna $objetivo no existe en la tabla")
    tr, te = _indices_train_test(nrow(df), proporcion, semilla)
    X = select(df, Not(objetivo))
    return X[tr, :], df[tr, objetivo], X[te, :], df[te, objetivo]
end

function train_test_split(df::DataFrame, proporcion::Real = 0.8; semilla = nothing)
    tr, te = _indices_train_test(nrow(df), proporcion, semilla)
    return df[tr, :], df[te, :]
end


#============================================================================
2. PREPARACIÓN DE LOS DATOS
============================================================================#

"""
Parámetros de una normalización, columna a columna: x ↦ (x - a) / b.
"""
struct Normalizador
    metodo::Symbol
    a::Vector{Float64}   # media (:z_score) o mínimo (:min_max)
    b::Vector{Float64}   # desviación típica (:z_score) o rango (:min_max)
end

"""
    ajustar_normalizador(X, metodo = :z_score) -> Normalizador

Calcula los parámetros para normalizar cada columna de `X`:
  · `:z_score` → media 0 y desviación típica 1,
  · `:min_max` → valores en [0, 1].
Se AJUSTA SOLO CON LOS DATOS DE ENTRENAMIENTO y después se aplica, con
`normalizar`, a los de entrenamiento y a los de test (si se usara el test
para calcular las medias, el modelo "vería" el test antes de evaluarlo).

    norm = ajustar_normalizador(Xtrain)
    Xtrain_n = normalizar(Xtrain, norm)
    Xtest_n  = normalizar(Xtest, norm)
"""
function ajustar_normalizador(X::AbstractMatrix, metodo::Symbol = :z_score)
    if metodo == :z_score
        a = vec(mean(X, dims = 1))
        b = vec(std(X, dims = 1))
    elseif metodo == :min_max
        a = vec(minimum(X, dims = 1))
        b = vec(maximum(X, dims = 1)) .- a
    else
        error("metodo debe ser :z_score o :min_max")
    end
    b = [x == 0 ? 1.0 : x for x in b]     # columnas constantes: evitar dividir por 0
    return Normalizador(metodo, Float64.(a), Float64.(b))
end

"""
    normalizar(X, normalizador)   -> X normalizada (matriz, o un solo ejemplo si X es un vector)
    normalizar(X, metodo::Symbol) -> (X normalizada, normalizador)   (atajo: ajusta y aplica)

Aplica a cada columna de `X` (o a cada coordenada de un ejemplo `x`) la
transformación x ↦ (x - a) / b del `Normalizador` (calculado con
`ajustar_normalizador` sobre los datos de ENTRENAMIENTO). Con un símbolo
(`:z_score` o `:min_max`) ajusta el normalizador con la propia `X`, la
normaliza y devuelve las dos cosas, para reutilizar el normalizador en el test.
"""
normalizar(X::AbstractMatrix, n::Normalizador) = (X .- n.a') ./ n.b'
normalizar(x::AbstractVector, n::Normalizador) = (x .- n.a) ./ n.b

function normalizar(X::AbstractMatrix, metodo::Symbol)
    n = ajustar_normalizador(X, metodo)
    return normalizar(X, n), n
end

"""
    codificar_etiquetas(y) -> (y_numerica, clases)

Convierte etiquetas de cualquier tipo en enteros 1, 2, ..., k (en el orden de
`clases`, que está ordenado). `clases[i]` es la etiqueta original del número i.
"""
function codificar_etiquetas(y::AbstractVector)
    clases = sort(unique(y))
    numero = Dict(c => i for (i, c) in enumerate(clases))
    return [numero[v] for v in y], clases
end

"""
    onehot(y, clases = sort(unique(y))) -> matriz m × k

Codificación "one-hot": una fila por ejemplo y una columna por clase, con un 1
en la columna de su clase y 0 en las demás.

    onehot(["a", "b", "a"])     # [1 0; 0 1; 1 0]
"""
function onehot(y::AbstractVector, clases = sort(unique(y)))
    columna = Dict(c => j for (j, c) in enumerate(clases))
    Y = zeros(Int, length(y), length(clases))
    for (i, v) in enumerate(y)
        Y[i, columna[v]] = 1
    end
    return Y
end


#============================================================================
3. DISTANCIAS (entre dos ejemplos, como vectores)
============================================================================#

# Distancia euclídea al cuadrado: ∑ (xᵢ - yᵢ)²
"""
    eucl2(x, y) -> número

Distancia euclídea AL CUADRADO entre los vectores `x` e `y`: ∑ (xᵢ - yᵢ)².
Ordena los puntos igual que `eucl` y se ahorra la raíz (la usa, p. ej., el
potencial de k-medias).
"""
function eucl2(x, y)
    sum((x .- y) .^ 2)
end

# Distancia euclídea: √(∑ (xᵢ - yᵢ)²)
"""
    eucl(x, y) -> número

Distancia euclídea (la "de la regla") entre los vectores `x` e `y`:
√(∑ (xᵢ - yᵢ)²). Es la distancia por defecto de kNN, DBSCAN y AGNES (k-medias usa `eucl2`, que ordena igual y se ahorra la raíz).
"""
function eucl(x, y)
    sqrt(eucl2(x, y))
end

# Distancia de Manhattan: ∑ |xᵢ - yᵢ|
"""
    manh(x, y) -> número

Distancia de Manhattan (o "del taxista") entre los vectores `x` e `y`:
∑ |xᵢ - yᵢ|, la suma de las diferencias coordenada a coordenada.
"""
function manh(x, y)
    sum(abs.(x .- y))
end


#============================================================================
4. MÉTRICAS
============================================================================#

# --- Regresión ---

"Error cuadrático medio: media de (yᵢ - ŷᵢ)²."
mse(y_real, y_pred) = mean((y_real .- y_pred) .^ 2)

"Error absoluto medio: media de |yᵢ - ŷᵢ|."
mae(y_real, y_pred) = mean(abs.(y_real .- y_pred))

"Coeficiente de determinación R² = 1 - SS_res / SS_tot (1 = ajuste perfecto)."
r2_score(y_real, y_pred) = 1 - sum((y_real .- y_pred) .^ 2) / sum((y_real .- mean(y_real)) .^ 2)

# --- Clasificación ---

"Proporción de predicciones correctas."
accuracy(y_real, y_pred) = mean(y_real .== y_pred)

"""
Matriz de confusión: `matriz[i, j]` = nº de ejemplos de la clase REAL
`clases[i]` que se han predicho como `clases[j]`.
"""
struct MatrizConfusion
    matriz::Matrix{Int}
    clases::Vector
end

# Clases distintas, ordenadas (si no se pueden comparar entre sí, como texto)
function _ordenar_clases(v)
    clases = unique(v)
    try
        return sort(clases)
    catch
        return sort(clases, by = string)
    end
end

"""
    matriz_confusion(y_real, y_pred; clases = etiquetas ordenadas) -> MatrizConfusion

Matriz de confusión para cualquier número de clases y de cualquier tipo
(números o texto). Filas = clase real, columnas = clase predicha. Se muestra
como una tabla; para dibujarla, `dibujar_matriz_confusion` (Vis.jl).
"""
function matriz_confusion(y_real::AbstractVector, y_pred::AbstractVector;
                          clases = _ordenar_clases(vcat(y_real, y_pred)))
    length(y_real) == length(y_pred) || error("y_real e y_pred deben tener la misma longitud")
    posicion = Dict(c => i for (i, c) in enumerate(clases))
    k = length(clases)
    M = zeros(Int, k, k)
    for (real, pred) in zip(y_real, y_pred)
        M[posicion[real], posicion[pred]] += 1
    end
    return MatrizConfusion(M, collect(clases))
end

"Accuracy a partir de la matriz: aciertos (diagonal) / total."
accuracy(cm::MatrizConfusion) = sum(diag(cm.matriz)) / sum(cm.matriz)

function Base.show(io::IO, cm::MatrizConfusion)
    etiquetas = string.(cm.clases)
    w = maximum(length.(vcat(etiquetas, string.(vec(cm.matriz))))) + 2
    println(io, "Matriz de confusión (filas = real, columnas = predicho)")
    println(io, lpad("", w), join(lpad.(etiquetas, w)))
    for (i, e) in enumerate(etiquetas)
        println(io, lpad(e, w), join(lpad.(string.(cm.matriz[i, :]), w)))
    end
    print(io, "Accuracy global: ", round(accuracy(cm), digits = 4))
end

"""
    metricas_por_clase(cm) -> tabla (DataFrame)

Métricas de cada clase, tratada como "positiva" frente al resto:
TP, FP, FN, TN, Precision = TP/(TP+FP), Recall = TP/(TP+FN),
Especificidad = TN/(TN+FP) y F1 = 2·P·R/(P+R).
Sirve igual para 2 clases (mira la fila de la clase positiva) que para más.
"""
function metricas_por_clase(cm::MatrizConfusion)
    M = cm.matriz
    total = sum(M)
    dividir(a, b) = b == 0 ? 0.0 : a / b

    filas_tabla = map(1:size(M, 1)) do i
        tp = M[i, i]
        fn = sum(M[i, :]) - tp
        fp = sum(M[:, i]) - tp
        tn = total - tp - fn - fp
        prec = dividir(tp, tp + fp)
        rec = dividir(tp, tp + fn)
        (Clase = cm.clases[i], TP = tp, FP = fp, FN = fn, TN = tn,
         Precision = prec, Recall = rec, Especificidad = dividir(tn, tn + fp),
         F1 = dividir(2 * prec * rec, prec + rec))
    end
    return DataFrame(filas_tabla)
end
