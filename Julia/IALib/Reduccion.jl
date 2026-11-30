#============================================================================

Reduccion.jl — Reducción de dimensionalidad

Representar cada ejemplo con MENOS características conservando lo esencial:
para visualizar datos de muchas dimensiones, comprimirlos, quitarles ruido o
facilitar el trabajo a otros algoritmos (kNN, clustering...).

    include("../../IALib/Reduccion.jl")       # carga también ML_Utils.jl

    modelo = pca(X; k = 2)       # aprende la proyección (X: un ejemplo por FILA)
    Z = proyectar(modelo, X)     # los datos en las nuevas coordenadas (m × 2)
    X̂ = reconstruir(modelo, Z)   # de vuelta al espacio original (aproximación)

CONTENIDO
  1. PCA ......... pca, proyectar, reconstruir, varianza_explicada, error_reconstruccion
  2. LDA ......... lda (proyección SUPERVISADA: usa las clases)
  3. MDS ......... distancias, mds (representar objetos de los que solo se conocen distancias)
  4. t-SNE ....... tsne (proyección no lineal que conserva los vecindarios)

PCA y LDA son proyecciones LINEALES: Z = (X − media) · W, donde las columnas
de W son las direcciones sobre las que se proyecta. MDS y t-SNE no dan una
fórmula: calculan directamente las coordenadas de los puntos que se le dan.

============================================================================#

include("ML_Utils.jl")      # convenio de datos, normalización, distancias
using LinearAlgebra
using Random
using Statistics


#============================================================================
1. ANÁLISIS DE COMPONENTES PRINCIPALES (PCA)
   Las componentes principales son los autovectores de la matriz de covarianza
   de los datos, ordenados por su autovalor (la varianza de los datos en esa
   dirección). Proyectar sobre las k primeras es la proyección lineal a k
   dimensiones que conserva más varianza y, a la vez, la que menos error de
   reconstrucción comete.
============================================================================#

"""
Una proyección lineal aprendida: `Z = (X .- media') * W[:, 1:k]`.
- `media`: la media de cada característica (para centrar los datos).
- `W`: matriz d × d con las direcciones por columnas, de la más importante a la menos.
- `valores`: lo que mide la importancia de cada dirección (en PCA, la varianza).
- `k`: cuántas direcciones se usan al proyectar.
"""
struct Proyeccion
    media::Vector{Float64}
    W::Matrix{Float64}
    valores::Vector{Float64}
    k::Int
end

"""
    pca(X; k = size(X, 2))

Análisis de componentes principales de `X` (un ejemplo por fila): centra los
datos, calcula la matriz de covarianza y sus autovectores, y los ordena de
mayor a menor varianza. `k` es el número de componentes que usará `proyectar`.
"""
function pca(X::AbstractMatrix; k::Int = size(X, 2))
    m, d = size(X)
    media = vec(mean(X, dims = 1))
    Xc = X .- media'                            # datos centrados
    C = (Xc' * Xc) / (m - 1)                    # matriz de covarianza (d × d)
    valores, vectores = eigen(Symmetric(C))     # autovalores en orden creciente
    orden = sortperm(valores, rev = true)       # de mayor a menor varianza
    valores = max.(valores[orden], 0.0)         # (los negativos son errores de redondeo)
    W = vectores[:, orden]
    # Signo de cada componente: que su coordenada más grande sea positiva (resultados reproducibles)
    for j in 1:d
        i = argmax(abs.(W[:, j]))
        W[i, j] < 0 && (W[:, j] .*= -1)
    end
    return Proyeccion(media, W, valores, min(k, d))
end

"""
    proyectar(modelo, X; k = modelo.k)

Las coordenadas de los ejemplos de `X` (un ejemplo por fila) en las `k`
primeras direcciones del modelo: una matriz m × k.
"""
proyectar(modelo::Proyeccion, X::AbstractMatrix; k::Int = modelo.k) = (X .- modelo.media') * modelo.W[:, 1:k]
proyectar(modelo::Proyeccion, x::AbstractVector; k::Int = modelo.k) = vec(proyectar(modelo, permutedims(x); k))

"""
    reconstruir(modelo, Z)

Vuelve al espacio original desde las coordenadas `Z` (m × k): es la mejor
aproximación de los datos que se puede escribir con esas k direcciones.
"""
function reconstruir(modelo::Proyeccion, Z::AbstractMatrix)
    k = size(Z, 2)
    return Z * modelo.W[:, 1:k]' .+ modelo.media'
end

"""
    varianza_explicada(modelo)

La proporción de la varianza total que recoge cada componente (suman 1).
Su suma acumulada (`cumsum`) dice cuánta varianza conservan las k primeras.
"""
varianza_explicada(modelo::Proyeccion) = modelo.valores ./ sum(modelo.valores)

"""
    error_reconstruccion(modelo, X; k = modelo.k)

El error cuadrático medio por ejemplo al proyectar `X` sobre `k` componentes
y reconstruirlo: la media de ‖x − x̂‖².
"""
function error_reconstruccion(modelo::Proyeccion, X::AbstractMatrix; k::Int = modelo.k)
    X̂ = reconstruir(modelo, proyectar(modelo, X; k))
    return mean(sum((X .- X̂) .^ 2, dims = 2))
end


#============================================================================
2. ANÁLISIS DISCRIMINANTE LINEAL (LDA)
   PCA no sabe nada de las clases. LDA (Fisher, 1936) busca las direcciones en
   las que las clases quedan más SEPARADAS: las que maximizan el cociente entre
   la dispersión ENTRE clases (S_B) y la dispersión DENTRO de las clases (S_W).
   Son los autovectores del problema generalizado S_B w = λ S_W w, y con C
   clases hay como mucho C − 1 direcciones útiles.
============================================================================#

"""
    lda(X, y; k = número de clases − 1, regularizacion = 1e-6)

Análisis discriminante lineal: las direcciones que mejor separan las clases
`y` de los ejemplos de `X`. Devuelve una `Proyeccion`, que se usa igual que la
de PCA (`proyectar`); sus `valores` miden la separación de cada dirección.
"""
function lda(X::AbstractMatrix, y::AbstractVector; k::Union{Int, Nothing} = nothing, regularizacion = 1e-6)
    m, d = size(X)
    clases = sort(unique(y))
    media = vec(mean(X, dims = 1))
    SW = zeros(d, d)                            # dispersión dentro de las clases
    SB = zeros(d, d)                            # dispersión entre las clases
    for c in clases
        Xc = X[y .== c, :]
        μc = vec(mean(Xc, dims = 1))
        D = Xc .- μc'
        SW .+= D' * D
        SB .+= size(Xc, 1) * (μc - media) * (μc - media)'
    end
    SW = SW + regularizacion * I                # evita que S_W sea singular
    valores, vectores = eigen(Symmetric(SB), Symmetric(SW))   # S_B w = λ S_W w
    orden = sortperm(valores, rev = true)
    W = vectores[:, orden]
    for j in 1:d                                # dirección unitaria y signo reproducible
        W[:, j] ./= norm(W[:, j])
        i = argmax(abs.(W[:, j]))
        W[i, j] < 0 && (W[:, j] .*= -1)
    end
    k = k === nothing ? min(length(clases) - 1, d) : k
    return Proyeccion(media, W, max.(valores[orden], 0.0), k)
end


#============================================================================
3. ESCALADO MULTIDIMENSIONAL (MDS)
   A veces no tenemos las características de los objetos, solo las DISTANCIAS
   entre ellos (o unas disimilitudes). El MDS clásico busca puntos en el plano
   (o en k dimensiones) cuyas distancias euclídeas se parezcan lo más posible a
   las dadas: doble centrado de las distancias al cuadrado y autovectores.
   Con distancias euclídeas, da lo mismo que PCA.
============================================================================#

"""
    distancias(X; dist = eucl)

La matriz de distancias entre los ejemplos de `X` (uno por fila), o entre los
elementos de un vector de puntos.
"""
distancias(X::AbstractMatrix; dist = eucl) = [dist(X[i, :], X[j, :]) for i in 1:size(X, 1), j in 1:size(X, 1)]
distancias(D::AbstractVector; dist = eucl) = [dist(a, b) for a in D, b in D]

"""
    mds(Δ, k = 2)

MDS clásico: a partir de la matriz de distancias `Δ` (n × n), devuelve una
matriz n × k con las coordenadas de los n objetos. Los objetos cercanos según
`Δ` quedan cerca en el dibujo.
"""
function mds(Δ::AbstractMatrix, k::Int = 2)
    n = size(Δ, 1)
    J = I - fill(1 / n, n, n)                   # matriz de centrado
    B = -0.5 * J * (Δ .^ 2) * J                 # producto escalar de los puntos centrados
    valores, vectores = eigen(Symmetric(B))
    orden = sortperm(valores, rev = true)[1:k]
    Y = vectores[:, orden] .* sqrt.(max.(valores[orden], 0.0))'
    for j in 1:k                                # signo reproducible
        i = argmax(abs.(Y[:, j]))
        Y[i, j] < 0 && (Y[:, j] .*= -1)
    end
    return Y
end


#============================================================================
4. t-SNE (t-distributed Stochastic Neighbor Embedding)
   van der Maaten y Hinton, 2008. Convierte las distancias en PROBABILIDADES
   de ser vecinos: en el espacio original, con una gaussiana alrededor de cada
   punto (su anchura se ajusta para que cada punto tenga unos `perplejidad`
   vecinos efectivos); en el plano, con una t de Student (de colas pesadas).
   Después mueve los puntos del plano por descenso por gradiente para que las
   dos distribuciones se parezcan (que su divergencia KL sea pequeña).
   Esta versión calcula todas las parejas: sirve para unos cientos de puntos.
============================================================================#

# Probabilidades condicionadas p(j|i) de la fila i con una gaussiana de precisión β,
# y su entropía (en bits): 2^entropía es la perplejidad
function _fila_p(d2::AbstractVector, i::Int, β::Float64)
    p = exp.(-β .* (d2 .- minimum(d2[j] for j in eachindex(d2) if j != i)))
    p[i] = 0.0
    s = sum(p)
    p ./= s
    H = -sum(x > 0 ? x * log2(x) : 0.0 for x in p)
    return p, H
end

# Distancias al cuadrado entre todas las filas, con ‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b
# (un producto de matrices: mucho más rápido que comparar las parejas una a una)
function _distancias2(X::AbstractMatrix)
    normas = sum(X .^ 2, dims = 2)
    return max.(normas .+ normas' .- 2 .* (X * X'), 0.0)
end

# Busca, para cada punto, la anchura de su gaussiana que da la perplejidad pedida (bisección)
function _afinidades(X::AbstractMatrix, perplejidad::Real)
    n = size(X, 1)
    D2 = _distancias2(X)
    P = zeros(n, n)
    objetivo = log2(perplejidad)
    for i in 1:n
        βmin, βmax, β = 0.0, Inf, 1.0
        p = zeros(n)
        for _ in 1:60
            p, H = _fila_p(D2[i, :], i, β)
            abs(H - objetivo) < 1e-5 && break
            if H > objetivo                     # demasiado ancha: más precisión
                βmin = β
                β = βmax == Inf ? 2β : (β + βmax) / 2
            else
                βmax = β
                β = (β + βmin) / 2
            end
        end
        P[i, :] = p
    end
    P = (P + P') / (2n)                         # simétrica, suma 1
    return max.(P, 1e-12)
end

"""
    tsne(X; perplejidad = 30, iteraciones = 500, η = 200, semilla = 1)

Proyección t-SNE de los ejemplos de `X` (uno por fila) en el plano. Devuelve
una tupla con nombre: `Y` (las coordenadas, n × 2) y `kl` (la divergencia KL
cada 25 iteraciones, para ver cómo converge). `perplejidad` es, más o menos,
el número de vecinos que cada punto tiene en cuenta.
"""
function tsne(X::AbstractMatrix; perplejidad = 30, iteraciones = 500, η = 200.0, semilla = 1)
    rng = MersenneTwister(semilla)
    n = size(X, 1)
    P = _afinidades(X, perplejidad)
    Y = 1e-4 .* randn(rng, n, 2)                # posiciones iniciales, muy juntas
    velocidad = zeros(n, 2)
    kl = Float64[]
    for t in 1:iteraciones
        exageracion = t <= 100 ? 4.0 : 1.0      # al principio, se exageran las afinidades
        momento = t <= 250 ? 0.5 : 0.8
        # Similitudes en el plano: t de Student con un grado de libertad
        num = 1 ./ (1 .+ _distancias2(Y))
        num[diagind(num)] .= 0.0
        Q = max.(num ./ sum(num), 1e-12)
        # Gradiente de KL(P‖Q): 4 Σ_j (p_ij − q_ij) (y_i − y_j) / (1 + ‖y_i − y_j‖²)
        A = (exageracion .* P .- Q) .* num
        G = 4 .* (Diagonal(vec(sum(A, dims = 2))) * Y .- A * Y)
        velocidad = momento .* velocidad .- η .* G
        Y .+= velocidad
        Y .-= mean(Y, dims = 1)                 # centrado
        t % 25 == 0 && push!(kl, sum(P .* log.(P ./ Q)))
    end
    return (Y = Y, kl = kl)
end
