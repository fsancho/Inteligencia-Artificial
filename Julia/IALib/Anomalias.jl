#============================================================================

Anomalias.jl — Detección de anomalías

Una ANOMALÍA es un dato que no se parece a los demás: una transacción
fraudulenta, una pieza defectuosa, un sensor que falla. Casi nunca hay
ejemplos etiquetados de anomalías (son raras y cada una es distinta), así que
los métodos aprenden cómo son los datos NORMALES y dan a cada dato una
PUNTUACIÓN de anomalía: cuanto mayor, más raro. Después se elige un umbral.

Todas las funciones reciben los datos como una matriz X con un ejemplo por FILA,
como en el resto del aprendizaje automático del libro.

ÍNDICE
  1. Por distancia ......... puntuacion_knn
  2. Por densidad .......... puntuacion_gaussiana
  3. Por reconstrucción .... puntuacion_pca
  4. Bosque de aislamiento . ArbolAislamiento, bosque_aislamiento,
                             longitud_camino, puntuacion_aislamiento
  5. Evaluar ............... umbral_por_proporcion, precision_exhaustividad,
                             precision_media, precision_en_k
  6. Datos ................. datos_con_anomalias

CÓMO CARGARLA (desde la carpeta de cualquier práctica):

    include("../../IALib/Anomalias.jl")

============================================================================#

using Random, Statistics, LinearAlgebra


#============================================================================
1. POR DISTANCIA
============================================================================#

"""
    puntuacion_knn(X, Xref = X; k = 5) -> Vector

La distancia de cada fila de X a su k-ésimo vecino más cercano en `Xref` (sin
contarse a sí misma si Xref es X). Un dato normal tiene vecinos cerca; uno raro,
lejos. Es la idea de kNN aplicada a la rareza.
"""
function puntuacion_knn(X, Xref = X; k = 5)
    misma = X === Xref
    # distancia entre la fila i de X y la fila j de Xref (sin copiar las filas)
    distancia(i, j) = sqrt(sum((X[i, c] - Xref[j, c])^2 for c in axes(X, 2)))
    return [begin
                d = sort([distancia(i, j) for j in axes(Xref, 1) if !(misma && j == i)])
                d[min(k, length(d))]
            end for i in axes(X, 1)]
end


#============================================================================
2. POR DENSIDAD
============================================================================#

"""
    puntuacion_gaussiana(X, Xref = X) -> Vector

Se ajusta UNA gaussiana a los datos de referencia (su media y su covarianza) y la
puntuación de cada dato es su DISTANCIA DE MAHALANOBIS a la media: la distancia
medida en desviaciones típicas, teniendo en cuenta las correlaciones. Es menos
log-verosimilitud (salvo constantes): lo que la gaussiana considera improbable.
Con datos de varios grupos, una mezcla de gaussianas (Clust.jl) lo hace mejor.
"""
function puntuacion_gaussiana(X, Xref = X)
    μ = vec(mean(Xref; dims = 1))
    Σ = cov(Xref) + 1e-6I
    Σi = inv(Σ)
    return [sqrt(max(0.0, dot(x .- μ, Σi * (x .- μ)))) for x in eachrow(X)]
end


#============================================================================
3. POR RECONSTRUCCIÓN
============================================================================#

"""
    puntuacion_pca(X, Xref = X; k = 2) -> Vector

Se calculan las k direcciones principales de los datos de referencia (PCA) y la
puntuación de cada dato es su ERROR DE RECONSTRUCCIÓN: lo que se pierde al
proyectarlo sobre esas k direcciones y volver. Los datos normales viven cerca del
subespacio que describe a la mayoría; los raros, no.
"""
function puntuacion_pca(X, Xref = X; k = 2)
    μ = mean(Xref; dims = 1)
    C = cov(Xref)
    W = eigen(Symmetric(C)).vectors[:, end:-1:end-k+1]       # las k direcciones de más varianza
    Xc = X .- μ
    return [norm(x .- W * (W' * x)) for x in eachrow(Xc)]
end


#============================================================================
4. BOSQUE DE AISLAMIENTO
============================================================================#

"""
    ArbolAislamiento

Un árbol de aislamiento: cada nodo interno corta por una característica elegida
al azar y un valor al azar entre su mínimo y su máximo; cada hoja guarda cuántos
datos llegaron a ella (`n`). Un dato raro, lejos de los demás, queda AISLADO en
pocos cortes: su camino desde la raíz es corto.
"""
struct ArbolAislamiento
    caracteristica::Int          # 0 en una hoja
    corte::Float64
    izquierda::Union{ArbolAislamiento, Nothing}
    derecha::Union{ArbolAislamiento, Nothing}
    n::Int                       # datos que llegaron a la hoja
end

"""
    c_promedio(n)

Longitud media del camino de una búsqueda fallida en un árbol binario de n datos:
c(n) = 2(ln(n - 1) + 0,5772) - 2(n - 1)/n. Normaliza las longitudes y estima lo que
falta por debajo de una hoja que se dejó de dividir con n datos.
"""
c_promedio(n) = n <= 1 ? 0.0 : n == 2 ? 1.0 : 2 * (log(n - 1) + 0.5772156649) - 2 * (n - 1) / n

function _arbol_aislamiento(X, filas, profundidad, limite, rng)
    if length(filas) <= 1 || profundidad >= limite
        return ArbolAislamiento(0, 0.0, nothing, nothing, length(filas))
    end
    j = rand(rng, axes(X, 2))
    bajo, alto = extrema(X[filas, j])
    bajo == alto && return ArbolAislamiento(0, 0.0, nothing, nothing, length(filas))
    corte = bajo + rand(rng) * (alto - bajo)
    izq = [f for f in filas if X[f, j] < corte]
    der = [f for f in filas if X[f, j] >= corte]
    return ArbolAislamiento(j, corte, _arbol_aislamiento(X, izq, profundidad + 1, limite, rng),
                            _arbol_aislamiento(X, der, profundidad + 1, limite, rng), 0)
end

"""
    bosque_aislamiento(X; arboles = 100, muestra = 256, semilla = 1) -> Vector{ArbolAislamiento}

Un BOSQUE DE AISLAMIENTO (*isolation forest*): `arboles` árboles de aislamiento,
cada uno construido con una submuestra de `muestra` datos y con profundidad
limitada a log₂(muestra), porque solo interesa distinguir los caminos cortos.
"""
function bosque_aislamiento(X; arboles = 100, muestra = 256, semilla = 1)
    rng = MersenneTwister(semilla)
    m = min(muestra, size(X, 1))
    limite = ceil(Int, log2(m))
    return [_arbol_aislamiento(X, randperm(rng, size(X, 1))[1:m], 0, limite, rng) for _ in 1:arboles]
end

"Profundidad a la que queda aislado x en el árbol (más la estimación c(n) de la hoja)."
function longitud_camino(arbol::ArbolAislamiento, x, profundidad = 0)
    arbol.caracteristica == 0 && return profundidad + c_promedio(arbol.n)
    siguiente = x[arbol.caracteristica] < arbol.corte ? arbol.izquierda : arbol.derecha
    return longitud_camino(siguiente, x, profundidad + 1)
end

"""
    puntuacion_aislamiento(bosque, X; muestra = 256) -> Vector

La puntuación del bosque de aislamiento: s = 2^(-E[h]/c(m)), con E[h] la
longitud media del camino de cada dato en los árboles y c(m) la de una búsqueda en
un árbol de m datos. Vale cerca de 1 para los datos que se aíslan muy pronto
(anomalías) y alrededor de 0,5 o menos para los normales.
"""
function puntuacion_aislamiento(bosque, X; muestra = 256)
    c = c_promedio(min(muestra, size(X, 1)))
    return [2.0^(-mean(longitud_camino(a, x) for a in bosque) / c) for x in eachrow(X)]
end


#============================================================================
5. EVALUAR
============================================================================#

"""
    umbral_por_proporcion(puntuaciones, proporcion) -> umbral

El umbral que marca como anomalías la `proporcion` de datos con más puntuación
(por ejemplo, el 2 % si se espera que haya en torno a un 2 % de anomalías).
"""
umbral_por_proporcion(puntuaciones, proporcion) = quantile(puntuaciones, 1 - proporcion)

"""
    precision_exhaustividad(y, puntuaciones) -> (exhaustividad, precision)

La curva precisión-exhaustividad: para cada umbral posible (cada puntuación,
de mayor a menor), la PRECISIÓN (de los marcados como anomalía, cuántos lo son) y
la EXHAUSTIVIDAD (de las anomalías, cuántas se marcan). `y` vale true en las
anomalías. Con muy pocas anomalías, el acierto no sirve (marcarlo todo como normal
acierta casi siempre), y la curva ROC puede ser engañosamente buena.
"""
function precision_exhaustividad(y, puntuaciones)
    orden = sortperm(puntuaciones; rev = true)
    total = count(y)
    aciertos = cumsum(y[orden])
    return (exhaustividad = aciertos ./ total, precision = aciertos ./ (1:length(y)))
end

"""
    precision_media(y, puntuaciones) -> número

Precisión media (*average precision*): la media de la precisión en cada posición
de la lista ordenada en la que aparece una anomalía. Resume la curva
precisión-exhaustividad en un número: 1 si todas las anomalías quedan arriba;
con puntuaciones al azar, la proporción de anomalías.
"""
function precision_media(y, puntuaciones)
    orden = sortperm(puntuaciones; rev = true)
    aciertos, suma = 0, 0.0
    for (pos, i) in enumerate(orden)
        if y[i]
            aciertos += 1
            suma += aciertos / pos
        end
    end
    return suma / max(aciertos, 1)
end

"De los k datos con más puntuación, qué proporción son anomalías."
precision_en_k(y, puntuaciones, k) = mean(y[sortperm(puntuaciones; rev = true)[1:k]])


#============================================================================
6. DATOS
============================================================================#

"""
    datos_con_anomalias(; normales = 500, anomalias = 15, semilla = 1) -> (X, y)

Datos INVENTADOS en el plano para ver los métodos: dos grupos de datos normales,
uno alargado y en diagonal y otro redondo y más pequeño, y unas pocas anomalías
repartidas al azar por la zona (y = true), siempre a más de 1 de cualquier dato
normal. Algunas anomalías caen entre los dos
grupos: no están lejos de todo, pero no se parecen a ninguno.
"""
function datos_con_anomalias(; normales = 500, anomalias = 15, semilla = 1)
    rng = MersenneTwister(semilla)
    n1 = round(Int, 0.7 * normales)
    t = randn(rng, n1)
    g1 = hcat(2 .* t .+ 0.3 .* randn(rng, n1), 1.5 .* t .+ 0.3 .* randn(rng, n1))
    g2 = hcat(4 .+ 0.4 .* randn(rng, normales - n1), -3 .+ 0.4 .* randn(rng, normales - n1))
    normal = vcat(g1, g2)
    # Las anomalías, al azar por la zona, pero a más de 1 de cualquier dato normal
    # (si no, algunas caerían dentro de un grupo y no serían anomalías de verdad)
    raras = zeros(0, 2)
    while size(raras, 1) < anomalias
        p = [-6 + 12rand(rng), -6 + 10rand(rng)]
        minimum(norm(p .- normal[i, :]) for i in axes(normal, 1)) > 1 && (raras = vcat(raras, p'))
    end
    X = vcat(normal, raras)
    y = vcat(falses(normales), trues(anomalias))
    return X, y
end
