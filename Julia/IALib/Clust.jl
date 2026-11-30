#============================================================================

Clust.jl — Librería de Clustering (tema "Clustering")

Algoritmos de agrupamiento (aprendizaje NO supervisado) sobre un dataset
`D`, que es un VECTOR DE PUNTOS (cada punto, un vector numérico):

    D = [[1.0, 2.0], [1.5, 1.8], [8.0, 8.0], ...]

Contenido:
  1. Utilidades y K-medias ... se reutilizan de ML_Basicos.jl (centroide,
                               k_medias, asignaciones, como_matriz); las
                               distancias eucl, eucl2 y manh vienen de la
                               caja común ML_Utils.jl, que carga
                               ML_Basicos.jl
  2. Método del codo ......... codo
  3. DBSCAN .................. entorno, dbscan
  4. AGNES ................... conexion_simple, conexion_completa,
                               conexion_media, conexion_centroide, agnes
  5. Mezclas gaussianas (EM) . em_gaussianas, responsabilidades,
                               asignar_mezcla, bic_mezcla, densidad_normal

Convenio común: los clusters se manejan por los ÍNDICES de los puntos de D
(el cluster [2, 5, 7] es {D[2], D[5], D[7]}), y `asignaciones(Cls, N)`
convierte una colección de clusters en el vector "punto i → nº de cluster",
que es lo que necesitan las funciones de dibujo de Vis.jl.

Las funciones de distancia se pasan como argumento (`dist = eucl`), así que
se pueden probar otras (p. ej. `manh`) sin tocar los algoritmos.

Fichero de ejemplos: `Ejemplos_Clust.jl` (en Julia/Practicas/Clustering).

============================================================================#

# K-medias es el mismo que en el tema de Modelos Básicos: lo cargamos de allí
# para no tener dos versiones distintas. ML_Basicos.jl carga a su vez
# ML_Utils.jl, de donde vienen las distancias (eucl, eucl2, manh).
include("ML_Basicos.jl")


#============================================================================
2. MÉTODO DEL CODO
============================================================================#

"""
    codo(D, K_max; repeticiones = 10, dist = eucl2)

Para cada K = 1, ..., K_max ejecuta K-medias `repeticiones` veces y devuelve
el vector con el potencial MEDIO obtenido para cada K.

El potencial siempre disminuye al aumentar K (con K = |D| vale 0: cada punto
es su propio centroide). Lo que se busca es el "codo" de la curva: el valor
de K a partir del cual añadir más clusters apenas reduce el potencial.

Se repite varias veces porque K-medias depende de los centroides iniciales,
que se eligen al azar.
"""
function codo(D, K_max; repeticiones = 10, dist = eucl2)
    potenciales = zeros(K_max)
    for K in 1:K_max
        suma = 0.0
        for _ in 1:repeticiones
            C, Cls, pots = k_medias(D, K; dist = dist)
            suma = suma + pots[end]          # potencial final de esta ejecución
        end
        potenciales[K] = suma / repeticiones
    end
    return potenciales
end


#============================================================================
3. DBSCAN
============================================================================#

# Valor que usamos para marcar los puntos de RUIDO (outliers)
const RUIDO = -1

"""
    entorno(D, i, ϵ, dist)

Índices de los puntos de D que están a distancia menor que ϵ del punto D[i]
(incluido el propio i). Es el conjunto E(P, ϵ) de la teoría.
"""
function entorno(D, i, ϵ, dist)
    return [j for j in eachindex(D) if dist(D[i], D[j]) < ϵ]
end

"""
    etiquetas = dbscan(D, ϵ, min_pts; dist = eucl)

Algoritmo DBSCAN. Devuelve un vector con una etiqueta por punto de D:
  - `c > 0`: el punto pertenece al cluster número c,
  - `RUIDO` (= -1): el punto es un outlier.

Sigue el pseudocódigo del tema:

    Para cada P ∈ D no visitado:
        Marcar P como visitado
        N = E(P, ϵ)
        Si |N| < min_pts: marcar P como OUTLIER (de momento)
        si no: crear un cluster nuevo a partir de P y N

Un punto marcado como ruido puede acabar dentro de un cluster si después
resulta estar en el entorno de un punto denso (es un punto FRONTERA).
"""
function dbscan(D, ϵ, min_pts; dist = eucl)
    N = length(D)
    etiquetas = zeros(Int, N)        # 0 = todavía sin etiqueta
    visitado  = falses(N)
    c = 0                            # nº de clusters creados
    for i in 1:N
        if visitado[i]
            continue
        end
        visitado[i] = true
        vecinos = entorno(D, i, ϵ, dist)
        if length(vecinos) < min_pts
            etiquetas[i] = RUIDO     # provisional: puede ser frontera de otro cluster
        else
            c = c + 1
            crear_cluster!(etiquetas, visitado, D, i, vecinos, c, ϵ, min_pts, dist)
        end
    end
    return etiquetas
end

"""
    crear_cluster!(etiquetas, visitado, D, i, vecinos, c, ϵ, min_pts, dist)

Construye el cluster número `c` a partir del punto denso D[i] y su entorno
(`vecinos`), como `creaCluster` en la teoría:

    Para cada P' ∈ N:
        Si P' no ha sido visitado:
            marcarlo como visitado
            N' = E(P', ϵ)
            Si |N'| ≥ min_pts:  N = N ∪ N'   (P' es denso: el cluster crece)
        Si P' no está en ningún cluster: añadirlo al cluster

Modifica `etiquetas` y `visitado` (por eso el nombre acaba en `!`).
"""
function crear_cluster!(etiquetas, visitado, D, i, vecinos, c, ϵ, min_pts, dist)
    etiquetas[i] = c
    pendientes = copy(vecinos)       # el conjunto N, que irá creciendo
    while !isempty(pendientes)
        j = popfirst!(pendientes)
        if !visitado[j]
            visitado[j] = true
            vecinos_j = entorno(D, j, ϵ, dist)
            if length(vecinos_j) >= min_pts
                append!(pendientes, vecinos_j)
            end
        end
        # Sin cluster (0) o marcado antes como ruido (-1): pasa a este cluster
        if etiquetas[j] <= 0
            etiquetas[j] = c
        end
    end
end


#============================================================================
4. AGNES (clustering jerárquico aglomerativo)
============================================================================#

#=
Distancia entre clusters ("métodos de conexión"). Todas reciben dos clusters
(vectores de índices), el dataset D y la distancia entre puntos `dist`:
  - simple:    d_min(C₁,C₂)  = min{ d(x₁,x₂) : x₁ ∈ C₁, x₂ ∈ C₂ }
  - completa:  d_max(C₁,C₂)  = max{ d(x₁,x₂) : x₁ ∈ C₁, x₂ ∈ C₂ }
  - media:     d_mean(C₁,C₂) = media{ d(x₁,x₂) : x₁ ∈ C₁, x₂ ∈ C₂ }
  - centroide: d_cent(C₁,C₂) = d(c₁, c₂), con cᵢ = centroide(Cᵢ)
=#
"""
    conexion_simple(c1, c2, D, dist) -> Float64

Distancia entre dos clusters por CONEXIÓN SIMPLE (single linkage): la MÍNIMA
distancia `dist` entre un punto de `c1` y uno de `c2` (vectores de índices de
los puntos de `D`). Tiende a formar cadenas. Se pasa a `agnes` como `conexion`.
"""
conexion_simple(c1, c2, D, dist)   = minimum([dist(D[i], D[j]) for i in c1 for j in c2])
"""
    conexion_completa(c1, c2, D, dist) -> Float64

Distancia entre dos clusters por CONEXIÓN COMPLETA: la MÁXIMA distancia entre
un punto de `c1` y uno de `c2` (vectores de índices de `D`). Da clusters
compactos. Se pasa a `agnes` como `conexion`.
"""
conexion_completa(c1, c2, D, dist) = maximum([dist(D[i], D[j]) for i in c1 for j in c2])
"""
    conexion_media(c1, c2, D, dist) -> Float64

Distancia entre dos clusters por CONEXIÓN MEDIA (UPGMA): la MEDIA de las
distancias entre todos los pares de puntos de `c1` y `c2` (vectores de índices
de `D`). Se pasa a `agnes` como `conexion`.
"""
conexion_media(c1, c2, D, dist)    = sum([dist(D[i], D[j]) for i in c1 for j in c2]) / (length(c1) * length(c2))
"""
    conexion_centroide(c1, c2, D, dist) -> Float64

Distancia entre dos clusters por CENTROIDES: la distancia entre el centroide
(punto medio) de los puntos de `c1` y el de los de `c2` (vectores de índices de
`D`). Se pasa a `agnes` como `conexion`.
"""
conexion_centroide(c1, c2, D, dist) =dist(centroide([D[i] for i in c1]), centroide([D[j] for j in c2]))

"""
    Cls, fusiones = agnes(D, K; conexion = conexion_simple, dist = eucl, traza = false)

Algoritmo AGNES: parte de un cluster por punto y, en cada etapa, une los dos
clusters más cercanos (según `conexion`), hasta que quedan K clusters.

Devuelve:
  - `Cls`: vector con los K clusters (cada uno, un vector ordenado de índices de D).
  - `fusiones`: la historia de uniones, en orden. Cada elemento es una tupla
    `(c1, c2, c12, d)`: se unieron c1 y c2, a distancia d, formando c12.
    Con K = 1 la historia completa es el DENDROGRAMA.

Con `traza = true` escribe cada etapa en pantalla.

(Coste: en cada etapa se recalculan las distancias entre todos los pares de
clusters. Es lo más claro, pero solo es práctico con unos pocos cientos de puntos.)
"""
function agnes(D, K; conexion = conexion_simple, dist = eucl, traza = false)
    # Inicialmente, cada cluster contiene un único punto de D
    Cls = [[i] for i in eachindex(D)]
    fusiones = []
    traza && println("Etapa 0: $Cls")
    etapa = 0
    while length(Cls) > K
        etapa = etapa + 1
        # 1. Buscamos el par de clusters (a, b) más cercanos
        mejor_d, a, b = Inf, 0, 0
        for i in 1:length(Cls)-1, j in i+1:length(Cls)
            d = conexion(Cls[i], Cls[j], D, dist)
            if d < mejor_d
                mejor_d, a, b = d, i, j
            end
        end
        # 2. Los sustituimos por su unión (ordenada, para que sea fácil de leer)
        c12 = sort(vcat(Cls[a], Cls[b]))
        push!(fusiones, (Cls[a], Cls[b], c12, mejor_d))
        traza && println("   Clusters más cercanos: $(Cls[a]) -- $(Cls[b])  (d = $(round(mejor_d, digits = 3)))")
        deleteat!(Cls, [a, b])       # a < b, en orden creciente
        push!(Cls, c12)
        traza && println("Etapa $etapa: $Cls")
    end
    return Cls, fusiones
end


#============================================================================
5. MEZCLAS GAUSSIANAS (algoritmo EM)

Un clustering BLANDO y PROBABILÍSTICO: se supone que los datos salen de K
distribuciones normales (gaussianas), cada una con su peso πₖ, su media μₖ y su
matriz de covarianza Σₖ (que da la forma: redonda, alargada, inclinada...):

    p(x) = Σₖ πₖ · N(x | μₖ, Σₖ)

No se sabe de qué gaussiana sale cada punto. El algoritmo EM (Expectation-
Maximization) alterna dos pasos, como K-medias, pero sin decidir del todo:
  · E (expectativa): para cada punto, la RESPONSABILIDAD de cada gaussiana,
    γᵢₖ = πₖ N(xᵢ | μₖ, Σₖ) / Σⱼ πⱼ N(xᵢ | μⱼ, Σⱼ): la probabilidad de que el
    punto haya salido de ella (cada fila suma 1);
  · M (maximización): cada gaussiana se reestima con TODOS los puntos,
    ponderados por su responsabilidad (Nₖ = Σᵢ γᵢₖ):
        πₖ = Nₖ / N,   μₖ = Σᵢ γᵢₖ xᵢ / Nₖ,   Σₖ = Σᵢ γᵢₖ (xᵢ - μₖ)(xᵢ - μₖ)ᵀ / Nₖ
Cada iteración no baja nunca la LOG-VEROSIMILITUD de los datos, Σᵢ log p(xᵢ).
K-medias es el caso límite: responsabilidades de 0 o 1 y gaussianas redondas
e iguales.
============================================================================#

"""
    MezclaGaussianas

Una mezcla de gaussianas ajustada con `em_gaussianas`: los pesos πₖ, las medias
μₖ y las covarianzas Σₖ de cada componente, y la log-verosimilitud de los datos
tras cada iteración de EM.
"""
struct MezclaGaussianas
    pesos::Vector{Float64}
    medias::Vector{Vector{Float64}}
    covarianzas::Vector{Matrix{Float64}}
    log_verosimilitud::Vector{Float64}
end

"""
    densidad_normal(x, μ, Σ) -> número

La densidad de la normal multivariante N(μ, Σ) en el punto x:

    N(x | μ, Σ) = exp(-½ (x - μ)ᵀ Σ⁻¹ (x - μ)) / √((2π)ᵈ det Σ)
"""
function densidad_normal(x, μ, Σ)
    d = length(x)
    diferencia = x .- μ
    return exp(-0.5 * dot(diferencia, Σ \ diferencia)) / sqrt((2π)^d * det(Σ))
end

"""
    responsabilidades(modelo, D) -> matriz N × K

El paso E: γ[i, k] = probabilidad de que el punto D[i] haya salido de la
componente k (cada fila suma 1). Es la asignación BLANDA de cada punto.
"""
function responsabilidades(modelo::MezclaGaussianas, D)
    K = length(modelo.pesos)
    γ = [modelo.pesos[k] * densidad_normal(x, modelo.medias[k], modelo.covarianzas[k]) for x in D, k in 1:K]
    return γ ./ max.(sum(γ, dims = 2), floatmin(Float64))
end

"La log-verosimilitud de los datos `D` con la mezcla: Σᵢ log Σₖ πₖ N(xᵢ | μₖ, Σₖ)."
log_verosimilitud(modelo::MezclaGaussianas, D) =
    sum(log(max(sum(modelo.pesos[k] * densidad_normal(x, modelo.medias[k], modelo.covarianzas[k])
                    for k in eachindex(modelo.pesos)), floatmin(Float64))) for x in D)

"""
    em_gaussianas(D, K; iteraciones = 200, tol = 1e-6, semilla = nothing,
                  regularizacion = 1e-6, repeticiones = 1) -> MezclaGaussianas

Ajusta una mezcla de K gaussianas a los puntos `D` con el algoritmo EM.
Empieza con las medias de K-medias, pesos iguales y la covarianza de todos los
datos para cada componente; para cuando la log-verosimilitud mejora menos que
`tol` (o tras `iteraciones`). `regularizacion` se suma a la diagonal de cada Σₖ
para que no se haga singular (una gaussiana que se encoge sobre un solo punto
daría una verosimilitud infinita).

EM solo garantiza que la verosimilitud no baja: puede quedarse en un máximo
LOCAL que depende del inicio. Con `repeticiones = r`, se ejecuta r veces (con
inicios distintos de K-medias) y se devuelve la mezcla de mayor
log-verosimilitud.
"""
function em_gaussianas(D, K; iteraciones::Int = 200, tol::Real = 1e-6, semilla = nothing,
                       regularizacion::Real = 1e-6, repeticiones::Int = 1)
    semilla === nothing || Random.seed!(semilla)
    if repeticiones > 1
        intentos = [em_gaussianas(D, K; iteraciones, tol, regularizacion) for _ in 1:repeticiones]
        return intentos[argmax([m.log_verosimilitud[end] for m in intentos])]
    end
    N, d = length(D), length(D[1])
    # Inicio: las medias de K-medias, pesos iguales y la covarianza global
    medias, _, _ = k_medias(D, K)
    media_global = sum(D) / N
    Σ_global = sum((x .- media_global) * (x .- media_global)' for x in D) / N
    modelo = MezclaGaussianas(fill(1 / K, K), [float.(m) for m in medias], [copy(Σ_global) for _ in 1:K], Float64[])
    historia = Float64[]
    for _ in 1:iteraciones
        # Paso E: responsabilidades (N × K)
        γ = responsabilidades(modelo, D)
        # Paso M: reestimar cada gaussiana con todos los puntos, ponderados
        Nk = vec(sum(γ, dims = 1))
        pesos = Nk ./ N
        medias = [sum(γ[i, k] .* D[i] for i in 1:N) ./ Nk[k] for k in 1:K]
        covarianzas = [sum(γ[i, k] .* ((D[i] .- medias[k]) * (D[i] .- medias[k])') for i in 1:N) ./ Nk[k] +
                       regularizacion * I(d) for k in 1:K]
        modelo = MezclaGaussianas(pesos, medias, covarianzas, historia)
        push!(historia, log_verosimilitud(modelo, D))
        if length(historia) > 1 && historia[end] - historia[end-1] < tol
            break
        end
    end
    return modelo
end

"""
    asignar_mezcla(modelo, D) -> vector de números de componente

La asignación DURA: cada punto, a la componente de mayor responsabilidad (el
vector "punto i → nº de cluster" que usan los dibujos de Vis.jl).
"""
asignar_mezcla(modelo::MezclaGaussianas, D) = vec(map(argmax, eachrow(responsabilidades(modelo, D))))

"""
    bic_mezcla(modelo, D) -> número

El criterio de información bayesiano, BIC = -2·log-verosimilitud + p·log N, con
p = (K - 1) + K·d + K·d(d+1)/2 parámetros libres. Premia ajustarse bien a los
datos y castiga tener muchos parámetros: entre mezclas con distinto K, se
prefiere la de MENOR BIC (una forma de elegir el número de clusters).
"""
function bic_mezcla(modelo::MezclaGaussianas, D)
    K, d, N = length(modelo.pesos), length(D[1]), length(D)
    p = (K - 1) + K * d + K * d * (d + 1) ÷ 2
    return -2 * log_verosimilitud(modelo, D) + p * log(N)
end

