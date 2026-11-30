#============================================================================

ML_Basicos.jl — Modelos básicos de aprendizaje (tema "Modelos Básicos")

  1. Utilidades ......... centroide, como_matriz, asignaciones
  2. kNN ................ knn (clasificación), knn_regresion (regresión)
  3. K-medias ........... k_medias
  4. SVM ................ svm_primal (lineal, subgradiente), svm_entrenar (dual, SMO,
                          con núcleos), svm_decision, svm_predecir, svm_pesos,
                          vectores_soporte, svm_multiclase; núcleos nucleo_lineal,
                          nucleo_polinomico, nucleo_gaussiano, matriz_nucleo

Esta librería carga antes la caja de herramientas común de ML
(`ML_Utils.jl`, en esta misma carpeta), de donde vienen:
  - las distancias `eucl`, `eucl2` y `manh`,
  - la lectura de datos (`cargar_datos`, `leer_dataset`) y `train_test_split`,
  - la normalización (`ajustar_normalizador`, `normalizar`),
  - las métricas (`accuracy`, `matriz_confusion`, `metricas_por_clase`, `mae`...).

Convenio de datos:
  - kNN usa el convenio de TODAS las prácticas de ML: una MATRIZ X con un
    ejemplo por FILA (y una característica por columna) y un VECTOR y con la
    clase (o el valor, en regresión) de cada ejemplo:
        X = [1.0 2.0          y = ["A",
             1.5 2.5               "A",
             5.0 6.0]              "B"]
    El ejemplo i es la pareja (X[i, :], y[i]).
  - K-medias trabaja con un vector de PUNTOS (sin etiquetas):
        D = [[1.0, 2.0], [1.5, 2.5], [5.0, 6.0]]
    (`como_matriz(D)` lo convierte en una matriz con un punto por fila.)

Las distancias se pasan como argumento (`dist = eucl`), así que se pueden
probar otras (p. ej. `manh`) sin tocar los algoritmos.

Ficheros de ejemplos: `Ejemplos_Basicos.jl` y `Ejemplo_*.jl` (en Julia/Practicas/Modelos_Basicos).

============================================================================#

include("ML_Utils.jl")         # datos, normalización, distancias y métricas comunes
using Random                   # randperm, para elegir los centroides iniciales sin repetir


#============================================================================
1. UTILIDADES
(las distancias eucl, eucl2 y manh están en ML_Utils.jl)
============================================================================#

# Centroide (punto medio) de un conjunto de puntos/vectores
"""
    centroide(D) -> vector

El centroide (punto medio) de los puntos de `D` (un vector de vectores): la
media, coordenada a coordenada. Es el "representante" de cada cluster en k-medias.
"""
function centroide(D)
	sum(D) / length(D)
end

"""
    como_matriz(D)

Convierte un vector de puntos `[[x₁, y₁], [x₂, y₂], ...]` en una matriz con
un punto por fila (el formato X de las prácticas de ML y de Vis.jl).
"""
como_matriz(D) = reduce(vcat, [permutedims(p) for p in D])

"""
    asignaciones(Cls, N)

Convierte una colección de clusters (diccionario `k => índices` como el que
devuelve `k_medias`, o vector de vectores de índices) en un vector de N
elementos donde la posición i guarda el número de cluster del punto i.

    asignaciones(Dict(1 => [1, 3], 2 => [2]), 3)    # [1, 2, 1]
"""
function asignaciones(Cls, N)
	grupo = zeros(Int, N)
	for (k, indices) in pairs(Cls)
		for i in indices
			grupo[i] = k
		end
	end
	return grupo
end


#============================================================================
2. kNN (k vecinos más cercanos)

Los datos de entrenamiento son una matriz X (un ejemplo por FILA) y un
vector y: el ejemplo i tiene características X[i, :] y clase (o valor) y[i].
kNN no tiene fase de entrenamiento: el "modelo" son los propios X e y.
============================================================================#

"""
    knn(k, X, y, x; dist = eucl)          -> clase predicha para el punto x
    knn(k, X, y, Xnuevos; dist = eucl)    -> vector de clases, una por fila de Xnuevos

Clasifica con el algoritmo kNN (k-Nearest Neighbors).

Argumentos:
    - k: número de vecinos más cercanos a considerar
    - X: matriz de entrenamiento, un ejemplo por fila
    - y: vector con la clase de cada ejemplo (y[i] es la clase de X[i, :])
    - x: punto a clasificar (vector), o una matriz `Xnuevos` con un punto
      por fila
    - dist: distancia entre puntos (por defecto, la euclídea)

Devuelve la clase más frecuente entre los k vecinos más cercanos. Si hay
EMPATE entre varias clases, se elige (como se indica en la teoría) la que
tiene sus representantes a menor distancia media de x.

Importante: suele funcionar mejor si las características están normalizadas.

Ejemplo:
    X = [1.0 2.0; 1.5 2.5; 5.0 6.0]
    y = ["A", "A", "B"]
    knn(2, X, y, [1.2, 2.1])                 # "A"
    knn(2, X, y, [1.2 2.1; 5.1 5.9])         # ["A", "B"]

La versión con matriz es la que necesita `dibujar_frontera` (Vis.jl):
    dibujar_frontera(Xm -> knn(5, X, y, Xm), X, y)
"""
function knn(k::Int, X::AbstractMatrix, y::AbstractVector, x::AbstractVector; dist = eucl)
    # 1. Distancia de x a cada ejemplo de entrenamiento: recorremos las filas
    #    de X; la fila i, X[i, :], es un ejemplo y y[i] es su clase
    distancias = [ (dist(x, X[i, :]), y[i]) for i in 1:size(X, 1) ]

    # 2. Ordenar por distancia (menor primero) y quedarnos con los k primeros
    sort!(distancias, by = d -> d[1])
    k_vecinos = distancias[1:min(k, length(distancias))]

    # 3. Votación: cuántos vecinos hay de cada clase (y la suma de sus distancias)
    votos = Dict()
    suma_distancias = Dict()
    for (d, clase) in k_vecinos
        votos[clase] = get(votos, clase, 0) + 1
        suma_distancias[clase] = get(suma_distancias, clase, 0.0) + d
    end

    # 4. Clases con el máximo número de votos (puede haber empate)
    max_votos = maximum(values(votos))
    empatadas = [clase for clase in keys(votos) if votos[clase] == max_votos]

    # 5. Desempate: la clase cuyos representantes están más cerca (en media)
    return argmin(clase -> suma_distancias[clase] / votos[clase], empatadas)
end

# Varios puntos a la vez (uno por fila de Xnuevos): se clasifica cada fila
function knn(k::Int, X::AbstractMatrix, y::AbstractVector, Xnuevos::AbstractMatrix; dist = eucl)
    return [knn(k, X, y, Xnuevos[j, :]; dist = dist) for j in 1:size(Xnuevos, 1)]
end

"""
    knn_regresion(k, X, y, x; dist = eucl)        -> valor predicho para el punto x
    knn_regresion(k, X, y, Xnuevos; dist = eucl)  -> vector de valores, uno por fila

Predice un valor numérico usando kNN con ponderación inversa por distancia.

Argumentos:
    - k: número de vecinos más cercanos a considerar
    - X: matriz de entrenamiento, un ejemplo por fila
    - y: vector con el valor numérico (continuo) de cada ejemplo
    - x: punto para el que predecir (o una matriz con un punto por fila)
    - dist: distancia entre puntos (por defecto, la euclídea)

Devuelve la media de los valores de los k vecinos, ponderada con el peso
w_i = 1 / (1 + d(x, x_i)): los vecinos más cercanos pesan más (el +1 evita
dividir por cero si x coincide con un ejemplo).

Ejemplo:
    X = [1.0 2.0; 2.0 3.0; 5.0 6.0]
    y = [5.0, 7.0, 15.0]
    knn_regresion(2, X, y, [1.5, 2.5])  # Predice 6.0
"""
function knn_regresion(k::Int, X::AbstractMatrix, y::AbstractVector, x::AbstractVector; dist = eucl)
    # 1. Distancia de x a cada ejemplo (fila i de X), junto con su valor y[i]
    distancias = [ (dist(x, X[i, :]), y[i]) for i in 1:size(X, 1) ]

    # 2. Ordenar por distancia (menor primero) y quedarnos con los k primeros
    sort!(distancias, by = d -> d[1])
    k_vecinos = distancias[1:min(k, length(distancias))]

    # 3. Pesos que decrecen con la distancia: w_i = 1 / (1 + d_i)
    pesos = Float64[]
    valores = Float64[]
    for (d, valor) in k_vecinos
        push!(pesos, 1.0 / (1.0 + d))
        push!(valores, valor)
    end

    # 4. Normalizar los pesos para que sumen 1 y hacer la media ponderada
    pesos = pesos ./ sum(pesos)
    return sum(pesos .* valores)
end

# Varios puntos a la vez (uno por fila de Xnuevos)
function knn_regresion(k::Int, X::AbstractMatrix, y::AbstractVector, Xnuevos::AbstractMatrix; dist = eucl)
    return [knn_regresion(k, X, y, Xnuevos[j, :]; dist = dist) for j in 1:size(Xnuevos, 1)]
end


#============================================================================
3. K-MEDIAS
============================================================================#

"""
    C, Cls, pots = k_medias(D, K; iter = 100, dist = eucl2)

Algoritmo K-medias sobre el vector de puntos `D`, buscando `K` clusters.

    K-MEANS(D, K)
        C = {c₁, ..., c_K} ⊆ D (al azar)
        Asignar cada punto al cluster del centroide más cercano
        Mientras algún cᵢ cambie (y como mucho `iter` veces):
            cᵢ = centroide del cluster i
            Reasignar los puntos

Devuelve:
  1. `C`: vector con los K centroides.
  2. `Cls`: diccionario `k => [índices de los puntos de D del cluster k]`
     (usa `asignaciones(Cls, length(D))` para tener "punto → cluster").
  3. `pots`: el potencial ∑ᵢ ∑_{x ∈ Clᵢ} ‖x - cᵢ‖² tras cada iteración
     (debe decrecer; el último valor es el potencial final).

`dist` es la distancia que se usa para decidir el centroide más cercano.
El potencial se mide siempre con la euclídea al cuadrado (`eucl2`), porque
es la cantidad que el centroide (la media) hace mínima.
"""
function k_medias(D, K; iter = 100, dist = eucl2)
	N = length(D)
	K <= N || error("K ($K) no puede ser mayor que el número de puntos ($N)")

	# 1. Centroides iniciales: K puntos DISTINTOS de D elegidos al azar
	#    (randperm(N) es una permutación aleatoria de 1:N)
	C = [D[i] for i in randperm(N)[1:K]]
	Cls = Dict{Int, Vector{Int}}()
	pots = Float64[]

	for _ in 1:iter
		# 2. Asignación: cada punto va al cluster de su centroide más cercano
		Cls = Dict(k => Int[] for k in 1:K)
		for i in 1:N
			distancias = [dist(D[i], c) for c in C]
			push!(Cls[argmin(distancias)], i)
		end

		# 3. Actualización: cada centroide pasa a ser el centro de su cluster
		#    (si un cluster se queda vacío, su centroide no se mueve)
		C_nuevos = copy(C)
		for k in 1:K
			if !isempty(Cls[k])
				C_nuevos[k] = centroide([D[i] for i in Cls[k]])
			end
		end

		# 4. Potencial de la partición actual
		pot = 0.0
		for k in 1:K, i in Cls[k]
			pot = pot + eucl2(D[i], C_nuevos[k])
		end
		push!(pots, pot)

		# 5. Convergencia: si ningún centroide ha cambiado, hemos terminado
		if C_nuevos == C
			break
		end
		C = C_nuevos
	end
	return (C, Cls, pots)
end



#============================================================================
4. MÁQUINAS DE VECTORES SOPORTE (SVM)
============================================================================#

#= Una SVM es un clasificador BINARIO: separa las clases −1 y +1 con el
hiperplano de MÁXIMO MARGEN (el que deja más espacio libre a cada lado).
Aquí están las dos formas de entrenarla que se ven en el capítulo:

  - `svm_primal`: el problema PRIMAL con margen blando, que es minimizar
        ½‖w‖² + C·∑ᵢ max(0, 1 − yᵢ(w·xᵢ + b))
    (regularización L2 + pérdida bisagra) por descenso del SUBGRADIENTE.
    Solo sirve para una frontera lineal.

  - `svm_entrenar`: el problema DUAL, que solo usa los datos a través de
    productos escalares xᵢ·xⱼ y, por eso, admite cualquier NÚCLEO K(xᵢ, xⱼ)
    (el "truco del núcleo"). Se resuelve con SMO simplificado.

Las etiquetas pueden ser de cualquier tipo, pero solo dos clases: la menor
(según `sort`) hace de −1 y la mayor de +1. Para más clases, `svm_multiclase`
(uno contra el resto). =#

using LinearAlgebra            # dot

# --- Núcleos: cada uno es una FUNCIÓN (x, z) -> número -----------------------

"""
    nucleo_lineal()

Núcleo lineal, `K(x, z) = x·z`: la SVM separa con un hiperplano en el espacio
original.
"""
nucleo_lineal() = (x, z) -> dot(x, z)

"""
    nucleo_polinomico(grado; c = 1.0)

Núcleo polinómico, `K(x, z) = (x·z + c)^grado`: equivale a un producto escalar
entre los monomios de las características hasta ese grado, sin calcularlos.
"""
nucleo_polinomico(grado::Integer; c::Real = 1.0) = (x, z) -> (dot(x, z) + c)^grado

"""
    nucleo_gaussiano(γ)

Núcleo gaussiano (RBF), `K(x, z) = exp(−γ‖x − z‖²)`: mide el PARECIDO entre dos
puntos (1 si son iguales, cerca de 0 si están lejos). Cuanto mayor `γ`, más
local es el parecido y más se ciñe la frontera a los datos.
"""
nucleo_gaussiano(γ::Real) = (x, z) -> exp(-γ * sum(abs2, x .- z))

"""
    matriz_nucleo(nucleo, X)

La matriz de Gram `K[i, j] = nucleo(X[i, :], X[j, :])` de los ejemplos (filas) de `X`.
"""
function matriz_nucleo(nucleo, X::AbstractMatrix)
	m = size(X, 1)
	filas = [X[i, :] for i in 1:m]
	return [nucleo(filas[i], filas[j]) for i in 1:m, j in 1:m]
end

# Las dos clases (la menor hace de −1) y las etiquetas convertidas a ±1
function _clases_pm1(y::AbstractVector)
	clases = sort(unique(y))
	length(clases) == 2 || error("una SVM separa DOS clases (hay $(length(clases))); usa svm_multiclase")
	return (clases[1], clases[2]), [v == clases[2] ? 1.0 : -1.0 for v in y]
end

"""
    w, b, historial = svm_primal(X, y; C = 1.0, lr = 0.01, epocas = 1000)

SVM LINEAL con margen blando, entrenada por descenso del SUBGRADIENTE sobre el
problema primal

    J(w, b) = ½‖w‖² + C·∑ᵢ max(0, 1 − yᵢ(w·xᵢ + b))

En cada época, solo los ejemplos con margen yᵢ(w·xᵢ + b) < 1 (dentro del margen
o mal clasificados) empujan a `w`: el subgradiente es `w − C·∑ yᵢxᵢ` sobre ellos.
La tasa decrece como `lr/√t`. Como el subgradiente no siempre hace bajar J, se
devuelven los MEJORES pesos y sesgo encontrados, y el valor de J en cada época.
La frontera es `w·x + b = 0` (clase +1 = la mayor de `y`).
"""
function svm_primal(X::AbstractMatrix, y::AbstractVector; C::Real = 1.0, lr::Real = 0.01, epocas::Int = 1000)
	_, ypm = _clases_pm1(y)
	m, n = size(X)
	w, b = zeros(n), 0.0
	mejor_w, mejor_b, mejor_J = w, b, Inf
	historial = Float64[]
	for t in 1:epocas
		margenes = ypm .* (X * w .+ b)
		J = 0.5 * dot(w, w) + C * sum(max.(0.0, 1 .- margenes))
		push!(historial, J)
		J < mejor_J && ((mejor_w, mejor_b, mejor_J) = (w, b, J))
		activos = findall(margenes .< 1)                 # los que pagan pérdida bisagra
		grad_w = w .- C .* vec(sum(ypm[activos] .* X[activos, :], dims = 1))
		grad_b = -C * sum(ypm[activos])
		η = lr / sqrt(t)
		w = w .- η .* grad_w
		b = b - η * grad_b
	end
	return mejor_w, mejor_b, historial
end

"""
Una SVM entrenada (forma dual). Solo guarda los VECTORES SOPORTE (los ejemplos
con αᵢ > 0), que son los únicos que intervienen en la decisión

    f(x) = ∑ᵢ αᵢ yᵢ K(xᵢ, x) + b

Campos: `alfa`, `X` (vectores soporte, por filas), `y` (sus etiquetas ±1), `b`,
`nucleo`, `clases` (la clase −1 y la +1), `indices` (sus filas en los datos
de entrenamiento), `C` y `pasos` (los pasos de SMO).
"""
struct SVM
	alfa::Vector{Float64}
	X::Matrix{Float64}
	y::Vector{Float64}
	b::Float64
	nucleo::Function
	clases::Tuple
	indices::Vector{Int}
	C::Float64
	pasos::Int
end

"""
    modelo = svm_entrenar(X, y; C = 1.0, nucleo = nucleo_lineal(), tol = 1e-3, max_iter = 100_000)

Entrena una SVM resolviendo el problema DUAL

    max  ∑ᵢ αᵢ − ½ ∑ᵢ ∑ⱼ αᵢ αⱼ yᵢ yⱼ K(xᵢ, xⱼ)
    sujeto a  0 ≤ αᵢ ≤ C,   ∑ᵢ αᵢ yᵢ = 0

con SMO (optimización mínima secuencial): en cada paso se mueven SOLO DOS
multiplicadores, αᵢ y αⱼ (la restricción ∑ αᵢyᵢ = 0 impide mover uno solo), y
el óptimo sobre esa pareja tiene una fórmula cerrada. Para elegir la pareja se
usa la regla de la PAREJA QUE MÁS INCUMPLE las condiciones de optimalidad:

  - para cada ejemplo t, vₜ = yₜ − gₜ, con gₜ = ∑ₛ αₛ yₛ K(xₛ, xₜ), es el sesgo
    que haría f(xₜ) = yₜ exactamente;
  - i = el de mayor vₜ entre los que pueden mover αₜyₜ hacia arriba;
    j = el de menor vₜ entre los que pueden moverlo hacia abajo;
  - si vᵢ − vⱼ < tol, ya es óptimo (todos "piden" el mismo sesgo) y se para.

Devuelve un `SVM`; se usa con `svm_decision`, `svm_predecir` y, si el núcleo es
lineal, `svm_pesos`. El número de pasos queda en `modelo.pasos`.
"""
function svm_entrenar(X::AbstractMatrix, y::AbstractVector; C::Real = 1.0, nucleo = nucleo_lineal(),
                      tol::Real = 1e-3, max_iter::Int = 100_000)
	clases, ypm = _clases_pm1(y)
	m = size(X, 1)
	K = matriz_nucleo(nucleo, X)
	α = zeros(m)
	g = zeros(m)                                       # gₜ = ∑ₛ αₛ yₛ K(xₛ, xₜ)

	# ¿Puede αₜyₜ subir (sin salirse de [0, C])? ¿Y bajar?
	puede_subir(t) = (ypm[t] > 0 && α[t] < C) || (ypm[t] < 0 && α[t] > 0)
	puede_bajar(t) = (ypm[t] > 0 && α[t] > 0) || (ypm[t] < 0 && α[t] < C)

	pasos = 0
	while pasos < max_iter
		v = ypm .- g
		arriba = [t for t in 1:m if puede_subir(t)]
		abajo  = [t for t in 1:m if puede_bajar(t)]
		i = arriba[argmax(v[arriba])]
		j = abajo[argmin(v[abajo])]
		v[i] - v[j] < tol && break                     # condiciones de optimalidad (KKT)
		pasos += 1

		# Paso óptimo λ sobre la pareja: αᵢyᵢ sube λ y αⱼyⱼ baja λ
		curvatura = max(K[i, i] + K[j, j] - 2K[i, j], 1e-12)
		λ = (v[i] - v[j]) / curvatura
		# ... recortado para que αᵢ y αⱼ sigan en [0, C]
		λ = min(λ, ypm[i] > 0 ? C - α[i] : α[i], ypm[j] > 0 ? α[j] : C - α[j])
		α[i] += ypm[i] * λ
		α[j] -= ypm[j] * λ
		g .+= λ .* (view(K, :, i) .- view(K, :, j))
	end

	# Sesgo: el que piden los vectores soporte "libres" (0 < α < C), que están
	# justo en el borde del margen; si no hay ninguno, el punto medio
	v = ypm .- g
	libres = findall(t -> 1e-8 < α[t] < C - 1e-8, 1:m)
	if !isempty(libres)
		b = sum(v[libres]) / length(libres)
	else
		arriba = [t for t in 1:m if puede_subir(t)]
		abajo  = [t for t in 1:m if puede_bajar(t)]
		b = (maximum(v[arriba]) + minimum(v[abajo])) / 2
	end

	sv = findall(α .> 1e-8)                            # los vectores soporte
	return SVM(α[sv], Matrix{Float64}(X[sv, :]), ypm[sv], b, nucleo, clases, sv, Float64(C), pasos)
end

"""
    svm_decision(modelo, X)
    svm_decision(modelo, x)

El valor de la función de decisión `f(x) = ∑ αᵢ yᵢ K(xᵢ, x) + b` para cada fila
de `X` (o para un punto `x`). Su signo da la clase; |f(x)| = 1 en el borde del
margen.
"""
function svm_decision(modelo::SVM, x::AbstractVector)
	s = modelo.b
	for i in eachindex(modelo.alfa)
		s += modelo.alfa[i] * modelo.y[i] * modelo.nucleo(view(modelo.X, i, :), x)
	end
	return s
end
svm_decision(modelo::SVM, X::AbstractMatrix) = [svm_decision(modelo, X[i, :]) for i in 1:size(X, 1)]

"""
    svm_predecir(modelo, X)

La clase (con las etiquetas originales) de cada fila de `X` (o de un punto):
la +1 si `f(x) ≥ 0` y la −1 si no.
"""
svm_predecir(modelo::SVM, x::AbstractVector) = svm_decision(modelo, x) >= 0 ? modelo.clases[2] : modelo.clases[1]
svm_predecir(modelo::SVM, X::AbstractMatrix) = [svm_predecir(modelo, X[i, :]) for i in 1:size(X, 1)]

"""
    w = svm_pesos(modelo)

Con el núcleo LINEAL, los pesos del hiperplano `w = ∑ αᵢ yᵢ xᵢ` (la frontera es
`w·x + b = 0` y la anchura del margen, `2/‖w‖`). Con otro núcleo no tiene sentido.
"""
svm_pesos(modelo::SVM) = vec(sum(modelo.alfa .* modelo.y .* modelo.X, dims = 1))

"""
    vectores_soporte(modelo)

Las filas (en los datos de entrenamiento) de los vectores soporte.
"""
vectores_soporte(modelo::SVM) = modelo.indices

"""
Varias SVM binarias, una por clase, entrenadas "uno contra el resto".
"""
struct SVMMulticlase
	clases::Vector
	modelos::Vector{SVM}
end

"""
    modelo = svm_multiclase(X, y; opciones de svm_entrenar...)

SVM para más de dos clases, UNO CONTRA EL RESTO: para cada clase c se entrena
una SVM que separa c (+1) de todas las demás (−1). Al predecir, gana la clase
cuya SVM da la decisión más alta.
"""
function svm_multiclase(X::AbstractMatrix, y::AbstractVector; opciones...)
	clases = sort(unique(y))
	modelos = [svm_entrenar(X, [v == c ? 1 : -1 for v in y]; opciones...) for c in clases]
	return SVMMulticlase(clases, modelos)
end

function svm_predecir(modelo::SVMMulticlase, x::AbstractVector)
	decisiones = [svm_decision(s, x) for s in modelo.modelos]
	return modelo.clases[argmax(decisiones)]
end
svm_predecir(modelo::SVMMulticlase, X::AbstractMatrix) = [svm_predecir(modelo, X[i, :]) for i in 1:size(X, 1)]
