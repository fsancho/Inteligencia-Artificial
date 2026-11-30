#============================================================================

Recomendacion.jl — Sistemas de recomendación: vecinos y factorización de matrices

Un sistema de recomendación tiene una MATRIZ DE VALORACIONES (usuarios × ítems)
casi vacía: cada usuario ha valorado unos pocos ítems. El problema es rellenar
los huecos, es decir, predecir cuánto le gustaría a cada usuario cada ítem que no
ha valorado, para recomendarle los mejores.

Las valoraciones se guardan como una lista de TRIPLETAS (usuario, ítem, valor),
porque la matriz completa tendría casi todo vacío.

ÍNDICE
  1. Datos ..................... valoraciones_sinteticas, dividir_valoraciones,
                                 matriz_valoraciones
  2. Referencias sencillas ..... media_global, sesgos, predecir_sesgos
  3. Vecinos entre ítems ....... similitudes_items, predecir_vecinos
  4. Factorización de matrices . Factorizacion, factorizar, predecir_valoracion
  5. Evaluar y recomendar ...... rmse, recomendar, precision_en_k

CÓMO CARGARLA (desde la carpeta de cualquier práctica):

    include("../../IALib/Recomendacion.jl")

============================================================================#

using Random, Statistics, LinearAlgebra


#============================================================================
1. DATOS
============================================================================#

"""
    valoraciones_sinteticas(; usuarios = 400, items = 60, generos = 3, densidad = 0.15,
                             ruido = 0.5, semilla = 1) -> (valoraciones, info)

Valoraciones INVENTADAS (de 1 a 5) con una estructura oculta conocida: cada ítem
pertenece sobre todo a uno de `generos` géneros, y cada usuario tiene un gusto (un
número entre -1 y 1) por cada género. La valoración de un usuario a un ítem es
3 + (gusto del usuario · perfil del ítem) · 1,5 + sesgo del ítem + ruido, redondeada
y limitada a 1-5. Solo se observa una fracción `densidad` de las parejas.
`info` tiene los gustos y perfiles verdaderos (`gustos`, `perfiles`), el género de
cada ítem (`genero`) y la matriz completa sin ruido (`verdadera`).
"""
function valoraciones_sinteticas(; usuarios = 400, items = 60, generos = 3, densidad = 0.15,
                                 ruido = 0.5, semilla = 1)
    rng = MersenneTwister(semilla)
    genero = [mod1(i, generos) for i in 1:items]
    perfiles = [g == genero[i] ? 1.0 : 0.2 * rand(rng) for i in 1:items, g in 1:generos]
    gustos = 2 .* rand(rng, usuarios, generos) .- 1
    sesgo_item = 0.5 .* randn(rng, items)
    verdadera = 3 .+ 1.5 .* (gustos * perfiles') .+ sesgo_item'
    valoraciones = Tuple{Int, Int, Float64}[]
    for u in 1:usuarios, i in 1:items
        rand(rng) < densidad || continue
        r = clamp(round(verdadera[u, i] + ruido * randn(rng)), 1, 5)
        push!(valoraciones, (u, i, r))
    end
    return valoraciones, (gustos = gustos, perfiles = perfiles, genero = genero, verdadera = verdadera,
                          usuarios = usuarios, items = items)
end

"""
    dividir_valoraciones(valoraciones, proporcion = 0.8; semilla = 1) -> (entrenamiento, prueba)

Reparte las valoraciones al azar: se ocultan algunas (la prueba) para ver si el
sistema las predice a partir de las demás.
"""
function dividir_valoraciones(valoraciones, proporcion = 0.8; semilla = 1)
    orden = randperm(MersenneTwister(semilla), length(valoraciones))
    corte = round(Int, proporcion * length(valoraciones))
    return valoraciones[orden[1:corte]], valoraciones[orden[corte+1:end]]
end

"""
    matriz_valoraciones(valoraciones, usuarios, items) -> Matrix{Union{Missing, Float64}}

La matriz usuarios × ítems, con `missing` en lo que no se ha valorado (para verla
o dibujarla; los algoritmos trabajan con la lista de tripletas).
"""
function matriz_valoraciones(valoraciones, usuarios, items)
    R = Matrix{Union{Missing, Float64}}(missing, usuarios, items)
    for (u, i, r) in valoraciones
        R[u, i] = r
    end
    return R
end


#============================================================================
2. REFERENCIAS SENCILLAS
============================================================================#

"La media de todas las valoraciones: la predicción más simple posible."
media_global(valoraciones) = mean(last.(valoraciones))

"""
    sesgos(valoraciones, usuarios, items; λ = 5.0) -> (μ, bu, bi)

El modelo de SESGOS: valoración ≈ μ + bu[u] + bi[i], con μ la media global, bu
lo que cada usuario puntúa por encima de la media (hay usuarios generosos y
exigentes) y bi lo que cada ítem recibe por encima (hay ítems mejores). Se
estiman con medias de residuos «encogidas» hacia 0 (regularización λ): con pocas
valoraciones, el sesgo estimado se queda cerca de 0.
"""
function sesgos(valoraciones, usuarios, items; λ = 5.0)
    μ = media_global(valoraciones)
    suma_i, n_i = zeros(items), zeros(items)
    for (u, i, r) in valoraciones
        suma_i[i] += r - μ; n_i[i] += 1
    end
    bi = suma_i ./ (n_i .+ λ)
    suma_u, n_u = zeros(usuarios), zeros(usuarios)
    for (u, i, r) in valoraciones
        suma_u[u] += r - μ - bi[i]; n_u[u] += 1
    end
    bu = suma_u ./ (n_u .+ λ)
    return (μ = μ, bu = bu, bi = bi)
end

"Predicción del modelo de sesgos: μ + bu[u] + bi[i], limitada a 1-5."
predecir_sesgos(s, u, i) = clamp(s.μ + s.bu[u] + s.bi[i], 1, 5)


#============================================================================
3. VECINOS ENTRE ÍTEMS
============================================================================#

"""
    similitudes_items(valoraciones, usuarios, items; s = nothing) -> Matrix

Similitud del coseno entre cada pareja de ítems, calculada con los RESIDUOS de
las valoraciones (valoración menos el modelo de sesgos `s`): dos ítems son
parecidos si los mismos usuarios los valoran por encima, o por debajo, de lo que
cabría esperar. Solo cuentan los usuarios que han valorado los dos.
"""
function similitudes_items(valoraciones, usuarios, items; s = sesgos(valoraciones, usuarios, items))
    R = zeros(usuarios, items)
    V = falses(usuarios, items)
    for (u, i, r) in valoraciones
        R[u, i] = r - predecir_sesgos(s, u, i)
        V[u, i] = true
    end
    S = zeros(items, items)
    for i in 1:items, j in i:items
        comunes = V[:, i] .& V[:, j]
        a, b = R[comunes, i], R[comunes, j]
        den = norm(a) * norm(b)
        S[i, j] = S[j, i] = (i == j) ? 1.0 : (den > 0 ? dot(a, b) / den : 0.0)
    end
    return S
end

"""
    predecir_vecinos(valoraciones_de_u, S, s, u, i; k = 10) -> valoración

Filtrado colaborativo por VECINOS ENTRE ÍTEMS: para predecir cuánto le gustará a u
el ítem i, se miran los k ítems que u ha valorado más parecidos a i y se promedian
sus residuos (lo que u los puntuó por encima de lo esperado), ponderados por la
similitud. `valoraciones_de_u` es un vector de pares (ítem, valoración).
"""
function predecir_vecinos(valoraciones_de_u, S, s, u, i; k = 10)
    candidatos = [(S[i, j], r - predecir_sesgos(s, u, j)) for (j, r) in valoraciones_de_u if j != i && S[i, j] > 0]
    isempty(candidatos) && return predecir_sesgos(s, u, i)
    sort!(candidatos; by = first, rev = true)
    elegidos = candidatos[1:min(k, length(candidatos))]
    ajuste = sum(sim * res for (sim, res) in elegidos) / sum(sim for (sim, _) in elegidos)
    return clamp(predecir_sesgos(s, u, i) + ajuste, 1, 5)
end

"Las valoraciones de cada usuario, como un vector (por usuario) de pares (ítem, valoración)."
function por_usuario(valoraciones, usuarios)
    lista = [Tuple{Int, Float64}[] for _ in 1:usuarios]
    for (u, i, r) in valoraciones
        push!(lista[u], (i, r))
    end
    return lista
end


#============================================================================
4. FACTORIZACIÓN DE MATRICES
============================================================================#

"""
    Factorizacion

Un modelo de factorización: valoración(u, i) ≈ μ + bu[u] + bi[i] + P[u, :] · Q[i, :].
Cada usuario y cada ítem se representan con un vector de k FACTORES LATENTES (filas
de P y de Q), y la afinidad entre los dos es su producto escalar. `historial`
guarda el error en entrenamiento (y en la prueba, si se dio) tras cada época.
"""
struct Factorizacion
    μ::Float64
    bu::Vector{Float64}
    bi::Vector{Float64}
    P::Matrix{Float64}
    Q::Matrix{Float64}
    historial::NamedTuple
end

"""
    factorizar(valoraciones, usuarios, items; k = 3, λ = 0.1, η = 0.02, epocas = 80,
               semilla = 1, prueba = nothing) -> Factorizacion

Aprende la factorización por DESCENSO DEL GRADIENTE ESTOCÁSTICO sobre las
valoraciones observadas (solo ellas: los huecos no cuentan). Para cada valoración
r de (u, i), con error e = r - predicción:
    bu ← bu + η (e - λ bu)          bi ← bi + η (e - λ bi)
    P[u] ← P[u] + η (e Q[i] - λ P[u])     Q[i] ← Q[i] + η (e P[u] - λ Q[i])
que es el gradiente de e² + λ(bu² + bi² + ‖P[u]‖² + ‖Q[i]‖²): la regularización λ
evita que los factores de usuarios con pocas valoraciones se ajusten al ruido.
Con `prueba`, apunta también el error en esas valoraciones tras cada época.
"""
function factorizar(valoraciones, usuarios, items; k = 3, λ = 0.1, η = 0.02, epocas = 80,
                    semilla = 1, prueba = nothing)
    rng = MersenneTwister(semilla)
    μ = media_global(valoraciones)
    bu, bi = zeros(usuarios), zeros(items)
    P, Q = 0.1 .* randn(rng, usuarios, k), 0.1 .* randn(rng, items, k)
    hist_ent, hist_pru = Float64[], Float64[]
    orden = collect(1:length(valoraciones))
    for _ in 1:epocas
        shuffle!(rng, orden)
        for t in orden
            u, i, r = valoraciones[t]
            pu, qi = P[u, :], Q[i, :]
            e = r - (μ + bu[u] + bi[i] + dot(pu, qi))
            bu[u] += η * (e - λ * bu[u])
            bi[i] += η * (e - λ * bi[i])
            P[u, :] .+= η .* (e .* qi .- λ .* pu)
            Q[i, :] .+= η .* (e .* pu .- λ .* qi)
        end
        m = Factorizacion(μ, bu, bi, P, Q, (entrenamiento = Float64[], prueba = Float64[]))
        push!(hist_ent, rmse(m, valoraciones))
        prueba === nothing || push!(hist_pru, rmse(m, prueba))
    end
    return Factorizacion(μ, bu, bi, P, Q, (entrenamiento = hist_ent, prueba = hist_pru))
end

"Predicción de la factorización para el usuario u y el ítem i, limitada a 1-5."
predecir_valoracion(m::Factorizacion, u, i) = clamp(m.μ + m.bu[u] + m.bi[i] + dot(m.P[u, :], m.Q[i, :]), 1, 5)


#============================================================================
5. EVALUAR Y RECOMENDAR
============================================================================#

"""
    rmse(modelo, valoraciones)
    rmse(predecir, valoraciones)

Raíz del error cuadrático medio de las predicciones en unas valoraciones. El modelo
puede ser una `Factorizacion` o una función `predecir(u, i)`.
"""
rmse(m::Factorizacion, valoraciones) = rmse((u, i) -> predecir_valoracion(m, u, i), valoraciones)
rmse(predecir::Function, valoraciones) = sqrt(mean((r - predecir(u, i))^2 for (u, i, r) in valoraciones))

"""
    recomendar(predecir, u, items; excluir = (), n = 5) -> Vector de (ítem, predicción)

Los n ítems con mejor predicción para el usuario u, sin los de `excluir` (los que
ya ha valorado). `predecir(u, i)` es cualquier modelo.
"""
function recomendar(predecir, u, items; excluir = (), n = 5)
    candidatos = [(i, predecir(u, i)) for i in 1:items if !(i in excluir)]
    sort!(candidatos; by = last, rev = true)
    return candidatos[1:min(n, length(candidatos))]
end

"""
    precision_en_k(recomendados, relevantes) -> proporción

De los ítems recomendados, qué proporción son relevantes (por ejemplo, ítems que el
usuario valoró con 4 o más en la prueba). Evalúa la LISTA de recomendaciones, que
es lo que el usuario ve, y no la precisión de cada valoración.
"""
precision_en_k(recomendados, relevantes) = isempty(recomendados) ? 0.0 :
    count(in(relevantes), recomendados) / length(recomendados)
