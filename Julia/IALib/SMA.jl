#============================================================================

SMA.jl — Sistemas multiagente: teoría de juegos y coaliciones

Cuando hay varios agentes, lo que le conviene a cada uno depende de lo que hagan
los demás. La TEORÍA DE JUEGOS estudia esas decisiones interdependientes.
(La otra mirada a los sistemas de muchos agentes, la de la EMERGENCIA en sistemas
de agentes simples, está en Complejos.jl: Schelling, juego de la vida, bandadas...)

    include("../../IALib/SMA.jl")

    dp = dilema_prisionero()
    equilibrios_puros(dp)             # [(:D, :D)]: el único equilibrio de Nash
    pareto_optimos(dp)                # ... y no es óptimo de Pareto

CONTENIDO
  1. Juegos en forma normal ..... JuegoNormal, juego_normal, pagos, mostrar_juego, juegos clásicos
                                  (dilema_prisionero, halcon_paloma, batalla_sexos, coordinacion,
                                  piedra_papel_tijera, cara_cruz)
  2. Soluciones ................. mejores_respuestas, equilibrios_puros, dominada, eliminar_dominadas,
                                  pareto_optimos, nash_mixto, pago_esperado, valor_suma_cero
  3. El dilema iterado .......... estrategias (siempre_coopera, siempre_traiciona, toma_y_daca,
                                  rencorosa, toma_y_daca_generosa, pavlov, al_azar),
                                  partida_repetida, torneo_axelrod, evolucion_poblacion,
                                  replicadores (dinámica de replicadores de un juego simétrico)
  4. Coaliciones ................ valor_shapley

Inspirado en la práctica de sistemas multiagente de SVRAI, sin Agents.jl.
Usa LinearAlgebra (equilibrios mixtos) y Vis.jl (dibujos).

============================================================================#

using LinearAlgebra
using Random
include("Vis.jl")


#============================================================================
1. JUEGOS EN FORMA NORMAL
   Dos jugadores eligen a la vez una acción cada uno; el resultado da a cada
   uno un PAGO. Se representa con dos matrices: A[i, j] es el pago del jugador
   1 (filas) y B[i, j] el del jugador 2 (columnas) si el 1 elige su acción i y
   el 2 su acción j (una "bimatriz").
============================================================================#

"""
Un juego en forma normal de dos jugadores: sus `acciones1` (filas) y `acciones2`
(columnas), y las matrices de pagos `A` (jugador 1) y `B` (jugador 2).
"""
struct JuegoNormal
    nombre::String
    acciones1::Vector{Any}
    acciones2::Vector{Any}
    A::Matrix{Float64}
    B::Matrix{Float64}
end

"""
    juego_normal(acciones1, acciones2, pagos; nombre = "")
    juego_normal(acciones1, acciones2, A, B; nombre = "")

Crea un juego. `pagos` es una matriz de pares `(pago1, pago2)`; también se pueden dar
las dos matrices `A` y `B`. En un juego de SUMA CERO basta con `A` (`B = -A`).
"""
juego_normal(a1, a2, pagos::AbstractMatrix{<:Tuple}; nombre = "") =
    JuegoNormal(nombre, collect(Any, a1), collect(Any, a2), Float64.(first.(pagos)), Float64.(last.(pagos)))
juego_normal(a1, a2, A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real} = -A; nombre = "") =
    JuegoNormal(nombre, collect(Any, a1), collect(Any, a2), Float64.(A), Float64.(B))

_fila(j::JuegoNormal, a) = findfirst(==(a), j.acciones1)
_columna(j::JuegoNormal, b) = findfirst(==(b), j.acciones2)

"`pagos(juego, a1, a2)`: los pagos `(jugador 1, jugador 2)` si juegan las acciones `a1` y `a2`."
pagos(j::JuegoNormal, a1, a2) = (j.A[_fila(j, a1), _columna(j, a2)], j.B[_fila(j, a1), _columna(j, a2)])

"Escribe la bimatriz del juego: en cada casilla, (pago del jugador 1, pago del jugador 2)."
function mostrar_juego(j::JuegoNormal)
    isempty(j.nombre) || println(j.nombre)
    casilla(i, k) = "(" * _num(j.A[i, k]) * ", " * _num(j.B[i, k]) * ")"
    ancho = max(12, maximum(length ∘ string, vcat(j.acciones1, j.acciones2)) + 2,
                maximum(length(casilla(i, k)) for i in axes(j.A, 1), k in axes(j.A, 2)) + 2)
    println(rpad("", ancho), join(rpad.(string.(j.acciones2), ancho)))
    for (i, a) in enumerate(j.acciones1)
        println(rpad(string(a), ancho), join(rpad(casilla(i, k), ancho) for k in eachindex(j.acciones2)))
    end
end
_num(x) = isinteger(x) ? string(Int(x)) : string(round(x, digits = 2))

"El dilema del prisionero: cooperar (:C) o traicionar (:D). Traicionar es mejor para cada uno, pero los dos ganan más cooperando."
dilema_prisionero(; T = 5, R = 3, P = 1, S = 0) =
    juego_normal([:C, :D], [:C, :D], [(R, R) (S, T); (T, S) (P, P)]; nombre = "Dilema del prisionero")

"Halcón y paloma: pelear por un recurso de valor `V` cuesta `C` (> V) si los dos pelean."
halcon_paloma(; V = 4, C = 6) =
    juego_normal([:halcon, :paloma], [:halcon, :paloma],
                 [((V - C) / 2, (V - C) / 2) (V, 0); (0, V) (V / 2, V / 2)]; nombre = "Halcón y paloma")

"La batalla de los sexos: quieren ir juntos, pero cada uno prefiere un plan distinto."
batalla_sexos() = juego_normal([:futbol, :teatro], [:futbol, :teatro], [(2, 1) (0, 0); (0, 0) (1, 2)];
                               nombre = "Batalla de los sexos")

"Un juego de coordinación: conviene hacer lo mismo que el otro (p. ej., conducir por el mismo lado)."
coordinacion() = juego_normal([:izquierda, :derecha], [:izquierda, :derecha], [(1, 1) (0, 0); (0, 0) (1, 1)];
                              nombre = "Coordinación")

"Piedra, papel o tijera (suma cero)."
piedra_papel_tijera() = juego_normal([:piedra, :papel, :tijera], [:piedra, :papel, :tijera],
                                     [0 -1 1; 1 0 -1; -1 1 0]; nombre = "Piedra, papel o tijera")

"Cara o cruz (suma cero): el jugador 1 gana si coinciden; el 2, si no."
cara_cruz() = juego_normal([:cara, :cruz], [:cara, :cruz], [1 -1; -1 1]; nombre = "Cara o cruz")


#============================================================================
2. SOLUCIONES DE UN JUEGO
   - MEJOR RESPUESTA: la acción que maximiza mi pago dada la del otro.
   - EQUILIBRIO DE NASH: una pareja de estrategias en la que cada una es mejor
     respuesta a la otra: nadie gana cambiando él solo.
   - Una acción está DOMINADA si otra da siempre más, haga lo que haga el otro.
   - Un resultado es ÓPTIMO DE PARETO si no hay otro mejor para uno sin ser
     peor para el otro.
   - Una ESTRATEGIA MIXTA elige al azar entre las acciones con unas
     probabilidades. Todo juego finito tiene algún equilibrio de Nash en
     estrategias mixtas (Nash, 1950).
============================================================================#

"""
    mejores_respuestas(juego, jugador, accion_del_otro)

Las acciones del `jugador` (1 o 2) que maximizan su pago si el otro juega `accion_del_otro`.
"""
function mejores_respuestas(j::JuegoNormal, jugador::Int, otra)
    if jugador == 1
        col = j.A[:, _columna(j, otra)]
        return [a for (a, v) in zip(j.acciones1, col) if v == maximum(col)]
    else
        fila = j.B[_fila(j, otra), :]
        return [b for (b, v) in zip(j.acciones2, fila) if v == maximum(fila)]
    end
end

"""
    equilibrios_puros(juego)

Los equilibrios de Nash en estrategias puras: las parejas `(a1, a2)` en las que cada
acción es mejor respuesta a la otra.
"""
equilibrios_puros(j::JuegoNormal) =
    [(a, b) for a in j.acciones1, b in j.acciones2 if a in mejores_respuestas(j, 1, b) && b in mejores_respuestas(j, 2, a)] |> vec

"""
    dominada(juego, jugador, accion)

¿Está la `accion` del `jugador` ESTRICTAMENTE dominada por otra (que le da más pago
haga lo que haga el rival)? Devuelve la acción que la domina, o `nothing`.
"""
function dominada(j::JuegoNormal, jugador::Int, a)
    M = jugador == 1 ? j.A : permutedims(j.B)
    acciones = jugador == 1 ? j.acciones1 : j.acciones2
    i = findfirst(==(a), acciones)
    for (k, otra) in enumerate(acciones)
        k != i && all(M[k, :] .> M[i, :]) && return otra
    end
    return nothing
end

"""
    eliminar_dominadas(juego; traza = false)

Elimina iterativamente las acciones estrictamente dominadas de los dos jugadores
(un jugador racional no las jugaría, y el otro lo sabe...). Devuelve el juego reducido.
"""
function eliminar_dominadas(j::JuegoNormal; traza::Bool = false)
    while true
        cambio = false
        for jugador in 1:2, a in (jugador == 1 ? j.acciones1 : j.acciones2)
            d = dominada(j, jugador, a)
            d === nothing && continue
            traza && println("el jugador $jugador no jugará $a (dominada por $d)")
            if jugador == 1
                i = findall(!=(a), j.acciones1)
                j = JuegoNormal(j.nombre, j.acciones1[i], j.acciones2, j.A[i, :], j.B[i, :])
            else
                i = findall(!=(a), j.acciones2)
                j = JuegoNormal(j.nombre, j.acciones1, j.acciones2[i], j.A[:, i], j.B[:, i])
            end
            cambio = true
            break
        end
        cambio || return j
    end
end

"""
    pareto_optimos(juego)

Los resultados `(a1, a2)` óptimos de Pareto: no hay otro que dé a uno de los
jugadores más sin dar al otro menos.
"""
function pareto_optimos(j::JuegoNormal)
    celdas = [(a, b) for a in j.acciones1, b in j.acciones2] |> vec
    p(c) = pagos(j, c...)
    domina(x, y) = all(p(x) .>= p(y)) && any(p(x) .> p(y))
    return [c for c in celdas if !any(domina(o, c) for o in celdas)]
end

"""
    pago_esperado(juego, x, y)

Los pagos esperados `(jugador 1, jugador 2)` si juegan las estrategias mixtas `x` e `y`
(vectores de probabilidades sobre sus acciones): `x' A y` y `x' B y`.
"""
pago_esperado(j::JuegoNormal, x, y) = (x' * j.A * y, x' * j.B * y)

"""
    nash_mixto(juego) -> lista de (x, y, pagos)

Todos los equilibrios de Nash (puros y mixtos) por ENUMERACIÓN DE SOPORTES: para
cada par de conjuntos de acciones del mismo tamaño (los soportes, las acciones que se
juegan con probabilidad positiva), se busca una estrategia de cada jugador que deje
al OTRO INDIFERENTE entre las acciones de su soporte (un sistema lineal); es un
equilibrio si las probabilidades son válidas y ninguna acción fuera del soporte da
más. Sirve para juegos pequeños (el número de soportes crece exponencialmente).
"""
function nash_mixto(j::JuegoNormal; tol = 1e-9)
    m, n = size(j.A)
    soluciones = []
    for k in 1:min(m, n), S1 in _subconjuntos(m, k), S2 in _subconjuntos(n, k)
        y = _indiferencia(j.A[S1, S2], n, S2)           # y deja indiferente al jugador 1 en S1
        x = _indiferencia(permutedims(j.B[S1, S2]), m, S1)   # x deja indiferente al jugador 2 en S2
        (x === nothing || y === nothing) && continue
        # ninguna acción fuera del soporte puede dar más
        u1, u2 = pago_esperado(j, x, y)
        all(j.A * y .<= u1 + tol) && all(j.B' * x .<= u2 + tol) || continue
        any(s -> all(abs.(s[1] .- x) .< 1e-7) && all(abs.(s[2] .- y) .< 1e-7), soluciones) && continue
        push!(soluciones, (round.(x, digits = 10), round.(y, digits = 10), (u1, u2)))
    end
    return soluciones
end

# Probabilidades sobre el soporte S (de un total de `n` acciones) que hacen iguales los
# pagos del rival en todas sus filas de M: M p = v·1, sum(p) = 1, p ≥ 0.
function _indiferencia(M, n, S)
    k = length(S)
    sistema = [M -ones(k); ones(1, k) 0]
    lado = [zeros(k); 1]
    sol = try sistema \ lado catch; return nothing end
    p = sol[1:k]
    (all(p .>= -1e-9) && abs(sum(p) - 1) < 1e-9 && norm(sistema * sol - lado) < 1e-7) || return nothing
    completo = zeros(n)
    completo[S] = max.(p, 0)
    return completo
end

_subconjuntos(n, k) = k == 0 ? [Int[]] : [vcat(s, i) for i in k:n for s in _subconjuntos(i - 1, k - 1)]

"""
    valor_suma_cero(juego) -> (valor, x, y)

En un juego de SUMA CERO, el VALOR del juego y las estrategias óptimas: lo que el
jugador 1 se asegura (maximin) es lo mismo que lo que el jugador 2 le concede (minimax),
en estrategias mixtas (teorema minimax de von Neumann, 1928). Coincide con el
equilibrio de Nash del juego.
"""
function valor_suma_cero(j::JuegoNormal)
    all(j.A .== -j.B) || error("el juego no es de suma cero")
    x, y, (u1, _) = first(nash_mixto(j))
    return (valor = u1, x = x, y = y)
end


#============================================================================
3. EL DILEMA DEL PRISIONERO ITERADO
   Si dos agentes juegan el dilema muchas veces, la amenaza de represalias
   puede sostener la cooperación. Una ESTRATEGIA es una función que, dado el
   historial de los dos, decide :C (cooperar) o :D (traicionar).
   Axelrod (1980) organizó torneos con estrategias propuestas por
   investigadores: ganó la más sencilla, TOMA Y DACA (tit for tat).
============================================================================#

# Cada estrategia: (mis_jugadas, sus_jugadas, rng) -> :C o :D
"Estrategia del dilema del prisionero repetido que coopera (`:C`) siempre, haga lo que haga el rival."
siempre_coopera(mias, suyas, rng) = :C
"Estrategia del dilema del prisionero repetido que traiciona (`:D`) siempre, haga lo que haga el rival."
siempre_traiciona(mias, suyas, rng) = :D
"Empieza cooperando y después repite la última jugada del rival."
toma_y_daca(mias, suyas, rng) = isempty(suyas) ? :C : suyas[end]
"Coopera hasta la primera traición del rival; desde entonces, traiciona siempre."
rencorosa(mias, suyas, rng) = :D in suyas ? :D : :C
"Como toma y daca, pero perdona una traición con probabilidad 0.1 (útil si hay ruido)."
toma_y_daca_generosa(mias, suyas, rng) = isempty(suyas) || suyas[end] == :C || rand(rng) < 0.1 ? :C : :D
"Gana-sigue, pierde-cambia: repite su jugada si le fue bien (el rival cooperó); si no, cambia."
pavlov(mias, suyas, rng) = isempty(mias) ? :C : suyas[end] == :C ? mias[end] : (mias[end] == :C ? :D : :C)
"Coopera o traiciona al azar."
al_azar(mias, suyas, rng) = rand(rng, (:C, :D))

"""
    partida_repetida(e1, e2; rondas = 200, juego = dilema_prisionero(), ruido = 0.0, semilla = 1)

Dos estrategias juegan el dilema `rondas` veces seguidas. Con `ruido`, cada jugada se
cambia por la contraria con esa probabilidad (un error). Devuelve los puntos totales
de cada una y las jugadas.
"""
function partida_repetida(e1, e2; rondas::Int = 200, juego::JuegoNormal = dilema_prisionero(), ruido = 0.0, semilla = 1)
    rng = MersenneTwister(semilla)
    j1, j2 = Symbol[], Symbol[]
    p1 = p2 = 0.0
    voltear(a) = rand(rng) < ruido ? (a == :C ? :D : :C) : a
    for _ in 1:rondas
        a, b = voltear(e1(j1, j2, rng)), voltear(e2(j2, j1, rng))
        push!(j1, a); push!(j2, b)
        u, v = pagos(juego, a, b)
        p1 += u; p2 += v
    end
    return (puntos = (p1, p2), jugadas = (j1, j2))
end

"""
    torneo_axelrod(estrategias; rondas = 200, ruido = 0.0, semilla = 1)

Torneo todos contra todos (incluida cada una contra sí misma), como los de Axelrod.
`estrategias` es una lista de pares `nombre => función`. Devuelve la clasificación por
puntos medios por partida y la matriz de resultados (puntos de la fila contra la
columna).
"""
function torneo_axelrod(estrategias; rondas::Int = 200, ruido = 0.0, semilla = 1)
    n = length(estrategias)
    M = zeros(n, n)
    for i in 1:n, k in i:n
        r = partida_repetida(estrategias[i][2], estrategias[k][2]; rondas, ruido, semilla = semilla + 31i + k)
        M[i, k] = r.puntos[1]
        M[k, i] = r.puntos[2]
    end
    medias = vec(sum(M, dims = 2)) ./ n
    orden = sortperm(medias; rev = true)
    clasificacion = [(estrategia = estrategias[i][1], puntos = medias[i]) for i in orden]
    return (clasificacion = clasificacion, matriz = M, nombres = first.(estrategias))
end

"""
    evolucion_poblacion(estrategias, proporciones; generaciones = 50, rondas = 200, ruido = 0.0)

Dinámica EVOLUTIVA (ecológica): una población con varias estrategias; en cada
generación, la proporción de cada estrategia crece en proporción a los puntos que
obtiene contra la población actual (las que lo hacen mejor "se reproducen" más).
Devuelve la historia de proporciones (una fila por generación).
"""
function evolucion_poblacion(estrategias, proporciones; generaciones::Int = 50, rondas::Int = 200, ruido = 0.0)
    M = torneo_axelrod(estrategias; rondas, ruido).matriz ./ rondas
    p = Float64.(proporciones) ./ sum(proporciones)
    historia = zeros(generaciones + 1, length(p))
    historia[1, :] = p
    for g in 1:generaciones
        aptitud = M * p                      # puntos medios de cada estrategia contra la población
        p = p .* aptitud ./ (p' * aptitud)
        historia[g + 1, :] = p
    end
    return historia
end

"""
    replicadores(juego, p0; generaciones = 100, paso = 0.1)

DINÁMICA DE REPLICADORES de un juego SIMÉTRICO (los dos jugadores tienen las
mismas acciones y `B = A'`): una población muy grande en la que cada individuo
juega siempre la misma acción; `p` son las proporciones de cada acción. Los
individuos se emparejan al azar, y una acción crece si su pago medio contra la
población supera la media de todos:

    p_i ← p_i + paso · p_i · (pago_i - pago_medio),   pago_i = (A p)_i

Devuelve la historia de proporciones (una fila por generación). Los equilibrios
mixtos de Nash del juego son puntos fijos de esta dinámica.
"""
function replicadores(j::JuegoNormal, p0; generaciones::Int = 100, paso = 0.1)
    p = Float64.(p0) ./ sum(p0)
    historia = zeros(generaciones + 1, length(p))
    historia[1, :] = p
    for g in 1:generaciones
        pago = j.A * p                       # pago medio de cada acción contra la población
        medio = p' * pago                    # pago medio de la población
        p = p .+ paso .* p .* (pago .- medio)
        p = max.(p, 0) ./ sum(max.(p, 0))    # por seguridad numérica, siguen siendo proporciones
        historia[g + 1, :] = p
    end
    return historia
end


#============================================================================
4. COALICIONES Y VALOR DE SHAPLEY
   Si unos agentes cooperan formando una COALICIÓN, generan un valor v(S).
   ¿Cómo repartir el valor de la coalición de todos de forma justa? El VALOR DE
   SHAPLEY da a cada agente su contribución MARGINAL media sobre todos los
   órdenes en que podrían haberse ido uniendo a la coalición.
============================================================================#

"""
    valor_shapley(jugadores, v)

El valor de Shapley de cada jugador: `v(S)` es el valor de la coalición `S` (un
`Set` de jugadores). Para cada orden posible de llegada de los jugadores, cada uno
recibe lo que aumenta el valor al unirse a los que ya estaban; se promedia sobre
todos los órdenes (n!, así que solo para pocos jugadores).
"""
function valor_shapley(jugadores, v)
    φ = Dict(j => 0.0 for j in jugadores)
    ordenes = _permutaciones(collect(jugadores))
    for orden in ordenes
        S = Set{eltype(jugadores)}()
        for j in orden
            antes = v(S)
            push!(S, j)
            φ[j] += v(S) - antes
        end
    end
    return Dict(j => x / length(ordenes) for (j, x) in φ)
end
_permutaciones(v) = length(v) <= 1 ? [v] : [vcat(v[i], p) for i in eachindex(v) for p in _permutaciones(deleteat!(copy(v), i))]
