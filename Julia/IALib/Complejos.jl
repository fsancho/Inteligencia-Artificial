#============================================================================

Complejos.jl — Sistemas complejos y emergencia

Muchos agentes MUY SIMPLES (sin inteligencia, sin planes, sin modelo del mundo),
cada uno siguiendo una regla LOCAL, pueden producir en conjunto un comportamiento
global complejo, que no está programado en ninguno de ellos: es la EMERGENCIA.
Esta librería reúne los modelos clásicos para estudiarla experimentando:

    include("../../IALib/Complejos.jl")

    M = automata_elemental(30, 101, 50)       # la regla 30 de Wolfram
    dibujar_automata(M)

CONTENIDO
  1. Autómatas celulares elementales ... regla_elemental, automata_elemental, dibujar_automata
  2. El juego de la vida .............. vida, PLANEADOR, vecinas_vivas, paso_vida, dibujar_vida
  3. La hormiga de Langton ............ hormiga_langton
  4. Segregación y opinión ............ schelling, paso_schelling!, segregacion, felices,
                                        dibujar_schelling, votante, paso_votante!, dibujar_votante
  5. Bandadas ......................... bandada, paso_boids!, paso_vicsek!, orden, orden_local,
                                        dibujar_bandada
  6. Hormigas y feromonas ............. colonia_hormigas (ACO para el viajante)
  7. Fenómenos críticos ............... percolacion, grupos, percola, dibujar_percolacion,
                                        pila_arena, grano!, dibujar_pila
  8. Redes complejas y epidemias ...... red_aleatoria, red_mundo_pequeno, red_libre_escala,
                                        grados, agrupamiento, distancia_media, sir
  9. Redes de Hopfield ................ hopfield, energia_hopfield, recordar
 10. Aprender una regla local ......... vecindarios, paso_local (con una red de NN.jl)

Las rejillas son matrices (casilla (i, j) = fila i, columna j, fila 1 arriba), las
redes son diccionarios nodo => vecinos (como en dibujar_grafo de Vis.jl) y las rutas
del viajante se dibujan con dibujar_ruta_tsp, como en el tema de Optimización.
Sin paquetes externos (solo Random y Statistics) salvo Plots, a través de Vis.jl.

============================================================================#

using Random
using Statistics
include("Vis.jl")


#============================================================================
1. AUTÓMATAS CELULARES ELEMENTALES (Wolfram)
   Una fila de casillas, cada una 0 o 1. En cada paso, cada casilla mira a su
   izquierda, a sí misma y a su derecha (8 configuraciones posibles) y una
   REGLA dice su nuevo valor. Hay 2^8 = 256 reglas, numeradas de 0 a 255: el
   bit k del número de la regla es el nuevo valor para la configuración cuyo
   valor binario (izquierda, centro, derecha) es k.
============================================================================#

"""
    regla_elemental(numero) -> Dict

La tabla de la regla elemental `numero` (0-255): para cada configuración
`(izquierda, centro, derecha)`, el nuevo valor de la casilla.
"""
regla_elemental(r::Integer) = Dict((a, b, c) => Bool((r >> (4a + 2b + c)) & 1) for a in 0:1, b in 0:1, c in 0:1)

"""
    automata_elemental(regla, ancho, pasos; inicial = :centro, semilla = 1)

Evoluciona el autómata elemental (la regla es un número o la tabla de
`regla_elemental`) durante `pasos` pasos, sobre una fila de `ancho` casillas unida
por los extremos (un anillo). La fila inicial es una sola casilla a 1 en el centro
(`:centro`), una fila al azar (`:azar`) o el vector de 0 y 1 que se dé. Devuelve una
matriz `(pasos + 1) × ancho`: cada fila es un instante (el tiempo va hacia abajo).
"""
function automata_elemental(regla, ancho::Int, pasos::Int; inicial = :centro, semilla = 1)
    tabla = regla isa Integer ? regla_elemental(regla) : regla
    fila = inicial == :centro ? [i == (ancho + 1) ÷ 2 for i in 1:ancho] :
           inicial == :azar ? rand(MersenneTwister(semilla), Bool, ancho) : Bool.(inicial)
    M = falses(pasos + 1, ancho)
    M[1, :] = fila
    for t in 1:pasos
        for i in 1:ancho
            M[t + 1, i] = tabla[(Int(M[t, mod1(i - 1, ancho)]), Int(M[t, i]), Int(M[t, mod1(i + 1, ancho)]))]
        end
    end
    return M
end

"Dibuja la evolución de un autómata elemental (negro = 1; el tiempo, hacia abajo)."
dibujar_automata(M; titulo = "") =
    heatmap(Int.(M), yflip = true, color = cgrad([:white, :black], categorical = true), clims = (-0.5, 1.5),
            colorbar = false, axis = false, ticks = false, title = titulo, titlefontsize = 11,
            aspect_ratio = :equal, size = (600, round(Int, 600 * size(M, 1) / size(M, 2)) + 40))


#============================================================================
2. EL JUEGO DE LA VIDA
   Un autómata celular (Conway, 1970): cada casilla de una rejilla está viva o
   muerta y, en cada paso, TODAS cambian a la vez según sus 8 vecinas:
     - una casilla viva con 2 o 3 vecinas vivas sigue viva (si no, muere);
     - una casilla muerta con exactamente 3 vecinas vivas nace.
   De esas dos reglas locales surgen estructuras estables, osciladores y
   "naves" que se desplazan por la rejilla.
============================================================================#


"""
    vida(n; densidad = 0.3, semilla = 1)
    vida(n, patron; fila = 2, columna = 2)

Una rejilla `n × n` del juego de la vida (matriz de `Bool`, `true` = viva): al azar,
con una proporción `densidad` de casillas vivas, o vacía con un `patron` (una matriz
de 0 y 1) colocado con su esquina superior izquierda en (`fila`, `columna`).
"""
vida(n::Int; densidad = 0.3, semilla = 1) = rand(MersenneTwister(semilla), n, n) .< densidad
function vida(n::Int, patron::AbstractMatrix; fila = 2, columna = 2)
    M = falses(n, n)
    a, b = size(patron)
    M[fila:fila+a-1, columna:columna+b-1] .= patron .== 1
    return M
end

"Un planeador: la nave más pequeña del juego de la vida (avanza una casilla en diagonal cada 4 pasos)."
const PLANEADOR = [0 1 0; 0 0 1; 1 1 1]

"El número de vecinas vivas de (i, j). La rejilla es un TORO: el borde derecho se une con el izquierdo y el de arriba con el de abajo."
function vecinas_vivas(M, i, j)
    n, m = size(M)
    return count(M[mod1(i + a, n), mod1(j + b, m)] for a in -1:1, b in -1:1 if (a, b) != (0, 0))
end

"""
    paso_vida(M) -> nueva rejilla

Un paso del juego de la vida: todas las casillas se actualizan A LA VEZ (la nueva
rejilla se calcula entera a partir de la anterior).
"""
function paso_vida(M)
    nueva = similar(M)
    for i in axes(M, 1), j in axes(M, 2)
        v = vecinas_vivas(M, i, j)
        nueva[i, j] = M[i, j] ? (v == 2 || v == 3) : (v == 3)
    end
    return nueva
end

"Dibuja la rejilla del juego de la vida (negro = viva)."
dibujar_vida(M; titulo = "vivas: $(count(M))") =
    heatmap(Int.(M), yflip = true, color = cgrad([:white, :black], categorical = true), clims = (-0.5, 1.5),
            colorbar = false, aspect_ratio = :equal, axis = false, ticks = false, title = titulo,
            titlefontsize = 11, size = (400, 420))


#============================================================================
3. LA HORMIGA DE LANGTON
   Una hormiga sobre una rejilla de casillas blancas y negras: si está en una
   blanca, gira 90° a la derecha; si está en una negra, a la izquierda; después
   cambia el color de la casilla y avanza una. Tras unos 10 000 pasos de
   aparente caos, construye una "autopista" que se repite indefinidamente.
============================================================================#

"""
    hormiga_langton(n, pasos) -> (rejilla, posicion)

Simula la hormiga de Langton en una rejilla `n × n` (unida por los bordes), empezando
en el centro mirando hacia arriba. Devuelve la rejilla (`true` = negra) y la posición final.
"""
function hormiga_langton(n::Int, pasos::Int)
    M = falses(n, n)
    i, j = n ÷ 2, n ÷ 2
    di, dj = -1, 0                                      # mirando hacia arriba
    for _ in 1:pasos
        di, dj = M[i, j] ? (-dj, di) : (dj, -di)         # negra: izquierda; blanca: derecha
        M[i, j] = !M[i, j]
        i, j = mod1(i + di, n), mod1(j + dj, n)
    end
    return (rejilla = M, posicion = (i, j))
end


#============================================================================
4. SEGREGACIÓN Y OPINIÓN
   - SCHELLING: agentes de dos grupos se mudan si menos de una fracción
     `umbral` de sus vecinos son de su grupo. Con umbrales moderados (nadie
     quiere segregación), la ciudad acaba muy segregada.
   - EL MODELO DEL VOTANTE: cada agente tiene una opinión y, en cada paso, uno
     al azar copia la de un vecino al azar. Sin ninguna presión, la población
     acaba, antes o después, en el CONSENSO (todos con la misma opinión).
============================================================================#


"""
    schelling(; n = 30, densidad = 0.9, umbral = 0.3, semilla = 1)

Una ciudad de Schelling: matriz `n × n` con 0 (libre), 1 o 2 (el grupo de cada
habitante), con una proporción `densidad` de casillas ocupadas, mitad de cada grupo.
Devuelve `(ciudad, umbral, rng)`.
"""
function schelling(; n::Int = 30, densidad = 0.9, umbral = 0.3, semilla = 1)
    rng = MersenneTwister(semilla)
    ocupadas = round(Int, densidad * n^2)
    valores = shuffle(rng, vcat(fill(1, ocupadas ÷ 2), fill(2, ocupadas - ocupadas ÷ 2), fill(0, n^2 - ocupadas)))
    return (ciudad = reshape(valores, n, n), umbral = umbral, rng = rng)
end

"Los vecinos (las 8 casillas de alrededor) ocupados de (i, j)."
_vecinos_ocupados(C, i, j) = [C[a, b] for a in max(1, i - 1):min(size(C, 1), i + 1),
                              b in max(1, j - 1):min(size(C, 2), j + 1) if (a, b) != (i, j) && C[a, b] != 0]

"¿Está contento el habitante de (i, j)? (sin vecinos, sí)"
function contento(C, i, j, umbral)
    v = _vecinos_ocupados(C, i, j)
    return isempty(v) || count(==(C[i, j]), v) / length(v) >= umbral
end

"Proporción de habitantes contentos."
felices(s) = (C = s.ciudad; occ = findall(!=(0), C); count(k -> contento(C, k[1], k[2], s.umbral), occ) / length(occ))

"""
    segregacion(s)

Medida de segregación: la proporción media de vecinos del mismo grupo (0.5 en una
ciudad mezclada al azar; cerca de 1, muy segregada).
"""
function segregacion(s)
    C = s.ciudad
    vals = Float64[]
    for k in findall(!=(0), C)
        v = _vecinos_ocupados(C, k[1], k[2])
        isempty(v) || push!(vals, count(==(C[k]), v) / length(v))
    end
    return sum(vals) / length(vals)
end

"""
    paso_schelling!(s) -> número de mudanzas

Una ronda: cada habitante descontento (en orden aleatorio) se muda a una casilla libre
al azar.
"""
function paso_schelling!(s)
    C = s.ciudad
    mudanzas = 0
    for k in shuffle(s.rng, findall(!=(0), C))
        C[k] == 0 && continue
        contento(C, k[1], k[2], s.umbral) && continue
        libre = rand(s.rng, findall(==(0), C))
        C[libre], C[k] = C[k], 0
        mudanzas += 1
    end
    return mudanzas
end

"Dibuja la ciudad: un color por grupo, blanco las casillas libres."
dibujar_schelling(s; titulo = "") =
    heatmap(s.ciudad, yflip = true, color = cgrad([:white, :royalblue, :darkorange], categorical = true),
            clims = (-0.5, 2.5), colorbar = false, aspect_ratio = :equal, axis = false, ticks = false,
            title = isempty(titulo) ? "segregación = $(round(segregacion(s), digits = 2))" : titulo,
            titlefontsize = 11, size = (420, 440))

"""
    votante(n; opiniones = 2, semilla = 1)

Una rejilla `n × n` del modelo del votante, con opiniones al azar (1, ..., `opiniones`).
Devuelve `(rejilla, rng)`.
"""
votante(n::Int; opiniones::Int = 2, semilla = 1) =
    (rng = MersenneTwister(semilla); (rejilla = rand(rng, 1:opiniones, n, n), rng = rng))

"""
    paso_votante!(v; veces = length(v.rejilla))

`veces` actualizaciones (por defecto, una por casilla en promedio): una casilla al azar
copia la opinión de una de sus 4 vecinas al azar (la rejilla se une por los bordes).
Devuelve el número de opiniones distintas que quedan.
"""
function paso_votante!(v; veces::Int = length(v.rejilla))
    M = v.rejilla
    n, m = size(M)
    for _ in 1:veces
        i, j = rand(v.rng, 1:n), rand(v.rng, 1:m)
        di, dj = rand(v.rng, ((-1, 0), (1, 0), (0, -1), (0, 1)))
        M[i, j] = M[mod1(i + di, n), mod1(j + dj, m)]
    end
    return length(unique(M))
end

"Dibuja la rejilla del modelo del votante: un color por opinión."
dibujar_votante(v; titulo = "opiniones distintas: $(length(unique(v.rejilla)))") =
    heatmap(v.rejilla, yflip = true, color = cgrad([:royalblue, :darkorange, :seagreen, :purple, :gold][1:max(2, maximum(v.rejilla))],
            categorical = true), colorbar = false, aspect_ratio = :equal, axis = false, ticks = false,
            title = titulo, titlefontsize = 11, size = (420, 440))


#============================================================================
5. BANDADAS
   - BOIDS (Reynolds, 1987): cada pájaro solo ve a sus vecinos cercanos y sigue
     tres reglas: SEPARACIÓN (no chocar), ALINEACIÓN (ir en la dirección media
     de los vecinos) y COHESIÓN (acercarse al centro de los vecinos). De ahí
     surgen bandadas que se mueven como un todo.
   - VICSEK (1995): aún más simple: cada partícula toma la dirección media de
     sus vecinas, con un poco de ruido. Con poco ruido, todas acaban moviéndose
     en la misma dirección (orden); con mucho, al azar: una TRANSICIÓN DE FASE.
   El mundo es un cuadrado de lado L unido por los bordes (un toro).
============================================================================#

"Una bandada: posiciones y velocidades (una fila por individuo) en un cuadrado de lado `L`."
mutable struct Bandada
    pos::Matrix{Float64}
    vel::Matrix{Float64}
    L::Float64
    rng::MersenneTwister
end

"""
    bandada(n; L = 10.0, velocidad = 0.1, semilla = 1)

`n` individuos en posiciones y direcciones al azar, todos con la misma `velocidad`.
"""
function bandada(n::Int; L = 10.0, velocidad = 0.1, semilla = 1)
    rng = MersenneTwister(semilla)
    θ = 2π .* rand(rng, n)
    return Bandada(L .* rand(rng, n, 2), velocidad .* [cos.(θ) sin.(θ)], Float64(L), rng)
end

"El vector más corto de `a` a `b` en el toro de lado L."
function _diferencia(a, b, L)
    d = b .- a
    return d .- L .* round.(d ./ L)
end

"""
    paso_boids!(b; radio = 1.0, separacion = 0.05, alineacion = 0.1, cohesion = 0.005,
                distancia_minima = 0.3, vmin = 0.05, vmax = 0.15)

Un paso de los boids: cada individuo ajusta su velocidad con las tres reglas (usando
solo los vecinos a distancia < `radio`), su rapidez se mantiene entre `vmin` y `vmax`
(un pájaro no puede pararse en el aire) y se mueve.
"""
function paso_boids!(b::Bandada; radio = 1.0, separacion = 0.05, alineacion = 0.1, cohesion = 0.005,
                     distancia_minima = 0.3, vmin = 0.05, vmax = 0.15)
    n = size(b.pos, 1)
    nueva = copy(b.vel)
    for i in 1:n
        sep, ali, coh, k = zeros(2), zeros(2), zeros(2), 0
        for j in 1:n
            j == i && continue
            d = _diferencia(b.pos[i, :], b.pos[j, :], b.L)
            dist = hypot(d...)
            dist < radio || continue
            k += 1
            ali .+= b.vel[j, :]
            coh .+= d
            dist < distancia_minima && (sep .-= d ./ max(dist, 1e-6))
        end
        if k > 0
            nueva[i, :] .+= separacion .* sep .+ alineacion .* (ali ./ k .- b.vel[i, :]) .+ cohesion .* (coh ./ k)
        end
        v = hypot(nueva[i, :]...)
        v > vmax && (nueva[i, :] .*= vmax / v)
        0 < v < vmin && (nueva[i, :] .*= vmin / v)
    end
    b.vel = nueva
    b.pos = mod.(b.pos .+ b.vel, b.L)
    return b
end

"""
    paso_vicsek!(b; radio = 1.0, ruido = 0.3, velocidad = 0.1)

Un paso del modelo de Vicsek: cada partícula toma la dirección media de las que están
a distancia < `radio` (incluida ella misma), más un ruido uniforme en
[−ruido·π, ruido·π], y avanza a velocidad constante.
"""
function paso_vicsek!(b::Bandada; radio = 1.0, ruido = 0.3, velocidad = 0.1)
    n = size(b.pos, 1)
    θ = zeros(n)
    for i in 1:n
        s = zeros(2)
        for j in 1:n
            hypot(_diferencia(b.pos[i, :], b.pos[j, :], b.L)...) < radio && (s .+= b.vel[j, :])
        end
        θ[i] = atan(s[2], s[1]) + ruido * π * (2rand(b.rng) - 1)
    end
    b.vel = velocidad .* [cos.(θ) sin.(θ)]
    b.pos = mod.(b.pos .+ b.vel, b.L)
    return b
end

"""
    orden(b)

El PARÁMETRO DE ORDEN de una bandada: el módulo de la dirección media (1 si todos van
en la misma dirección, cerca de 0 si van en direcciones al azar).
"""
function orden(b::Bandada)
    unitarias = b.vel ./ max.(hypot.(b.vel[:, 1], b.vel[:, 2]), 1e-12)
    return hypot(mean(unitarias[:, 1]), mean(unitarias[:, 2]))
end

"""
    orden_local(b; radio = 1.0)

El orden LOCAL: para cada individuo, el módulo de la dirección media de los que tiene a
distancia < `radio` (él incluido), promediado. Si se forman varias bandadas que van en
direcciones distintas, el orden global es bajo, pero el local es alto.
"""
function orden_local(b::Bandada; radio = 1.0)
    n = size(b.pos, 1)
    u = b.vel ./ max.(hypot.(b.vel[:, 1], b.vel[:, 2]), 1e-12)
    total = 0.0
    for i in 1:n
        cerca = [j for j in 1:n if hypot(_diferencia(b.pos[i, :], b.pos[j, :], b.L)...) < radio]
        total += hypot(mean(u[cerca, 1]), mean(u[cerca, 2]))
    end
    return total / n
end

"Dibuja la bandada: cada individuo con una flecha en la dirección en que se mueve."
function dibujar_bandada(b::Bandada; titulo = "orden = $(round(orden(b), digits = 2))")
    u = b.vel ./ max.(hypot.(b.vel[:, 1], b.vel[:, 2]), 1e-12) .* (b.L / 40)
    p = quiver(b.pos[:, 1], b.pos[:, 2], quiver = (u[:, 1], u[:, 2]), color = :royalblue, linewidth = 1.5,
               aspect_ratio = :equal, xlims = (0, b.L), ylims = (0, b.L), legend = false, title = titulo,
               titlefontsize = 11, ticks = false, framestyle = :box, size = (420, 440))
    scatter!(p, b.pos[:, 1], b.pos[:, 2], markersize = 2.5, color = :royalblue, markerstrokewidth = 0)
    return p
end


#============================================================================
6. HORMIGAS Y FEROMONAS
   Las hormigas encuentran el camino más corto a la comida sin que ninguna lo
   conozca: cada una deja FEROMONA por donde pasa, y las demás prefieren los
   caminos con más feromona. Como por un camino corto se va y se vuelve antes,
   acumula feromona más deprisa (y la feromona se evapora): el camino corto se
   refuerza solo. Es ESTIGMERGIA: coordinación a través del entorno.
   La OPTIMIZACIÓN POR COLONIAS DE HORMIGAS (ACO, Dorigo, 1992) usa esta idea
   para el problema del viajante.
============================================================================#

"""
    colonia_hormigas(ciudades; hormigas = 20, iteraciones = 100, α = 1.0, β = 3.0, ρ = 0.5,
                     Q = 1.0, semilla = 1)

ACO para el viajante. `ciudades` es un vector de puntos `(x, y)` o una matriz n × 2.
En cada iteración, cada hormiga construye una ruta eligiendo la siguiente ciudad j
desde i con probabilidad proporcional a `τ[i,j]^α · (1/d[i,j])^β` (feromona y
cercanía); después la feromona se evapora (`τ ← (1 − ρ) τ`) y cada hormiga deposita
`Q / longitud` en las aristas de su ruta. Devuelve la mejor ruta encontrada, su
longitud, la mejor longitud tras cada iteración y la matriz de feromona final.
"""
function colonia_hormigas(ciudades; hormigas::Int = 20, iteraciones::Int = 100, α = 1.0, β = 3.0, ρ = 0.5,
                          Q = 1.0, semilla = 1)
    P = ciudades isa AbstractMatrix ? [Tuple(ciudades[i, :]) for i in axes(ciudades, 1)] : ciudades
    n = length(P)
    rng = MersenneTwister(semilla)
    d = [i == j ? Inf : hypot(P[i][1] - P[j][1], P[i][2] - P[j][2]) for i in 1:n, j in 1:n]
    τ = ones(n, n)
    longitud(r) = sum(d[r[k], r[mod1(k + 1, n)]] for k in 1:n)
    mejor, mejor_l = collect(1:n), Inf
    historia = Float64[]
    for _ in 1:iteraciones
        rutas = Vector{Vector{Int}}()
        for _ in 1:hormigas
            ruta = [rand(rng, 1:n)]
            libres = setdiff(1:n, ruta)
            while !isempty(libres)
                i = ruta[end]
                peso = [τ[i, j]^α * (1 / d[i, j])^β for j in libres]
                j = libres[_ruleta(peso, rng)]
                push!(ruta, j)
                deleteat!(libres, findfirst(==(j), libres))
            end
            push!(rutas, ruta)
            l = longitud(ruta)
            l < mejor_l && ((mejor, mejor_l) = (ruta, l))
        end
        τ .*= (1 - ρ)                                    # evaporación
        for r in rutas                                    # depósito
            l = longitud(r)
            for k in 1:n
                a, b = r[k], r[mod1(k + 1, n)]
                τ[a, b] += Q / l
                τ[b, a] += Q / l
            end
        end
        push!(historia, mejor_l)
    end
    return (ruta = mejor, longitud = mejor_l, historia = historia, feromona = τ)
end
_ruleta(pesos, rng) = something(findfirst(>=(rand(rng) * sum(pesos)), cumsum(pesos)), length(pesos))


#============================================================================
7. FENÓMENOS CRÍTICOS
   - PERCOLACIÓN: cada casilla está abierta con probabilidad p. ¿Hay un camino
     de casillas abiertas de arriba abajo? Para p pequeño casi nunca, para p
     grande casi siempre, y el cambio es BRUSCO alrededor de un valor crítico
     (p ≈ 0,593 en una rejilla cuadrada): una transición de fase.
   - LA PILA DE ARENA (Bak, Tang y Wiesenfeld, 1987): se dejan caer granos; una
     casilla con 4 granos se derrumba y reparte uno a cada vecina, que puede
     derrumbarse a su vez (una AVALANCHA). La pila se coloca SOLA en un estado
     crítico, en el que hay avalanchas de todos los tamaños (una ley de
     potencias): es la CRITICIDAD AUTOORGANIZADA.
============================================================================#

"Una rejilla `n × n` de percolación: cada casilla abierta (`true`) con probabilidad `p`."
percolacion(n::Int, p; semilla = 1) = rand(MersenneTwister(semilla), n, n) .< p

"""
    grupos(M) -> matriz de etiquetas

Los grupos de casillas abiertas conectadas (por arriba, abajo, izquierda o derecha):
cada casilla abierta recibe el número de su grupo (0 las cerradas). Se recorre cada
grupo en anchura, como BFS en el tema de Espacios de Estados.
"""
function grupos(M::AbstractMatrix{Bool})
    n, m = size(M)
    etiqueta = zeros(Int, n, m)
    actual = 0
    for i in 1:n, j in 1:m
        (M[i, j] && etiqueta[i, j] == 0) || continue
        actual += 1
        cola = [(i, j)]
        etiqueta[i, j] = actual
        while !isempty(cola)
            a, b = popfirst!(cola)
            for (c, e) in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1))
                if 1 <= c <= n && 1 <= e <= m && M[c, e] && etiqueta[c, e] == 0
                    etiqueta[c, e] = actual
                    push!(cola, (c, e))
                end
            end
        end
    end
    return etiqueta
end

"¿Hay un grupo de casillas abiertas que una la fila de arriba con la de abajo?"
percola(M::AbstractMatrix{Bool}) = (g = grupos(M); !isempty(intersect(setdiff(g[1, :], 0), setdiff(g[end, :], 0))))

"""
    dibujar_percolacion(M; titulo = "")

Dibuja una rejilla de percolación: casillas cerradas en blanco, abiertas en gris y,
en naranja, el grupo de casillas abiertas más grande (si une la fila de arriba con
la de abajo, el título lo dice).
"""
function dibujar_percolacion(M::AbstractMatrix{Bool}; titulo = "")
    g = grupos(M)
    tamaños = [count(==(k), g) for k in 1:maximum(g; init = 0)]
    mayor = isempty(tamaños) ? 0 : argmax(tamaños)
    C = [g[i, j] == 0 ? 0 : (g[i, j] == mayor ? 2 : 1) for i in axes(M, 1), j in axes(M, 2)]
    texto = isempty(titulo) ? (percola(M) ? "percola" : "no percola") : titulo
    return heatmap(C, yflip = true, color = cgrad([:white, :gray70, :darkorange], categorical = true),
                   clims = (-0.5, 2.5), colorbar = false, aspect_ratio = :equal, axis = false, ticks = false,
                   title = texto, titlefontsize = 11, size = (400, 420))
end

"Una pila de arena `n × n` vacía (el número de granos de cada casilla)."
pila_arena(n::Int) = zeros(Int, n, n)

"""
    grano!(pila; rng = Random.GLOBAL_RNG) -> tamaño de la avalancha

Deja caer un grano en una casilla al azar y resuelve los derrumbes: toda casilla con 4
o más granos pierde 4 y da uno a cada vecina (los que caen por el borde se pierden).
Devuelve cuántos derrumbes ha habido (el tamaño de la avalancha).
"""
function grano!(pila::Matrix{Int}; rng = Random.GLOBAL_RNG)
    n, m = size(pila)
    i, j = rand(rng, 1:n), rand(rng, 1:m)
    pila[i, j] += 1
    derrumbes = 0
    inestables = [(i, j)]
    while !isempty(inestables)
        a, b = pop!(inestables)
        pila[a, b] < 4 && continue
        pila[a, b] -= 4
        derrumbes += 1
        pila[a, b] >= 4 && push!(inestables, (a, b))
        for (c, e) in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1))
            if 1 <= c <= n && 1 <= e <= m
                pila[c, e] += 1
                pila[c, e] >= 4 && push!(inestables, (c, e))
            end
        end
    end
    return derrumbes
end

"Dibuja la pila de arena: el número de granos de cada casilla (de 0, blanco, a 3, oscuro)."
dibujar_pila(pila; titulo = "granos por casilla: $(round(sum(pila) / length(pila), digits = 2)) de media") =
    heatmap(pila, yflip = true, color = cgrad([:white, :khaki, :darkorange, :saddlebrown], categorical = true),
            clims = (-0.5, 3.5), colorbar = false, aspect_ratio = :equal, axis = false, ticks = false,
            title = titulo, titlefontsize = 11, size = (400, 420))


#============================================================================
8. REDES COMPLEJAS Y EPIDEMIAS
   Muchos sistemas son REDES: amistades, Internet, neuronas, contagios. Tres
   modelos clásicos de cómo se forman:
   - ALEATORIA (Erdős-Rényi, 1959): cada par de nodos se une con probabilidad p.
   - MUNDO PEQUEÑO (Watts-Strogatz, 1998): un anillo con cada nodo unido a sus
     k vecinos más cercanos, en el que cada arista se "recablea" al azar con
     probabilidad p: unas pocas conexiones lejanas bastan para que todo esté
     cerca (los "seis grados de separación") sin perder el agrupamiento.
   - LIBRE DE ESCALA (Barabási-Albert, 1999): cada nodo nuevo se une a m nodos
     existentes, con más probabilidad a los que ya tienen más conexiones
     (APEGO PREFERENTE): aparecen unos pocos nodos muy conectados (hubs).
   Las redes son diccionarios nodo => vecinos (como en dibujar_grafo de Vis.jl).
============================================================================#

_red_vacia(n) = Dict(i => Int[] for i in 1:n)
_unir!(G, a, b) = (a != b && !(b in G[a])) && (push!(G[a], b); push!(G[b], a))

"Red aleatoria de Erdős-Rényi: `n` nodos, cada par unido con probabilidad `p`."
function red_aleatoria(n::Int, p; semilla = 1)
    rng = MersenneTwister(semilla)
    G = _red_vacia(n)
    for a in 1:n, b in a+1:n
        rand(rng) < p && _unir!(G, a, b)
    end
    return G
end

"Red de mundo pequeño de Watts-Strogatz: anillo de `n` nodos unidos a sus `k` vecinos más cercanos (k par), con cada arista recableada con probabilidad `p`."
function red_mundo_pequeno(n::Int, k::Int, p; semilla = 1)
    rng = MersenneTwister(semilla)
    G = _red_vacia(n)
    for a in 1:n, s in 1:k÷2
        b = mod1(a + s, n)
        if rand(rng) < p                                  # recablear: otro extremo al azar
            c = rand(rng, 1:n)
            while c == a || c in G[a]
                c = rand(rng, 1:n)
            end
            _unir!(G, a, c)
        else
            _unir!(G, a, b)
        end
    end
    return G
end

"Red libre de escala de Barabási-Albert: cada nodo nuevo se une a `m` existentes, elegidos con probabilidad proporcional a su número de conexiones."
function red_libre_escala(n::Int, m::Int; semilla = 1)
    rng = MersenneTwister(semilla)
    G = _red_vacia(n)
    for a in 1:m+1, b in a+1:m+1                          # un núcleo inicial completo
        _unir!(G, a, b)
    end
    extremos = reduce(vcat, ([a, b] for a in 1:m+1 for b in G[a] if a < b))   # cada nodo, tantas veces como conexiones
    for nuevo in m+2:n
        elegidos = Set{Int}()
        while length(elegidos) < m
            push!(elegidos, rand(rng, extremos))
        end
        for v in elegidos
            _unir!(G, nuevo, v)
            push!(extremos, nuevo, v)
        end
    end
    return G
end

"El grado (número de vecinos) de cada nodo, en el orden 1:n."
grados(G) = [length(G[v]) for v in sort(collect(keys(G)))]

"Coeficiente de agrupamiento medio: para cada nodo, la proporción de pares de vecinos suyos que también son vecinos entre sí."
function agrupamiento(G)
    cs = Float64[]
    for (v, vs) in G
        k = length(vs)
        k < 2 && continue
        enlaces = count(vs[b] in G[vs[a]] for a in 1:k for b in a+1:k)
        push!(cs, enlaces / (k * (k - 1) / 2))
    end
    return isempty(cs) ? 0.0 : mean(cs)
end

"Distancia media (número de saltos) entre pares de nodos conectados, por búsqueda en anchura desde cada nodo."
function distancia_media(G)
    total, pares = 0, 0
    for s in keys(G)
        dist = Dict(s => 0)
        cola = [s]
        while !isempty(cola)
            u = popfirst!(cola)
            for w in G[u]
                haskey(dist, w) || (dist[w] = dist[u] + 1; push!(cola, w))
            end
        end
        total += sum(values(dist))
        pares += length(dist) - 1
    end
    return total / pares
end

"""
    sir(G; β = 0.1, γ = 0.05, iniciales = 1, pasos = 200, semilla = 1)

Una epidemia SIR sobre la red `G`: cada nodo está Susceptible, Infectado o
Recuperado. En cada paso, cada infectado contagia a cada vecino susceptible con
probabilidad `β` y se recupera con probabilidad `γ`. Devuelve el número de S, I y R
en cada paso (matriz con una fila por paso).
"""
function sir(G; β = 0.1, γ = 0.05, iniciales::Int = 1, pasos::Int = 200, semilla = 1)
    rng = MersenneTwister(semilla)
    nodos = sort(collect(keys(G)))
    estado = Dict(v => :S for v in nodos)
    for v in shuffle(rng, nodos)[1:iniciales]
        estado[v] = :I
    end
    cuenta() = [count(==(e), values(estado)) for e in (:S, :I, :R)]
    historia = [cuenta()]
    for _ in 1:pasos
        nuevo = copy(estado)
        for v in nodos
            estado[v] == :I || continue
            for w in G[v]
                estado[w] == :S && rand(rng) < β && (nuevo[w] = :I)
            end
            rand(rng) < γ && (nuevo[v] = :R)
        end
        estado = nuevo
        push!(historia, cuenta())
        historia[end][2] == 0 && break
    end
    return permutedims(reduce(hcat, historia))
end


#============================================================================
9. REDES DE HOPFIELD
   Una red de neuronas binarias (+1 / −1), todas conectadas entre sí con pesos
   simétricos. Cada neurona se actualiza con una regla local: su nuevo estado es
   el signo de la suma ponderada de las demás. La red tiene una ENERGÍA que
   nunca aumenta, así que acaba en un mínimo local (un ATRACTOR). Con la regla
   de Hebb, los patrones que se le enseñan se convierten en atractores: si se le
   da un patrón incompleto o con ruido, la red lo COMPLETA (memoria asociativa).
   Es una red neuronal vista como sistema dinámico de unidades simples, como un
   autómata celular en el que todas las células son vecinas.
============================================================================#

"""
    hopfield(patrones) -> W

Los pesos de una red de Hopfield que memoriza los `patrones` (vectores de +1 y −1,
todos de la misma longitud) con la regla de Hebb: `W = (1/n) Σ p pᵀ`, sin
autoconexiones (diagonal 0).
"""
function hopfield(patrones)
    n = length(first(patrones))
    W = sum(p * p' for p in patrones) ./ n
    for i in 1:n
        W[i, i] = 0
    end
    return W
end

"La energía de un estado `x`: `E = −½ xᵀ W x`. Cada actualización de una neurona la mantiene o la baja."
energia_hopfield(W, x) = -0.5 * x' * W * x

"""
    recordar(W, x; pasos = 5, semilla = 1) -> (estados, energias)

Actualiza la red desde el estado `x`: en cada paso, cada neurona (en orden al azar)
toma el signo de su entrada `Σⱼ W[i,j] x[j]`. Devuelve el estado tras cada paso y su
energía.
"""
function recordar(W, x; pasos::Int = 5, semilla = 1)
    rng = MersenneTwister(semilla)
    x = Float64.(copy(x))
    estados, energias = [copy(x)], [energia_hopfield(W, x)]
    for _ in 1:pasos
        for i in shuffle(rng, eachindex(x))
            h = W[i, :]' * x
            h != 0 && (x[i] = sign(h))
        end
        push!(estados, copy(x))
        push!(energias, energia_hopfield(W, x))
    end
    return (estados = estados, energias = energias)
end


#============================================================================
10. APRENDER UNA REGLA LOCAL
    Un autómata celular es una función LOCAL (vecindario → nuevo estado)
    aplicada a la vez en todas las casillas. Si esa función es una red
    neuronal, el autómata se puede APRENDER de ejemplos: es la idea de los
    autómatas celulares neuronales. Aquí se preparan los datos para que una red
    de NN.jl aprenda la regla del juego de la vida (o cualquier otra) a partir
    de pares (vecindario, estado siguiente).
============================================================================#

"""
    vecindarios(M) -> X

Una matriz con una FILA por casilla de `M` (recorridas por columnas) y 9 columnas:
los valores de su vecindario 3 × 3 (la rejilla se une por los bordes). Es el formato
de los datos de NN.jl (un ejemplo por fila).
"""
function vecindarios(M::AbstractMatrix)
    n, m = size(M)
    X = zeros(Float32, n * m, 9)
    k = 0
    for j in 1:m, i in 1:n
        k += 1
        X[k, :] = [M[mod1(i + a, n), mod1(j + b, m)] for b in -1:1 for a in -1:1]
    end
    return X
end

"""
    paso_local(M, regla) -> nueva rejilla

Un paso de un autómata celular con una regla LOCAL cualquiera: `regla(X)` recibe la
matriz de vecindarios (`vecindarios(M)`) y devuelve el nuevo valor de cada casilla
(un vector, en el mismo orden). Con `regla = X -> predecir(red, X) .> 0.5`, el
autómata lo gobierna una red neuronal.
"""
paso_local(M::AbstractMatrix, regla) = reshape(regla(vecindarios(M)), size(M)) .|> Bool
