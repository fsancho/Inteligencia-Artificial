#============================================================================

Busqueda_Avanzada.jl — Más allá de A*: IDA*, búsqueda bidireccional, bases de
datos de patrones y búsqueda AND-OR (capítulo «Espacios de Estados»)

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Funciones de `Search.jl` que se usan aquí (además de `astar` y `BFS`):
  * `ida_estrella(vecinos, inicio, meta; heuristic, traza)` → A* con memoria lineal
  * `bidireccional(vecinos, inicio, meta; predecessors)`     → anchura desde los dos extremos
  * `base_de_patrones(vecinos, objetivo; cost, clave)`       → distancias exactas de un
                                                               problema abstracto
  * `busqueda_and_or(inicio; acciones, resultados, es_objetivo)` → plan condicional
  * `mostrar_plan`, `politica_del_plan`, `ejecutar_plan`

ÍNDICE
  0. Preparación: el 8-puzzle con tuplas
  1. Todas las distancias: una base de patrones que no olvida nada
  2. ¿Cuánto se acercan las heurísticas a la distancia real?
  3. IDA* frente a A*: memoria y repeticiones
  4. Búsqueda bidireccional en un laberinto
  5. AND-OR: ¿cuántas veces se cae el camino más corto?
  6. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN: EL 8-PUZZLE CON TUPLAS ════════════════════════════════

include("../../IALib/Search.jl")
include("../../IALib/Vis.jl")
using Random, Statistics, Printf

#=
Un estado es una tupla de 9 números leída por filas, con el 0 como hueco.
Las tuplas no se pueden modificar y Julia calcula su hash por contenido, así
que sirven directamente como estados (sin definir `hash` ni `==`).
=#
const OBJETIVO8 = (1, 2, 3, 4, 5, 6, 7, 8, 0)

function vecinos8(s)
    i = findfirst(==(0), s)
    fila, col = divrem(i - 1, 3)
    resultado = typeof(s)[]
    for (df, dc) in ((-1, 0), (1, 0), (0, -1), (0, 1))
        f, c = fila + df, col + dc
        (0 <= f < 3 && 0 <= c < 3) || continue
        j = 3f + c + 1
        t = collect(s)
        t[i], t[j] = t[j], t[i]
        push!(resultado, Tuple(t))
    end
    return resultado
end

# Distancia de Manhattan de cada ficha a su sitio
function manhattan8(s, meta = OBJETIVO8)
    total = 0
    for (i, v) in enumerate(s)
        v == 0 && continue
        j = findfirst(==(v), meta)
        total += abs(div(i - 1, 3) - div(j - 1, 3)) + abs(rem(i - 1, 3) - rem(j - 1, 3))
    end
    return total
end

desordenar(n; semilla) = (Random.seed!(semilla); s = OBJETIVO8; for _ in 1:n; s = rand(vecinos8(s)); end; s)


## ═══ 1. TODAS LAS DISTANCIAS: UNA BASE DE PATRONES QUE NO OLVIDA NADA ══════

#=
Una base de datos de patrones calcula, hacia atrás desde el objetivo, la
distancia exacta de todos los estados de un problema abstracto. Si no
abstraemos nada (el «patrón» son todas las fichas), obtenemos la distancia
EXACTA h* de todos los estados del 8-puzzle: 9!/2 = 181 440 estados.
=#
@time DISTANCIA = base_de_patrones(vecinos8, OBJETIVO8)
println("Estados: ", length(DISTANCIA), "; distancia máxima: ", maximum(values(DISTANCIA)))
dibujar_curvas([count(==(d), values(DISTANCIA)) for d in 0:31]; x = 0:31, marcadores = true,
               xlabel = "distancia al objetivo", ylabel = "número de estados",
               titulo = "Cuántos estados del 8-puzzle hay a cada distancia")
# EJERCICIO: ¿cuántos estados están a la distancia máxima? Dibuja uno.


## ═══ 2. ¿CUÁNTO SE ACERCAN LAS HEURÍSTICAS A LA DISTANCIA REAL? ═══════════

#=
Dos bases de patrones aditivas: fichas 1-4 y fichas 5-8. En cada una, las
demás fichas son comodines (-1) y solo cuestan los movimientos de SUS fichas.
Las sumamos y comparamos con Manhattan y con la distancia real en todos los
estados: la media de cada heurística dice cuánto se acerca a h*.
=#
abstraer8(s, grupo) = Tuple(v == 0 || v in grupo ? v : -1 for v in s)
# De s a t, el hueco va a la casilla donde estaba la ficha que se mueve: cuesta 1 si es del grupo
coste_grupo(s, t) = s[findfirst(==(0), t)] > 0 ? 1 : 0
clave_grupo(s, grupo) = Tuple(findfirst(==(f), s) for f in grupo)
GRUPOS8 = [[1, 2, 3, 4], [5, 6, 7, 8]]
BASES8 = [base_de_patrones(vecinos8, abstraer8(OBJETIVO8, g); cost = coste_grupo,
                           clave = s -> clave_grupo(s, g)) for g in GRUPOS8]
patrones8(s) = sum(BASES8[k][clave_grupo(s, g)] for (k, g) in enumerate(GRUPOS8))

estados = collect(keys(DISTANCIA))
h_real = [DISTANCIA[s] for s in estados]
for (nombre, h) in [("Manhattan", manhattan8), ("patrones 4 + 4", patrones8)]
    valores = h.(estados)
    @printf("%-15s media %.2f (la real: %.2f); exacta en el %.1f %% de los estados; ¿admisible? %s\n",
            nombre, mean(valores), mean(h_real), 100 * mean(valores .== h_real), all(valores .<= h_real))
end
# EJERCICIO: prueba otros grupos (por ejemplo, [1, 2, 4, 5] y [3, 6, 7, 8]). ¿Importa cuáles se juntan?


## ═══ 3. IDA* FRENTE A A*: MEMORIA Y REPETICIONES ═════════════════════════

#=
En 20 puzzles a la distancia máxima o casi, A* e IDA* con Manhattan y con los
patrones. A* guarda todo lo que genera; IDA* solo el camino, pero repite.
=#
dificiles = [s for s in estados if DISTANCIA[s] >= 28][1:20]
for (nombre, h) in [("Manhattan", manhattan8), ("patrones", patrones8)]
    a = [astar(vecinos8, s, OBJETIVO8; heuristic = (x, g) -> h(x)) for s in dificiles]
    b = [ida_estrella(vecinos8, s, OBJETIVO8; heuristic = (x, g) -> h(x)) for s in dificiles]
    @assert all(r.cost == DISTANCIA[s] for (r, s) in zip(a, dificiles))
    @assert all(r.cost == DISTANCIA[s] for (r, s) in zip(b, dificiles))
    @printf("%-10s A*: %8.0f expandidos y %8.0f en memoria de media | IDA*: %8.0f expandidos\n", nombre,
            mean(r.closedsetsize for r in a), mean(r.closedsetsize + r.opensetsize for r in a),
            mean(r.closedsetsize for r in b))
end
# EJERCICIO: con Manhattan, ¿cuántas iteraciones hace IDA* de media? (usa traza = true en uno)


## ═══ 4. BÚSQUEDA BIDIRECCIONAL EN UN LABERINTO ════════════════════════════

#=
En un laberinto, BFS se extiende en círculos alrededor del inicio, y la
bidireccional, en dos círculos de la mitad de radio que se encuentran en el
medio. Pero en una rejilla las casillas a distancia d no crecen como b^d, sino
como d: dos círculos de radio d/2 cubren más o menos la MITAD que uno de radio
d, no una fracción exponencialmente menor. Por eso aquí la ganancia es modesta,
muy lejos de la del 15-puzzle del capítulo. Con `registrar_llamadas` apuntamos
las casillas que expande cada una.
=#
Random.seed!(7)
lab = [rand() < 0.25 ? 1 : 0 for i in 1:25, j in 1:40]
inicio_lab, meta_lab = (13, 2), (13, 39)
lab[inicio_lab...] = 0; lab[meta_lab...] = 0
libre(p) = 1 <= p[1] <= size(lab, 1) && 1 <= p[2] <= size(lab, 2) && lab[p...] == 0
vecinos_lab((x, y)) = filter(libre, [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)])

v1, explorados_bfs = registrar_llamadas(vecinos_lab)
sol_bfs = BFS(v1, inicio_lab, meta_lab)
v2, explorados_bi = registrar_llamadas(vecinos_lab)
sol_bi = bidireccional(v2, inicio_lab, meta_lab)
println("BFS: ", length(sol_bfs.path) - 1, " pasos, ", length(explorados_bfs), " casillas expandidas")
println("Bidireccional: ", length(sol_bi.path) - 1, " pasos, ", length(explorados_bi), " casillas expandidas")
juntar(dibujar_rejilla(lab; camino = sol_bfs.path, explorados = explorados_bfs, titulo = "Anchura"),
       dibujar_rejilla(lab; camino = sol_bi.path, explorados = explorados_bi, titulo = "Bidireccional"); columnas = 1)
# EJERCICIO: cuenta cuántos estados del 8-puzzle hay a distancia d del objetivo (sección 1) y cuántas
# casillas de un tablero sin muros hay a distancia d de una casilla. ¿Cómo crece cada uno con d?


## ═══ 5. AND-OR: ¿CUÁNTAS VECES SE CAE EL CAMINO MÁS CORTO? ═════════════════

#=
El robot sobre hielo del capítulo. Comparamos dos formas de actuar, ejecutando
cada una 1000 veces con el hielo resbalando al azar (la mitad de las veces):
  · seguir el camino más corto que da una búsqueda que ignora el resbalón,
    replanificando si el hielo lo saca del camino;
  · seguir el plan de la búsqueda AND-OR.
=#
mapa = ["R.HX...",
        ".#.#.#.",
        ".#....M",
        "...H..."]
M_hielo = permutedims(hcat(collect.(mapa)...))
casilla(p) = M_hielo[p...]
transitable(p) = 1 <= p[1] <= size(M_hielo, 1) && 1 <= p[2] <= size(M_hielo, 2) && casilla(p) != '#'
MOVIMIENTOS = Dict(:norte => (-1, 0), :sur => (1, 0), :este => (0, 1), :oeste => (0, -1))
robot, meta_hielo = Tuple(findfirst(==('R'), M_hielo)), Tuple(findfirst(==('M'), M_hielo))
distancia_meta(p) = abs(p[1] - meta_hielo[1]) + abs(p[2] - meta_hielo[2])
function acciones_hielo(s)
    casilla(s) in ('M', 'X') && return Symbol[]
    posibles = [a for (a, d) in MOVIMIENTOS if transitable(s .+ d)]
    return sort(posibles; by = a -> (distancia_meta(s .+ MOVIMIENTOS[a]), string(a)))
end
function resultados_hielo(s, a)
    d = MOVIMIENTOS[a]
    t = s .+ d
    return casilla(t) == 'H' && transitable(t .+ d) ? [t, t .+ d] : [t]
end
plan = busqueda_and_or(robot; acciones = acciones_hielo, resultados = resultados_hielo,
                       es_objetivo = s -> s == meta_hielo)

# El camino más corto ignorando el resbalón (cada acción lleva a su primer resultado)
vecinos_optimista(s) = [first(resultados_hielo(s, a)) for a in acciones_hielo(s)]
function ejecutar_optimista(rng)
    s = robot
    while s != meta_hielo && casilla(s) != 'X'
        camino = BFS(vecinos_optimista, s, meta_hielo).path    # replanifica desde donde esté
        siguiente = camino[2]
        a = only(a for a in acciones_hielo(s) if first(resultados_hielo(s, a)) == siguiente)
        s = rand(rng, resultados_hielo(s, a))
    end
    return s == meta_hielo
end
rng = MersenneTwister(1)
llega_optimista = mean(ejecutar_optimista(rng) for _ in 1:1000)
llega_plan = mean(last(ejecutar_plan(plan, robot, (s, a) -> rand(rng, resultados_hielo(s, a)))) == meta_hielo for _ in 1:1000)
println("Llega a la meta: camino más corto ", llega_optimista, ";  plan AND-OR ", llega_plan)
# EJERCICIO: si resbalar ocurre solo el 10 % de las veces, ¿cuánto llega el camino corto? ¿Y cuánto tarda
# de media cada forma de actuar? (Es el compromiso que estudian los procesos de decisión de Markov.)


## ═══ 6. PROPUESTAS ════════════════════════════════════════════════════════

#=
1. Escribe una heurística para el 15-puzzle con bases de patrones de grupos de
   4 fichas (16·15·14·13 = 43 680 entradas cada una) y compárala con la de
   grupos de 3 del capítulo. ¿Cuánto tarda en construirse? ¿Cuánto ahorra?
2. IDA* repite estados. Añádele una tabla (un Dict) con los estados ya vistos y
   su menor g, limitada a un tamaño máximo. ¿Cuánto ahorra? ¿Qué pierde?
3. Implementa la búsqueda bidireccional con A* en las dos direcciones. Busca
   un caso en el que la primera vez que se tocan las búsquedas el camino no sea
   el óptimo.
4. Modifica `busqueda_and_or` para que admita planes con bucles («repite la
   acción hasta que salga bien») y úsala con una puerta que a veces no se abre.
=#
