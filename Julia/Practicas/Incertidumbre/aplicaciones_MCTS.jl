#============================================================================

aplicaciones_MCTS.jl — MCTS para planificación y búsqueda (un solo agente)

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

En `Incertidumbre.jl` se usa MCTS en juegos con adversario (Nim, 3 en raya,
Conecta-4, Gomoku). Aquí lo usamos para PLANIFICAR: un único agente busca la
secuencia de acciones que maximiza su recompensa, a veces en un entorno con
azar. Usamos la misma librería, `MCTS.jl`, con `adversario = false`.

Recordemos cómo se describe el problema (`JuegoGenerico.jl`):

    JuegoGenerico(acc_disponibles,  # s   -> colección de acciones aplicables a `s`
                  aplica_acc,       # s,a -> estado resultante de aplicar `a` a `s`
                  es_terminal,      # s   -> true/false decide si `s` es terminal
                  resultado)        # s,p -> Ganancia (en [0,1]) de `p` en el estado `s`

DOS LECCIONES QUE SE REPITEN EN TODOS LOS EJEMPLOS:
  1. Las simulaciones al azar TIENEN QUE TERMINAR en un tiempo razonable. Si el
     único estado terminal es la meta (un camino en un grafo, el 8-puzzle), un
     paseo aleatorio puede tardar muchísimo en llegar. Solución: limitar el
     número de pasos (guardándolo en el estado).
  2. La recompensa tiene que DISTINGUIR los buenos finales de los malos. Si
     todas las simulaciones dan la misma recompensa, MCTS no aprende nada.

ÍNDICE
  0. Preparación
  1. Camino en un grafo
  2. 8-puzzle
  3. Planificación de entregas
  4. Planificación completa: la rama principal del árbol (Nim)
  5. Robot en una rejilla con ruido en los movimientos
  6. Apéndice: MCTS en entornos de un solo agente con incertidumbre
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

using Random, Printf, Statistics
include("../../IALib/MCTS.jl")  # Algoritmo MCTS (UCT)
include("../../IALib/Vis.jl")   # Visualización (carga también Plots)

Random.seed!(2024)           # Semilla fija: resultados reproducibles

#=
Planificación "en línea": en cada paso se lanza MCTS desde el estado actual,
se ejecuta SOLO la primera acción recomendada y se vuelve a planificar desde
el estado al que se llega. Es la forma habitual de usar MCTS para actuar, y
funciona también cuando las acciones tienen efectos aleatorios.
=#
function planificar_en_linea(juego, s0, n_iter; max_pasos = 50)
    estados = [s0]
    s = s0
    while !juego.es_terminal(s) && length(estados) <= max_pasos
        a = mcts_accion(s, juego, n_iter, 1; adversario = false)
        s = juego.aplica_acc(s, a)
        push!(estados, s)
    end
    return estados
end


#============================================================================
1. CAMINO EN UN GRAFO

Buscamos un camino desde el nodo 1 hasta el 9. Estado: (nodo actual, pasos
dados). Acción: moverse a un nodo adyacente.

Si el único estado terminal fuese llegar al objetivo, TODAS las simulaciones
acabarían llegando (el grafo es conexo) con recompensa 1, y MCTS no podría
distinguir un camino corto de uno larguísimo. Por eso limitamos los pasos y
premiamos llegar pronto.
============================================================================#

## ─── 1.1 El grafo y el problema ─────────────────────────────────────────

grafo_conexiones = Dict(
    1 => [2, 3],
    2 => [1, 4, 5],
    3 => [1, 6],
    4 => [2, 7],
    5 => [2, 8],
    6 => [3, 9],
    7 => [4],
    8 => [5, 9],
    9 => [6, 8]
)

function crear_juego_grafo(grafo, objetivo; max_pasos = 8)
    return JuegoGenerico(
        # Acciones: moverse a los nodos adyacentes
        s -> grafo[s[1]],

        # Aplicar acción: cambiar de nodo y contar un paso más
        (s, a) -> (a, s[2] + 1),

        # Terminal: llegar al objetivo o agotar los pasos
        s -> s[1] == objetivo || s[2] >= max_pasos,

        # Resultado: llegar es bueno (≥ 0.5), y mejor cuanto antes; no llegar, 0
        (s, p) -> s[1] == objetivo ? 0.5 + 0.5 * (1 - s[2] / max_pasos) : 0.0
    )
end

juego_grafo = crear_juego_grafo(grafo_conexiones, 9)

dibujar_grafo(grafo_conexiones; titulo = "Ir del nodo 1 al nodo 9")

## ─── 1.2 Siguiente paso y camino completo ────────────────────────────────

siguiente_grafo = mcts((1, 0), juego_grafo, 1000, 1; adversario = false)
println("Desde el nodo 1, MCTS recomienda ir a: $(siguiente_grafo[1])")

recorrido_grafo = planificar_en_linea(juego_grafo, (1, 0), 1000)
camino_grafo = [s[1] for s in recorrido_grafo]
dibujar_grafo(grafo_conexiones; camino = camino_grafo,
              titulo = "Camino encontrado por MCTS: $(join(camino_grafo, " → "))")

## ─── 1.3 ¿Cómo cambia la decisión con más iteraciones? ──────────────────

# `mcts_planificacion_iterativa` lanza MCTS con 10%, 20%, ..., 100% de las
# iteraciones y guarda el movimiento elegido y su recompensa media estimada.
pasos_grafo = mcts_planificacion_iterativa((1, 0), juego_grafo, 1000, 1; adversario = false)
for paso in pasos_grafo
    println(lpad(paso.numero, 5), " iteraciones → ir a $(paso.estado_actual[1])   ",
            @sprintf("Q/N = %.3f", paso.recompensa_parcial))
end


#============================================================================
2. 8-PUZZLE

Reorganizar las fichas de un tablero 3x3 deslizando el hueco hasta llegar al
objetivo. Estado: (tablero como vector de 9 casillas por filas, pasos dados).
Acción: posición con la que se intercambia el hueco.

Un paseo aleatorio por los 181 440 estados del 8-puzzle casi nunca llega al
objetivo, así que:
  - limitamos los pasos de cada simulación, y
  - si no se ha resuelto, la recompensa mide lo CERCA que se ha quedado
    (con la distancia Manhattan, la misma heurística que en A*).

(Para el 8-puzzle, A* es mucho mejor opción: este ejemplo sirve para ver
cómo una recompensa informada permite usar MCTS en problemas de búsqueda.)
============================================================================#

## ─── 2.1 Definición del problema ─────────────────────────────────────────

OBJETIVO_8P = [1, 2, 3, 4, 5, 6, 7, 8, 0]

# Distancia Manhattan de un tablero (vector por filas) al objetivo
function manhattan_8p(tablero)
    distancia = 0
    for num in 1:8
        actual = findfirst(==(num), tablero) - 1        # posición 0..8
        meta = findfirst(==(num), OBJETIVO_8P) - 1
        distancia += abs(div(actual, 3) - div(meta, 3)) + abs(mod(actual, 3) - mod(meta, 3))
    end
    return distancia
end

function crear_juego_puzzle8(; max_pasos = 20)
    return JuegoGenerico(
        # Acciones: posiciones vecinas del hueco (arriba, abajo, izquierda, derecha)
        s -> begin
            tablero, pasos = s
            hueco = findfirst(==(0), tablero)
            fila, col = div(hueco - 1, 3), mod(hueco - 1, 3)
            acciones = Int[]
            fila > 0 && push!(acciones, hueco - 3)
            fila < 2 && push!(acciones, hueco + 3)
            col > 0 && push!(acciones, hueco - 1)
            col < 2 && push!(acciones, hueco + 1)
            return acciones
        end,

        # Aplicar acción: intercambiar el hueco con la ficha de la posición `a`
        (s, a) -> begin
            tablero, pasos = s
            nuevo = copy(tablero)
            hueco = findfirst(==(0), nuevo)
            nuevo[hueco], nuevo[a] = nuevo[a], nuevo[hueco]
            return (nuevo, pasos + 1)
        end,

        # Terminal: resuelto o agotados los pasos
        s -> s[1] == OBJETIVO_8P || s[2] >= max_pasos,

        # Resultado: resuelto → [0.5, 1] (mejor cuanto antes);
        #            sin resolver → [0, 0.5) según la distancia Manhattan
        (s, p) -> begin
            tablero, pasos = s
            if tablero == OBJETIVO_8P
                return 0.5 + 0.5 * (1 - pasos / max_pasos)
            else
                return 0.5 * max(0.0, 1 - manhattan_8p(tablero) / 20)
            end
        end
    )
end

juego_puzzle = crear_juego_puzzle8()

# Dibujo: el vector por filas se convierte en matriz 3x3
dibujar_8p(s) = dibujar_puzzle(permutedims(reshape(s[1], 3, 3));
                               objetivo = permutedims(reshape(OBJETIVO_8P, 3, 3)))

puzzle_inicial = ([4, 1, 3, 7, 2, 5, 0, 8, 6], 0)     # a 6 movimientos del objetivo
dibujar_8p(puzzle_inicial)

## ─── 2.2 Resolver planificando en línea ─────────────────────────────────

recorrido_puzzle = planificar_en_linea(juego_puzzle, puzzle_inicial, 2000)
println("Resuelto: $(recorrido_puzzle[end][1] == OBJETIVO_8P) en $(length(recorrido_puzzle) - 1) movimientos")
dibujar_secuencia(recorrido_puzzle, dibujar_8p; columnas = 7)

## ─── 2.3 La solución, animada ───────────────────────────────────────────

animar(recorrido_puzzle, dibujar_8p; archivo = "8puzzle_mcts.gif")

## ─── 2.4 Planificar de una vez: la rama más visitada del árbol ───────────

#=
En lugar de replanificar en cada paso, podemos lanzar MCTS una sola vez y
seguir en su árbol la rama de hijos más visitados (`mcts_con_planificacion`).
Es más barato, pero los niveles profundos tienen pocas visitas y, en
problemas más difíciles, la rama puede "perderse" antes de llegar al
objetivo. Prueba con un tablero más desordenado y compara con 2.2.
=#
_, plan_puzzle = mcts_con_planificacion(puzzle_inicial, juego_puzzle, 2000, 1; adversario = false)
for paso in plan_puzzle
    println("Paso $(paso.numero): $(paso.estado_actual[1])   $(paso.información)")
end
dibujar_secuencia([p.estado_actual for p in plan_puzzle], dibujar_8p; columnas = 7)


#============================================================================
3. PLANIFICACIÓN DE ENTREGAS

Un repartidor sale del almacén y debe entregar 4 paquetes (en las casas A,
B, C y D) en menos de 20 unidades de tiempo. El tiempo de cada viaje es la
distancia euclídea entre los dos puntos.

Estado: (ubicación actual, paquetes entregados, tiempo consumido).
Acción: ir a una casa con paquete pendiente (o volver al almacén).

Recompensa (en [0, 1]):
  • todo entregado a tiempo → 0.6 + 0.4·(1 - tiempo/límite): cuanto antes, mejor
  • en otro caso            → 0.5·(fracción de paquetes entregados)
Así cualquier ruta completa a tiempo es mejor que cualquier ruta incompleta,
y entre las completas se prefieren las más cortas.
============================================================================#

## ─── 3.1 Definición del problema ─────────────────────────────────────────

ubicaciones_entrega = Dict(
    :almacen => (0, 0),
    :A => (2, 3),
    :B => (5, 1),
    :C => (3, 4),
    :D => (1, 5)
)
paquetes_entrega = [:A, :B, :C, :D]
limite_tiempo = 20.0

# Distancia euclídea entre dos ubicaciones
function distancia_euclidea(loc1, loc2)
    p, q = ubicaciones_entrega[loc1], ubicaciones_entrega[loc2]
    return sqrt((p[1] - q[1])^2 + (p[2] - q[2])^2)
end

function crear_juego_entregas()
    return JuegoGenerico(
        # Acciones: ir a una casa con paquete pendiente, o volver al almacén
        s -> begin
            ubicacion, entregados, tiempo = s
            acciones = [p for (i, p) in enumerate(paquetes_entrega) if !entregados[i]]
            if ubicacion != :almacen
                push!(acciones, :almacen)
            end
            return acciones
        end,

        # Aplicar acción: viajar (consume tiempo) y entregar si es una casa
        (s, destino) -> begin
            ubicacion, entregados, tiempo = s
            nuevos = copy(entregados)
            i = findfirst(==(destino), paquetes_entrega)
            if i !== nothing
                nuevos[i] = true
            end
            return (destino, nuevos, tiempo + distancia_euclidea(ubicacion, destino))
        end,

        # Terminal: todo entregado o tiempo agotado
        s -> all(s[2]) || s[3] > limite_tiempo,

        # Resultado (ver arriba)
        (s, p) -> begin
            ubicacion, entregados, tiempo = s
            if all(entregados) && tiempo <= limite_tiempo
                return 0.6 + 0.4 * (1 - tiempo / limite_tiempo)
            else
                return 0.5 * count(entregados) / length(entregados)
            end
        end
    )
end

juego_entrega = crear_juego_entregas()
estado_inicial_entrega = (:almacen, [false, false, false, false], 0.0)

## ─── 3.2 Planificar la ruta ─────────────────────────────────────────────

recorrido_entrega = planificar_en_linea(juego_entrega, estado_inicial_entrega, 2000)
ruta_entrega = [s[1] for s in recorrido_entrega]
tiempo_entrega = recorrido_entrega[end][3]
println("Ruta: $(join(ruta_entrega, " → "))")
println("Paquetes entregados: $(count(recorrido_entrega[end][2]))/4 · ",
        "tiempo $(round(tiempo_entrega, digits = 2)) (límite $limite_tiempo)")

# Dibujamos todos los trayectos posibles (grafo completo) y la ruta elegida
todos_los_trayectos = Dict(u => [v for v in keys(ubicaciones_entrega) if v != u]
                           for u in keys(ubicaciones_entrega))
dibujar_grafo(todos_los_trayectos, ubicaciones_entrega; camino = ruta_entrega,
              peso = (u, v) -> round(distancia_euclidea(u, v), digits = 1),
              titulo = "Ruta de MCTS: tiempo $(round(tiempo_entrega, digits = 2))")

# EJERCICIO: calcula a mano (o por fuerza bruta, con las 24 permutaciones) la
# ruta más corta. ¿Coincide con la de MCTS? Prueba con menos iteraciones.


#============================================================================
4. PLANIFICACIÓN COMPLETA: LA RAMA PRINCIPAL DEL ÁRBOL (NIM)

`mcts_con_planificacion` devuelve, además del mejor movimiento, la rama del
árbol que MCTS considera más probable: mi mejor jugada, la mejor respuesta
del rival, mi mejor réplica... (la "variación principal").

Usamos Nim en su versión normal: GANA quien toma la última ficha (en
`Incertidumbre.jl` está la versión misère). Estado: (pilas, turno).
Este es un juego con adversario, así que aquí `adversario = true`.
============================================================================#

## ─── 4.1 Nim (gana quien toma la última ficha) ──────────────────────────

function crear_juego_nim_normal()
    return JuegoGenerico(
        s -> [(i, q) for i in 1:length(s[1]) for q in 1:s[1][i]],
        (s, a) -> begin
            pilas, turno = s
            nuevas = copy(pilas)
            nuevas[a[1]] -= a[2]
            return (nuevas, 3 - turno)
        end,
        s -> all(==(0), s[1]),
        # En el estado final ha ganado el que acaba de mover (3 - turno)
        (s, p) -> p == 3 - s[2] ? 1.0 : 0.0
    )
end

juego_nim_normal = crear_juego_nim_normal()

# Teoría: en [3, 2, 2] (suma XOR = 3) la jugada ganadora es vaciar la pila 1
estado_nim_simple = ([3, 2, 2], 1)
mejor_nim, planificacion_nim = mcts_con_planificacion(estado_nim_simple, juego_nim_normal, 5000, 1)

for paso in planificacion_nim
    println("Paso $(paso.numero): pilas $(paso.estado_actual[1]), mueve J$(paso.estado_actual[2])   $(paso.información)")
end

dibujar_nim_fichas(s) = dibujar_tablero([k <= s[1][i] ? 1 : 0 for i in 1:length(s[1]), k in 1:3];
                                        color = v -> v == 1 ? :saddlebrown : :white, texto = v -> "",
                                        titulo = "mueve J$(s[2])")
dibujar_secuencia([p.estado_actual for p in planificacion_nim], dibujar_nim_fichas; columnas = 4)

## ─── 4.2 Evolución de la decisión con las iteraciones ───────────────────

pasos_iterativos = mcts_planificacion_iterativa(estado_nim_simple, juego_nim_normal, 5000, 1)

println("Iteración | Pilas tras la jugada | Q/N")
for paso in pasos_iterativos[2:end]
    println(lpad(paso.numero, 9), " | ", rpad(string(paso.estado_actual[1]), 20), " | ",
            @sprintf("%.3f", paso.recompensa_parcial))
end

dibujar_curvas([p.recompensa_parcial for p in pasos_iterativos[2:end]];
               x = [p.numero for p in pasos_iterativos[2:end]],
               xlabel = "Iteraciones de MCTS", ylabel = "Q/N del movimiento elegido",
               titulo = "Nim [3,2,2]: valor estimado de la jugada elegida")


#============================================================================
5. ROBOT EN UNA REJILLA CON RUIDO EN LOS MOVIMIENTOS

ESCENARIO:
  • Rejilla 5×5 con obstáculos. El robot sale de (1,1) y quiere llegar a (5,5).
    (En los dibujos, la primera coordenada es la fila y la segunda la columna.)
  • Movimientos: 1 = (0,+1), 2 = (0,-1), 3 = (-1,0), 4 = (+1,0).
  • RUIDO en los actuadores:
      - 70% ejecuta la acción elegida
      - 20% ejecuta una acción perpendicular
      - 10% no se mueve
  • Si el movimiento choca con un obstáculo o con el borde, el robot no se mueve.

Comparamos tres estrategias:
  1. Voraz: ir siempre a la casilla libre más cercana al objetivo (ignora el ruido).
  2. Muestreo plano: para cada acción, simular varias veces repetirla y
     quedarse con la de mejor resultado medio.
  3. MCTS: planificar en línea con MCTS (`adversario = false`), simulando el ruido.
============================================================================#

## ─── 5.1 El entorno ─────────────────────────────────────────────────────

tam_rejilla = 5
obstaculos = Set([(2, 2), (2, 3), (3, 2), (3, 4), (4, 3)])
inicio_robot, objetivo_robot = (1, 1), (5, 5)
const DIRECCIONES = ((0, 1), (0, -1), (-1, 0), (1, 0))

es_valido(pos) = 1 <= pos[1] <= tam_rejilla && 1 <= pos[2] <= tam_rejilla && !(pos in obstaculos)

distancia_manhattan(p1, p2) = abs(p1[1] - p2[1]) + abs(p1[2] - p2[2])

# Simulador del entorno: aplica la acción con ruido
function mover_con_ruido(pos, accion)
    azar = rand()
    if azar < 0.7                              # 70%: la acción elegida
        mov = DIRECCIONES[accion]
    elseif azar < 0.9                          # 20%: una perpendicular
        perpendiculares = accion in (1, 2) ? (3, 4) : (1, 2)
        mov = DIRECCIONES[rand(perpendiculares)]
    else                                       # 10%: no se mueve
        mov = (0, 0)
    end
    nueva = (pos[1] + mov[1], pos[2] + mov[2])
    return es_valido(nueva) ? nueva : pos
end

# Matriz del laberinto para dibujarlo (1 = obstáculo)
laberinto_robot = [(i, j) in obstaculos ? 1 : 0 for i in 1:tam_rejilla, j in 1:tam_rejilla]
dibujar_rejilla(laberinto_robot; inicio = inicio_robot, meta = objetivo_robot,
                titulo = "Robot: de (1,1) a (5,5)")

## ─── 5.2 Las tres estrategias ───────────────────────────────────────────

# 1. Voraz: la acción cuya casilla destino (sin ruido) está más cerca del objetivo
function accion_voraz(pos, objetivo)
    mejor_accion, mejor_dist = 1, Inf
    for (acc, dir) in enumerate(DIRECCIONES)
        nueva = (pos[1] + dir[1], pos[2] + dir[2])
        if es_valido(nueva) && distancia_manhattan(nueva, objetivo) < mejor_dist
            mejor_dist = distancia_manhattan(nueva, objetivo)
            mejor_accion = acc
        end
    end
    return mejor_accion
end

# 2. Muestreo plano (Monte Carlo sin árbol): repetir cada acción hasta 10 veces
#    con ruido, `muestras` veces, y quedarse con la de mayor valor medio
function accion_muestreada(pos, objetivo; muestras = 30)
    mejor_accion, mejor_valor = 1, -Inf      # -Inf: cualquier valor real es mejor
    for acc in 1:4
        valor = 0.0
        for _ in 1:muestras
            p = pos
            for paso in 1:10
                p = mover_con_ruido(p, acc)
                if p == objetivo
                    valor += 10 - paso       # premio mayor cuanto antes se llega
                    break
                end
            end
            valor -= 0.1 * distancia_manhattan(p, objetivo)
        end
        valor /= muestras
        if valor > mejor_valor
            mejor_valor, mejor_accion = valor, acc
        end
    end
    return mejor_accion
end

# 3. MCTS: el problema como JuegoGenerico. Estado: (posición, pasos).
#    El azar está dentro de `aplica_acc` (cada nodo guarda una muestra).
function crear_juego_robot(objetivo; max_pasos = 20)
    return JuegoGenerico(
        s -> 1:4,
        (s, a) -> (mover_con_ruido(s[1], a), s[2] + 1),
        s -> s[1] == objetivo || s[2] >= max_pasos,
        (s, p) -> s[1] == objetivo ? 0.5 + 0.5 * (1 - s[2] / max_pasos) :
                                     0.5 * (1 - distancia_manhattan(s[1], objetivo) / 8)
    )
end
juego_robot = crear_juego_robot(objetivo_robot)

accion_mcts(pos, objetivo) = mcts_accion((pos, 0), juego_robot, 200, 1; adversario = false)

## ─── 5.3 Trayectorias simuladas ─────────────────────────────────────────

# Simula una trayectoria completa (con ruido) siguiendo una estrategia
function trayectoria_con_ruido(estrategia; max_pasos = 30)
    pos = inicio_robot
    camino = [pos]
    while length(camino) <= max_pasos && pos != objetivo_robot
        pos = mover_con_ruido(pos, estrategia(pos, objetivo_robot))
        push!(camino, pos)
    end
    return camino
end

# Estadísticas de varias trayectorias: tasa de éxito y pasos medios (si llega)
function evaluar_estrategia(estrategia, n)
    exitos, pasos_total = 0, 0
    for _ in 1:n
        camino = trayectoria_con_ruido(estrategia)
        if last(camino) == objetivo_robot
            exitos += 1
            pasos_total += length(camino) - 1
        end
    end
    return 100 * exitos / n, exitos > 0 ? pasos_total / exitos : Inf
end

# Una trayectoria de ejemplo de cada estrategia (las casillas repetidas son
# pasos en los que el ruido la ha dejado quieta o la ha desviado)
juntar(dibujar_rejilla(laberinto_robot; camino = trayectoria_con_ruido(accion_voraz), titulo = "Voraz"),
       dibujar_rejilla(laberinto_robot; camino = trayectoria_con_ruido(accion_muestreada), titulo = "Muestreo plano"),
       dibujar_rejilla(laberinto_robot; camino = trayectoria_con_ruido(accion_mcts), titulo = "MCTS"))

## ─── 5.4 Comparación estadística ────────────────────────────────────────

# (MCTS es la más cara: la evaluamos con menos trayectorias)
exito_voraz, pasos_voraz = evaluar_estrategia(accion_voraz, 1000)
exito_muestreo, pasos_muestreo = evaluar_estrategia(accion_muestreada, 1000)
exito_mcts, pasos_mcts = evaluar_estrategia(accion_mcts, 200)

println("┌─────────────────────────────┬────────────┬────────────┐")
println("│ Estrategia                  │ Éxito  (%) │ Pasos prom │")
println("├─────────────────────────────┼────────────┼────────────┤")
@printf "│ %-27s │ %9.1f%% │ %8.1f   │\n" "Voraz (ignora el ruido)" exito_voraz pasos_voraz
@printf "│ %-27s │ %9.1f%% │ %8.1f   │\n" "Muestreo plano" exito_muestreo pasos_muestreo
@printf "│ %-27s │ %9.1f%% │ %8.1f   │\n" "MCTS (200 iteraciones)" exito_mcts pasos_mcts
println("└─────────────────────────────┴────────────┴────────────┘")

#=
CONCLUSIONES (comprueba si se cumplen en tu ejecución; en la nuestra:
voraz ≈ 100% de éxito en ≈ 12 pasos, muestreo plano ≈ 86% en ≈ 17 pasos,
MCTS ≈ 92% en ≈ 18 pasos):
  • En este laberinto tan pequeño la estrategia voraz es la mejor: el ruido
    solo la retrasa, porque desde cualquier casilla sabe volver a acercarse
    (¡y usa una heurística, la distancia Manhattan, que las otras no tienen!).
  • El muestreo plano evalúa "repetir la misma acción 10 veces", que no es lo
    que luego hace el robot: es una aproximación burda.
  • MCTS no conoce ninguna heurística: solo simula paseos al azar (con ruido)
    y aun así consigue decisiones razonables. Con más iteraciones, o con una
    política de simulación menos aleatoria (por ejemplo, la voraz), mejora.
  • Moraleja: con poco cálculo, una buena heurística gana; la fuerza de MCTS
    aparece cuando no hay heurística fiable o el entorno es complejo.
EJERCICIO: añade más obstáculos formando un pasillo estrecho junto a una
"trampa" (casillas de las que es difícil salir) y repite la comparación.
=#


#============================================================================
6. APÉNDICE: MCTS EN ENTORNOS DE UN SOLO AGENTE CON INCERTIDUMBRE

PREGUNTA: ¿se puede usar MCTS para buscar acciones óptimas cuando hay un solo
"jugador" y el entorno tiene azar? SÍ, y es una aplicación muy útil.

1. MCTS CON ADVERSARIO frente a MCTS CON AZAR
   • Con adversario (Go, ajedrez...): dos agentes con objetivos opuestos; la
     incertidumbre son las decisiones del rival; los niveles del árbol
     alternan entre MAX y MIN.
         valor(s) = max_a min_rival valor(tras la acción)
   • Con azar (un agente): la incertidumbre es la dinámica del mundo; cada
     acción tiene una distribución de resultados posibles.
         valor(s) = max_a E[valor(tras la acción)]

2. LAS 4 FASES CUANDO HAY AZAR
   • Selección y expansión: igual que siempre (UCB1).
   • Simulación: se MUESTREAN los resultados aleatorios (s' ~ P(·|s,a)) hasta
     llegar a un estado terminal. El promedio de muchas simulaciones aproxima
     la esperanza de la recompensa.
   • Retropropagación: igual que siempre, pero sin cambiar el punto de vista
     (`adversario = false`).
   • Detalle: en nuestra implementación cada nodo guarda UNA muestra del
     resultado de su acción. Para entornos muy aleatorios es mejor decidir
     solo la primera acción (`mcts_accion`) y replanificar tras observar lo
     que ocurre de verdad, como hacemos en `planificar_en_linea`.

3. VENTAJAS
   ✓ No necesita conocer P(s'|s,a): basta con poder SIMULAR el entorno.
   ✓ Solo visita los estados relevantes (la programación dinámica necesita
     enumerarlos todos).
   ✓ Es un algoritmo "anytime": se puede parar cuando se quiera.

4. LIMITACIONES
   ✗ Más azar → más varianza → más iteraciones para estimar bien.
   ✗ No garantiza la optimalidad con un número finito de iteraciones.
   ✗ El árbol crece muy deprisa si hay muchas acciones o muchos resultados
     posibles (se combate con heurísticas en la simulación, abstracción de
     acciones o conocimiento previo).

5. COMPARACIÓN CON OTROS MÉTODOS PARA UN AGENTE (MDP)
   ┌──────────────────────┬────────────────┬────────────────┐
   │ Método               │ Necesita       │ Convergencia   │
   ├──────────────────────┼────────────────┼────────────────┤
   │ Programación dinámica│ Modelo exacto  │ Garantizada    │
   │ Q-Learning           │ Muestras       │ Lenta          │
   │ MCTS                 │ Un simulador   │ Asintótica     │
   └──────────────────────┴────────────────┴────────────────┘
   MCTS es buena opción cuando hay un simulador, el horizonte no es muy largo
   y hay que decidir rápido. El aprendizaje por refuerzo es preferible si el
   horizonte es muy largo y se quiere reutilizar la política aprendida.

6. EJEMPLOS DE APLICACIÓN
   a) Robot con sensores y actuadores ruidosos (sección 5).
   b) Juegos con dados o eventos aleatorios.
   c) Exploración de entornos desconocidos.
   d) Asignación de tareas con duraciones inciertas.

RESUMEN: CUÁNDO USAR MCTS
  ✓ Hay un modelo del mundo que se puede simular.
  ✓ El horizonte es corto o medio.
  ✓ Hace falta decidir en un tiempo limitado.
  ✓ Hay incertidumbre (adversario, ruido, azar) y el espacio es grande.
  ✗ No conviene si hacen falta garantías de optimalidad, o si el espacio es
    enorme y sin estructura (las simulaciones al azar no informan de nada).
============================================================================#
