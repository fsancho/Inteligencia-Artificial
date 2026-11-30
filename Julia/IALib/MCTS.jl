#============================================================================

MCTS.jl — Monte Carlo Tree Search (variante UCT)

Librería del tema "Incertidumbre". Se carga con

    include("../../IALib/MCTS.jl")

y la usan los ejemplos `Incertidumbre.jl` y `aplicaciones_MCTS.jl`.

CONTENIDO
  1. JuegoGenerico ............ las reglas del juego/problema, como funciones
  2. Nodo ..................... nodo del árbol de estadísticas de MCTS
  3. Las 4 fases de MCTS ...... ucb1, seleccionaUCB1, expande, simula, retropropaga
  4. El algoritmo completo .... iteracion_mcts!, mcts_arbol, mcts, mcts_accion
  5. Utilidades ............... valor_medio, mejor_hijo, mcts_con_planificacion,
                                mcts_planificacion_iterativa

CONVENIO DE RECOMPENSAS (importante para entender la retropropagación):
  - `resultado(s, p)` es la ganancia del jugador `p` en el estado terminal `s`,
    un número en [0, 1] (1 = gana, 0 = pierde, 0.5 = empate en los juegos).
  - La simulación SIEMPRE evalúa el estado final para el jugador que lanza MCTS
    (`jugador_actual`, el que mueve en la raíz).
  - Cada nodo acumula la recompensa VISTA POR QUIEN ELIGIÓ ESE NODO, es decir,
    por el jugador que movía en su padre (así UCB1 siempre maximiza):
      * Juegos con adversario (`adversario = true`): los nodos de profundidad
        impar los elige `jugador_actual` (se suma r); los de profundidad par,
        su rival (se suma 1 - r, porque lo que uno gana lo pierde el otro).
      * Problemas de un solo agente (`adversario = false`): todos los nodos los
        elige el mismo agente y se suma siempre r.
  - En los juegos con adversario, el estado debe permitir saber a quién le toca
    mover (por ejemplo, contando fichas o guardando el turno en el estado),
    porque `aplica_acc(s, a)` tiene que poner la ficha del jugador correcto.

============================================================================#


#============================================================================
1. JUEGO GENÉRICO
============================================================================#

# La estructura que describe un juego está en `JuegoGenerico.jl`, porque la
# comparten MCTS y minimax. MCTS usa sus campos
#     acc_disponibles(s), aplica_acc(s, a), es_terminal(s), resultado(s, p)
# y se crea con  JuegoGenerico(acc_disponibles, aplica_acc, es_terminal, resultado)
include("JuegoGenerico.jl")


#============================================================================
2. NODO DEL ÁRBOL DE MCTS
============================================================================#

"""
    Nodo(estado)
    Nodo(estado, accion, padre)

Nodo del árbol de estadísticas de MCTS. Campos:
- `estado`: el estado del juego en el nodo;
- `accion`: la acción que lleva del padre a este nodo (`nothing` en la raíz);
- `padre`, `hijos`: los enlaces del árbol;
- `visitas`: N(n), cuántas veces ha pasado una iteración por el nodo;
- `recompensa`: Q(n), la recompensa acumulada, VISTA POR QUIEN ELIGIÓ el nodo
  (el jugador que movía en su padre), así que Q(n)/N(n) es su valor medio;
- `profundidad`: el nivel en el árbol (0 en la raíz).

`Nodo(estado)` crea la raíz, sin visitas ni recompensa.
"""
mutable struct Nodo
    estado                     # Estado del juego en este nodo
    accion                      # Acción que lleva del padre a este nodo (nothing en la raíz)
    padre::Union{Nodo, Nothing} # Nodo padre
    hijos::Vector{Nodo}         # Hijos del nodo
    visitas::Int64              # N(n): número de veces que se visitó este nodo
    recompensa::Float64         # Q(n): recompensa acumulada (vista por quien eligió este nodo)
    profundidad::Int            # Nivel en el árbol (la raíz tiene profundidad 0)

    # Método de creación de nodos (sin visitas ni recompensa todavía)
    function Nodo(estado, accion, padre)
        prof = padre === nothing ? 0 : padre.profundidad + 1
        new(estado, accion, padre, Nodo[], 0, 0.0, prof)
    end
end

# Creación de la raíz: solo necesita el estado
Nodo(estado) = Nodo(estado, nothing, nothing)


#============================================================================
3. LAS 4 FASES DE MCTS
============================================================================#

# Función UCB1 / UCT para la selección del nodo:
#       UCT(n) = Q(n)/N(n) + c·sqrt( ln N(padre) / N(n) )
#   El primer sumando es la EXPLOTACIÓN (recompensa media) y el segundo la
#   EXPLORACIÓN (crece si el nodo se visita poco respecto a sus hermanos).
#   c = 2·Cp con Cp = 1/√2 (el valor del análisis de Kocsis y Szepesvári para
#   recompensas en [0,1]) → c = √2.
"""
    ucb1(n::Nodo, c = 1.414) -> Float64

Valor UCB1 (UCT) del nodo `n`, el criterio de la fase de SELECCIÓN:

    UCT(n) = Q(n)/N(n) + c·√( ln N(padre) / N(n) )

El primer sumando es la EXPLOTACIÓN (la recompensa media del nodo) y el segundo
la EXPLORACIÓN (crece si el nodo se ha visitado poco respecto a su padre); `c`
equilibra los dos (√2 es el valor del análisis teórico de UCT para recompensas
en [0, 1]; en la práctica se ajusta para cada problema). Un nodo
sin visitas vale `Inf`, así que se prueba antes que ningún otro.
"""
function ucb1(n::Nodo, c::Float64 = 1.414)
    if n.visitas == 0
        return Inf          # Un hijo nunca visitado se prueba antes que ningún otro
    else
        return (n.recompensa / n.visitas) + c * sqrt(log(n.padre.visitas) / n.visitas)
    end
end

# 1. SELECCIÓN: desde `n`, baja por el árbol eligiendo en cada nivel el hijo
#    con mayor UCB1, hasta llegar a una hoja (un nodo todavía sin hijos).
"""
    seleccionaUCB1(n::Nodo, c = 1.414) -> Nodo

Fase 1 de MCTS, SELECCIÓN: desde `n` baja por el árbol eligiendo en cada nivel
el hijo de mayor `ucb1` (con constante de exploración `c`) hasta llegar a una
hoja, un nodo todavía sin hijos, que devuelve.
"""
function seleccionaUCB1(n::Nodo, c::Float64 = 1.414)
    while !isempty(n.hijos)
        n = argmax(h -> ucb1(h, c), n.hijos)
    end
    return n
end

# 2. EXPANSIÓN: añade a `n` un hijo por cada acción disponible del juego.
#    Si el nodo es terminal, no hace nada.
#    (Variante sencilla: se crean todos los hijos a la vez; como los hijos sin
#    visitas tienen UCB1 = ∞, la selección los irá eligiendo uno a uno. A
#    diferencia del pseudocódigo del tema, que añade un hijo no probado y simula
#    desde él, aquí, cuando la selección llega a un hijo sin visitas, este se
#    expande a su vez y se simula desde uno de SUS hijos, elegido al azar.)
"""
    expande(n::Nodo, g::JuegoGenerico)

Fase 2 de MCTS, EXPANSIÓN: añade a `n` un hijo por cada acción disponible en su
estado (`g.acc_disponibles`), con el estado que resulta de aplicarla. Si el
estado es terminal, no hace nada. Se crean todos los hijos a la vez; como los
no visitados tienen UCB1 = ∞, la selección los irá eligiendo uno a uno. Cuando
llega a uno de ellos (una hoja), `iteracion_mcts!` lo expande a su vez y simula
desde uno de sus hijos al azar, no desde él.
"""
function expande(n::Nodo, g::JuegoGenerico)
    if !g.es_terminal(n.estado)
        for a in g.acc_disponibles(n.estado)        # Recorre las acciones
            s = g.aplica_acc(n.estado, a)           #   las aplica
            push!(n.hijos, Nodo(s, a, n))           #   y crea el nodo hijo
        end
    end
end

# 3. SIMULACIÓN: juega el resto de la partida al azar hasta llegar a un estado
#    terminal y devuelve su resultado para el jugador `p` (el que lanzó MCTS).
#    Nota: no usa nodos, solo estados, porque es información que no queremos
#    almacenar. Corresponde a un muestreo aleatorio.
"""
    simula(s, g::JuegoGenerico, p) -> Float64

Fase 3 de MCTS, SIMULACIÓN (rollout): desde el estado `s` juega el resto de la
partida eligiendo acciones AL AZAR hasta un estado terminal y devuelve su
`resultado` para el jugador `p` (el que lanzó MCTS), en [0, 1]. Trabaja con
estados, no con nodos: lo simulado no se guarda en el árbol.
"""
function simula(s, g::JuegoGenerico, p)
    while !g.es_terminal(s)
        a = rand(g.acc_disponibles(s))  # Selección aleatoria de acción
        s = g.aplica_acc(s, a)          # cálculo del estado obtenido
    end
    return g.resultado(s, p) # Devuelve la ganancia del jugador en s
end

# 4. RETROPROPAGACIÓN: actualiza las estadísticas desde la hoja hasta la raíz.
#    `r` es la ganancia (en [0,1]) del jugador que lanzó MCTS. Cada nodo suma
#    la ganancia de quien lo eligió (ver CONVENIO DE RECOMPENSAS arriba).
"""
    retropropaga(n::Nodo, r, adversario = true)

Fase 4 de MCTS, RETROPROPAGACIÓN: sube desde `n` hasta la raíz sumando una
visita a cada nodo y la recompensa vista por quien lo eligió. `r` es la
ganancia (en [0, 1]) del jugador que lanzó MCTS. Con `adversario = true`
(dos jugadores por turnos), los nodos de profundidad par los elige el rival y
suman `1 - r`; los de profundidad impar suman `r`. Con `adversario = false`
(un solo agente), todos suman `r`.
"""
function retropropaga(n::Nodo, r::Number, adversario::Bool = true)
    while n !== nothing
        n.visitas += 1
        if adversario && iseven(n.profundidad)
            n.recompensa += 1 - r   # nodo elegido por el rival: lo que gana uno lo pierde el otro
        else
            n.recompensa += r       # nodo elegido por el jugador que lanzó MCTS
        end
        n = n.padre
    end
end


#============================================================================
4. EL ALGORITMO COMPLETO
============================================================================#

# Una iteración completa de MCTS (las 4 fases) sobre el árbol de raíz `raiz`.
# Se separa en una función propia para poder observar cómo evoluciona el árbol
# iteración a iteración (ver las curvas de convergencia de los ejemplos).
"""
    iteracion_mcts!(raiz::Nodo, g::JuegoGenerico, jugador_actual; adversario = true, c = 1.414) -> raiz

Una iteración completa de MCTS sobre el árbol de raíz `raiz`: SELECCIÓN
(`seleccionaUCB1`), EXPANSIÓN (`expande`), SIMULACIÓN (`simula`, desde uno de
los hijos nuevos elegido al azar) y RETROPROPAGACIÓN (`retropropaga`).
Modifica el árbol. Sirve para observar cómo evoluciona iteración a iteración.
"""
function iteracion_mcts!(raiz::Nodo, g::JuegoGenerico, jugador_actual;
                         adversario::Bool = true, c::Float64 = 1.414)
    # 1. Selección del nodo a explorar a partir de la raíz
    n = seleccionaUCB1(raiz, c)

    # 2. Expansión del nodo seleccionado
    expande(n, g)

    # 3. Simulación (desde uno de los hijos nuevos, elegido al azar)
    if !isempty(n.hijos)
        n = rand(n.hijos)
    end
    r = simula(n.estado, g, jugador_actual)

    # 4. Retropropagación
    retropropaga(n, r, adversario)
    return raiz
end

# Ejecuta `n_iter` iteraciones de MCTS desde `s0` y devuelve la RAÍZ del árbol
# construido (útil para inspeccionarlo o dibujarlo).
#   - jugador_actual: jugador que mueve en `s0` (para quien se calcula `resultado`)
#   - adversario:     true en juegos de dos jugadores por turnos; false si hay un
#                     solo agente (planificación, puzzles, problemas con azar...)
#   - c:              constante de exploración de UCB1
"""
    mcts_arbol(s0, g::JuegoGenerico, n_iter, jugador_actual; adversario = true, c = 1.414) -> Nodo

Ejecuta `n_iter` iteraciones de MCTS (`iteracion_mcts!`) desde el estado `s0` y
devuelve la RAÍZ del árbol construido, para inspeccionarlo o dibujarlo.
- `jugador_actual`: el jugador que mueve en `s0` (para quien se calcula `resultado`);
- `adversario`: `true` en juegos de dos jugadores por turnos; `false` si hay un
  solo agente (planificación, puzzles, problemas con azar...);
- `c`: la constante de exploración de `ucb1`.

Da error si `s0` ya es terminal.
"""
function mcts_arbol(s0, g::JuegoGenerico, n_iter::Int64, jugador_actual;
                    adversario::Bool = true, c::Float64 = 1.414)
    g.es_terminal(s0) && error("MCTS: el estado inicial ya es terminal, no hay nada que decidir")
    raiz = Nodo(s0)
    for _ in 1:n_iter
        iteracion_mcts!(raiz, g, jugador_actual; adversario, c)
    end
    return raiz
end

# Función principal MCTS
#   s0,g,n,p -> Mejor ESTADO siguiente para el jugador p aplicando n iteraciones
#               de MCTS en el juego g, comenzando desde el estado s0.
#   La elección final es el hijo MÁS VISITADO de la raíz (la elección "robusta":
#   UCB1 visita más los movimientos que más prometen).
"""
    mcts(s0, g::JuegoGenerico, n_iter, jugador_actual; adversario = true, c = 1.414) -> estado

Monte Carlo Tree Search (variante UCT): construye el árbol con `n_iter`
iteraciones desde `s0` (`mcts_arbol`, que explica las opciones) y devuelve el
mejor ESTADO siguiente para `jugador_actual`: el del hijo MÁS VISITADO de la
raíz (la elección "robusta"). Si interesa la acción, `mcts_accion`.

    g = JuegoGenerico(acciones, aplicar, es_final, resultado)
    s1 = mcts(s0, g, 1000, 1)
"""
function mcts(s0, g::JuegoGenerico, n_iter::Int64, jugador_actual;
              adversario::Bool = true, c::Float64 = 1.414)
    raiz = mcts_arbol(s0, g, n_iter, jugador_actual; adversario, c)
    return mejor_hijo(raiz).estado
end

# Igual que `mcts`, pero devuelve la mejor ACCIÓN (como en el pseudocódigo del
# tema). Es lo que interesa cuando el entorno tiene azar: el estado guardado
# en el árbol es solo una muestra de lo que puede pasar al aplicar la acción.
"""
    mcts_accion(s0, g::JuegoGenerico, n_iter, jugador_actual; adversario = true, c = 1.414) -> acción

Igual que `mcts`, pero devuelve la mejor ACCIÓN (la del hijo más visitado de la
raíz), como en el pseudocódigo del tema. Es lo que interesa si el entorno tiene
azar: el estado guardado en el árbol es solo una muestra de lo que puede pasar
al aplicar la acción.
"""
function mcts_accion(s0, g::JuegoGenerico, n_iter::Int64, jugador_actual;
                     adversario::Bool = true, c::Float64 = 1.414)
    raiz = mcts_arbol(s0, g, n_iter, jugador_actual; adversario, c)
    return mejor_hijo(raiz).accion
end


#============================================================================
5. UTILIDADES
============================================================================#

# Recompensa media Q(n)/N(n) de un nodo (0 si no se ha visitado)
"La recompensa media Q(n)/N(n) del nodo `n` (vista por quien lo eligió); 0 si no se ha visitado."
valor_medio(n::Nodo) = n.visitas == 0 ? 0.0 : n.recompensa / n.visitas

# Hijo más visitado de un nodo
"El hijo MÁS VISITADO de `n`: la elección final de MCTS (da error si `n` no tiene hijos)."
mejor_hijo(n::Nodo) = argmax(h -> h.visitas, n.hijos)

# Estructura para representar un paso de la planificación
"""
    PasoPlane(numero, estado_actual, recompensa_parcial, información)

Un paso de la planificación que devuelven `mcts_con_planificacion` y
`mcts_planificacion_iterativa`: su número (o el número de iteraciones usadas),
el estado, la recompensa media estimada (o el valor heurístico) y un texto
que lo describe.
"""
struct PasoPlane
    numero::Int                 # Número del paso
    estado_actual::Any          # Estado en este paso
    recompensa_parcial::Float64 # Recompensa media estimada del paso
    información::String         # Descripción del paso
end

# Planificación completa: ejecuta MCTS y, en el árbol obtenido, sigue desde la
# raíz la rama de hijos más visitados (la "variación principal").
#   s0,g,n,p -> Tupla (mejor_estado, planificacion), donde planificacion es la
#               lista de pasos (PasoPlane) de esa rama.
# OJO: los niveles profundos del árbol tienen pocas visitas, así que los últimos
#      pasos de la planificación son mucho menos fiables que los primeros.
"""
    mcts_con_planificacion(s0, g, n_iter, jugador_actual; adversario = true, c = 1.414) -> (mejor_estado, plan)

Ejecuta MCTS (`mcts_arbol`) y, en el árbol obtenido, sigue desde la raíz la
rama de hijos más visitados (la "variación principal"). Devuelve el mejor
estado siguiente y la lista de pasos (`PasoPlane`) de esa rama, con las visitas
y la recompensa media de cada uno. Ojo: los niveles profundos tienen pocas
visitas, así que los últimos pasos son mucho menos fiables que los primeros.
"""
function mcts_con_planificacion(s0, g::JuegoGenerico, n_iter::Int64, jugador_actual;
                                adversario::Bool = true, c::Float64 = 1.414)
    n0 = mcts_arbol(s0, g, n_iter, jugador_actual; adversario, c)

    planificacion = [PasoPlane(1, s0, 0.0, "Estado inicial")]
    nodo_actual = n0
    while !isempty(nodo_actual.hijos) && nodo_actual.visitas > 1
        siguiente = mejor_hijo(nodo_actual)
        q = valor_medio(siguiente)
        push!(planificacion, PasoPlane(length(planificacion) + 1, siguiente.estado, q,
              "Visitas=$(siguiente.visitas), Recompensa media=$(round(q, digits=3))"))
        nodo_actual = siguiente
    end

    return (mejor_hijo(n0).estado, planificacion)
end

# Muestra cómo cambia la decisión de MCTS al aumentar el número de iteraciones:
# ejecuta MCTS con 10%, 20%, ..., 100% de `n_iter` iteraciones y guarda, para
# cada presupuesto, el estado elegido y su valor:
#   - si se da `heuristica`, se usa heuristica(estado);
#   - si no, la recompensa media estimada por MCTS para ese movimiento.
"""
    mcts_planificacion_iterativa(s0, g, n_iter, jugador_actual; heuristica = nothing, adversario = true, c = 1.414) -> Vector{PasoPlane}

Muestra cómo cambia la decisión de MCTS al aumentar el número de iteraciones:
ejecuta MCTS desde cero con el 10 %, 20 %, ..., 100 % de `n_iter` iteraciones y
guarda, para cada presupuesto, el estado elegido y su valor: `heuristica(estado)`
si se da, o la recompensa media estimada por MCTS. El primer paso es `s0`.
"""
function mcts_planificacion_iterativa(s0, g::JuegoGenerico, n_iter::Int64, jugador_actual;
                                      heuristica = nothing, adversario::Bool = true,
                                      c::Float64 = 1.414)
    pasos = [PasoPlane(0, s0, heuristica === nothing ? 0.0 : heuristica(s0), "Estado inicial")]
    incremento = max(1, div(n_iter, 10))
    presupuestos = collect(incremento:incremento:n_iter)
    if last(presupuestos) != n_iter
        push!(presupuestos, n_iter)     # Aseguramos incluir la iteración final
    end

    for iter_actual in presupuestos
        raiz = mcts_arbol(s0, g, iter_actual, jugador_actual; adversario, c)
        elegido = mejor_hijo(raiz)
        score = heuristica === nothing ? valor_medio(elegido) : heuristica(elegido.estado)
        push!(pasos, PasoPlane(iter_actual, elegido.estado, score,
                               "Iter $iter_actual: Score=$(round(score, digits=3))"))
    end
    return pasos
end

println("Carga de la librería MCTS realizada con éxito")
