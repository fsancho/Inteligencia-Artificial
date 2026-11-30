#============================================================================

JuegoGenerico.jl — Descripción común de un juego (o problema) por turnos

La usan los dos algoritmos del tema "Incertidumbre":
  - Minimax y poda alfa-beta (`MinimaxFinal.jl`), que necesitan
        hijos(s)   -> vector de estados sucesores de `s` (vacío si es terminal)
        evalua(s)  -> puntuación de `s` desde el punto de vista de MAX
  - MCTS (`MCTS.jl`), que necesita
        acc_disponibles(s) -> acciones aplicables a `s`
        aplica_acc(s, a)   -> estado resultante de aplicar `a` a `s`
        es_terminal(s)     -> true si la partida ha terminado en `s`
        resultado(s, p)    -> ganancia (en [0,1]) del jugador `p` en el estado final `s`

Las dos visiones describen lo mismo (las reglas del juego), así que se guardan
en UNA sola estructura con los 6 campos. No hace falta escribirlos todos: hay
dos formas cortas de crearla y el resto de campos se deducen solos (salvo
`resultado` con la forma de minimax y `evalua` con la de MCTS, si no se da):

    JuegoGenerico(hijos, evalua)                                  # para minimax
    JuegoGenerico(acc_disponibles, aplica_acc, es_terminal, resultado)  # para MCTS
    JuegoGenerico(acc_disponibles, aplica_acc, es_terminal, resultado;
                  evalua = f)                                      # para los dos

Se carga con `include("../../IALib/JuegoGenerico.jl")` (ya lo hacen `MCTS.jl` y
`MinimaxFinal.jl`; cargarlo dos veces no da problemas).
============================================================================#

"""
    JuegoGenerico(hijos, evalua)
    JuegoGenerico(acc_disponibles, aplica_acc, es_terminal, resultado; evalua)
    JuegoGenerico(acc_disponibles, aplica_acc, es_terminal, resultado, hijos, evalua)

Las reglas de un juego por turnos (o de un problema), comunes a minimax y a MCTS.
Campos (todos funciones):
- `acc_disponibles(s)`: las acciones aplicables en el estado `s`;
- `aplica_acc(s, a)`: el estado al que se llega al aplicar `a` en `s`;
- `es_terminal(s)`: si la partida ha terminado en `s`;
- `resultado(s, p)`: la ganancia (en [0, 1]) del jugador `p` en el estado final `s`;
- `hijos(s)`: los estados sucesores de `s` (vacío si es terminal);
- `evalua(s)`: la puntuación de `s` desde el punto de vista de MAX.

Minimax usa `hijos` y `evalua`; MCTS, los cuatro primeros. Con las formas
cortas, el resto se deduce: con (`hijos`, `evalua`) las acciones son los propios
hijos; con las cuatro funciones de MCTS, los hijos se obtienen aplicando cada
acción. Un campo que no se puede deducir da un error explicativo si se usa.
"""
struct JuegoGenerico
    # --- Visión de MCTS: acciones explícitas ---
    acc_disponibles::Function   # s   -> colección de acciones aplicables a `s`
    aplica_acc::Function        # s,a -> estado resultante de aplicar `a` a `s`
    es_terminal::Function       # s   -> true/false decide si `s` es terminal
    resultado::Function         # s,p -> ganancia (en [0,1]) de `p` en el estado `s`
    # --- Visión de minimax: sucesores y evaluación ---
    hijos::Function             # s   -> vector de estados sucesores de `s`
    evalua::Function            # s   -> puntuación de `s` (valores altos favorecen a MAX)
end

# Campo que el juego no ha definido: si un algoritmo lo usa, da un error que
# explica qué falta (en vez de un error críptico de Julia).
"""
    sin_definir(nombre) -> Function

Función que ocupa el lugar de un campo que el `JuegoGenerico` no ha definido:
si un algoritmo la llama, da un error que explica que falta `nombre`.
"""
function sin_definir(nombre)
    return (args...) -> error("Este JuegoGenerico no define `$nombre`. " *
                              "Créalo indicando esa función (ver JuegoGenerico.jl).")
end

# Forma corta para MINIMAX: basta con los sucesores y la evaluación.
#   Las "acciones" son los propios estados sucesores (elegir una acción es
#   elegir a qué hijo se va), y un estado es terminal si no tiene hijos.
function JuegoGenerico(hijos::Function, evalua::Function)
    acc_disponibles = s -> hijos(s)
    aplica_acc      = (s, a) -> a
    es_terminal     = s -> isempty(hijos(s))
    return JuegoGenerico(acc_disponibles, aplica_acc, es_terminal,
                         sin_definir("resultado"), hijos, evalua)
end

# Forma corta para MCTS: las reglas con acciones explícitas.
#   Los hijos se obtienen aplicando cada acción disponible (ninguno si el
#   estado es terminal). Si además se da `evalua`, el juego sirve para minimax.
function JuegoGenerico(acc_disponibles::Function, aplica_acc::Function,
                       es_terminal::Function, resultado::Function;
                       evalua::Function = sin_definir("evalua"))
    hijos = s -> es_terminal(s) ? [] : [aplica_acc(s, a) for a in acc_disponibles(s)]
    return JuegoGenerico(acc_disponibles, aplica_acc, es_terminal, resultado,
                         hijos, evalua)
end
