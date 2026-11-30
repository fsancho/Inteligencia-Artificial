#============================================================================

MinimaxFinal.jl — Minimax y poda alfa-beta en juegos con adversario

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.
  - Los juegos INTERACTIVOS (sección 6) piden datos por teclado: sus celdas
    solo DEFINEN funciones; para jugar hay que llamarlas desde el REPL.

Las reglas de cada juego se describen con `JuegoGenerico` (`JuegoGenerico.jl`),
la misma estructura que usa MCTS: aquí se crea con `JuegoGenerico(hijos, evalua)`.

Contenido (sigue el tema "Incertidumbre" — Minimax y poda alfa-beta):
  - `minimax(nodo, prof, jugadorMax, juego)`: valor minimax de un estado.
  - `minimax_alphabeta(nodo, prof, α, β, jugadorMax, juego)`: igual, con poda.
  - `mejor_movimiento(...)` y `mejor_movimiento_alphabeta(...)`: el hijo
    (estado siguiente) con mejor valor, y ese valor.
Para VER el árbol minimax, las partidas y el efecto de la poda usamos `Vis.jl`.

CONVENIO: el jugador MAX es el 1 (X) y el jugador MIN es el -1 (O). La
evaluación de un estado es siempre desde el punto de vista de MAX.

ÍNDICE
  0. Preparación
  1. Minimax y poda alfa-beta
  2. Nim (tomar 1, 2 o 3 piedras; gana quien toma la última)
  3. Tres en raya (estado con turno) y el árbol minimax
  4. ¿Cuánto poda alfa-beta?
  5. Tres en raya: una heurística mejorada
  6. Otros juegos: Torres, Conexión y Captura (IA contra IA e interactivos)
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

using Random
include("../../IALib/Vis.jl")   # Visualización (carga también Plots)

Random.seed!(2024)


## ═══ 1. MINIMAX Y PODA ALFA-BETA ═════════════════════════════════════════

#= Las reglas del juego se dan con un `JuegoGenerico` (fichero `JuegoGenerico.jl`,
   el mismo que usa MCTS). Para minimax basta crearlo con dos funciones:
     JuegoGenerico(hijos, evalua)
   - `hijos(nodo)`: vector con los estados sucesores de `nodo` (vacío si es terminal).
   - `evalua(nodo)`: puntuación del estado. Valores altos favorecen a MAX.
   Minimax solo usa los campos `g.hijos` y `g.evalua`. =#
include("../../IALib/JuegoGenerico.jl")

"""
    minimax(nodo, prof, jugadorMax, g)

Valor minimax de `nodo` explorando hasta `prof` niveles. `jugadorMax = true`
si en `nodo` le toca mover a MAX. Si se alcanza la profundidad límite o un
estado terminal (sin hijos), se usa la evaluación `g.evalua`.
"""
function minimax(nodo, prof, jugadorMax, g::JuegoGenerico)
    hijos = g.hijos(nodo)
    # Caso base: profundidad límite alcanzada o estado terminal
    if prof == 0 || isempty(hijos)
        return g.evalua(nodo)
    end

    if jugadorMax
        # MAX se queda con el MAYOR valor de sus hijos
        maxEval = -Inf
        for n in hijos
            maxEval = max(maxEval, minimax(n, prof - 1, false, g))
        end
        return maxEval
    else
        # MIN se queda con el MENOR valor de sus hijos
        minEval = Inf
        for n in hijos
            minEval = min(minEval, minimax(n, prof - 1, true, g))
        end
        return minEval
    end
end

"""
    minimax_alphabeta(nodo, prof, α, β, jugadorMax, g)

Igual que `minimax`, pero con poda alfa-beta: α es lo mínimo que MAX ya tiene
asegurado y β lo máximo que MIN ya tiene asegurado. Si α ≥ β, el resto de
hermanos no puede cambiar la decisión y se dejan de explorar (poda).
"""
function minimax_alphabeta(nodo, prof, α, β, jugadorMax, g::JuegoGenerico)
    hijos = g.hijos(nodo)
    if prof == 0 || isempty(hijos)
        return g.evalua(nodo)
    end

    if jugadorMax
        maxEval = -Inf
        for n in hijos
            eval_hijo = minimax_alphabeta(n, prof - 1, α, β, false, g)
            maxEval = max(maxEval, eval_hijo)
            α = max(α, eval_hijo)
            if β <= α
                break           # poda β: MIN nunca dejará llegar aquí
            end
        end
        return maxEval
    else
        minEval = Inf
        for n in hijos
            eval_hijo = minimax_alphabeta(n, prof - 1, α, β, true, g)
            minEval = min(minEval, eval_hijo)
            β = min(β, eval_hijo)
            if β <= α
                break           # poda α: MAX nunca dejará llegar aquí
            end
        end
        return minEval
    end
end

"""
    mejor_movimiento(estado, profundidad, es_max, juego) -> (mejor_hijo, valor)

El sucesor de `estado` con mejor valor minimax para quien mueve (MAX si
`es_max`), y ese valor. Devuelve `(nothing, evaluación)` si no hay movimientos.
"""
function mejor_movimiento(estado, profundidad, es_max, juego::JuegoGenerico)
    mejor_mov = nothing
    mejor_val = es_max ? -Inf : Inf
    for hijo in juego.hijos(estado)
        val = minimax(hijo, profundidad - 1, !es_max, juego)
        if mejor_mov === nothing || (es_max && val > mejor_val) || (!es_max && val < mejor_val)
            mejor_val = val
            mejor_mov = hijo
        end
    end
    return mejor_mov === nothing ? (nothing, juego.evalua(estado)) : (mejor_mov, mejor_val)
end

"""
    mejor_movimiento_alphabeta(estado, profundidad, es_max, juego) -> (mejor_hijo, valor)

Como `mejor_movimiento`, usando la poda alfa-beta (también entre los hijos
de la raíz: el mejor valor encontrado hasta ahora actualiza α o β).
"""
function mejor_movimiento_alphabeta(estado, profundidad, es_max, juego::JuegoGenerico)
    mejor_mov = nothing
    mejor_val = es_max ? -Inf : Inf
    α, β = -Inf, Inf
    for hijo in juego.hijos(estado)
        val = minimax_alphabeta(hijo, profundidad - 1, α, β, !es_max, juego)
        if mejor_mov === nothing || (es_max && val > mejor_val) || (!es_max && val < mejor_val)
            mejor_val = val
            mejor_mov = hijo
        end
        if es_max
            α = max(α, val)
        else
            β = min(β, val)
        end
    end
    return mejor_mov === nothing ? (nothing, juego.evalua(estado)) : (mejor_mov, mejor_val)
end

# Partida entre dos jugadores minimax (con poda), cada uno con su profundidad.
# `turno(estado)` dice quién mueve: 1 (MAX) o -1 (MIN).
# Devuelve la lista de estados de la partida (para dibujarla o animarla).
function partida_minimax(juego, estado, turno; prof_max = 3, prof_min = 3, max_jugadas = 100)
    estados = [estado]
    while !isempty(juego.hijos(estado)) && length(estados) <= max_jugadas
        es_max = turno(estado) == 1
        estado, _ = mejor_movimiento_alphabeta(estado, es_max ? prof_max : prof_min, es_max, juego)
        push!(estados, estado)
    end
    return estados
end


#============================================================================
2. NIM

Dos jugadores toman, por turnos, entre 1 y 3 piedras de un montón común.
Gana quien toma la ÚLTIMA piedra.

El estado TIENE que incluir a quién le toca: con solo el número de piedras,
al llegar a 0 no sabríamos quién ha ganado (y la evaluación no tendría
sentido para uno de los dos jugadores).

Teoría: quien recibe un múltiplo de 4 pierde (haga lo que haga, el rival
completa hasta 4). Así que la jugada óptima es dejar un múltiplo de 4.
============================================================================#

## ─── 2.1 Definición del juego ────────────────────────────────────────────

struct EstadoNim
    piedras::Int
    turno::Int          # 1 = MAX, -1 = MIN (quien mueve)
end

function hijos_nim(s::EstadoNim)
    return [EstadoNim(s.piedras - i, -s.turno) for i in 1:3 if s.piedras - i >= 0]
end

# Sin heurística: solo se evalúan los estados finales.
# Si no quedan piedras, el último en mover (el rival de quien tiene el turno)
# ha ganado: +1 si ha ganado MAX, -1 si ha ganado MIN.
function evalua_nim(s::EstadoNim)
    if s.piedras == 0
        return -s.turno
    end
    return 0            # posición no terminal: no sabemos (valor neutro)
end

nim = JuegoGenerico(hijos_nim, evalua_nim)

# El mejor movimiento para MAX con poda alfa-beta (como en el tema)
function mov_optimo_nim(s, prof)
    mejor_valor = -Inf
    mejor_mov = nothing
    α, β = -Inf, Inf
    for n in hijos_nim(s)
        valor = minimax_alphabeta(n, prof - 1, α, β, false, nim)
        if valor > mejor_valor
            mejor_valor = valor
            mejor_mov = n
        end
        α = max(α, valor)       # lo que MAX ya tiene asegurado en la raíz
    end
    return mejor_mov
end

mov_optimo_nim(EstadoNim(10, 1), 20)        # Teoría: dejar 8 piedras

## ─── 2.2 El árbol minimax de Nim con 5 piedras ───────────────────────────

#=
Cada nodo muestra las piedras que quedan y su valor minimax (+1 gana MAX,
-1 gana MIN). Los niveles alternan MAX (mueve el jugador 1) y MIN. Observa
cómo se propagan los valores desde las hojas: un nodo MAX toma el MAYOR de
sus hijos y un nodo MIN, el MENOR. La rama resaltada es la jugada óptima de
MAX (dejar 4 piedras) seguida de las mejores respuestas.
=#
valor_nim(s) = minimax(s, 20, s.turno == 1, nim)

# Rama óptima: en cada nivel, el hijo con el mejor valor para quien mueve
function rama_optima(s, juego, valor)
    rama = [s]
    while !isempty(juego.hijos(s))
        hijos = juego.hijos(s)
        s = s.turno == 1 ? argmax(valor, hijos) : argmin(valor, hijos)
        push!(rama, s)
    end
    return rama
end

nim_5 = EstadoNim(5, 1)
dibujar_arbol(nim_5, hijos_nim;
              etiqueta = s -> "$(s.piedras)\n$(s.turno == 1 ? "MAX" : "MIN")\nv=$(valor_nim(s))",
              color = s -> valor_nim(s) > 0 ? :palegreen : :lightsalmon,
              camino = rama_optima(nim_5, nim, valor_nim),
              etiqueta_arista = (p, h) -> "-$(p.piedras - h.piedras)",
              max_profundidad = 5, tam_texto = 7,
              titulo = "Minimax en Nim con 5 piedras (verde: gana MAX, rojo: gana MIN)")

## ─── 2.3 Una partida: minimax contra un jugador al azar ───────────────────

function partida_nim(piedras; prof = 20)
    s = EstadoNim(piedras, 1)
    println("Estado inicial: $(s.piedras) piedras")
    while s.piedras > 0
        if s.turno == 1
            s = mov_optimo_nim(s, prof)                 # Jugador 1: minimax
            println("Jugador 1 (minimax) deja $(s.piedras) piedras")
        else
            s = rand(hijos_nim(s))                      # Jugador 2: al azar
            println("Jugador 2 (azar)    deja $(s.piedras) piedras")
        end
    end
    println(s.turno == -1 ? "¡Gana el jugador 1!" : "¡Gana el jugador 2!")
end

partida_nim(10)

## ─── 2.4 Una heurística perfecta ────────────────────────────────────────

# Con la teoría de los múltiplos de 4 podemos evaluar CUALQUIER estado, y
# basta profundidad 1 para jugar perfectamente.
function evalua_nim_heuristica(s::EstadoNim)
    perdedor_quien_mueve = s.piedras % 4 == 0      # incluye s.piedras == 0
    return perdedor_quien_mueve ? -s.turno : s.turno
end

nim_h = JuegoGenerico(hijos_nim, evalua_nim_heuristica)
mejor_movimiento(EstadoNim(23, 1), 1, true, nim_h)    # Teoría: dejar 20


#============================================================================
3. TRES EN RAYA

Estado: el tablero (matriz 3×3 con 1 = X, -1 = O, 0 = vacía) y el turno.
Empieza X (MAX). La evaluación vale +10 si gana X, -10 si gana O y 0 en
otro caso (empate o partida sin terminar).
============================================================================#

## ─── 3.1 Definición del juego ────────────────────────────────────────────

struct EstadoTicTacToe
    tablero::Matrix{Int}  # 0=vacío, 1=X, -1=O
    turno::Int            # 1=X, -1=O
end

function hijos_tictactoe(estado::EstadoTicTacToe)
    movimientos = EstadoTicTacToe[]
    # Si el juego terminó, no hay hijos
    if juego_terminado(estado)
        return movimientos
    end
    # Generar todos los movimientos posibles
    for i in 1:3, j in 1:3
        if estado.tablero[i, j] == 0  # Casilla vacía
            nuevo_tablero = copy(estado.tablero)
            nuevo_tablero[i, j] = estado.turno
            push!(movimientos, EstadoTicTacToe(nuevo_tablero, -estado.turno))
        end
    end
    return movimientos
end

function evalua_tictactoe(estado::EstadoTicTacToe)
    t = estado.tablero
    # Las 8 líneas: 3 filas, 3 columnas y las 2 diagonales
    lineas = [[t[i, 1], t[i, 2], t[i, 3]] for i in 1:3]
    append!(lineas, [[t[1, j], t[2, j], t[3, j]] for j in 1:3])
    push!(lineas, [t[1, 1], t[2, 2], t[3, 3]], [t[1, 3], t[2, 2], t[3, 1]])
    for linea in lineas
        if sum(linea) == 3
            return 10       # X gana
        elseif sum(linea) == -3
            return -10      # O gana
        end
    end
    return 0                # Empate o juego en curso
end

function juego_terminado(estado::EstadoTicTacToe)
    return abs(evalua_tictactoe(estado)) > 0 || all(estado.tablero .!= 0)
end

tictactoe = JuegoGenerico(hijos_tictactoe, evalua_tictactoe)

# Dos estados son iguales si tienen el mismo tablero y el mismo turno.
# (Por defecto, Julia compararía si son la MISMA matriz en memoria; lo
# necesitamos para resaltar la rama óptima al dibujar el árbol.)
Base.:(==)(a::EstadoTicTacToe, b::EstadoTicTacToe) = a.tablero == b.tablero && a.turno == b.turno

turno_ttt(s::EstadoTicTacToe) = s.turno

## ─── 3.2 El ejemplo del tema ─────────────────────────────────────────────

# O amenaza con completar la fila 2: X tiene que tapar en (2, 3)
# (es el de la figura del árbol minimax del tema)
estado_ejemplo_tema = EstadoTicTacToe([1 -1 1; -1 -1 0; 0 1 0], 1)    # X mueve
s2, v2 = mejor_movimiento(estado_ejemplo_tema, 9, true, tictactoe)
s2_ab, v2_ab = mejor_movimiento_alphabeta(estado_ejemplo_tema, 9, true, tictactoe)
println("Minimax: valor $v2 · Alfa-beta: valor $v2_ab · mismo movimiento: $(s2.tablero == s2_ab.tablero)")

juntar(dibujar_tres_en_raya(estado_ejemplo_tema.tablero; titulo = "Estado actual (mueve X)"),
       dibujar_tres_en_raya(s2.tablero; resaltar = [Tuple(findfirst(s2.tablero .!= estado_ejemplo_tema.tablero))],
                            titulo = "Mejor movimiento (valor $v2)"))

## ─── 3.3 El árbol minimax completo de esa posición ──────────────────────

#=
Cada nodo muestra el tablero y su valor minimax. Verde: gana X (+10);
rojo: gana O (-10); amarillo: empate (0). La rama resaltada es la partida
que resulta si ambos juegan de forma óptima.
=#
valor_ttt(s) = minimax(s, 9, s.turno == 1, tictactoe)
ficha_ttt(v) = v == 1 ? "X" : v == -1 ? "O" : "·"
etiqueta_ttt(s) = texto_matriz(ficha_ttt.(s.tablero)) * "\nv=$(valor_ttt(s))"
color_ttt(s) = valor_ttt(s) > 0 ? :palegreen : valor_ttt(s) < 0 ? :lightsalmon : :lightyellow

dibujar_arbol(estado_ejemplo_tema, hijos_tictactoe;
              etiqueta = etiqueta_ttt, color = color_ttt,
              camino = rama_optima(estado_ejemplo_tema, tictactoe, valor_ttt),
              max_profundidad = 3, tam_texto = 7,
              titulo = "Árbol minimax (MAX = X): los valores suben desde las hojas")

## ─── 3.4 Desde el tablero vacío ─────────────────────────────────────────

# Minimax completo (profundidad 9) desde el tablero vacío: ~550 000 nodos.
# Con juego perfecto el tres en raya es empate (valor 0).
estado_vacio = EstadoTicTacToe(zeros(Int, 3, 3), 1)
@time resultado_mm = mejor_movimiento(estado_vacio, 9, true, tictactoe)
@time resultado_ab = mejor_movimiento_alphabeta(estado_vacio, 9, true, tictactoe)
println("Valor del tablero vacío: $(resultado_mm[2]) (minimax) / $(resultado_ab[2]) (alfa-beta)")

## ─── 3.5 Una partida perfecta, animada ──────────────────────────────────

partida_perfecta = partida_minimax(tictactoe, estado_vacio, turno_ttt; prof_max = 9, prof_min = 9)
animar([s.tablero for s in partida_perfecta], dibujar_tres_en_raya;
       archivo = "tres_en_raya_minimax.gif", fps = 1)

##
dibujar_secuencia([s.tablero for s in partida_perfecta], dibujar_tres_en_raya; columnas = 5)


#============================================================================
4. ¿CUÁNTO PODA ALFA-BETA?

Para contar los nodos que visita cada algoritmo, "espiamos" la función
`hijos` con `registrar_llamadas` (de Vis.jl): cada llamada corresponde a un
nodo visitado. Los algoritmos no se modifican en absoluto.
============================================================================#

## ─── 4.1 Nodos visitados por minimax y por alfa-beta ─────────────────────

estado_medio = EstadoTicTacToe([1 0 0; 0 -1 0; 0 0 0], 1)    # 7 casillas libres

hijos_reg_mm, visitados_mm = registrar_llamadas(hijos_tictactoe)
mejor_movimiento(estado_medio, 9, true, JuegoGenerico(hijos_reg_mm, evalua_tictactoe))

hijos_reg_ab, visitados_ab = registrar_llamadas(hijos_tictactoe)
mejor_movimiento_alphabeta(estado_medio, 9, true, JuegoGenerico(hijos_reg_ab, evalua_tictactoe))

println("Minimax:   $(length(visitados_mm)) nodos visitados")
println("Alfa-beta: $(length(visitados_ab)) nodos visitados")

## ─── 4.2 Nodos visitados según la profundidad ───────────────────────────

function nodos_visitados(algoritmo, estado, prof)
    hijos_reg, visitados = registrar_llamadas(hijos_tictactoe)
    algoritmo(estado, prof, true, JuegoGenerico(hijos_reg, evalua_tictactoe))
    return length(visitados)
end

profundidades = 1:7
dibujar_curvas(["Minimax" => [nodos_visitados(mejor_movimiento, estado_medio, d) for d in profundidades],
                "Alfa-beta" => [nodos_visitados(mejor_movimiento_alphabeta, estado_medio, d) for d in profundidades]];
               x = profundidades, escala_log = true, xlabel = "Profundidad de búsqueda",
               ylabel = "Nodos visitados (escala log)",
               titulo = "El coste crece exponencialmente; la poda lo reduce mucho")


#============================================================================
5. TRES EN RAYA: UNA HEURÍSTICA MEJORADA

Con profundidad limitada, la calidad del jugador depende de la evaluación de
los estados NO terminales. `evalua_tictactoe` solo distingue victoria,
derrota y "lo demás", así que a poca profundidad juega casi al azar.

`evalua_tictactoe_mejorada` puntúa además:
  - líneas abiertas con 1 o 2 fichas de un jugador (±10, ±100),
  - el centro (±30) y las esquinas (±20),
  - las "horquillas": jugadas que crean dos amenazas a la vez (±50).
============================================================================#

## ─── 5.1 Funciones auxiliares ───────────────────────────────────────────

function verificar_ganador(tablero)
    for linea in obtener_todas_las_lineas(tablero)
        if sum(linea) == 3
            return 1
        elseif sum(linea) == -3
            return -1
        end
    end
    return 0  # No hay ganador
end

tablero_lleno(tablero) = all(tablero .!= 0)

function obtener_todas_las_lineas(tablero)
    lineas = []
    for i in 1:3
        push!(lineas, tablero[i, :])             # Filas
    end
    for j in 1:3
        push!(lineas, tablero[:, j])             # Columnas
    end
    push!(lineas, [tablero[1, 1], tablero[2, 2], tablero[3, 3]])   # Diagonales
    push!(lineas, [tablero[1, 3], tablero[2, 2], tablero[3, 1]])
    return lineas
end

function evaluar_linea(linea)
    x_count = count(==(1), linea)
    o_count = count(==(-1), linea)
    # Si hay piezas de ambos jugadores, la línea está bloqueada
    if x_count > 0 && o_count > 0
        return 0
    end
    if x_count == 2
        return 100  # X puede ganar en esta línea
    elseif x_count == 1
        return 10   # X tiene potencial en esta línea
    elseif o_count == 2
        return -100 # O puede ganar en esta línea
    elseif o_count == 1
        return -10  # O tiene potencial en esta línea
    end
    return 0
end

# Número de casillas en las que `jugador` crearía dos amenazas a la vez
function contar_amenazas_horquilla(tablero, jugador)
    amenazas = 0
    for i in 1:3, j in 1:3
        if tablero[i, j] == 0
            temp_tablero = copy(tablero)
            temp_tablero[i, j] = jugador
            lineas_ganadoras = 0
            for linea in obtener_todas_las_lineas(temp_tablero)
                if count(==(jugador), linea) == 2 && count(==(-jugador), linea) == 0
                    lineas_ganadoras += 1
                end
            end
            if lineas_ganadoras >= 2
                amenazas += 1
            end
        end
    end
    return amenazas
end

## ─── 5.2 Las dos evaluaciones ───────────────────────────────────────────

function evalua_tictactoe_basica(estado::EstadoTicTacToe)
    return 10 * verificar_ganador(estado.tablero)
end

function evalua_tictactoe_mejorada(estado::EstadoTicTacToe)
    # Primero, las condiciones de victoria/derrota/empate
    g = verificar_ganador(estado.tablero)
    if g != 0
        return 1000 * g             # ±1000: gana X / gana O
    elseif tablero_lleno(estado.tablero)
        return 0                    # Empate
    end

    # Evaluación heurística para estados no terminales
    puntuacion = sum(evaluar_linea(linea) for linea in obtener_todas_las_lineas(estado.tablero))
    puntuacion += 30 * estado.tablero[2, 2]                                   # centro
    puntuacion += 20 * sum(estado.tablero[i, j] for (i, j) in ((1, 1), (1, 3), (3, 1), (3, 3)))
    puntuacion -= 50 * contar_amenazas_horquilla(estado.tablero, -1)
    puntuacion += 50 * contar_amenazas_horquilla(estado.tablero, 1)
    return puntuacion
end

tablero_ejemplo = [1  0  0;
                   0  1  0;
                   0  0 -1]
estado_ejemplo = EstadoTicTacToe(tablero_ejemplo, -1)
println("Evaluación básica:   ", evalua_tictactoe_basica(estado_ejemplo))
println("Evaluación mejorada: ", evalua_tictactoe_mejorada(estado_ejemplo))
dibujar_tres_en_raya(tablero_ejemplo; titulo = "Básica: 0 · Mejorada: $(evalua_tictactoe_mejorada(estado_ejemplo))")

## ─── 5.3 Partida: heurística mejorada (X) contra básica (O), profundidad 2 ─

tictactoe_basico = JuegoGenerico(hijos_tictactoe, evalua_tictactoe_basica)
tictactoe_mejorado = JuegoGenerico(hijos_tictactoe, evalua_tictactoe_mejorada)

# Cada jugador evalúa con SU heurística: el juego usado depende del turno
function partida_dos_heuristicas(juego_X, juego_O, prof)
    s = estado_vacio
    estados = [s]
    while !juego_terminado(s)
        juego = s.turno == 1 ? juego_X : juego_O
        s, _ = mejor_movimiento_alphabeta(s, prof, s.turno == 1, juego)
        push!(estados, s)
    end
    return estados
end

partida_heuristicas = partida_dos_heuristicas(tictactoe_mejorado, tictactoe_basico, 2)
dibujar_secuencia([s.tablero for s in partida_heuristicas], dibujar_tres_en_raya; columnas = 5)

# EJERCICIO: cambia los papeles (básica con X, mejorada con O) y prueba con
# profundidades 1, 2 y 3. ¿A partir de qué profundidad da igual la heurística?


#============================================================================
6. OTROS JUEGOS: TORRES, CONEXIÓN Y CAPTURA

Tres juegos más elaborados, con su función de evaluación heurística. Primero
los vemos jugar IA contra IA (con dibujos) y al final se definen las
versiones INTERACTIVAS para jugar contra la máquina desde el REPL.
============================================================================#

## ─── 6.1 Juego de las Torres ────────────────────────────────────────────

#=
Tablero 4×4. Cada jugador coloca 3 torres por turnos. Al final, cada casilla
vacía es territorio del jugador con la torre más cercana (distancia
Manhattan). Gana quien controla más territorio.
=#

struct EstadoTorres
    tablero::Matrix{Int}               # 0=vacío, 1=jugador 1, -1=jugador 2
    turno::Int                         # 1 o -1
    torres_restantes::Tuple{Int,Int}   # (torres_j1, torres_j2)
end

function hijos_torres(estado::EstadoTorres)
    movimientos = EstadoTorres[]
    torres_actuales = estado.turno == 1 ? estado.torres_restantes[1] : estado.torres_restantes[2]
    if torres_actuales <= 0
        return movimientos
    end
    for i in 1:4, j in 1:4
        if estado.tablero[i, j] == 0
            nuevo_tablero = copy(estado.tablero)
            nuevo_tablero[i, j] = estado.turno
            nuevas_torres = estado.turno == 1 ?
                (estado.torres_restantes[1] - 1, estado.torres_restantes[2]) :
                (estado.torres_restantes[1], estado.torres_restantes[2] - 1)
            push!(movimientos, EstadoTorres(nuevo_tablero, -estado.turno, nuevas_torres))
        end
    end
    return movimientos
end

function distancia_minima_torres(tablero, fila, col, jugador)
    min_dist = Inf
    for i in 1:4, j in 1:4
        if tablero[i, j] == jugador
            min_dist = min(min_dist, abs(i - fila) + abs(j - col))
        end
    end
    return min_dist
end

# Dueño de una casilla vacía: 1, -1 o 0 (empate de distancias)
function dueño_casilla(tablero, i, j)
    d1 = distancia_minima_torres(tablero, i, j, 1)
    d2 = distancia_minima_torres(tablero, i, j, -1)
    return d1 < d2 ? 1 : d2 < d1 ? -1 : 0
end

function calcular_territorio(tablero)
    territorio = sum(dueño_casilla(tablero, i, j) for i in 1:4, j in 1:4 if tablero[i, j] == 0; init = 0)
    return territorio * 5 + (count(==(1), tablero) - count(==(-1), tablero)) * 10
end

function evalua_torres(estado::EstadoTorres)
    if sum(estado.torres_restantes) == 0 || all(estado.tablero .!= 0)
        return calcular_territorio(estado.tablero)
    end
    puntuacion = (count(==(1), estado.tablero) - count(==(-1), estado.tablero)) * 10
    for (i, j) in [(1, 1), (1, 4), (4, 1), (4, 4)]        # esquinas
        puntuacion += 25 * estado.tablero[i, j]
    end
    for (i, j) in [(2, 2), (2, 3), (3, 2), (3, 3)]        # centro
        puntuacion += 15 * estado.tablero[i, j]
    end
    return puntuacion
end

# Dibujo: torres en color intenso y territorio de cada jugador en color claro
function dibujar_torres(estado::EstadoTorres; titulo = "")
    t = estado.tablero
    colores = [t[i, j] == 1 ? :royalblue : t[i, j] == -1 ? :crimson :
               (dueño_casilla(t, i, j) == 1 ? :lightblue : dueño_casilla(t, i, j) == -1 ? :mistyrose : :white)
               for i in 1:4, j in 1:4]
    return dibujar_tablero(t; color = colores, texto = v -> v == 0 ? "" : "T",
                           color_texto = v -> :white, titulo)
end

juego_torres = JuegoGenerico(hijos_torres, evalua_torres)
partida_torres = partida_minimax(juego_torres, EstadoTorres(zeros(Int, 4, 4), 1, (3, 3)), s -> s.turno;
                                 prof_max = 3, prof_min = 3)
println("Puntuación final (positiva: gana el jugador 1, azul): ", calcular_territorio(partida_torres[end].tablero))
dibujar_secuencia(partida_torres, dibujar_torres; columnas = 4)

## ─── 6.2 Juego de Conexión ──────────────────────────────────────────────

#=
Tablero n×n. El jugador 1 (negro) quiere unir el borde de ARRIBA con el de
ABAJO; el jugador 2 (blanco), el de la IZQUIERDA con el de la DERECHA, con
fichas adyacentes (en horizontal o vertical).
=#

struct EstadoConexion
    tablero::Matrix{Int}
    turno::Int
    tamaño::Int
end

function hijos_conexion(estado::EstadoConexion)
    movimientos = EstadoConexion[]
    if juego_terminado_conexion(estado)
        return movimientos
    end
    for i in 1:estado.tamaño, j in 1:estado.tamaño
        if estado.tablero[i, j] == 0
            nuevo_tablero = copy(estado.tablero)
            nuevo_tablero[i, j] = estado.turno
            push!(movimientos, EstadoConexion(nuevo_tablero, -estado.turno, estado.tamaño))
        end
    end
    return movimientos
end

function evalua_conexion(estado::EstadoConexion)
    if hay_conexion(estado.tablero, 1, estado.tamaño)
        return 1000
    elseif hay_conexion(estado.tablero, -1, estado.tamaño)
        return -1000
    end
    dist_j1 = distancia_conexion_minima(estado.tablero, 1, estado.tamaño)
    dist_j2 = distancia_conexion_minima(estado.tablero, -1, estado.tamaño)
    return (dist_j2 - dist_j1) * 10
end

# ¿Hay un camino de fichas de `jugador` entre sus dos bordes? (búsqueda en profundidad)
function hay_conexion(tablero, jugador, tamaño)
    visitado = zeros(Bool, tamaño, tamaño)
    for k in 1:tamaño
        # Jugador 1: desde la fila 1 hacia la última; jugador -1: desde la columna 1
        i, j = jugador == 1 ? (1, k) : (k, 1)
        direccion = jugador == 1 ? "vertical" : "horizontal"
        if tablero[i, j] == jugador && !visitado[i, j] &&
           dfs_conexion(tablero, i, j, jugador, visitado, tamaño, direccion)
            return true
        end
    end
    return false
end

function dfs_conexion(tablero, i, j, jugador, visitado, tamaño, direccion)
    if i < 1 || i > tamaño || j < 1 || j > tamaño || visitado[i, j] || tablero[i, j] != jugador
        return false
    end
    visitado[i, j] = true
    if (direccion == "vertical" && i == tamaño) || (direccion == "horizontal" && j == tamaño)
        return true
    end
    for (di, dj) in [(0, 1), (0, -1), (1, 0), (-1, 0)]
        if dfs_conexion(tablero, i + di, j + dj, jugador, visitado, tamaño, direccion)
            return true
        end
    end
    return false
end

# Heurística sencilla: menor separación entre fichas propias en bordes opuestos
function distancia_conexion_minima(tablero, jugador, tamaño)
    min_dist = tamaño
    for a in 1:tamaño, b in 1:tamaño
        inicio = jugador == 1 ? tablero[1, a] : tablero[a, 1]
        fin = jugador == 1 ? tablero[tamaño, b] : tablero[b, tamaño]
        if inicio == jugador && fin == jugador
            min_dist = min(min_dist, abs(a - b) + (tamaño - 1))
        end
    end
    return min_dist
end

function juego_terminado_conexion(estado)
    return hay_conexion(estado.tablero, 1, estado.tamaño) ||
           hay_conexion(estado.tablero, -1, estado.tamaño) ||
           all(estado.tablero .!= 0)
end

dibujar_conexion(s::EstadoConexion; titulo = "") =
    dibujar_tablero(s.tablero; color = v -> v == 1 ? :black : v == -1 ? :gray85 : :white,
                    texto = v -> "", titulo)

juego_conexion = JuegoGenerico(hijos_conexion, evalua_conexion)
partida_conexion = partida_minimax(juego_conexion, EstadoConexion(zeros(Int, 4, 4), 1, 4), s -> s.turno;
                                   prof_max = 3, prof_min = 2)
println(hay_conexion(partida_conexion[end].tablero, 1, 4) ? "Gana el jugador 1 (negro, arriba-abajo)" :
        hay_conexion(partida_conexion[end].tablero, -1, 4) ? "Gana el jugador 2 (gris, izquierda-derecha)" : "Empate")
dibujar_secuencia(partida_conexion, dibujar_conexion; columnas = 6)

## ─── 6.3 Juego de Captura ───────────────────────────────────────────────

#=
Tablero 5×5. Al colocar una pieza, las piezas enemigas que quedan encerradas
en línea recta entre ella y otra pieza propia se capturan (como en Reversi,
pero retirándolas del tablero). Se juegan como máximo 20 turnos.
=#

struct EstadoCaptura
    tablero::Matrix{Int}
    turno::Int
    piezas_capturadas::Tuple{Int,Int}
end

function hijos_captura(estado::EstadoCaptura)
    movimientos = EstadoCaptura[]
    for i in 1:5, j in 1:5
        if estado.tablero[i, j] == 0
            nuevo_tablero = copy(estado.tablero)
            nuevo_tablero[i, j] = estado.turno
            nuevas_capturas = procesar_capturas(nuevo_tablero, i, j, estado.turno, estado.piezas_capturadas)
            push!(movimientos, EstadoCaptura(nuevo_tablero, -estado.turno, nuevas_capturas))
        end
    end
    return movimientos
end

# Retira (modificando `tablero`) las piezas enemigas encerradas y devuelve las
# capturas acumuladas de cada jugador
function procesar_capturas(tablero, fila, col, jugador, capturas_actuales)
    capturas = [capturas_actuales[1], capturas_actuales[2]]
    for (di, dj) in [(0, 1), (0, -1), (1, 0), (-1, 0)]
        grupo_enemigo = []
        i, j = fila + di, col + dj
        while 1 <= i <= 5 && 1 <= j <= 5 && tablero[i, j] == -jugador
            push!(grupo_enemigo, (i, j))
            i, j = i + di, j + dj
        end
        if 1 <= i <= 5 && 1 <= j <= 5 && tablero[i, j] == jugador && !isempty(grupo_enemigo)
            for (gi, gj) in grupo_enemigo
                tablero[gi, gj] = 0
                capturas[jugador == 1 ? 1 : 2] += 1
            end
        end
    end
    return (capturas[1], capturas[2])
end

function evalua_captura(estado::EstadoCaptura)
    puntuacion = (estado.piezas_capturadas[1] - estado.piezas_capturadas[2]) * 100
    puntuacion += (count(==(1), estado.tablero) - count(==(-1), estado.tablero)) * 10
    puntuacion += 20 * estado.tablero[3, 3]            # centro
    return puntuacion
end

dibujar_captura(s::EstadoCaptura; titulo = "") =
    dibujar_tablero(s.tablero; color = v -> v == 1 ? :black : v == -1 ? :white : :burlywood1,
                    texto = v -> v == -1 ? "○" : "",
                    titulo = titulo == "" ? "Capturas: $(s.piezas_capturadas[1]) - $(s.piezas_capturadas[2])" : titulo)

juego_captura = JuegoGenerico(hijos_captura, evalua_captura)
partida_captura = partida_minimax(juego_captura, EstadoCaptura(zeros(Int, 5, 5), 1, (0, 0)), s -> s.turno;
                                  prof_max = 2, prof_min = 2, max_jugadas = 12)
dibujar_secuencia(partida_captura, dibujar_captura; columnas = 5)

## ─── 6.4 (INTERACTIVO) Jugar contra la máquina ──────────────────────────

#=
Esta celda solo DEFINE las funciones (piden datos por teclado). Para jugar,
ejecuta en el REPL una de estas líneas:

    jugar_torres()
    jugar_conexion()
    jugar_captura()
    menu_principal()
=#

# Lee un entero dentro de `rango`, insistiendo hasta que la entrada sea válida
function leer_entero(mensaje, rango)
    while true
        print(mensaje)
        valor = tryparse(Int, strip(readline()))
        if valor !== nothing && valor in rango
            return valor
        end
        println("❌ Introduce un número entre $(first(rango)) y $(last(rango)).")
    end
end

# Profundidad según la dificultad elegida
leer_profundidad() = [2, 3, 4][leer_entero("Dificultad: 1. Fácil · 2. Medio · 3. Difícil (1-3): ", 1:3)]

# Jugador humano: 1 → 1 (empieza), 2 → -1
leer_jugador_humano() = leer_entero("¿Quieres ser el jugador 1 o el 2? ", 1:2) == 1 ? 1 : -1

function jugar_torres()
    println("🏰 JUEGO DE LAS TORRES: coloca 3 torres; controlas las casillas más cercanas a ellas")
    estado = EstadoTorres(zeros(Int, 4, 4), 1, (3, 3))
    profundidad = leer_profundidad()
    jugador_humano = leer_jugador_humano()

    while sum(estado.torres_restantes) > 0 && !all(estado.tablero .!= 0)
        display(dibujar_torres(estado; titulo = "Turno del jugador $(estado.turno == 1 ? 1 : 2)"))
        if estado.turno == jugador_humano
            fila = leer_entero("Fila (1-4): ", 1:4)
            col = leer_entero("Columna (1-4): ", 1:4)
            if estado.tablero[fila, col] != 0
                println("❌ Casilla ocupada. Intenta de nuevo.")
                continue
            end
            nuevo_tablero = copy(estado.tablero)
            nuevo_tablero[fila, col] = estado.turno
            nuevas_torres = estado.turno == 1 ?
                (estado.torres_restantes[1] - 1, estado.torres_restantes[2]) :
                (estado.torres_restantes[1], estado.torres_restantes[2] - 1)
            estado = EstadoTorres(nuevo_tablero, -estado.turno, nuevas_torres)
        else
            estado, valor = mejor_movimiento_alphabeta(estado, profundidad, estado.turno == 1, juego_torres)
            println("🤖 La IA coloca una torre (evaluación: $valor)")
        end
    end

    puntuacion_final = calcular_territorio(estado.tablero)
    display(dibujar_torres(estado; titulo = "Final: $puntuacion_final"))
    println(puntuacion_final > 0 ? "¡Gana el jugador 1!" : puntuacion_final < 0 ? "¡Gana el jugador 2!" : "¡Empate!")
end

function jugar_conexion()
    println("🔗 JUEGO DE CONEXIÓN: J1 (negro) une arriba-abajo; J2 (gris) une izquierda-derecha")
    tamaño = leer_entero("Tamaño del tablero (4-6): ", 4:6)
    estado = EstadoConexion(zeros(Int, tamaño, tamaño), 1, tamaño)
    profundidad = leer_profundidad()
    jugador_humano = leer_jugador_humano()

    while !juego_terminado_conexion(estado)
        display(dibujar_conexion(estado; titulo = "Turno del jugador $(estado.turno == 1 ? 1 : 2)"))
        if estado.turno == jugador_humano
            fila = leer_entero("Fila (1-$tamaño): ", 1:tamaño)
            col = leer_entero("Columna (1-$tamaño): ", 1:tamaño)
            if estado.tablero[fila, col] != 0
                println("❌ Casilla ocupada. Intenta de nuevo.")
                continue
            end
            nuevo_tablero = copy(estado.tablero)
            nuevo_tablero[fila, col] = estado.turno
            estado = EstadoConexion(nuevo_tablero, -estado.turno, tamaño)
        else
            estado, valor = mejor_movimiento_alphabeta(estado, profundidad, estado.turno == 1, juego_conexion)
            println("🤖 La IA juega (evaluación: $valor)")
        end
    end

    display(dibujar_conexion(estado; titulo = "Final"))
    if hay_conexion(estado.tablero, 1, tamaño)
        println("¡Gana el jugador 1!")
    elseif hay_conexion(estado.tablero, -1, tamaño)
        println("¡Gana el jugador 2!")
    else
        println("¡Empate!")
    end
end

function jugar_captura()
    println("⚔️ JUEGO DE CAPTURA: encierra piezas enemigas entre dos tuyas para capturarlas")
    estado = EstadoCaptura(zeros(Int, 5, 5), 1, (0, 0))
    profundidad = leer_profundidad()
    jugador_humano = leer_jugador_humano()

    turnos = 0
    max_turnos = 20  # Límite para evitar juegos infinitos
    while turnos < max_turnos && !all(estado.tablero .!= 0)
        display(dibujar_captura(estado))
        if estado.turno == jugador_humano
            fila = leer_entero("Fila (1-5): ", 1:5)
            col = leer_entero("Columna (1-5): ", 1:5)
            if estado.tablero[fila, col] != 0
                println("❌ Casilla ocupada. Intenta de nuevo.")
                continue
            end
            nuevo_tablero = copy(estado.tablero)
            nuevo_tablero[fila, col] = estado.turno
            nuevas_capturas = procesar_capturas(nuevo_tablero, fila, col, estado.turno, estado.piezas_capturadas)
            estado = EstadoCaptura(nuevo_tablero, -estado.turno, nuevas_capturas)
        else
            estado, valor = mejor_movimiento_alphabeta(estado, profundidad, estado.turno == 1, juego_captura)
            println("🤖 La IA juega (evaluación: $valor)")
        end
        turnos += 1
    end

    puntuacion_final = evalua_captura(estado)
    display(dibujar_captura(estado; titulo = "Final: $puntuacion_final"))
    println(puntuacion_final > 0 ? "¡Gana el jugador 1!" : puntuacion_final < 0 ? "¡Gana el jugador 2!" : "¡Empate!")
end

function menu_principal()
    juegos = [("🏰 Juego de las Torres", jugar_torres),
              ("🔗 Juego de Conexión", jugar_conexion),
              ("⚔️ Juego de Captura", jugar_captura)]
    while true
        println("\n", "="^50, "\n🎮 JUEGOS CON MINIMAX 🎮\n", "="^50)
        for (k, (nombre, _)) in enumerate(juegos)
            println("$k. $nombre")
        end
        println("4. 🚪 Salir")
        opcion = leer_entero("Selecciona un juego (1-4): ", 1:4)
        if opcion == 4
            println("¡Gracias por jugar! 👋")
            break
        end
        juegos[opcion][2]()
    end
end
