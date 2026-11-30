#============================================================================

Incertidumbre.jl — Monte Carlo Tree Search (MCTS) en juegos y problemas con azar

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.
  - MCTS es aleatorio: si cambias la semilla (celda 0) los números cambian algo,
    pero las conclusiones deberían mantenerse.

La librería del tema, `MCTS.jl`, implementa MCTS con la estrategia UCT. Para
usarla basta describir el juego (o problema) con un `JuegoGenerico`
(`JuegoGenerico.jl`, la misma estructura que usa minimax) dando cuatro funciones:

    JuegoGenerico(acc_disponibles,  # s   -> colección de acciones aplicables a `s`
                  aplica_acc,       # s,a -> estado resultante de aplicar `a` a `s`
                  es_terminal,      # s   -> true/false decide si `s` es terminal
                  resultado)        # s,p -> Ganancia (en [0,1]) de `p` en el estado `s`

y llamar a `mcts(s0, juego, n_iteraciones, jugador)`, que devuelve el mejor
estado siguiente (o `mcts_accion`, que devuelve la mejor acción).

En los juegos de DOS jugadores el estado debe permitir saber a quién le toca
(contando fichas o guardando el turno), y MCTS alterna el punto de vista en
la retropropagación. En los problemas de UN SOLO agente se usa
`adversario = false`.

Para VER lo que hace MCTS usamos `Vis.jl` (tableros, árbol de MCTS, curvas
de convergencia y animaciones de partidas completas).

ÍNDICE
  0. Preparación
  1. Nim (misère): el árbol de MCTS y la convergencia de las estimaciones
  2. Tres en raya: jugadas tácticas, árbol y partida completa
  3. Conecta-4
  4. Gomoku (5 en línea)
  5. Desastre climático (un solo agente)
  6. Subasta ciega (un solo agente con azar)
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

using Random, Printf, Statistics
include("../../IALib/MCTS.jl")  # Algoritmo MCTS (UCT)
include("../../IALib/Vis.jl")   # Visualización (carga también Plots)

Random.seed!(2024)           # Semilla fija: resultados reproducibles

#=
Dos utilidades que usaremos con todos los juegos:

- `jugar_partida`: enfrenta a dos jugadores MCTS (cada uno con su número de
  iteraciones, que es su "tiempo para pensar") y devuelve la lista de estados
  de la partida, lista para dibujar o animar.
- `hijos_por_visitas`: los hijos de un nodo del árbol de MCTS, ordenados de
  más a menos visitados. Con ella dibujamos solo la parte más explorada del
  árbol (`max_hijos`), que es la que decide el movimiento.
=#

# quien_mueve: función estado -> jugador (1 o 2) al que le toca mover
function jugar_partida(juego, s0, quien_mueve; iteraciones_j1 = 1000, iteraciones_j2 = 1000)
    estados = [s0]
    s = s0
    while !juego.es_terminal(s)
        p = quien_mueve(s)
        iteraciones = p == 1 ? iteraciones_j1 : iteraciones_j2
        s = mcts(s, juego, iteraciones, p)
        push!(estados, s)
    end
    return estados
end

hijos_por_visitas(n) = sort(n.hijos, by = h -> -h.visitas)

# Texto de un nodo del árbol: visitas N y recompensa media Q/N
texto_estadisticas(n) = "N=$(n.visitas)\nQ/N=$(round(valor_medio(n), digits = 2))"


#============================================================================
1. JUEGO DE NIM (versión misère)

REGLAS:
  • Hay varias pilas de fichas. Dos jugadores alternan quitando fichas.
  • En cada turno se quitan las que se quiera (al menos 1) de UNA sola pila.
  • Quien TOMA LA ÚLTIMA FICHA PIERDE.

ESTADO: (pilas, turno), donde `pilas` es un vector con las fichas de cada
pila y `turno` el jugador (1 o 2) al que le toca mover. El turno TIENE que
estar en el estado: sin él, al llegar a las pilas vacías no sabríamos quién
ha ganado.

ACCIÓN: (i, q) = quitar q fichas de la pila i.

La función `resultado` es "agnóstica": solo dice quién gana al final, sin
ninguna estrategia codificada. MCTS tiene que descubrir la estrategia
jugando partidas al azar.
============================================================================#

## ─── 1.1 Definición del juego ────────────────────────────────────────────

function crear_juego_nim()
    return JuegoGenerico(
        # Acciones disponibles: quitar 1..pilas[i] fichas de cualquier pila no vacía
        s -> begin
            pilas, turno = s
            return [(i, q) for i in 1:length(pilas) for q in 1:pilas[i]]
        end,

        # Aplicar acción: restar fichas de la pila y pasar el turno al otro jugador
        (s, a) -> begin
            pilas, turno = s
            i, q = a
            nuevas = copy(pilas)
            nuevas[i] -= q
            return (nuevas, 3 - turno)      # 3 - 1 = 2 y 3 - 2 = 1
        end,

        # Terminal: todas las pilas están vacías
        s -> all(p == 0 for p in s[1]),

        # Resultado: en el estado final, el que acaba de mover tomó la última
        # ficha y PIERDE, así que gana el jugador al que le tocaría mover ahora.
        (s, p) -> begin
            pilas, turno = s
            return p == turno ? 1.0 : 0.0
        end
    )
end

juego_nim = crear_juego_nim()

# Dibujo de un estado: una fila por pila, una casilla marrón por ficha
function dibujar_nim(s; titulo = "")
    pilas, turno = s
    M = [k <= pilas[i] ? 1 : 0 for i in 1:length(pilas), k in 1:max(maximum(pilas), 1)]
    titulo = titulo == "" ? "Pilas $(pilas) · mueve J$(turno)" : titulo
    return dibujar_tablero(M; color = v -> v == 1 ? :saddlebrown : :white, texto = v -> "",
                           titulo)
end

dibujar_nim(([3, 5, 4], 1))

## ─── 1.2 Un caso pequeño: [2, 0, 0] ──────────────────────────────────────

# Con 2 fichas en una pila, lo correcto es quitar 1: el rival se ve obligado
# a tomar la última. Basta con muy pocas iteraciones para descubrirlo.
nim_estado_1 = ([2, 0, 0], 1)
mejor_nim_1 = mcts(nim_estado_1, juego_nim, 50, 1)

## ─── 1.3 El árbol que construye MCTS ─────────────────────────────────────

#=
Dibujamos el árbol de estadísticas para un caso algo mayor, [2, 3, 0]. Cada
nodo muestra sus visitas N y su recompensa media Q/N VISTA POR QUIEN ELIGIÓ
ese movimiento (en el nivel 1, el jugador 1; en el nivel 2, el jugador 2...).

  - El tamaño del nodo crece con las visitas: UCB1 concentra las visitas en
    los movimientos que parecen mejores (explotación) sin abandonar del todo
    los demás (exploración).
  - El color va de rojo (Q/N bajo) a verde (Q/N alto).
  - El texto de las aristas es la acción (pila, fichas quitadas).
=#
raiz_nim = mcts_arbol(([2, 3, 0], 1), juego_nim, 400, 1)

# El movimiento elegido es el hijo más visitado de la raíz:
println("MCTS elige: ", mejor_hijo(raiz_nim).accion)    # Teoría: (2, 1), que deja [2, 2, 0]

# EJERCICIO: comprueba a mano que [2, 2, 0] es perdedora para quien mueve
# (haga lo que haga, el rival puede "copiar" su jugada en la otra pila).

dibujar_arbol(raiz_nim, hijos_por_visitas;
              etiqueta = texto_estadisticas,
              color = n -> valor_medio(n),
              tam_nodo = n -> 12 + 25 * sqrt(n.visitas / raiz_nim.visitas),
              etiqueta_arista = (padre, hijo) -> string(hijo.accion),
              max_profundidad = 2, max_hijos = 4, tam_texto = 7,
              titulo = "MCTS en Nim [2,3,0]: 400 iteraciones (hijos ordenados por visitas)")

## ─── 1.4 Un caso grande: [3, 5, 4] ───────────────────────────────────────

#=
Para Nim se conoce la estrategia óptima (con la suma XOR de las pilas). En
[3, 5, 4] el único movimiento ganador es quitar 2 fichas de la primera pila,
dejando [1, 5, 4]. ¿Lo descubre MCTS sin saber nada de XOR?

Sí, pero necesita MUCHAS iteraciones: con 10 000 casi nunca acierta y con
200 000 acierta casi siempre (tarda menos de un segundo). Las partidas al azar
son una estimación muy ruidosa del valor de un movimiento en Nim, porque un
solo error en la simulación cambia el ganador.
=#
nim_estado_2 = ([3, 5, 4], 1)
mejor_nim_2 = mcts(nim_estado_2, juego_nim, 200_000, 1)
println("MCTS juega: $(nim_estado_2[1]) → $(mejor_nim_2[1])   (teoría: [1, 5, 4])")

## ─── 1.5 Convergencia: las estimaciones mejoran con las iteraciones ───────

#=
MCTS es un algoritmo "anytime": se puede parar en cualquier momento y dar la
mejor decisión encontrada hasta entonces. Para verlo, hacemos las
iteraciones a mano con `iteracion_mcts!` y cada 100 iteraciones apuntamos la
recompensa media Q/N de cada movimiento de la raíz.
=#
function evolucion_mcts(s0, juego, n_iter, jugador; cada = 100, adversario = true)
    raiz = Nodo(s0)
    historia = Dict()                  # accion => vector de Q/N a lo largo del tiempo
    marcas = Int[]
    for k in 1:n_iter
        iteracion_mcts!(raiz, juego, jugador; adversario)
        if k % cada == 0
            push!(marcas, k)
            for h in raiz.hijos
                push!(get!(historia, h.accion, Float64[]), valor_medio(h))
            end
        end
    end
    return raiz, marcas, historia
end

raiz_nim2, marcas_nim, historia_nim = evolucion_mcts(nim_estado_2, juego_nim, 200_000, 1; cada = 2000)

# Dibujamos los 5 movimientos más visitados al final
mas_visitados = [h.accion for h in hijos_por_visitas(raiz_nim2)[1:5]]
dibujar_curvas(["quitar $(a[2]) de pila $(a[1])" => historia_nim[a] for a in mas_visitados];
               x = marcas_nim, xlabel = "Iteraciones de MCTS", ylabel = "Recompensa media Q/N",
               titulo = "Nim [3,5,4]: estimación de cada movimiento")

# Al principio todas las estimaciones rondan 0.5; poco a poco UCB1 concentra
# las visitas en "quitar 2 de pila 1" y su estimación sube hacia 1 (con juego
# perfecto, ese movimiento gana siempre).
# EJERCICIO: repite con 20 000 iteraciones en total. ¿Sigue eligiendo [1, 5, 4]?


#============================================================================
2. TRES EN RAYA

Estado: vector de 9 casillas por filas (0 = vacía, 1 = X, 2 = O).
Acción: índice (1..9) de la casilla en la que se juega.
Empieza X, así que le toca a X si hay tantas X como O, y a O en otro caso.

ERROR TÍPICO: poner siempre la ficha del jugador 1. Entonces los dos
"jugadores" ponen X, el juego deja de ser un juego con adversario, y MCTS
aprende que cualquier jugada lleva a ganar: sus decisiones no significan nada.
============================================================================#

## ─── 2.1 Definición del juego ────────────────────────────────────────────

# (tupla de tuplas constante: se puede volver a ejecutar la celda sin avisos)
const LINEAS_3R = ((1, 2, 3), (4, 5, 6), (7, 8, 9),     # filas
                   (1, 4, 7), (2, 5, 8), (3, 6, 9),     # columnas
                   (1, 5, 9), (3, 5, 7))                # diagonales

# Jugador al que le toca mover
turno_3r(s) = count(==(1), s) == count(==(2), s) ? 1 : 2

# Ganador del tablero (1, 2) o 0 si no hay
function ganador_3r(s)
    for linea in LINEAS_3R
        if s[linea[1]] != 0 && s[linea[1]] == s[linea[2]] == s[linea[3]]
            return s[linea[1]]
        end
    end
    return 0
end

function crear_juego_tres_en_raya()
    return JuegoGenerico(
        # Acciones: jugar en cualquier casilla vacía
        s -> findall(==(0), s),

        # Aplicar acción: poner la ficha DEL JUGADOR AL QUE LE TOCA
        (s, a) -> begin
            s_nuevo = copy(s)
            s_nuevo[a] = turno_3r(s)
            return s_nuevo
        end,

        # Terminal: hay ganador o el tablero está lleno
        s -> ganador_3r(s) != 0 || all(s .!= 0),

        # Resultado para el jugador p: 1 si gana, 0 si pierde, 0.5 si empate
        (s, p) -> begin
            g = ganador_3r(s)
            return g == 0 ? 0.5 : (g == p ? 1.0 : 0.0)
        end
    )
end

juego_3r = crear_juego_tres_en_raya()

## ─── 2.2 Jugadas tácticas ───────────────────────────────────────────────

# a) Le toca a X y puede ganar en la casilla 3
tactica_ganar = [1, 1, 0,
                 2, 2, 0,
                 0, 0, 0]
jugada_ganar = mcts(tactica_ganar, juego_3r, 2000, turno_3r(tactica_ganar))
casilla_ganar = findfirst(tactica_ganar .!= jugada_ganar)
juntar(dibujar_tres_en_raya(tactica_ganar; titulo = "Antes (mueve X)"),
       dibujar_tres_en_raya(jugada_ganar; resaltar = [(cld(casilla_ganar, 3), mod1(casilla_ganar, 3))],
                            titulo = "MCTS juega en $casilla_ganar"))

## ─── 2.3 Defender: le toca a O y tiene que tapar ────────────────────────

tactica_tapar = [1, 1, 0,
                 0, 2, 0,
                 0, 0, 0]
jugada_tapar = mcts(tactica_tapar, juego_3r, 2000, turno_3r(tactica_tapar))
casilla_tapar = findfirst(tactica_tapar .!= jugada_tapar)
juntar(dibujar_tres_en_raya(tactica_tapar; titulo = "Antes (mueve O)"),
       dibujar_tres_en_raya(jugada_tapar; resaltar = [(cld(casilla_tapar, 3), mod1(casilla_tapar, 3))],
                            titulo = "MCTS juega en $casilla_tapar"))

## ─── 2.4 El árbol de MCTS en la posición defensiva ──────────────────────

#=
Fíjate en el nivel 2 (respuestas de X): para las jugadas de O que NO tapan,
X encuentra enseguida la casilla 3 y gana, así que esas ramas acaban con una
recompensa media baja para O y UCB1 deja de visitarlas.
=#
raiz_3r = mcts_arbol(tactica_tapar, juego_3r, 2000, 2)
dibujar_arbol(raiz_3r, hijos_por_visitas;
              etiqueta = texto_estadisticas,
              color = n -> valor_medio(n),
              tam_nodo = n -> 12 + 25 * sqrt(n.visitas / raiz_3r.visitas),
              etiqueta_arista = (padre, hijo) -> "c$(hijo.accion)",
              max_profundidad = 2, max_hijos = 4, tam_texto = 7,
              titulo = "Árbol MCTS (mueve O): casilla jugada en cada arista")

## ─── 2.5 Convergencia en la posición defensiva ──────────────────────────

raiz_3r_b, marcas_3r, historia_3r = evolucion_mcts(tactica_tapar, juego_3r, 2000, 2; cada = 20)
dibujar_curvas(["casilla $a" => historia_3r[a] for a in sort(collect(keys(historia_3r)))];
               x = marcas_3r, xlabel = "Iteraciones de MCTS", ylabel = "Recompensa media Q/N (para O)",
               titulo = "Tres en raya: estimación de cada jugada de O")

## ─── 2.6 Una partida completa: MCTS contra MCTS ─────────────────────────

# Con suficientes iteraciones, ambos juegan bien y el resultado debe ser empate.
partida_3r = jugar_partida(juego_3r, zeros(Int, 9), turno_3r;
                           iteraciones_j1 = 2000, iteraciones_j2 = 2000)
ganador_partida = ganador_3r(partida_3r[end])
println(ganador_partida == 1 ? "Gana X" : ganador_partida == 2 ? "Gana O" : "Empate")
dibujar_secuencia(partida_3r, dibujar_tres_en_raya; columnas = 5)

## ─── 2.7 La misma partida, animada ──────────────────────────────────────

animar(partida_3r, dibujar_tres_en_raya; archivo = "tres_en_raya_mcts.gif", fps = 1)

## ─── 2.8 Un jugador débil contra uno fuerte ─────────────────────────────

# X piensa solo 20 iteraciones; O, 2000. ¿Quién gana normalmente?
partida_3r_b = jugar_partida(juego_3r, zeros(Int, 9), turno_3r;
                             iteraciones_j1 = 20, iteraciones_j2 = 2000)
dibujar_secuencia(partida_3r_b, dibujar_tres_en_raya; columnas = 5)

## ─── 2.9 (INTERACTIVO) Juega tú contra MCTS ─────────────────────────────

#=
Esta celda solo DEFINE la función. Para jugar, ejecuta en el REPL:

    jugar_contra_mcts(2000)

Tú eres X (empiezas) y la máquina, O. Las casillas se numeran por filas:
    1 2 3
    4 5 6
    7 8 9
=#
function jugar_contra_mcts(iteraciones = 2000)
    s = zeros(Int, 9)
    display(dibujar_tres_en_raya(s; titulo = "Tu turno (X)"))
    while !juego_3r.es_terminal(s)
        if turno_3r(s) == 1
            print("Elige una casilla libre (1-9): ")
            a = tryparse(Int, readline())
            if a === nothing || !(1 <= a <= 9) || s[a] != 0
                println("   Casilla no válida, prueba otra vez.")
                continue
            end
            s = juego_3r.aplica_acc(s, a)
        else
            s = mcts(s, juego_3r, iteraciones, 2)
        end
        display(dibujar_tres_en_raya(s))
    end
    g = ganador_3r(s)
    println(g == 1 ? "¡Has ganado!" : g == 2 ? "La máquina ha ganado." : "¡Empate!")
end


#============================================================================
3. CUATRO EN LÍNEA (Conecta-4)

Tablero de 6 filas y 7 columnas (0 = vacío, 1 = rojo, 2 = amarillo). La fila
1 es la de ARRIBA y la 6 la de ABAJO (como se dibuja la matriz): las fichas
caen hasta la fila vacía más baja. Una columna está disponible mientras su
casilla de ARRIBA (fila 1) esté vacía.

Acción: número de columna (1..7). Gana quien alinea 4 fichas.
============================================================================#

## ─── 3.1 Definición del juego ────────────────────────────────────────────

turno_c4(s) = count(==(1), s) == count(==(2), s) ? 1 : 2

# Ganador (1 o 2) del tablero, o 0 si no hay
function ganador_c4(s)
    filas, cols = size(s)
    direcciones = [(0, 1), (1, 0), (1, 1), (-1, 1)]   # →, ↓, ↘, ↗
    for f in 1:filas, c in 1:cols
        jugador = s[f, c]
        jugador == 0 && continue
        for (df, dc) in direcciones
            ff, cc = f + 3df, c + 3dc            # casilla final de la línea de 4
            if 1 <= ff <= filas && 1 <= cc <= cols &&
               all(s[f + k * df, c + k * dc] == jugador for k in 1:3)
                return jugador
            end
        end
    end
    return 0
end

function crear_juego_conecta4()
    return JuegoGenerico(
        # Acciones: columnas cuya casilla superior (fila 1) está vacía
        s -> [col for col in 1:size(s, 2) if s[1, col] == 0],

        # Aplicar acción: la ficha del jugador que mueve cae a la fila vacía más baja
        (s, col) -> begin
            s_nuevo = copy(s)
            for fila in size(s, 1):-1:1
                if s_nuevo[fila, col] == 0
                    s_nuevo[fila, col] = turno_c4(s)
                    break
                end
            end
            return s_nuevo
        end,

        # Terminal: hay ganador o el tablero está lleno
        s -> ganador_c4(s) != 0 || all(s .!= 0),

        # Resultado para el jugador p
        (s, p) -> begin
            g = ganador_c4(s)
            return g == 0 ? 0.5 : (g == p ? 1.0 : 0.0)
        end
    )
end

juego_c4 = crear_juego_conecta4()

function dibujar_conecta4(s; titulo = "", resaltar = [])
    return dibujar_tablero(s; color = v -> v == 1 ? :red : v == 2 ? :gold : :white,
                           texto = v -> "", resaltar, color_resaltado = :limegreen, titulo)
end

# Casilla (fila, columna) en la que se diferencian dos tableros
casilla_cambiada(antes, despues) = Tuple(findfirst(antes .!= despues))

## ─── 3.2 Jugada táctica: rojo gana en la columna 4 ──────────────────────

c4_tactico = zeros(Int, 6, 7)
c4_tactico[6, 1:3] .= 1          # tres rojas abajo a la izquierda
c4_tactico[5, 1:3] .= 2          # tres amarillas encima
jugada_c4 = mcts(c4_tactico, juego_c4, 2000, turno_c4(c4_tactico))
juntar(dibujar_conecta4(c4_tactico; titulo = "Antes (mueve rojo)"),
       dibujar_conecta4(jugada_c4; resaltar = [casilla_cambiada(c4_tactico, jugada_c4)],
                        titulo = "MCTS juega"))

## ─── 3.3 Una partida: MCTS fuerte (rojo) contra MCTS débil (amarillo) ────

# (tarda unos segundos: cada jugada del rojo son 1000 partidas simuladas)
partida_c4 = jugar_partida(juego_c4, zeros(Int, 6, 7), turno_c4;
                           iteraciones_j1 = 1000, iteraciones_j2 = 50)
ganador_partida = ganador_c4(partida_c4[end])
println(ganador_partida == 1 ? "Gana rojo" : ganador_partida == 2 ? "Gana amarillo" : "Empate",
        " en $(length(partida_c4) - 1) jugadas")
dibujar_conecta4(partida_c4[end]; titulo = "Posición final")

## ─── 3.4 La partida, animada ────────────────────────────────────────────

animar(partida_c4, dibujar_conecta4; archivo = "conecta4_mcts.gif", fps = 2)


#============================================================================
4. GOMOKU (5 EN LÍNEA)

Gomoku se juega en una cuadrícula NxN (aquí 9x9). Dos jugadores colocan
fichas por turnos en CUALQUIER casilla vacía (sin gravedad, a diferencia de
Conecta-4). Gana quien forma una línea de 5 fichas seguidas, en horizontal,
vertical o diagonal.

INTERÉS PARA MCTS:
  • El factor de ramificación es grande (81 jugadas al principio frente a 7
    en Conecta-4): con el mismo número de iteraciones, cada jugada recibe muy
    pocas visitas. Es un buen ejemplo para ver cómo se degrada MCTS puro
    cuando el espacio crece, y por qué en la práctica se combina con
    heurísticas o con redes neuronales (como hizo AlphaGo en el Go).
  • Permite comparar tamaños (5x5, 9x9, 15x15) con el mismo código.

  ┌──────────────────┬───────────────┬─────────────┬──────────────────┐
  │ Aspecto          │ Conecta-4     │ Gomoku 9x9  │ Gomoku 19x19     │
  ├──────────────────┼───────────────┼─────────────┼──────────────────┤
  │ Casillas         │ 42            │ 81          │ 361              │
  │ Línea ganadora   │ 4             │ 5           │ 5                │
  │ Jugadas posibles │ ≤ 7           │ ≤ 81        │ ≤ 361            │
  │ MCTS puro        │ Bueno         │ Aceptable   │ Muy lento        │
  └──────────────────┴───────────────┴─────────────┴──────────────────┘
============================================================================#

## ─── 4.1 Definición del juego ────────────────────────────────────────────

turno_gomoku(s) = count(==(1), s) == count(==(2), s) ? 1 : 2

# ¿Tiene `jugador` una línea de 5 en el tablero?
function gomoku_hay_ganador(estado, jugador)
    n = size(estado, 1)
    direcciones = [(0, 1), (1, 0), (1, 1), (-1, 1)]   # →, ↓, ↘, ↗
    for f in 1:n, c in 1:n
        estado[f, c] == jugador || continue
        for (df, dc) in direcciones
            ff, cc = f + 4df, c + 4dc            # casilla final de la línea de 5
            if 1 <= ff <= n && 1 <= cc <= n &&
               all(estado[f + k * df, c + k * dc] == jugador for k in 1:4)
                return true
            end
        end
    end
    return false
end

function crear_juego_gomoku()
    return JuegoGenerico(
        # Acciones: cualquier casilla vacía (i, j)
        s -> [(i, j) for i in 1:size(s, 1) for j in 1:size(s, 2) if s[i, j] == 0],

        # Aplicar acción: ficha del jugador al que le toca
        (s, a) -> begin
            s_nuevo = copy(s)
            s_nuevo[a[1], a[2]] = turno_gomoku(s)
            return s_nuevo
        end,

        # Terminal: alguien tiene 5 en línea o el tablero está lleno
        s -> gomoku_hay_ganador(s, 1) || gomoku_hay_ganador(s, 2) || all(s .!= 0),

        # Resultado para el jugador p
        (s, p) -> begin
            if gomoku_hay_ganador(s, p)
                return 1.0
            elseif gomoku_hay_ganador(s, 3 - p)
                return 0.0
            end
            return 0.5
        end
    )
end

juego_gomoku = crear_juego_gomoku()

function dibujar_gomoku(s; titulo = "", resaltar = [])
    return dibujar_tablero(s; color = v -> v == 1 ? :black : v == 2 ? :white : :burlywood1,
                           texto = v -> v == 2 ? "○" : "", resaltar,
                           color_resaltado = :limegreen, titulo)
end

## ─── 4.2 Primera jugada en un tablero vacío ─────────────────────────────

gomoku_vacio = zeros(Int, 9, 9)
mejor_gomoku = mcts(gomoku_vacio, juego_gomoku, 1000, 1)
dibujar_gomoku(mejor_gomoku; resaltar = [casilla_cambiada(gomoku_vacio, mejor_gomoku)],
               titulo = "Primera jugada de MCTS (1000 iteraciones)")

# Con 81 jugadas posibles y 1000 iteraciones, cada jugada se prueba ~12 veces:
# la elección es casi aleatoria. EJERCICIO: ¿cuántas iteraciones hacen falta
# para que MCTS prefiera sistemáticamente el centro?

## ─── 4.3 Posición intermedia: negras tienen 4 en línea ──────────────────

gomoku_intermedio = zeros(Int, 9, 9)
gomoku_intermedio[5, 4:7] .= 1      # Línea de 4 de las negras (jugador 1)
gomoku_intermedio[5, 3] = 2         # Bloqueo de las blancas por la izquierda
gomoku_intermedio[2, 2] = 2         # Otras blancas, para que le toque a negras
gomoku_intermedio[8, 8] = 2
gomoku_intermedio[2, 8] = 2
turno_gomoku(gomoku_intermedio)     # → 1: mueven negras

# Con pocas iteraciones (500) MCTS puede fallar: desde casi cualquier jugada
# las negras ganan la mayoría de las simulaciones al azar, y con 77 jugadas
# posibles a cada una le tocan muy pocas visitas para distinguirlas.
mejor_intermedio = mcts(gomoku_intermedio, juego_gomoku, 5000, 1)
dibujar_gomoku(mejor_intermedio; resaltar = [casilla_cambiada(gomoku_intermedio, mejor_intermedio)],
               titulo = "Negras completan el 5 en línea")


#============================================================================
5. DESASTRE CLIMÁTICO (UN SOLO AGENTE)

Un agente debe CONTENER varias amenazas (incendios, inundaciones...) durante
un número de turnos.

DINÁMICA:
  • Estado: (turno, [nivel_amenaza_1, ..., nivel_amenaza_N])
  • Cada turno se mitiga UNA amenaza (su nivel baja `mitigacion` puntos),
    mientras las demás AVANZAN (+1 cada una).
  • Si alguna amenaza llega al umbral (10), se descontrola: fracaso.
  • Si se llega al último turno con todas controladas: éxito.

No hay rival: es un problema de planificación de UN SOLO agente, así que
usamos `adversario = false` (todos los nodos del árbol los elige el mismo
agente y la recompensa no cambia de signo al subir por el árbol).

DISEÑO DE LA RECOMPENSA (en [0, 1]): sobrevivir siempre debe ser mejor que
fracasar, y fracasar tarde mejor que fracasar pronto:
  • éxito   → 0.5 + 0.5·(1 - nivel_máximo/umbral)   ∈ [0.5, 1]
  • fracaso → 0.5·(turno alcanzado / turnos totales) ∈ [0, 0.5)

NOTA: si la mitigación fuera de solo 1 punto con 3 amenazas, el total de las
amenazas crecería +1 por turno y NINGUNA estrategia evitaría el desastre; con
mitigación 2 el total se mantiene y el problema tiene solución, pero exige
atender siempre a la amenaza adecuada.
============================================================================#

## ─── 5.1 Definición del problema ─────────────────────────────────────────

function crear_juego_desastre_climatico(; max_turnos = 15, umbral = 10, mitigacion = 2)
    return JuegoGenerico(
        # Acciones: mitigar cualquiera de las amenazas
        s -> collect(1:length(s[2])),

        # Aplicar acción: mitigar una amenaza, avanzar las otras
        (s, accion) -> begin
            turno, amenazas = s
            nuevas = copy(amenazas)
            for i in 1:length(nuevas)
                if i == accion
                    nuevas[i] = max(0, nuevas[i] - mitigacion)
                else
                    nuevas[i] += 1
                end
            end
            return (turno + 1, nuevas)
        end,

        # Terminal: turnos agotados o alguna amenaza descontrolada
        s -> s[1] >= max_turnos || any(a >= umbral for a in s[2]),

        # Resultado (en [0, 1], ver arriba)
        (s, p) -> begin
            turno, amenazas = s
            if all(a < umbral for a in amenazas)
                return 0.5 + 0.5 * (1 - maximum(amenazas) / umbral)
            else
                return 0.5 * turno / max_turnos
            end
        end
    )
end

juego_desastre = crear_juego_desastre_climatico()

# Juega un episodio completo eligiendo cada acción con `politica(s)`
function episodio(juego, s0, politica)
    estados = [s0]
    s = s0
    while !juego.es_terminal(s)
        s = juego.aplica_acc(s, politica(s))
        push!(estados, s)
    end
    return estados
end

politica_mcts_desastre(s) = mcts_accion(s, juego_desastre, 1000, 1; adversario = false)
politica_azar(s) = rand(juego_desastre.acc_disponibles(s))

# Evolución de las amenazas a lo largo de un episodio, con el umbral marcado
function dibujar_amenazas(estados; titulo = "", umbral = 10)
    n = length(estados[1][2])
    series = ["Amenaza $i" => [s[2][i] for s in estados] for i in 1:n]
    return dibujar_curvas(series; x = [s[1] for s in estados], xlabel = "Turno",
                          ylabel = "Nivel de amenaza", titulo, umbral)
end

## ─── 5.2 Un episodio con MCTS frente a uno al azar ──────────────────────

estado_inicial_desastre = (0, [4, 6, 5])
episodio_mcts = episodio(juego_desastre, estado_inicial_desastre, politica_mcts_desastre)
episodio_azar = episodio(juego_desastre, estado_inicial_desastre, politica_azar)

juntar(dibujar_amenazas(episodio_mcts; titulo = "MCTS (1000 iteraciones por turno)"),
       dibujar_amenazas(episodio_azar; titulo = "Acciones al azar"); columnas = 1)

## ─── 5.3 Situación crítica ──────────────────────────────────────────────

# Turno 5 y amenazas muy altas: en cada turno solo UNA acción evita el desastre.
estado_critico = (5, [8, 7, 9])
episodio_critico = episodio(juego_desastre, estado_critico, politica_mcts_desastre)
dibujar_amenazas(episodio_critico; titulo = "Situación crítica gestionada por MCTS")

## ─── 5.4 Varios escenarios ──────────────────────────────────────────────

escenarios_desastre = [("Amenazas equilibradas", [4, 4, 4]),
                       ("Una amenaza crítica", [2, 2, 8]),
                       ("Dos amenazas altas", [6, 7, 3])]

for (nombre, amenazas_init) in escenarios_desastre
    final = episodio(juego_desastre, (0, amenazas_init), politica_mcts_desastre)[end]
    estado_txt = all(a < 10 for a in final[2]) ? "CONTROLADO" : "DESCONTROLADO"
    println(rpad(nombre, 24), "inicial $(amenazas_init) → turno $(final[1]): $(final[2])  $estado_txt")
end


#============================================================================
6. SUBASTA CIEGA (UN SOLO AGENTE CON AZAR)

Se subastan varios objetos, uno por ronda. El jugador 1 (nuestro agente) y
el jugador 2 pujan en secreto; la puja más alta se lleva el objeto y paga lo
que pujó. Objetivo: conseguir la mayor parte posible del valor total.

El jugador 2 NO es un adversario que piensa: puja al azar (entre 0 y la mitad
de su presupuesto). Por eso es un problema de UN agente con incertidumbre, y
el azar está dentro de `aplica_acc`.

ESTADO: (objetos_restantes, presupuesto_1, presupuesto_2, obtenidos_1, obtenidos_2, ronda)
ACCIÓN: cuánto puja el jugador 1 (múltiplos de 10, para que haya pocas acciones)

LIMITACIÓN IMPORTANTE: cuando la transición es aleatoria, cada nodo del árbol
guarda UNA muestra de lo que pasó al aplicar la acción (una puja concreta del
rival). Las estimaciones de los niveles profundos quedan sesgadas por esa
muestra; las variantes de MCTS para entornos estocásticos añaden "nodos de
azar". Aquí lo mitigamos usando MCTS solo para decidir la acción de cada ronda
(`mcts_accion`) y aplicándola después en el entorno "real", con azar nuevo.
============================================================================#

## ─── 6.1 Definición del problema ─────────────────────────────────────────

function crear_juego_subasta_ciega(objetos_valores = [100, 80, 60, 50]; paso_puja = 10)
    return JuegoGenerico(
        # Acciones: pujar 0, 10, 20, ... hasta el presupuesto disponible
        s -> collect(0:paso_puja:s[2]),

        # Aplicar acción: el rival puja al azar y se decide el ganador del objeto
        (s, puja_1) -> begin
            objetos_restantes, presupuesto_1, presupuesto_2, obtenidos_1, obtenidos_2, ronda = s
            puja_2 = rand(0:max(1, div(presupuesto_2, 2)))
            valor_objeto = objetos_valores[ronda + 1]

            gana_1 = puja_1 > puja_2 || (puja_1 == puja_2 && rand() < 0.5)
            if gana_1
                presupuesto_1 -= puja_1
                obtenidos_1 = [obtenidos_1..., valor_objeto]
            else
                presupuesto_2 -= puja_2
                obtenidos_2 = [obtenidos_2..., valor_objeto]
            end
            return (objetos_restantes - 1, presupuesto_1, presupuesto_2,
                    obtenidos_1, obtenidos_2, ronda + 1)
        end,

        # Terminal: no quedan objetos
        s -> s[1] == 0,

        # Resultado: proporción del valor total que se lleva el jugador 1
        (s, p) -> begin
            valor_1, valor_2 = sum(s[4]; init = 0), sum(s[5]; init = 0)
            return valor_1 + valor_2 == 0 ? 0.5 : valor_1 / (valor_1 + valor_2)
        end
    )
end

function mostrar_estado_subasta(s)
    objetos_restantes, presupuesto_1, presupuesto_2, obtenidos_1, obtenidos_2, ronda = s
    println("Ronda $ronda · J1: presupuesto $(rpad(presupuesto_1, 4)) objetos $(obtenidos_1)",
            " · J2: presupuesto $(rpad(presupuesto_2, 4)) objetos $(obtenidos_2)")
end

objetos = [100, 80, 60, 50]
juego_subasta = crear_juego_subasta_ciega(objetos)

# Una subasta completa: en cada ronda MCTS decide la puja y el entorno la aplica
function subasta_completa(juego, s0; iteraciones = 800)
    estados = [s0]
    s = s0
    while !juego.es_terminal(s)
        puja = mcts_accion(s, juego, iteraciones, 1; adversario = false)
        s = juego.aplica_acc(s, puja)      # azar "real", nuevo
        push!(estados, s)
    end
    return estados
end

## ─── 6.2 Presupuestos iguales ───────────────────────────────────────────

subasta_1 = subasta_completa(juego_subasta, (length(objetos), 200, 200, Int[], Int[], 0))
foreach(mostrar_estado_subasta, subasta_1)

valores_1 = [sum(s[4]; init = 0) for s in subasta_1]
valores_2 = [sum(s[5]; init = 0) for s in subasta_1]
dibujar_curvas(["Valor J1 (MCTS)" => valores_1, "Valor J2 (azar)" => valores_2,
                "Presupuesto J1" => [s[2] for s in subasta_1],
                "Presupuesto J2" => [s[3] for s in subasta_1]];
               x = 0:length(objetos), xlabel = "Ronda", ylabel = "Unidades",
               titulo = "Subasta con presupuestos iguales")

## ─── 6.3 Presupuesto desigual ───────────────────────────────────────────

subasta_2 = subasta_completa(juego_subasta, (length(objetos), 300, 150, Int[], Int[], 0); iteraciones = 600)
foreach(mostrar_estado_subasta, subasta_2)

## ─── 6.4 Objetos de diferentes valores ──────────────────────────────────

escenarios_objetos = [("Valores equilibrados", [100, 100, 100, 100]),
                      ("Un objeto muy valioso", [300, 50, 50, 50]),
                      ("Valores decrecientes", [120, 100, 80, 60])]

for (nombre, objs) in escenarios_objetos
    final = subasta_completa(crear_juego_subasta_ciega(objs), (length(objs), 200, 200, Int[], Int[], 0);
                             iteraciones = 400)[end]
    println(rpad(nombre, 24), "J1 obtiene $(final[4]) (valor $(sum(final[4]; init = 0)))",
            " · J2 obtiene $(final[5]) (valor $(sum(final[5]; init = 0)))")
end

# EJERCICIO: haz que el rival puje siempre la mitad de su presupuesto (sin azar).
# ¿Cambia la estrategia que encuentra MCTS?
