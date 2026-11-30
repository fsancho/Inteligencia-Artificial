#============================================================================

Busquedas.jl — Búsquedas en Espacios de Estados

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado una librería propia, `Search.jl`, con las
estructuras y funciones necesarias para las Búsquedas en Espacios de Estados.
Ofrece 4 algoritmos de búsqueda:
  * BFS (`BFS`)
  * DFS (`DFS`)
  * DFS iterado (`iterative_DFS`)
  * A* (`astar`)
Todos reciben lo mismo: una función que da los vecinos de un estado, el estado
inicial y el objetivo (y, opcionalmente, heurística, coste, test de objetivo...).

Para VER lo que hacen usamos la librería de visualización del libro,
`Vis.jl` (tableros, laberintos, árboles, grafos, animaciones...).

ÍNDICE
  0. Preparación
  1. Problema básico (×3, +7, −2)
  2. Collatz: comparar A* y BFS
  3. Las 2 jarras
  4. Misioneros y caníbales
  5. El granjero
  6. Cuadrados mágicos
  7. Las N reinas
  8. Laberinto
  9. Caminos mínimos en grafos geométricos
 10. El 15-puzzle (y coste uniforme, voraz y A*)
 11. Todos los dígitos del rey
 12. Problemas propuestos
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Search.jl") # Algoritmos de búsqueda
include("../../IALib/Vis.jl")   # Visualización (carga también Plots)

#=
Los algoritmos BFS, DFS e iterative_DFS devuelven el mismo tipo de estructura:

    struct UISResult{TState}
        status::Symbol          # :success, :timeout, :nopath
        path::Vector{TState}    # Camino de estados devuelto
        closedsetsize::Int64    # Nº de estados que han sido comprobados (cerrados)
        opensetsize::Int64      # Nº de estados construidos pero sin comprobar
    end

(A* devuelve además el campo `cost`, con el coste del camino.)
Vamos a preparar una función para sacarle partido:
=#

function ResumeSol(sol, metodo)
    if sol.status == :success
        println("-----------------------------------")
        println("La búsqueda con $metodo ha sido exitosa. El camino encontrado es\n")
        println("$(sol.path), con $(length(sol.path)) estados.\n")
        println("Durante la búsqueda, se han visitado $(sol.closedsetsize) nodos, que se han cerrado,\ny otros $(sol.opensetsize) que se han quedado abiertos.")
        println("-----------------------------------")
    else
        println("La búsqueda con $metodo no ha dado resultado")
    end
end


#============================================================================
1. PROBLEMA BÁSICO

Usando solo las operaciones específicas:
  - multiplicar por 3,
  - sumar 7, o
  - restar 2,
queremos encontrar una forma de alcanzar un número objetivo prefijado comenzando
por un número inicial. Solo se permite trabajar con números positivos.

Los estados son simplemente números, por lo que no tenemos que definir una
estructura específica para ellos (en otros casos, hemos de prepararla
explícitamente).

No queda claro cuál podría ser una heurística, así que vamos a usar BFS y DFS
iterado, no A* (ni DFS sin cota, que fácilmente nos llevaría a caminos infinitos).
============================================================================#

## ─── 1.1 Vecinos y búsquedas ─────────────────────────────────────────────

vecinos_basico(n) = n > 2 ? [3n, n + 7, n - 2] : [3n, n + 7]

vecinos_basico(4)
vecinos_basico(1)

# Intentamos llegar del 2 al 159. Para DFS acotamos la profundidad a 5 pasos
# (sin cota se perdería por una rama infinita).
solBFS = BFS(vecinos_basico, 2, 159)
solIDFS = iterative_DFS(vecinos_basico, 2, 159)
solDFS = DFS(vecinos_basico, 2, 159; maxdepth = 5)

ResumeSol(solBFS, "BFS")
ResumeSol(solIDFS, "DFS Iterado")
ResumeSol(solDFS, "DFS")

## ─── 1.2 El árbol de búsqueda ─────────────────────────────────────────────

# El espacio de estados desplegado como árbol: los hijos de un nodo son sus
# vecinos, así que `dibujar_arbol` usa la MISMA función que la búsqueda.
# La rama del camino encontrado por BFS aparece resaltada.
dibujar_arbol(2, vecinos_basico; max_profundidad = 3, camino = solBFS.path,
              titulo = "Primeros niveles del árbol de búsqueda desde 2")

# EJERCICIO: ¿cuántos nodos hay en el nivel k? ¿Cuántos tendría que generar
# BFS para encontrar una solución a profundidad d?


#============================================================================
2. COLLATZ

Un pequeño puzzle inspirado en la conjetura de Collatz: llegar hasta el 1 usando
las operaciones n÷2 o 3n+1 de forma iterada (la diferencia con la verdadera
conjetura es que podremos usar la operación 3n+1 para cualquier número,
independientemente de que sea par o impar).

Al igual que en el ejemplo anterior, los estados son simplemente números.
============================================================================#

## ─── 2.1 Vecinos y heurística ─────────────────────────────────────────────

sucesoresCollatz(n) = n % 2 == 0 ? [n ÷ 2, 3n + 1] : [3n + 1]

#=
Para la heurística, hemos de tener en cuenta que el mejor caso se tiene cuando
el número inicial es una potencia de 2, porque de esa forma basta dar log2(n)
pasos, ya que podemos usar siempre la operación n ÷ 2. Si no estamos en ese
caso, log2(n) se convierte en una heurística muy optimista.
=#

heuristic(n, goal) = floor(Int64, log2(n))

## ─── 2.2 Búsquedas sencillas ──────────────────────────────────────────────

solastar = astar(sucesoresCollatz, 12, 1; heuristic)
solBFS = BFS(sucesoresCollatz, 12, 1)

ResumeSol(solastar, "A*")
println("Coste del camino: $(solastar.cost)")
ResumeSol(solBFS, "BFS")

# Una prueba acotando el coste máximo a 5, comenzando por 12:
solastar5 = astar(sucesoresCollatz, 12, 1; heuristic, maxcost = 5)
ResumeSol(solastar5, "A*")

## ─── 2.3 Comparativa del coste de A* y BFS ────────────────────────────────

# Vamos a ver cómo varía el proceso de encontrar el camino para cada estado
# inicial por debajo de 100. Analizamos dos valores:
#   1. Coste del camino encontrado.
#   2. Cantidad de memoria utilizada (número de nodos abiertos + cerrados).
#
# ⚠ Los 100 primeros se calculan en unos pocos segundos, pero el tiempo crece
# rápidamente para algunos estados iniciales.
#
# Observa que los caminos se calculan una sola vez, y después usamos los datos
# almacenados en los campos de cada resultado.

x = 1:100
experimento_astar = @time [astar(sucesoresCollatz, i, 1; heuristic) for i in x];
experimento_bfs = @time [BFS(sucesoresCollatz, i, 1) for i in x];

# Coste del mejor camino en función del dato de entrada.
# 👀 getfield.(v, :cost) toma el campo cost de cada elemento de v
dibujar_curvas(getfield.(experimento_astar, :cost); x,
               titulo = "Coste del camino encontrado", xlabel = "Valor inicial", ylabel = "Coste")

##
# Memoria total usada (abiertos + cerrados) en función del dato de entrada
memoria(sol) = sol.closedsetsize + sol.opensetsize
dibujar_curvas(["A*" => memoria.(experimento_astar), "BFS" => memoria.(experimento_bfs)]; x,
               titulo = "Nº de nodos usados", xlabel = "Valor inicial", ylabel = "Nº de nodos")


#============================================================================
3. PROBLEMA DE LAS 2 JARRAS

Se tienen dos jarras de agua, una de 3 litros y otra de 4 litros, sin escala de
medición. Se desea obtener 2 litros de agua en la jarra de 4 litros. Las
operaciones válidas son:
  - llenar completamente cada una de las jarras,
  - vaciar completamente una de las jarras,
  - pasar agua de una jarra a otra (hasta que la primera se vacía o la segunda
    se llena).
============================================================================#

## ─── 3.1 Estados, sucesores y búsqueda ───────────────────────────────────

# Los estados vendrán dados por un vector s = [j1, j2], donde j1 es el
# contenido de la Jarra 1 (3 litros) y j2 el de la Jarra 2 (4 litros).

function sucesoresJarras(s)
    res = [
            [s[1], 0],  # Vaciar J2
            [0, s[2]],  # Vaciar J1
            [s[1], 4],  # Llenar J2
            [3, s[2]]   # Llenar J1
    ]
    if s[1] > 0 && s[2] < 4
        trasvase = min(s[1], 4 - s[2])
        push!(res, [s[1] - trasvase, s[2] + trasvase]) # Pasar de J1 a J2
    end
    if s[2] > 0 && s[1] < 3
        trasvase = min(s[2], 3 - s[1])
        push!(res, [s[1] + trasvase, s[2] - trasvase]) # Pasar de J2 a J1
    end
    return res
end

# El objetivo no es un estado concreto, sino una propiedad: J2 tiene 2 litros.
# Por eso pasamos `isgoal` y un objetivo cualquiera (false), que no se usa.
function final(s, g)
    s[2] == 2
end

solJarras = BFS(sucesoresJarras, [0, 0], false; isgoal = final)
ResumeSol(solJarras, "BFS")

## ─── 3.2 El árbol de búsqueda ─────────────────────────────────────────────

# Observa que algunas operaciones no cambian nada (vaciar una jarra vacía...):
# son hijos iguales a su padre. El conjunto de cerrados evita expandirlos otra vez.
dibujar_arbol([0, 0], sucesoresJarras; max_profundidad = 2, camino = solJarras.path,
              etiqueta = s -> "$(s[1]),$(s[2])", titulo = "Jarras: dos primeros niveles")


#============================================================================
4. MISIONEROS Y CANÍBALES

Hay 3 misioneros y 3 caníbales a la orilla de un río. Tienen una canoa con
capacidad para dos personas como máximo. Se desea que los seis crucen el río,
pero hay que considerar que no debe haber más caníbales que misioneros en
ningún sitio porque entonces los caníbales se comerían a los misioneros.
Además, la canoa siempre debe ser conducida por alguien (no puede cruzar el
río sola).
============================================================================#

## ─── 4.1 Estados, sucesores y búsqueda ───────────────────────────────────

# Estados: (misioneros_izq, canibales_izq, pos_barca)
#   misioneros_der = 3 - misioneros_izq
#   canibales_der  = 3 - canibales_izq
#   pos_barca = -1 (izquierda) | 1 (derecha)

# Mover m misioneros y c caníbales desde la orilla de la barca a la contraria
function mover(s, mv)
    mi, ci, b = s
    m, c = mv
    return (mi + b * m, ci + b * c, -b)
end

# Un estado es válido si en cada orilla hay entre 0 y 3 personas de cada tipo
# (no se puede mover a quien no está en la orilla de la barca) y en ninguna
# orilla hay más caníbales que misioneros (salvo que no haya misioneros).
function valido_mis(s)
    m, c = s
    dentro = 0 <= m <= 3 && 0 <= c <= 3
    return dentro && (m >= c || m == 0) && (3 - m >= 3 - c || m == 3)
end

function sucesoresMisioneros(s)
    res = []
    # Posibles traslados (máx. 2 personas en la barca) en cualquier dirección
    moves = [(m, c) for m in 0:2 for c in 0:2 if 1 <= m + c <= 2]
    for mv in moves
        s1 = mover(s, mv)  # Aplicación del movimiento mv
        # Comprobación de que el estado es válido
        if valido_mis(s1)
            push!(res, s1)
        end
    end
    return res
end

solMis = BFS(sucesoresMisioneros, (3, 3, -1), (0, 0, 1))
ResumeSol(solMis, "BFS")

## ─── 4.2 La solución, dibujada ───────────────────────────────────────────

# Representamos cada estado como un tablero de 2 filas (misioneros y caníbales)
# y 2 columnas (orilla izquierda y derecha). La orilla con la barca, en azul.
function dibujar_misioneros(s)
    mi, ci, b = s
    personas = [mi 3-mi
                ci 3-ci]
    fondo = b == -1 ? [:lightblue :white; :lightblue :white] : [:white :lightblue; :white :lightblue]
    return dibujar_tablero(personas; color = fondo, tam_texto = 18,
                           texto = [repeat("M", mi) repeat("M", 3 - mi); repeat("C", ci) repeat("C", 3 - ci)])
end

dibujar_secuencia(solMis.path, dibujar_misioneros; columnas = 6)


#============================================================================
5. EL GRANJERO

Un granjero va al mercado y compra un lobo, una oveja y una col. Para volver a
su casa tiene que cruzar un río. El granjero dispone de una barca para cruzar a
la otra orilla, pero en la barca solo caben él y una de sus compras. Si el lobo
se queda solo con la oveja, se la come; si la oveja se queda sola con la col,
se la come. El reto del granjero es cruzar el río con todas sus compras.

    Estado: [p_granjero, p_lobo, p_oveja, p_col], posiciones de cada objeto
        1  = derecha
        -1 = izquierda
============================================================================#

## ─── 5.1 Estados, sucesores y búsqueda ───────────────────────────────────

# Pasar un objeto de un lado a otro (obj = 1 significa que cruza solo el granjero).
# Solo se puede llevar un objeto que esté en la misma orilla que el granjero.
function mover_gr(s, obj) # obj ∈ 1:4
    s1 = copy(s)
    if s[obj] == s[1]
        s1[obj] = -s[obj]
        s1[1] = -s[1]
    end
    return s1
end

function valido_gr(s)
    g, l, o, c = s
    return (l != o || g == l) && (o != c || g == o)
end

function sucesoresGranjero(s)
    res = []
    for obj in 1:4
        s1 = mover_gr(s, obj)
        # Si el objeto no estaba con el granjero, mover_gr no cambia nada:
        # eso no es un movimiento, así que no lo añadimos
        if s1 != s && valido_gr(s1)
            push!(res, s1)
        end
    end
    return res
end

solGr = BFS(sucesoresGranjero, [-1, -1, -1, -1], [1, 1, 1, 1])
ResumeSol(solGr, "BFS")


#============================================================================
6. CUADRADOS MÁGICOS

Un cuadrado mágico consiste en una distribución de números en filas y columnas,
formando un cuadrado, de forma que los números de cada fila, columna y diagonal
suman lo mismo. Tradicionalmente se forman con los números naturales desde el 1
hasta n², donde n es el lado del cuadrado. Representa el problema de generación
automática de cuadrados mágicos de tamaño n como un problema de espacio de
estados.

Ayuda: en este problema el objetivo será navegar por estados que no son mágicos
hasta llegar a uno que sí lo sea. No hay una única opción para representar este
problema correctamente, pero sí hay representaciones que no facilitarían la
generación de cuadrados mágicos (por lo que serían incorrectas). A diferencia de
los problemas anteriores, aquí no hay transiciones naturales que vayan
implícitas en el propio problema.
============================================================================#

## ─── 6.1 Estados, sucesores, objetivo y heurística ───────────────────────

# Estados: matrices N×N con los números 1..N²

# Los sucesores se consiguen intercambiando 2 elementos cualesquiera del estado.
# Recorremos las casillas con un único índice k = 1..N² (orden por columnas) y
# tomamos cada pareja k < l una sola vez.
function sucesores_cm(s)
    res = []
    casillas = length(s)
    for k in 1:casillas, l in (k+1):casillas
        s1 = copy(s)
        s1[k], s1[l] = s1[l], s1[k]
        push!(res, s1)
    end
    return res
end

# Predicado para determinar si s es un objetivo (filas, columnas y diagonales
# suman lo mismo)
function isgoal(s, g)
    N = size(s)[1]
    correct = (sum(1:(N^2))) / N  # suma correcta de filas, columnas,...
    # Filas
    for f in 1:N
        if sum(s[f, :]) != correct
            return false
        end
    end
    # Columnas
    for c in 1:N
        if sum(s[:, c]) != correct
            return false
        end
    end
    # Diagonales
    if sum([s[i, i] for i in 1:N]) != correct || sum([s[i, N-i+1] for i in 1:N]) != correct
        return false
    end
    return true
end

# Definimos como heurística la media de los errores cometidos en filas y
# columnas
function h(s, goal)
    N = size(s)[1]
    correct = (sum(1:(N^2))) / N
    sumas = []
    # filas
    for f in 1:N
        push!(sumas, abs(sum(s[f, :]) - correct))
    end
    # columnas
    for c in 1:N
        push!(sumas, abs(sum(s[:, c]) - correct))
    end
    sum(sumas) / length(sumas)
end

# Genera una matriz ordenada como estado inicial
function generaCuadrado(n)
    return Matrix(reshape(1:(n^2), (n, n)))
end

## ─── 6.2 Tamaño 3: ya se nota diferencia frente a h = 0 ──────────────────

g = generaCuadrado(3)
sol1 = @time astar(sucesores_cm, g, []; isgoal = isgoal)
sol2 = @time astar(sucesores_cm, g, []; isgoal = isgoal, heuristic = h)
dibujar_tablero(sol2.path[end]; titulo = "Cuadrado mágico 3×3 (suma 15)")

## ─── 6.3 Tamaño 4: la diferencia es mucho más apreciable ─────────────────

g = generaCuadrado(4)
sol1 = @time astar(sucesores_cm, g, []; isgoal = isgoal, timeout = 10)
sol2 = @time astar(sucesores_cm, g, []; isgoal = isgoal, heuristic = h, timeout = 10)
println("Sin heurística: $(sol1.status).   Con heurística: $(sol2.status)")
dibujar_tablero(sol2.path[end]; titulo = "Cuadrado 4×4 encontrado ($(sol2.status))")

# ¡Cuidado con tamaños mayores!


#============================================================================
7. PROBLEMA DE LAS N REINAS

Situar N reinas en un tablero de ajedrez de tamaño N×N sin que se amenacen
entre sí. Dos reinas se amenazan si están en la misma fila, columna o diagonal.
El caso más común es el de N=8, el tablero de ajedrez estándar.
============================================================================#

## ─── 7.1 Estados, sucesores y heurística ─────────────────────────────────

# Estados [n_1,...n_N]: n_i es la altura/fila de la reina que está en la
# columna i, así que se distribuye una reina en cada columna.

# Los sucesores de un estado consisten en mover una de las reinas un paso
# arriba o abajo
function sucesores_Nr(s)
    res = []
    N = size(s)[1]
    for i in 1:N
        for j in [-1, 1]
            s1 = copy(s)
            s1[i] = s1[i] + j
            if 1 <= s1[i] <= N
                push!(res, s1)
            end
        end
    end
    return res
end

# En el estado s, ¿se amenazan las reinas i y j?
function amenaza(s, i, j)
    return (s[i] == s[j] || abs(s[i] - s[j]) == abs(i - j)) ? 1 : 0
end

# Número de amenazas de un estado (solo se cuenta una vez cada amenaza)
function num_amenazas(s)
    N = size(s)[1]
    return sum([amenaza(s, i, j) for i in 1:(N-1) for j in (i+1):N])
end

# Un estado es solución si no tiene amenazas
function isgoal_nr(s, g)
    return num_amenazas(s) == 0
end

# Podemos usar el número de amenazas como una heurística (aunque no sabemos si
# es admisible ni consistente)
function h_Nr(s, g)
    return num_amenazas(s)
end

# Cada línea roja es una amenaza: su número es justo h_Nr
dibujar_reinas(collect(1:6))

## ─── 7.2 Búsquedas ────────────────────────────────────────────────────────

reinas4_1 = @time astar(sucesores_Nr, collect(1:4), false; isgoal = isgoal_nr)
reinas4_2 = @time astar(sucesores_Nr, collect(1:4), false; isgoal = isgoal_nr, heuristic = h_Nr)
ResumeSol(reinas4_1, "A*")
ResumeSol(reinas4_2, "A*")

reinas6_1 = @time astar(sucesores_Nr, collect(1:6), false; isgoal = isgoal_nr)
reinas6_2 = @time astar(sucesores_Nr, collect(1:6), false; isgoal = isgoal_nr, heuristic = h_Nr)
ResumeSol(reinas6_1, "A*")
ResumeSol(reinas6_2, "A*")

reinas6_IDFS = @time iterative_DFS(sucesores_Nr, collect(1:6), false; isgoal = isgoal_nr, maxdepth = 30)
ResumeSol(reinas6_IDFS, "I_DFS")

reinas8_1 = @time astar(sucesores_Nr, collect(1:8), false; isgoal = isgoal_nr, timeout = 10)
reinas8_2 = @time astar(sucesores_Nr, collect(1:8), false; isgoal = isgoal_nr, heuristic = h_Nr, timeout = 20)
ResumeSol(reinas8_1, "A*")
ResumeSol(reinas8_2, "A*")

## ─── 7.3 Ver la solución y el camino hasta ella ──────────────────────────

dibujar_reinas(reinas6_2.path[end])

# Cada paso del camino mueve una reina una casilla: las amenazas van desapareciendo
animar(reinas6_2.path, dibujar_reinas; archivo = "reinas.gif")

##
# La heurística a lo largo del camino. ¿Baja siempre?
dibujar_curvas(num_amenazas.(reinas6_2.path); x = 0:length(reinas6_2.path)-1,
               xlabel = "Paso", ylabel = "Amenazas", titulo = "h_Nr a lo largo del camino")


#============================================================================
8. LABERINTO

Tenemos un laberinto, representado por medio de una matriz de 0/1 (0: libre,
1: obstáculo), y comenzando por una casilla de la matriz hemos de alcanzar otra
dando el menor número de pasos.
============================================================================#

## ─── 8.1 El laberinto ─────────────────────────────────────────────────────

lab = [
    0 1 0 0 0
    0 1 0 1 0
    0 0 0 1 0
    1 1 0 1 0
    0 0 0 0 0
]

# La casilla (i, j) del dibujo es lab[i, j]: la fila 1 queda arriba, como al
# imprimir la matriz
dibujar_rejilla(lab)

## ─── 8.2 Vecinos, heurística y coste ─────────────────────────────────────

# Verifica si la posición es válida (dentro de los límites y no una pared)
function valido_lab(pos)
    x, y = pos
    return 0 < x <= size(lab, 1) && 0 < y <= size(lab, 2) && lab[x, y] == 0
end

# Vecinos válidos (arriba, abajo, izquierda, derecha)
function vecinos_lab(pos)
    x, y = pos
    movs_posibles = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
    return [p for p in movs_posibles if valido_lab(p)]
end

# Heurística de distancia Manhattan
function heur_manhattan(s, g)
    x1, y1 = s
    x2, y2 = g
    return abs(x1 - x2) + abs(y1 - y2)
end

# Coste uniforme de 1 por cada movimiento
function coste_mov(s1, s2)
    return 1
end

## ─── 8.3 Resolver y dibujar el camino ────────────────────────────────────

inicio = (1, 1)   # Posición inicial
meta = (3, 5)     # Posición objetivo

sol = astar(vecinos_lab, inicio, meta; heuristic = heur_manhattan, cost = coste_mov)
ResumeSol(sol, "A*")

dibujar_rejilla(lab; camino = sol.path, numerar = true)

## ─── 8.4 ¿Qué ha explorado cada algoritmo? ───────────────────────────────

# Los algoritmos llaman a la función de vecinos cada vez que EXPANDEN un estado.
# `registrar_llamadas` nos da una versión de vecinos_lab que, además, apunta
# los estados que recibe: así vemos qué se ha explorado sin tocar el algoritmo.
vecinos_bfs, explorados_bfs = registrar_llamadas(vecinos_lab)
sol_bfs = BFS(vecinos_bfs, inicio, meta)

vecinos_astar, explorados_astar = registrar_llamadas(vecinos_lab)
sol_astar = astar(vecinos_astar, inicio, meta; heuristic = heur_manhattan)

plot(dibujar_rejilla(lab; camino = sol_bfs.path, explorados = explorados_bfs, titulo = "BFS"),
     dibujar_rejilla(lab; camino = sol_astar.path, explorados = explorados_astar, titulo = "A*"),
     size = (700, 380))

# EJERCICIO: en un laberinto tan pequeño la diferencia es poca. Construye uno
# mayor (por ejemplo 15×20, con muros al azar) y repite la comparación.
# EJERCICIO: haz una animación del orden de exploración:
#   animar(1:length(explorados_astar),
#          k -> dibujar_rejilla(lab; explorados = explorados_astar[1:k], inicio, meta); fps = 4)


#============================================================================
9. CAMINOS MÍNIMOS EN GRAFOS GEOMÉTRICOS

Dado un grafo ponderado (con pesos en las aristas), encontrar el camino mínimo
entre dos de sus vértices. Vamos a suponer que el grafo está inmerso en R².
============================================================================#

## ─── 9.1 El grafo ─────────────────────────────────────────────────────────

# Nodos del grafo y aristas. Se da como lista de adyacencias.
G = Dict(
    1 => [2, 3, 4],
    2 => [1, 3, 5],
    3 => [1, 2, 6],
    4 => [1, 6],
    5 => [2, 6],
    6 => [3, 4, 5]
)

# Coordenadas de cada vértice en R²
coord = Dict(
    1 => (0, 0),
    2 => (3, 1),
    3 => (5, 0),
    4 => (1, -4),
    5 => (7, 0),
    6 => (7, -2)
)

dibujar_grafo(G, coord)

## ─── 9.2 Vecinos, heurística y coste ─────────────────────────────────────

function vecinos_grafo(v)
    return G[v]
end

# Heurística basada en distancia euclídea
function heur_euclidea(v, obj)
    x1, y1 = coord[v]
    x2, y2 = coord[obj]
    return sqrt((x1 - x2)^2 + (y1 - y2)^2)
end

# Función de coste a partir del grafo: la longitud de la arista
function coste(v1, v2)
    if v2 in vecinos_grafo(v1)
        return heur_euclidea(v1, v2)
    else
        return Inf  # Si no están conectados, el coste es infinito
    end
end

## ─── 9.3 Resolver y dibujar ───────────────────────────────────────────────

inicio = 1
meta = 6

sol = astar(vecinos_grafo, inicio, meta; heuristic = heur_euclidea, cost = coste)
ResumeSol(sol, "A*")

# Cada arista muestra su coste; el camino mínimo, resaltado
dibujar_grafo(G, coord; peso = coste, camino = sol.path,
              titulo = "Camino mínimo de 1 a 6 (coste $(round(sol.cost, digits = 2)))")


#============================================================================
10. EL 15-PUZZLE

Resolver el 15-puzzle, un juego solitario de piezas deslizantes que consiste en
ordenar unas piezas numeradas del 1 al 15 dentro de una cuadrícula de tamaño
4×4. El hueco de la pieza faltante se usa como espacio para deslizar las piezas
adyacentes.
============================================================================#

## ─── 10.1 Elección de los estados ─────────────────────────────────────────

# Un estado representa la situación completa del 15-puzzle: las 16 posiciones
# de los números como un array 2D de enteros (`Int8`). Además, añadimos
# funciones para copiar, comparar y comprimir estados.

struct Estado
    table::Array{Int8,2}
end

# Añadimos la capacidad de copiar y comparar estados
Base.copy(s::Estado) = Estado(copy(s.table))
Base.:(==)(s1::Estado, s2::Estado) = s1.table == s2.table

# Función para calcular el hash (identificador único) de un estado.
# Se almacenan los hash de los estados que se visitan para saber si
# el estado actual ha sido ya visitado y no hace falta seguir con él.
function Base.hash(s::Estado)
    # Un estado puede ser comprimido en un UInt64 (16 valores x 4 bits el valor)
    h = UInt64(0)
    # Lo comprimimos por columnas
    for j = 1:4, i = 1:4
        h += s.table[i, j]
        h <<= 4
    end
    return h
end

#=
El estado objetivo que estamos buscando en este problema es una ordenación
específica de los números 1 a 15 (el 0 representa el hueco). Representa la
solución del problema, porque el puzzle no consiste en dar una solución, sino
el conjunto de acciones que te llevan hasta ella.
=#

OBJETIVO = Estado(Matrix(reshape(0:15, 4, 4))')
dibujar_puzzle(OBJETIVO)

## ─── 10.2 Elección de las acciones (transición) ───────────────────────────

#=
Las acciones permitidas en el puzzle (cuyas ejecuciones conformarán una
función de transición válida) vienen dadas por los movimientos del hueco
(intercambios con otras fichas) en las 4 direcciones principales.

Usamos una estructura de Julia, `CartesianIndex`, que proporciona un índice
multidimensional (en nuestro caso, 2D) y facilita trabajar con posiciones como
si fueran índices de arrays.
=#

UP    = CartesianIndex(-1, 0)
DOWN  = CartesianIndex(1, 0)
LEFT  = CartesianIndex(0, -1)
RIGHT = CartesianIndex(0, 1)

ACCIONES = [UP, DOWN, LEFT, RIGHT]

# Funciones útiles para aplicar una acción sobre un estado:

# Posición del hueco (0) dentro de s
pos_0(s::Estado) = findfirst(x -> x == 0, s.table)

# Devuelve si el índice multidimensional c es válido dentro del puzzle
ind_valido(c) = (1 <= c[1] <= 4) && (1 <= c[2] <= 4)

# Movimientos válidos desde una posición e
acs_disp(e::CartesianIndex) =
    [a for a in ACCIONES if ind_valido(e + a)]

# Movimientos válidos del hueco de s
acs_disp(s::Estado) = s |> pos_0 |> acs_disp

# Estados sucesores de s
sucesores(s::Estado) = map(a -> aplica(s, a), acs_disp(s))

# Aplica (devuelve una copia) el movimiento del hueco en dirección a sobre s
function aplica(s::Estado, a::CartesianIndex)
    sucesor = copy(s.table)
    h = pos_0(s)
    dest = h + a
    sucesor[h], sucesor[dest] = sucesor[dest], sucesor[h]
    return Estado(sucesor)
end

# Aplica (modifica s) el movimiento del hueco en dirección a sobre s
function aplica!(s::Estado, a::CartesianIndex)
    h = pos_0(s)
    dest = h + a
    s.table[h], s.table[dest] = s.table[dest], s.table[h]
    return nothing
end

# Los sucesores del objetivo, dibujados
dibujar_secuencia(sucesores(OBJETIVO), dibujar_puzzle; pasos = false)

## ─── 10.3 Heurísticas ─────────────────────────────────────────────────────

# Distancia de Manhattan entre dos índices multidimensionales
manhattan(c1::CartesianIndex, c2::CartesianIndex) =
        c1 - c2 |> x -> (x.I .|> abs) |> sum

# Índices de cada valor dentro del estado objetivo. Se usa en la heurística de
# Manhattan para comparar las posiciones actuales con las que debe ocupar finalmente
INDICES_EN_OBJETIVO = [findfirst(x -> x == i, OBJETIVO.table) for i = 1:15]

# Heurística de Manhattan de un estado: suma de las distancias de Manhattan de
# la posición de cada ficha a su posición final (el hueco no cuenta)
heur_manhattan(s::Estado) =
    sum(manhattan(findfirst(x -> x == i, s.table), INDICES_EN_OBJETIVO[i]) for i = 1:15)

# Intercambios directos: pares de fichas vecinas que están cada una en el sitio
# de la otra. Para deshacer uno hacen falta al menos 2 movimientos más de los
# que cuenta Manhattan. El hueco NO es una ficha: si lo contásemos, la
# heurística podría sobreestimar (y dejaría de ser admisible).

# ¿Las fichas de las casillas c1 y c2 (vecinas) están intercambiadas respecto al objetivo?
function intercambiadas(s::Estado, c1::CartesianIndex, c2::CartesianIndex)
    a, b = s.table[c1], s.table[c2]
    return a != 0 && b != 0 && a == OBJETIVO.table[c2] && b == OBJETIVO.table[c1]
end

function n_intercambios(s::Estado)
    acc = 0
    for i = 1:4, j = 1:4
        c = CartesianIndex(i, j)
        # Vecina de abajo (intercambio vertical)
        if i < 4 && intercambiadas(s, c, c + DOWN)
            acc += 1
        end
        # Vecina de la derecha (intercambio horizontal)
        if j < 4 && intercambiadas(s, c, c + RIGHT)
            acc += 1
        end
    end
    return acc
end

function heur2(s::Estado)
    return heur_manhattan(s) + 2n_intercambios(s)
end

# Como en este problema el objetivo es fijo, la heurística realmente solo
# depende del estado actual
heuristica(s, goal) = heur2(s)

## ─── 10.4 Test 1: búsqueda trivial ───────────────────────────────────────

# El caso más sencillo es en el que el estado inicial es ya el estado objetivo.
# Todos los algoritmos deben dar una salida directa de un solo estado, ya que no
# han de ejecutar ninguna transición.

I1 = OBJETIVO
sol = BFS(sucesores, I1, OBJETIVO)
astar(sucesores, I1, OBJETIVO, heuristic = heuristica)

## ─── 10.5 Test 2: tablero aleatorio ──────────────────────────────────────

# Para estar seguros de que comenzamos con una configuración que tiene
# solución, desordenamos la configuración objetivo al azar (con movimientos
# válidos) y después intentamos resolver el puzzle.

# Genera un estado desde OBJETIVO ejecutando n movimientos al azar
function Inicio_Aleatorio(n)
    s = copy(OBJETIVO)
    for _ = 1:n
        a = rand(acs_disp(s))
        aplica!(s, a)
    end
    return s
end

I2 = Inicio_Aleatorio(40)

# Verde = ficha en su sitio, naranja = descolocada
dibujar_puzzle(I2; objetivo = OBJETIVO)

##
sol_p3 = @time astar(sucesores, I2, OBJETIVO, heuristic = heuristica)
ResumeSol(sol_p3, "A*")

## ─── 10.6 Ver la solución ─────────────────────────────────────────────────

# Todos los pasos en una figura...
dibujar_secuencia(sol_p3.path, s -> dibujar_puzzle(s; objetivo = OBJETIVO); columnas = 6)

##
# ...o como animación
animar(sol_p3.path, s -> dibujar_puzzle(s; objetivo = OBJETIVO); archivo = "15puzzle.gif")

# EJERCICIO: compara cuántos estados cierra A* con heur_manhattan y con heur2
# (campo closedsetsize) para varios tableros aleatorios.

## ─── 10.7 Coste uniforme, voraz y A* ─────────────────────────────────────

#=
A* ordena los abiertos por f = g + h. Con f = g (heurística nula) es la
búsqueda de COSTE UNIFORME, y con f = h (sin tener en cuenta el coste) es la
búsqueda VORAZ. En Search.jl son `coste_uniforme` y `voraz`. Las comparamos
en un tablero desordenado con 60 movimientos al azar: fíjate en la longitud
del camino (¿es óptimo?) y en el número de estados cerrados (el esfuerzo).
(El coste uniforme cierra cientos de miles de estados: le ponemos un límite de 30 s.)
=#
using Random, Printf
Random.seed!(1)
I3 = Inicio_Aleatorio(60)
for (nombre, buscar) in [("Coste uniforme", () -> coste_uniforme(sucesores, I3, OBJETIVO; timeout = 30)),
                         ("Voraz",          () -> voraz(sucesores, I3, OBJETIVO; heuristic = heuristica)),
                         ("A*",             () -> astar(sucesores, I3, OBJETIVO; heuristic = heuristica))]
    t = @elapsed res = buscar()
    @printf("%-15s %-8s movimientos: %3d   estados cerrados: %7d   tiempo: %.2f s\n",
            nombre, res.status, length(res.path) - 1, res.closedsetsize, t)
end

# EJERCICIO: prueba con otras semillas (por ejemplo, Random.seed!(2026)).
# ¿Cuál deja de ser viable? ¿Sigue la voraz dando caminos largos?


#============================================================================
11. TODOS LOS DÍGITOS DEL REY

Insertar operadores aritméticos (+, −, ×, ÷) entre los dígitos 0 1 2 ... 9
para que la expresión resultante valga 100 (con la precedencia habitual:
× y ÷ antes que + y −). Por ejemplo: 0+1+2+3+4+5+6+7+8×9 = 100.

Como espacio de estados:
  - Estado: la lista de operadores ya elegidos para los primeros huecos
    (hay 9 huecos, entre cada dos dígitos consecutivos).
  - Estado inicial: la lista vacía.
  - Transiciones: elegir el operador del siguiente hueco (4 sucesores).
  - Objetivo: los 9 huecos rellenos y la expresión vale 100.
Es un árbol de profundidad 9 con 4⁹ = 262 144 hojas: lo recorremos en
profundidad (DFS), que solo necesita memoria para una rama.
============================================================================#

## ─── 11.1 Modelo y búsqueda ──────────────────────────────────────────────

const OPERADORES = ['+', '-', '*', '/']

# Valor de 0 op₁ 1 op₂ 2 ... respetando la precedencia: se acumula una lista de
# sumandos; × y ÷ modifican el último sumando, + y − empiezan uno nuevo.
# Usamos números racionales (//) para que las divisiones sean exactas.
function valor_rey(ops)
    sumandos = [0 // 1]
    for (i, op) in enumerate(ops)        # el hueco i va entre los dígitos i-1 e i
        if op == '+'
            push!(sumandos, i // 1)
        elseif op == '-'
            push!(sumandos, -i // 1)
        elseif op == '*'
            sumandos[end] *= i
        else
            sumandos[end] /= i
        end
    end
    return sum(sumandos)
end

sucesores_rey(ops) = length(ops) < 9 ? [vcat(ops, op) for op in OPERADORES] : Vector{Char}[]
es_solucion_rey(ops, _) = length(ops) == 9 && valor_rey(ops) == 100
expresion_rey(ops) = "0" * join(["$(op)$(i)" for (i, op) in enumerate(ops)]) * " = 100"

sol_rey = @time DFS(sucesores_rey, Char[], nothing; isgoal = es_solucion_rey)
println(sol_rey.status, ": ", expresion_rey(sol_rey.path[end]))

## ─── 11.2 ¿Cuántas soluciones hay? ───────────────────────────────────────

# Recorremos el árbol entero (como DFS, pero sin parar en la primera solución)
function todas_las_soluciones(ops = Char[])
    if length(ops) == 9
        return es_solucion_rey(ops, nothing) ? [ops] : Vector{Char}[]
    end
    return reduce(vcat, [todas_las_soluciones(s) for s in sucesores_rey(ops)])
end
soluciones_rey = todas_las_soluciones()
println(length(soluciones_rey), " soluciones; por ejemplo:")
foreach(ops -> println("  ", expresion_rey(ops)), soluciones_rey[1:5])

# EJERCICIO: permite también CONCATENAR dígitos (por ejemplo 0+12+3×...),
# como un quinto operador. ¿Cuántas soluciones hay ahora?


#============================================================================
12. PROBLEMAS PROPUESTOS

En la relación de problemas de clase hay muchos problemas propuestos que pueden
resolverse como una búsqueda en Espacios de Estados. Por ejemplo:

TORRES DE HANOI
Se tienen N discos (en el problema clásico, N=3) de distinto tamaño apilados
sobre una base A de manera que cada disco se encuentra sobre uno de mayor radio.
Existen otras dos bases vacías, B y C. Haciendo uso únicamente de las 3 bases,
el objetivo es llevar todos los discos de la base A hasta la base C. Solo se
puede mover un disco a la vez, y cada disco puede descansar solamente en las
bases o sobre otro disco de tamaño superior, pero no en el suelo.

JUEGO DE LAS CIFRAS (Cifras y Letras)
Dada una colección de 6 números, C, y un número objetivo, O, encontrar la
combinación aritmética entre los elementos de C que se aproxima lo más posible
a O.
============================================================================#
