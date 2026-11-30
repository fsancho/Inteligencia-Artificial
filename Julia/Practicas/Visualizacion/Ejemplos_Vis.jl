#============================================================================

Ejemplos_Vis.jl — Ver lo que hacen los algoritmos

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots; los GIF, también.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.
  - Los comentarios son la explicación; las líneas `# EJERCICIO` son enunciados.

IDEA CENTRAL: la librería Vis.jl dibuja en UNA línea los objetos del
libro (tableros, laberintos, árboles, grafos, dominios de un CSP...) a
partir de los mismos datos que devuelven los algoritmos. No hace falta saber
Plots. Y cuando queremos ver algo que el algoritmo no devuelve (qué estados ha
explorado, por dónde ha pasado), lo "espiamos" con `registrar_llamadas`, sin
tocar el algoritmo.

ÍNDICE
  0. Preparación
  1. Tableros: la función base
  2. Búsqueda en laberintos: BFS frente a A*
  3. El 8-puzzle: camino solución, árbol de búsqueda y animación
  4. N reinas como búsqueda: ver bajar la heurística
  5. N reinas como CSP: solución y poda de dominios con AC-3
  6. Sudoku como CSP: lo que hace la propagación
  7. Coloreado de mapas como CSP
  8. El resto de la librería (curvas, TSP, fronteras de decisión)
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

# Ejecuta VS Code con la carpeta de este fichero como directorio de trabajo
# (o ajusta las rutas de los include).
include("../../IALib/Vis.jl")        # la librería de visualización (carga Plots)
include("../../IALib/Search.jl")     # BFS, DFS, iterative_DFS, astar
include("../../IALib/CSP.jl")        # CSP, AC3!, solve_BT, ...

using Random
Random.seed!(2026)


#============================================================================
1. TABLEROS: LA FUNCIÓN BASE
============================================================================#

## ─── 1.1 Una matriz es un tablero ─────────────────────────────────────────

# `dibujar_tablero(M)` dibuja la matriz M casilla a casilla. La casilla (i, j)
# es la fila i y la columna j, como en la matriz: la fila 1 queda ARRIBA, así
# que el dibujo coincide con lo que ves en el REPL.
M = [1 2 3
     4 5 6]
dibujar_tablero(M)

## ─── 1.2 Colores, textos y casillas resaltadas ───────────────────────────

# Todo se controla con funciones del valor de la casilla:
#   color = v -> ...   (color de fondo)      texto = v -> ...  (qué se escribe)
dibujar_tablero(M; color = v -> iseven(v) ? :lightblue : :white,
                   texto = v -> iseven(v) ? "par" : "",
                   resaltar = [(1, 1)])

# Las funciones específicas (reinas, sudoku, puzzle, 3 en raya) son solo
# llamadas a `dibujar_tablero` con los colores y textos adecuados.
dibujar_tres_en_raya([1, 2, 0,
                      2, 1, 0,
                      0, 2, 1])      # la línea ganadora se resalta sola


#============================================================================
2. BÚSQUEDA EN LABERINTOS: BFS FRENTE A A*
============================================================================#

## ─── 2.1 El laberinto ─────────────────────────────────────────────────────

# Escribimos el laberinto como texto ('X' = muro, '.' = libre), que es más
# cómodo de leer, y lo convertimos en una matriz de 0 (libre) y 1 (muro).
# (No usamos '#' porque una línea que empieza por "##" es, para VS Code, el
# comienzo de una celda nueva.)
plano = """
.....X..............
.XXX.X.XXXXX.XXXXXX.
.X...X.....X......X.
.X.XXXXXXX.XXXXXX.X.
.X.......X......X...
.XXXXXXX.XXXXXX.XXX.
.......X......X.....
XXXXXX.XXXXXX.XXXXX.
.....X......X.......
.XXX.XXXXXX.XXXXXXX.
...X................
"""
filas_plano = split(strip(plano), '\n')
lab = [filas_plano[i][j] == 'X' ? 1 : 0 for i in 1:length(filas_plano), j in 1:length(filas_plano[1])]

dibujar_rejilla(lab)

## ─── 2.2 El problema de búsqueda ─────────────────────────────────────────

# Estados: posiciones (fila, columna). Vecinos: las 4 casillas adyacentes
# que están dentro del laberinto y no son muro.
function vecinos_lab(pos)
    i, j = pos
    candidatas = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
    return [(a, b) for (a, b) in candidatas
            if 1 <= a <= size(lab, 1) && 1 <= b <= size(lab, 2) && lab[a, b] == 0]
end

# Heurística: distancia de Manhattan (admisible: nunca sobreestima)
manhattan(s, g) = abs(s[1] - g[1]) + abs(s[2] - g[2])

inicio = (1, 1)
meta = (11, 20)

## ─── 2.3 Espiar qué estados expande cada algoritmo ───────────────────────

# Los algoritmos de Search.jl llaman a `vecinos(s)` justo cuando EXPANDEN el
# estado s. Si les damos una versión "espiada" de vecinos_lab, que apunta
# cada estado que recibe, obtenemos la lista de estados explorados, en orden.
vecinos_bfs, explorados_bfs = registrar_llamadas(vecinos_lab)
sol_bfs = BFS(vecinos_bfs, inicio, meta)

vecinos_astar, explorados_astar = registrar_llamadas(vecinos_lab)
sol_astar = astar(vecinos_astar, inicio, meta; heuristic = manhattan)

# Los dos encuentran un camino óptimo (misma longitud)...
println("BFS: ", length(sol_bfs.path) - 1, " pasos.   A*: ", length(sol_astar.path) - 1, " pasos")

## ─── 2.4 ...pero no exploran lo mismo ─────────────────────────────────────

# Azul claro = explorado, amarillo = camino. BFS avanza en "ondas" en todas
# las direcciones; A* se deja guiar por la heurística hacia la meta.
dibujar_rejilla(lab; camino = sol_bfs.path, explorados = explorados_bfs, titulo = "BFS")

##
dibujar_rejilla(lab; camino = sol_astar.path, explorados = explorados_astar, titulo = "A*")

# Pon las dos figuras lado a lado con `plot(fig1, fig2)`:
plot(dibujar_rejilla(lab; camino = sol_bfs.path, explorados = explorados_bfs),
     dibujar_rejilla(lab; camino = sol_astar.path, explorados = explorados_astar),
     layout = (2, 1), size = (650, 700))

## ─── 2.5 Animar el orden de exploración ──────────────────────────────────

# `animar(estados, dibujar)` crea un GIF: un fotograma por cada estado.
# Aquí cada "estado" es un número k y el fotograma muestra los k primeros
# explorados: vemos crecer la frontera de la búsqueda.
explorados_unicos = unique(explorados_astar)
animar(1:length(explorados_unicos),
       k -> dibujar_rejilla(lab; explorados = explorados_unicos[1:k], inicio, meta);
       fps = 8, archivo = "astar_laberinto.gif", pasos = false)

# EJERCICIO: haz la misma animación con BFS y con DFS. ¿Qué forma tiene la
# frontera de cada uno?
# EJERCICIO: multiplica la heurística por 3 (`heuristic = (s, g) -> 3manhattan(s, g)`).
# ¿Explora menos? ¿Sigue encontrando el camino más corto? ¿Por qué?


#============================================================================
3. EL 8-PUZZLE
============================================================================#

## ─── 3.1 Estados y vecinos ───────────────────────────────────────────────

# Un estado es una matriz 3×3 con 0 en el hueco. Los vecinos se obtienen
# moviendo el hueco arriba, abajo, izquierda o derecha.
OBJETIVO_8 = [1 2 3
              4 5 6
              7 8 0]

function vecinos_8puzzle(M)
    hueco = findfirst(==(0), M)
    resultado = Matrix{Int}[]
    for d in (CartesianIndex(-1, 0), CartesianIndex(1, 0), CartesianIndex(0, -1), CartesianIndex(0, 1))
        destino = hueco + d
        if checkbounds(Bool, M, destino)
            N = copy(M)
            N[hueco], N[destino] = N[destino], N[hueco]
            push!(resultado, N)
        end
    end
    return resultado
end

# Heurística: número de fichas descolocadas (sin contar el hueco)
descolocadas(M, objetivo) = count(i -> M[i] != 0 && M[i] != objetivo[i], eachindex(M))

inicial_8 = [4 1 3
             7 2 5
             0 8 6]

# Verde = ficha en su sitio, naranja = descolocada. La heurística es contar
# las casillas naranjas.
dibujar_puzzle(inicial_8; objetivo = OBJETIVO_8)

## ─── 3.2 Resolver y ver el camino completo ───────────────────────────────

sol_8 = astar(vecinos_8puzzle, inicial_8, OBJETIVO_8; heuristic = descolocadas)

# `dibujar_secuencia` dibuja todos los estados del camino en una cuadrícula.
# Su segundo argumento es la función que dibuja UN estado.
dibujar_secuencia(sol_8.path, s -> dibujar_puzzle(s; objetivo = OBJETIVO_8))

## ─── 3.3 El mismo camino, animado ────────────────────────────────────────

animar(sol_8.path, s -> dibujar_puzzle(s; objetivo = OBJETIVO_8); archivo = "8puzzle.gif")

## ─── 3.4 El árbol de búsqueda ─────────────────────────────────────────────

# El espacio de estados, desplegado como árbol a partir del inicial: los hijos
# de un nodo son... sus vecinos. Por eso `dibujar_arbol` recibe la misma
# función `vecinos_8puzzle` que usa la búsqueda. `texto_matriz` convierte cada
# estado en una etiqueta de 3 líneas. La rama de la solución, en amarillo.
dibujar_arbol(inicial_8, vecinos_8puzzle; max_profundidad = 3, camino = sol_8.path,
              etiqueta = M -> texto_matriz(M; hueco = 0), tam_texto = 7)

# Observa los estados repetidos: muchos hijos deshacen el último movimiento
# y vuelven al estado del abuelo. Para eso sirve el conjunto de cerrados.
# EJERCICIO: colorea cada nodo según su heurística, con
#   color = M -> descolocadas(M, OBJETIVO_8)
# ¿Baja la heurística a lo largo de la rama solución?


#============================================================================
4. N REINAS COMO BÚSQUEDA: VER BAJAR LA HEURÍSTICA
============================================================================#

## ─── 4.1 Estados ──────────────────────────────────────────────────────────

# Estado: vector `filas`, donde filas[c] es la fila de la reina de la columna c.
# Las reinas en rojo están amenazadas, y cada línea roja es una amenaza.
dibujar_reinas([1, 2, 3, 4, 5, 6])

## ─── 4.2 Búsqueda con la heurística "número de amenazas" ─────────────────

# Vecinos: mover una reina una fila arriba o abajo (como en Busquedas.jl)
function vecinos_reinas(s)
    resultado = []
    for c in eachindex(s), paso in (-1, 1)
        t = copy(s)
        t[c] += paso
        if 1 <= t[c] <= length(s)
            push!(resultado, t)
        end
    end
    return resultado
end

amenazas(s) = count(s[a] == s[b] || abs(s[a] - s[b]) == b - a
                    for a in 1:length(s)-1 for b in a+1:length(s))

sol_reinas = astar(vecinos_reinas, collect(1:6), nothing;
                   isgoal = (s, g) -> amenazas(s) == 0,
                   heuristic = (s, g) -> amenazas(s))

# Cada paso mueve una reina, y las líneas rojas van desapareciendo.
animar(sol_reinas.path, dibujar_reinas; archivo = "reinas_busqueda.gif")

## ─── 4.3 Y la evolución de la heurística, como curva ─────────────────────

dibujar_curvas(amenazas.(sol_reinas.path); x = 0:length(sol_reinas.path)-1,
               xlabel = "Paso", ylabel = "Amenazas",
               titulo = "Heurística a lo largo del camino")

# EJERCICIO: ¿la curva baja siempre? Si no, ¿qué significa eso para la
# heurística? (Pista: ¿es consistente?)


#============================================================================
5. N REINAS COMO CSP
============================================================================#

## ─── 5.1 El CSP ───────────────────────────────────────────────────────────

# Mismo modelo que en SatRestricciones.jl: una variable :r1, ..., :rN por
# columna, cuyo valor es la fila de la reina.
function csp_reinas(n)
    variables = [Symbol("r$i") for i in 1:n]
    dominios = Dict(v => collect(1:n) for v in variables)
    restricciones = Constraint[]
    for i in 1:n, j in (i+1):n
        vi, vj = variables[i], variables[j]
        push!(restricciones, Constraint([vi, vj], a -> a[vi] != a[vj], "$vi ≠ $vj"))
        push!(restricciones, Constraint([vi, vj], a -> abs(a[vi] - a[vj]) != j - i,
                                        "|$vi - $vj| ≠ $(j - i)"))
    end
    return CSP(variables, dominios, restricciones)
end

reinas8 = csp_reinas(8)
sol_csp = solve_BT(reinas8)

# `dibujar_reinas` acepta directamente la asignación del CSP (un Dict)
dibujar_reinas(sol_csp)

## ─── 5.2 ¿Qué poda AC-3? ─────────────────────────────────────────────────

# Al principio AC-3 no puede podar nada: con dominios completos, todo valor
# tiene apoyo. Pero si FIJAMOS una reina (r1 = 3, como haría el backtracking),
# la propagación elimina valores de las demás.
dominios_fijados = copy(reinas8.domains)
dominios_fijados[:r1] = [3]
reinas8_r1 = CSP(reinas8.variables, dominios_fijados, reinas8.constraints)
consistente, D = AC3!(reinas8_r1)

# Verde = valor que sigue en el dominio; ✗ rojo = valor podado por AC-3
dibujar_dominios(D; original = reinas8.domains, titulo = "Dominios tras fijar r1 = 3 y aplicar AC-3")

# EJERCICIO: fija también r2 = 1 y vuelve a aplicar AC-3. ¿Queda algún
# dominio vacío? ¿Qué le diría eso al backtracking?


#============================================================================
6. SUDOKU COMO CSP
============================================================================#

## ─── 6.1 El tablero ───────────────────────────────────────────────────────

# 0 = casilla vacía
sudoku = [5 3 0 0 7 0 0 0 0
          6 0 0 1 9 5 0 0 0
          0 9 8 0 0 0 0 6 0
          8 0 0 0 6 0 0 0 3
          4 0 0 8 0 3 0 0 1
          7 0 0 0 2 0 0 0 6
          0 6 0 0 0 0 2 8 0
          0 0 0 4 1 9 0 0 5
          0 0 0 0 8 0 0 7 9]

dibujar_sudoku(sudoku)

## ─── 6.2 El CSP ───────────────────────────────────────────────────────────

# Variables: una por casilla, :x11, :x12, ..., :x99 (fila y columna).
# Dominios: {1..9}, o solo el número dado si la casilla es una pista.
# Restricciones: dos casillas de la misma fila, columna o caja deben ser
# distintas (restricciones binarias ≠, que es lo que procesa AC-3).
casilla(i, j) = Symbol("x$(i)$(j)")
misma_caja(i, j, k, l) = div(i - 1, 3) == div(k - 1, 3) && div(j - 1, 3) == div(l - 1, 3)

function csp_sudoku(S)
    variables = [casilla(i, j) for i in 1:9 for j in 1:9]
    dominios = Dict(casilla(i, j) => (S[i, j] == 0 ? collect(1:9) : [S[i, j]])
                    for i in 1:9 for j in 1:9)
    restricciones = Constraint[]
    for i in 1:9, j in 1:9, k in 1:9, l in 1:9
        # Cada par de casillas una sola vez: (i, j) antes que (k, l)
        if (i, j) < (k, l) && (i == k || j == l || misma_caja(i, j, k, l))
            a, b = casilla(i, j), casilla(k, l)
            push!(restricciones, Constraint([a, b], asig -> asig[a] != asig[b], "$a ≠ $b"))
        end
    end
    return CSP(variables, dominios, restricciones)
end

csp_sud = csp_sudoku(sudoku)
println(length(csp_sud.variables), " variables, ", length(csp_sud.constraints), " restricciones")

## ─── 6.3 Lo que hace la propagación ──────────────────────────────────────

# Aplicamos AC-3 y dibujamos los dominios que quedan como "candidatos" en
# pequeño dentro de cada casilla vacía. Las casillas con un solo candidato
# ya están resueltas por pura propagación, sin buscar. En este sudoku (fácil)
# AC-3 lo resuelve ENTERO; en CSP/SatRestricciones.jl hay uno difícil en el que
# no deduce ninguna casilla y sí quedan candidatos.
consistente, D_sud = AC3!(csp_sud)
candidatos = [D_sud[casilla(i, j)] for i in 1:9, j in 1:9]
resueltas_por_AC3 = [length(c) == 1 ? only(c) : 0 for c in candidatos]

dibujar_sudoku(resueltas_por_AC3; inicial = sudoku, candidatos,
               titulo = "Tras AC-3: azul = deducido, pequeño = candidatos")

## ─── 6.4 Terminar con backtracking sobre los dominios reducidos ──────────

# Es exactamente la estrategia "AC-3 + backtracking": buscamos, pero ya con
# los dominios podados (muchos menos valores que probar).
csp_reducido = CSP(csp_sud.variables, D_sud, csp_sud.constraints)
sol_sud = solve_BT(csp_reducido)
solucion = [sol_sud[casilla(i, j)] for i in 1:9, j in 1:9]

dibujar_sudoku(solucion; inicial = sudoku)

# EJERCICIO: prueba con un sudoku "difícil" (busca uno en internet): ¿cuántas
# casillas resuelve AC-3 ahora por sí solo?


#============================================================================
7. COLOREADO DE MAPAS COMO CSP
============================================================================#

## ─── 7.1 El mapa de Australia como grafo ─────────────────────────────────

# Un mapa es un grafo: un vértice por región, una arista entre regiones vecinas.
australia = Dict(:WA => [:NT, :SA], :NT => [:WA, :SA, :Q],
                 :SA => [:WA, :NT, :Q, :NSW, :V], :Q => [:NT, :SA, :NSW],
                 :NSW => [:Q, :SA, :V], :V => [:SA, :NSW], :T => Symbol[])

# Posiciones aproximadas en el mapa (para que el dibujo se parezca a Australia)
posiciones = Dict(:WA => (0, 0), :NT => (2, 1.5), :SA => (2.5, -0.5), :Q => (4.5, 1),
                  :NSW => (5, -1), :V => (4, -2.2), :T => (4.5, -3.5))
dibujar_grafo(australia, posiciones)

## ─── 7.2 Resolver y colorear ──────────────────────────────────────────────

regiones = collect(keys(australia))
colores_mapa = Dict(r => ["Rojo", "Verde", "Azul"] for r in regiones)
restricciones_mapa = Constraint[]
for r in regiones, s in australia[r]
    if r < s          # cada frontera una sola vez
        push!(restricciones_mapa, Constraint([r, s], a -> a[r] != a[s], "$r ≠ $s"))
    end
end
sol_mapa = solve_BT(CSP(regiones, colores_mapa, restricciones_mapa))

# Los valores "Rojo", "Verde", "Azul" se entienden directamente como colores
dibujar_grafo(australia, posiciones; colores = sol_mapa, titulo = "Coloreado con 3 colores")

# EJERCICIO: ¿y con 2 colores? ¿Qué devuelve solve_BT? ¿Qué región lo impide?


#============================================================================
8. EL RESTO DE LA LIBRERÍA
   (se usará en los temas de Optimización y Aprendizaje; aquí, con datos
   inventados, solo para ver qué hace cada función)
============================================================================#

## ─── 8.1 Curvas de convergencia ──────────────────────────────────────────

# Varias series con nombre: vector de pares "nombre" => valores
iteraciones = 1:200
dibujar_curvas(["rápido" => 100 .* exp.(-0.05 .* iteraciones),
                "lento" => 100 .* exp.(-0.01 .* iteraciones)];
               escala_log = true, ylabel = "Error")

## ─── 8.2 Curvas de nivel y trayectoria de un descenso ────────────────────

# Una función de dos variables (en la forma f(θ) de Opt.jl) y su gradiente
f(θ) = θ[1]^2 + 10θ[2]^2
∇f(θ) = [2θ[1], 20θ[2]]

# Descenso de gradiente mínimo, escrito aquí para el ejemplo. Espiamos ∇f con
# `registrar_llamadas` para obtener los puntos por los que pasa.
∇f_espiado, trayectoria = registrar_llamadas(∇f)
θ = [-4.0, 1.5]
for t in 1:40
    global θ = θ .- 0.09 .* ∇f_espiado(θ)
end
dibujar_curvas_nivel(f, -5:0.05:5, -2:0.05:2; trayectorias = trayectoria,
                     titulo = "Descenso de gradiente (η = 0.09)")

# EJERCICIO: repite con η = 0.04 y compara las dos trayectorias en la misma
# figura con `trayectorias = ["η=0.09" => t1, "η=0.04" => t2]`.

## ─── 8.2b La misma función como paisaje 3D ──────────────────────────────

# `dibujar_superficie` recibe lo mismo que `dibujar_curvas_nivel`, pero dibuja la
# altura f(x, y) como una superficie, con la trayectoria "bajando" por ella.
# `camara = (giro, elevación)` cambia el punto de vista. Para poder girarla con
# el ratón, ejecuta antes `plotly()` (viene con Plots; `gr()` para volver).
dibujar_superficie(f, -5:0.2:5, -2:0.1:2; trayectorias = trayectoria,
                   titulo = "El mismo descenso, en 3D", camara = (40, 35))

## ─── 8.3 Rutas del viajante (TSP) ────────────────────────────────────────

ciudades = rand(15, 2)
dibujar_ruta_tsp(ciudades, randperm(15))   # una ruta al azar: ¡muy mala!

## ─── 8.4 Fronteras de decisión ────────────────────────────────────────────

# `dibujar_frontera(f, X, y)`: f recibe una matriz de puntos (una fila por
# punto) y devuelve la clase predicha para cada uno (como en ML.jl).
X = randn(200, 2)
y = [x[1] * x[2] > 0 ? "mismo signo" : "distinto signo" for x in eachrow(X)]
clasificador(Xm) = [x[1] * x[2] > 0 ? "mismo signo" : "distinto signo" for x in eachrow(Xm)]
dibujar_frontera(clasificador, X, y)
