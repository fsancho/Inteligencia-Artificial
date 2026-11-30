#=
FIGURAS DEL TEMA "BÚSQUEDAS EN ESPACIOS DE ESTADOS"
===================================================

Genera las figuras y animaciones propias del tema (Temas/Espacios_de_Estados/index.html)
con las librerías del libro: Search.jl (BFS, DFS, A*) y Vis.jl (dibujar_grafo,
dibujar_arbol, dibujar_puzzle, dibujar_rejilla, registrar_llamadas, animar...).
Todo lo aleatorio lleva semilla fija: el resultado es siempre el mismo.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda alrededor de un minuto):

    julia --project=. Temas/Espacios_de_Estados/img/figuras.jl
    julia --project=. Temas/Espacios_de_Estados/img/figuras.jl astar   # solo las que contienen "astar"

Escribe en esta misma carpeta (img/):

    grafo_espacio_estados.png   un espacio de estados como grafo dirigido (S ... G) con
                                un camino solución resaltado
    grafo_frente_arbol.png      el mismo grafo y su árbol de búsqueda desde S: cada nodo
                                del árbol es un camino completo del grafo
    arbol_terminologia.png      raíz, hojas, padre/hijo, niveles, profundidad y factor
                                de ramificación de un árbol
    tres_en_raya_espacio.png    parte del espacio de estados del 3 en raya: es un grafo
                                (a un mismo estado se llega por dos caminos)
    arbol_en_grafo.gif          un árbol enraizado (en anchura) creciendo dentro de un grafo
    misioneros_canibales.png    el espacio de estados completo de misioneros y caníbales,
                                con la solución de BFS resaltada
    puzzle15.png                el 15-puzzle desordenado y ordenado
    arbol_8puzzle.png           dos niveles del árbol de búsqueda del 8-puzzle y los
                                campos de un nodo
    bfs_dfs.gif                 orden en que BFS y DFS visitan los nodos del mismo árbol
    astar_laberinto.gif         estados que expande A* en un laberinto y camino que encuentra
    frontera_busqueda.png       nodos explorados, frontera y sin explorar tras unas expansiones de BFS
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Search.jl"))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))
using Random

const CARPETA = @__DIR__

# Con argumentos, solo se generan las figuras cuyo nombre contiene alguno de ellos
quiero(nombre) = isempty(ARGS) || any(a -> occursin(a, nombre), ARGS)

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end

# Guarda una animación (los GIF, con la resolución de pantalla, para que pesen poco)
function guardar_gif(estados, dibujar, nombre; fps = 2, pausa_final = 4)
    ruta = joinpath(CARPETA, nombre)
    animar(estados, dibujar; fps = fps, archivo = ruta, pasos = false, pausa_final = pausa_final)
    println("Escrita: ", ruta, " (", round(filesize(ruta) / 1024, digits = 1), " KB)")
end


##
#= 1. UN ESPACIO DE ESTADOS COMO GRAFO =========================================
Un grafo dirigido pequeño: S es el estado inicial y G el final. El camino que
devuelve BFS (S → d → e → r → f → G) se resalta.
=============================================================================#
const G_EJEMPLO = Dict(
    :S => [:d, :e, :p], :d => [:b, :c, :e], :b => [:a], :c => [:a],
    :e => [:h, :r], :h => [:p, :q], :p => [:q], :r => [:f], :f => [:c, :G])
const POS_EJEMPLO = Dict(
    :S => (0.0, 1.0), :p => (1.0, 0.0), :q => (2.4, -0.2), :d => (2.0, 1.6),
    :b => (0.6, 2.5), :a => (1.7, 3.3), :c => (3.4, 2.6), :e => (4.0, 1.9),
    :h => (3.4, 0.6), :r => (5.0, 0.0), :f => (5.6, 1.6), :G => (5.8, 3.3))
vecinos_ejemplo(s) = get(G_EJEMPLO, s, Symbol[])
camino_ejemplo = BFS(vecinos_ejemplo, :S, :G).path

if quiero("grafo_espacio_estados")
    p = dibujar_grafo(G_EJEMPLO, POS_EJEMPLO; dirigido = true, camino = camino_ejemplo,
                      titulo = "Espacio de estados (grafo)")
    plot!(p, size = (520, 420))
    guardar(p, "grafo_espacio_estados.png")
end

##
#= 2. GRAFO FRENTE A ÁRBOL DE BÚSQUEDA ==========================================
El árbol de búsqueda desde S se obtiene con dibujar_arbol usando como `hijos` la
propia función de vecinos: los estados se repiten (a, c, q... aparecen varias veces)
porque cada nodo del árbol representa un CAMINO distinto desde S.
=============================================================================#
if quiero("grafo_frente_arbol")
    p1 = dibujar_grafo(G_EJEMPLO, POS_EJEMPLO; dirigido = true, camino = camino_ejemplo,
                       titulo = "Grafo del espacio de estados")
    p2 = dibujar_arbol(:S, vecinos_ejemplo; max_profundidad = 10, camino = camino_ejemplo,
                       tam_texto = 9, titulo = "Árbol de búsqueda desde S")
    p = plot(p1, p2, layout = grid(1, 2, widths = [0.36, 0.64]), size = (1200, 480),
             plot_title = "Cada nodo del árbol es un camino completo del grafo",
             plot_titlefontsize = 12)
    guardar(p, "grafo_frente_arbol.png")
end

##
#= 3. TERMINOLOGÍA DE ÁRBOLES ==================================================
Un árbol con la raíz en el nivel 0; se señalan la raíz, una hoja, un padre y su
hijo, los niveles, la profundidad (máximo nivel) y el factor de ramificación
(máximo número de hijos de un nodo).
=============================================================================#
if quiero("arbol_terminologia")
    hijos_t = Dict(:A => [:B, :C, :D], :B => [:E, :F], :D => [:G], :F => [:H, :I], :G => [:J])
    p = dibujar_arbol(:A, n -> get(hijos_t, n, Symbol[]); tam_texto = 10, tam_nodo = 16,
                      ancho = 720, alto = 420, titulo = "")
    # Posiciones (las que calcula dibujar_arbol): hojas E=0, H=1, I=2, C=3, J=4
    azul = :steelblue
    nota(x, y, s; al = :left) = annotate!(p, x, y, text(s, 10, azul, al))
    flecha(x1, y1, x2, y2) = plot!(p, [x1, x2], [y1, y2], arrow = arrow(:closed, :head, 0.3, 0.3),
                                   color = azul, linewidth = 1.2, label = "")
    plot!(p, xlims = (-1.9, 5.6), ylims = (-3.6, 0.5))
    # Niveles, a la izquierda
    for nivel in 0:3
        annotate!(p, -1.85, -nivel, text("Nivel $nivel", 10, :firebrick, :left))
    end
    # Posiciones de los nodos: E = 0, H = 1, I = 2, C = 3, J = G = D = 4,
    # F = 1,5, B = 0,75, A = 2,375 (y = −nivel)
    flecha(3.2, 0.25, 2.55, 0.05);    nota(3.25, 0.25, "Raíz")
    flecha(3.55, -1.6, 3.12, -1.15);  nota(3.45, -1.72, "Hoja")
    flecha(-0.25, -1.2, 0.58, -1.03); nota(-1.0, -1.25, "Padre (de E y F)")
    flecha(-0.75, -1.9, -0.15, -1.98); nota(-1.3, -1.9, "Hijo")
    # Profundidad (a la derecha) y factor de ramificación (abajo)
    plot!(p, [5.2, 5.2], [0, -3], color = azul, linewidth = 1, label = "")
    for y in (0, -3)
        plot!(p, [5.1, 5.3], [y, y], color = azul, linewidth = 1, label = "")
    end
    annotate!(p, 5.35, -1.5, text("Profundidad = 3", 10, azul, :left, rotation = 90))
    annotate!(p, 1.8, -3.45, text("Factor de ramificación = 3 (los hijos de la raíz)", 10, azul, :center))
    plot!(p, xlims = (-1.9, 5.7))
    guardar(p, "arbol_terminologia.png")
end

##
#= 4. EL ESPACIO DEL 3 EN RAYA ES UN GRAFO =====================================
Unos cuantos estados del 3 en raya unidos por flechas (un movimiento). Al estado de
abajo se llega por dos caminos distintos: el espacio no es un árbol, sino un grafo.
Cada tablero se dibuja a mano en el mismo lienzo (dibujar_tres_en_raya crea una
figura por tablero y aquí queremos flechas entre ellos).
=============================================================================#
function tablero!(p, s, x0, y0; lado = 1.0)
    c = lado / 3
    plot!(p, Shape([x0, x0 + lado, x0 + lado, x0], [y0, y0, y0 + lado, y0 + lado]),
          fillcolor = :white, linecolor = :gray30, linewidth = 1.5, label = "")
    for k in 1:2
        plot!(p, [x0 + k * c, x0 + k * c], [y0, y0 + lado], color = :gray50, label = "")
        plot!(p, [x0, x0 + lado], [y0 + k * c, y0 + k * c], color = :gray50, label = "")
    end
    for i in 1:3, j in 1:3
        v = s[i, j]
        v == ' ' && continue
        annotate!(p, x0 + (j - 0.5) * c, y0 + lado - (i - 0.5) * c,
                  text(string(v), 13, v == 'X' ? :royalblue : :crimson, :center))
    end
end

function flecha_entre!(p, (x1, y1), (x2, y2); lado = 1.0)
    # De la mitad inferior del tablero de origen a la superior del de destino
    plot!(p, [x1 + lado / 2, x2 + lado / 2], [y1, y2 + lado], color = :gray30,
          arrow = arrow(:closed, :head, 0.25, 0.25), linewidth = 1, label = "")
end

if quiero("tres_en_raya")
    t(filas...) = permutedims(hcat([collect(f) for f in filas]...))
    estados = Dict(
        :vacio => (t("   ", "   ", "   "), (4.0, 6.0)),
        :x11   => (t("X  ", "   ", "   "), (1.2, 4.0)),
        :x12   => (t(" X ", "   ", "   "), (4.0, 4.0)),
        :x22   => (t("   ", " X ", "   "), (6.6, 4.0)),
        :x11o22 => (t("X  ", " O ", "   "), (0.0, 2.0)),
        :x11o12 => (t("XO ", "   ", "   "), (1.6, 2.0)),
        :x11o13 => (t("X O", "   ", "   "), (3.2, 2.0)),
        :x22o13 => (t("  O", " X ", "   "), (6.6, 2.0)),
        :final  => (t("X O", " X ", "   "), (4.9, 0.0)))
    aristas = [(:vacio, :x11), (:vacio, :x12), (:vacio, :x22), (:x11, :x11o22),
               (:x11, :x11o12), (:x11, :x11o13), (:x22, :x22o13),
               (:x11o13, :final), (:x22o13, :final)]
    p = plot(aspect_ratio = :equal, legend = false, axis = false, grid = false, ticks = false,
             xlims = (-0.3, 7.9), ylims = (-0.3, 7.2), size = (560, 500))
    for (a, b) in aristas
        flecha_entre!(p, estados[a][2], estados[b][2])
    end
    for (s, pos) in values(estados)
        tablero!(p, s, pos...)
    end
    # Puntos suspensivos: el espacio sigue (muchos más estados)
    for (x, y) in [(4.5, 3.4), (0.5, 1.4), (2.1, 1.4)]
        annotate!(p, x, y, text("···", 14, :gray30, :center))
    end
    plot!(p, [4.5, 4.5], [4.0, 3.6], color = :gray30, label = "")
    annotate!(p, 7.05, 0.5, text("se llega por\ndos caminos", 9, :gray25, :left))
    plot!(p, xlims = (-0.3, 8.6))
    guardar(p, "tres_en_raya_espacio.png")
end

##
#= 5. UN ÁRBOL ENRAIZADO DENTRO DE UN GRAFO (animación) ========================
Un grafo geométrico aleatorio (vértices al azar unidos si están cerca) y el árbol
de BFS que crece desde una raíz, nivel a nivel: las aristas del árbol son un
subconjunto de las del grafo, y otra raíz daría otro árbol del mismo espacio.
=============================================================================#
if quiero("arbol_en_grafo")
    Random.seed!(7)
    n = 45
    puntos = [(rand() * 2.0, rand()) for _ in 1:n]
    distancia(a, b) = hypot(puntos[a][1] - puntos[b][1], puntos[a][2] - puntos[b][2])
    vecinos_g = Dict(a => [b for b in 1:n if b != a && distancia(a, b) < 0.33] for a in 1:n)
    raiz = argmin([hypot(puntos[k][1] - 1.0, puntos[k][2] - 0.5) for k in 1:n])   # el más céntrico

    # BFS a mano, guardando el padre y el nivel de cada vértice alcanzado
    padre = Dict(raiz => 0)
    nivel = Dict(raiz => 0)
    cola = [raiz]
    while !isempty(cola)
        a = popfirst!(cola)
        for b in vecinos_g[a]
            if !haskey(padre, b)
                padre[b] = a
                nivel[b] = nivel[a] + 1
                push!(cola, b)
            end
        end
    end
    max_nivel = maximum(values(nivel))

    function dibujar_arbol_en_grafo(L)
        p = plot(aspect_ratio = :equal, legend = false, axis = false, grid = false, ticks = false,
                 size = (640, 360), xlims = (-0.05, 2.05), ylims = (-0.05, 1.05),
                 title = "Árbol en anchura desde la raíz (en rojo): nivel $L", titlefontsize = 11)
        for a in 1:n, b in vecinos_g[a]
            a < b && plot!(p, [puntos[a][1], puntos[b][1]], [puntos[a][2], puntos[b][2]],
                           color = :gray80, linewidth = 1, label = "")
        end
        for (b, a) in padre
            if a != 0 && nivel[b] <= L
                plot!(p, [puntos[a][1], puntos[b][1]], [puntos[a][2], puntos[b][2]],
                      color = COLOR_LINEA, linewidth = 3, label = "")
            end
        end
        colores = [k == raiz ? :crimson : (get(nivel, k, typemax(Int)) <= L ? COLOR_CAMINO : :gray70) for k in 1:n]
        tamaños = [k == raiz ? 9 : (get(nivel, k, typemax(Int)) <= L ? 6 : 4) for k in 1:n]
        scatter!(p, first.(puntos), last.(puntos), markercolor = colores, markersize = tamaños,
                 markerstrokecolor = :gray30, label = "")
        return p
    end
    guardar_gif(0:max_nivel, dibujar_arbol_en_grafo, "arbol_en_grafo.gif"; fps = 1, pausa_final = 2)
end

##
#= 6. MISIONEROS Y CANÍBALES ===================================================
Los estados alcanzables desde (3, 3, izquierda) con la función de sucesores del
tema (la misma que en Busquedas.jl): (misioneros en la orilla izquierda, caníbales
en la orilla izquierda, barca). Se colocan en columnas según su distancia al estado
inicial, y se resalta el camino que encuentra BFS (11 viajes).
=============================================================================#
function mover(s, mv)
    mi, ci, b = s
    m, c = mv
    return (mi + b * m, ci + b * c, -b)
end
function valido(s)
    m, c = s
    dentro = 0 <= m <= 3 && 0 <= c <= 3
    return dentro && (m >= c || m == 0) && (3 - m >= 3 - c || m == 3)
end
function sucesoresMisioneros(s)
    moves = [(m, c) for m in 0:2 for c in 0:2 if 1 <= m + c <= 2]
    return [mover(s, mv) for mv in moves if valido(mover(s, mv))]
end

if quiero("misioneros")
    inicio, meta = (3, 3, -1), (0, 0, 1)
    sol = BFS(sucesoresMisioneros, inicio, meta)
    # Todos los estados alcanzables y su distancia (en viajes) al inicial
    distancia_mc = Dict(inicio => 0)
    cola = [inicio]
    while !isempty(cola)
        s = popfirst!(cola)
        for v in sucesoresMisioneros(s)
            if !haskey(distancia_mc, v)
                distancia_mc[v] = distancia_mc[s] + 1
                push!(cola, v)
            end
        end
    end
    nombre(s) = "$(s[1])M $(s[2])C\n" * (s[3] == -1 ? "◀ izq" : "der ▶")
    G = Dict(nombre(s) => [nombre(v) for v in sucesoresMisioneros(s)] for s in keys(distancia_mc))
    # Coordenadas: columna = distancia; dentro de la columna, los del camino en el centro
    coords = Dict{String, Tuple{Float64, Float64}}()
    for d in 0:maximum(values(distancia_mc))
        columna = sort([s for s in keys(distancia_mc) if distancia_mc[s] == d];
                       by = s -> (s in sol.path ? 0 : 1, s))
        desplazamientos = [0.0, 1.0, -1.0, 2.0][1:length(columna)]
        for (k, s) in enumerate(columna)
            coords[nombre(s)] = (1.25 * d, 1.1 * desplazamientos[k])
        end
    end
    p = dibujar_grafo(G, coords; camino = nombre.(sol.path), tam_nodo = 30,
                      titulo = "Misioneros y caníbales: estados (orilla izquierda, barca) y la solución de $(length(sol.path) - 1) viajes")
    plot!(p, size = (1200, 360), ylims = (-1.75, 1.75))
    guardar(p, "misioneros_canibales.png")
end

##
#= 7. EL 15-PUZZLE ==============================================================
Un estado desordenado (obtenido moviendo el hueco al azar desde el objetivo, así que
es resoluble) y el objetivo con el hueco al final.
=============================================================================#
function mover_hueco(M, (di, dj))
    i, j = Tuple(findfirst(==(0), M))
    i2, j2 = i + di, j + dj
    (1 <= i2 <= size(M, 1) && 1 <= j2 <= size(M, 2)) || return nothing
    N = copy(M)
    N[i, j], N[i2, j2] = N[i2, j2], 0
    return N
end

if quiero("puzzle15")
    objetivo = [1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 0]
    function desordenar(M, pasos)
        for _ in 1:pasos
            N = mover_hueco(M, rand([(-1, 0), (1, 0), (0, -1), (0, 1)]))
            N === nothing || (M = N)
        end
        return M
    end
    Random.seed!(3)
    M = desordenar(objetivo, 60)
    p1 = dibujar_puzzle(M; titulo = "Un estado cualquiera")
    p2 = dibujar_puzzle(objetivo; titulo = "El objetivo (hueco al final)")
    guardar(plot(p1, p2, layout = (1, 2), size = (640, 340)), "puzzle15.png")
end

##
#= 8. DOS NIVELES DEL ÁRBOL DEL 8-PUZZLE ========================================
Cada nodo guarda el estado, su padre, la acción que lo generó y su profundidad.
Los hijos se obtienen moviendo el hueco en las direcciones posibles (sin deshacer
el movimiento anterior).
=============================================================================#
if quiero("arbol_8puzzle")
    DIRECCIONES = [("arriba", (-1, 0)), ("abajo", (1, 0)), ("izquierda", (0, -1)), ("derecha", (0, 1))]
    raiz = (estado = [1 2 3; 8 0 4; 7 6 5], padre = nothing, accion = "", profundidad = 0)
    function hijos_8puzzle(nodo)
        hijos = []
        for (accion, d) in DIRECCIONES
            N = mover_hueco(nodo.estado, d)
            if N !== nothing && (nodo.padre === nothing || N != nodo.padre.estado)
                push!(hijos, (estado = N, padre = nodo, accion = accion, profundidad = nodo.profundidad + 1))
            end
        end
        return hijos
    end
    p = dibujar_arbol(raiz, hijos_8puzzle; max_profundidad = 2,
                      etiqueta = n -> texto_matriz(n.estado; hueco = 0),
                      etiqueta_arista = (padre, hijo) -> hijo.accion,
                      tam_texto = 10, ancho = 1300, alto = 500)
    # Los campos de un nodo
    annotate!(p, -0.5, 0.0, text("Cada nodo guarda:\n· estado\n· padre\n· acción (mover el hueco)\n· profundidad",
                                   9, :steelblue, :left))
    guardar(p, "arbol_8puzzle.png")
end

##
#= 9. ORDEN DE VISITA DE BFS Y DFS ==============================================
El mismo árbol recorrido por BFS (por niveles) y por DFS (por ramas): en cada
fotograma se visita un nodo más, numerado según el orden de visita.
=============================================================================#
if quiero("bfs_dfs")
    hijos_bd = Dict(1 => [2, 3, 4], 2 => [5], 3 => [6, 7], 4 => [8], 6 => [9])
    hijos_de(n) = get(hijos_bd, n, Int[])
    function orden_bfs(r)
        orden, cola = Int[], [r]
        while !isempty(cola)
            n = popfirst!(cola); push!(orden, n); append!(cola, hijos_de(n))
        end
        return orden
    end
    function orden_dfs(r)
        orden, pila = Int[], [r]
        while !isempty(pila)
            n = pop!(pila); push!(orden, n); append!(pila, reverse(hijos_de(n)))
        end
        return orden
    end
    ob, od = orden_bfs(1), orden_dfs(1)
    function panel(orden, k, nombre)
        visitados = orden[1:k]
        etiqueta(n) = n in visitados ? string(findfirst(==(n), orden)) : ""
        color(n) = n == orden[k] ? :darkorange : (n in visitados ? :palegreen : :white)
        dibujar_arbol(1, hijos_de; etiqueta, color, tam_nodo = 16, tam_texto = 10,
                      ancho = 330, alto = 300, titulo = nombre)
    end
    fotograma(k) = plot(panel(ob, k, "BFS (en anchura)"), panel(od, k, "DFS (en profundidad)"),
                        layout = (1, 2), size = (660, 300))
    guardar_gif(1:length(ob), fotograma, "bfs_dfs.gif"; fps = 1, pausa_final = 3)
end

##
#= 10. A* EN UN LABERINTO =======================================================
Laberinto aleatorio de 25×25 (semilla fija). A* con la distancia Manhattan; con
registrar_llamadas obtenemos los estados que expande, en orden. La animación los
va mostrando por tandas y al final dibuja el camino.
La semilla se ha elegido para que se vea que A* va dirigido hacia el objetivo:
expande 119 de las 442 casillas libres y, aun así, tiene que rodear algunos muros
(camino de 52 pasos, 4 más que la distancia Manhattan, 48).
=============================================================================#
if quiero("astar")
    Random.seed!(318)
    n = 25
    lab = [rand() < 0.28 ? 1 : 0 for _ in 1:n, _ in 1:n]
    inicio, meta = (1, 1), (n, n)
    lab[1, 1] = 0; lab[n, n] = 0
    libre(p) = 1 <= p[1] <= n && 1 <= p[2] <= n && lab[p[1], p[2]] == 0
    vecinos_lab(p) = [q for q in [(p[1] - 1, p[2]), (p[1] + 1, p[2]), (p[1], p[2] - 1), (p[1], p[2] + 1)] if libre(q)]
    manhattan(s, g) = abs(s[1] - g[1]) + abs(s[2] - g[2])
    vecinos_reg, explorados = registrar_llamadas(vecinos_lab)
    sol = astar(vecinos_reg, inicio, meta; heuristic = manhattan)
    sol.status == :success || error("El laberinto no tiene solución: cambia la semilla")
    tandas = unique([round(Int, x) for x in range(1, length(explorados), length = 30)])
    fotograma(k) = dibujar_rejilla(lab; explorados = explorados[1:k], inicio, meta,
                                   titulo = "A*: $k estados expandidos")
    fotogramas = vcat([(:explorar, k) for k in tandas], [(:fin, 0)])
    dibujar_f(f) = f[1] == :explorar ? fotograma(f[2]) :
                   dibujar_rejilla(lab; explorados, camino = sol.path,
                                   titulo = "A*: $(length(explorados)) expandidos · camino de $(length(sol.path) - 1) pasos")
    guardar_gif(fotogramas, dibujar_f, "astar_laberinto.gif"; fps = 6, pausa_final = 12)
end

##
#= 11. EXPLORADOS, FRONTERA Y SIN EXPLORAR ======================================
Un árbol de búsqueda aleatorio (semilla fija). Se ejecuta BFS de Search.jl con un
objetivo inalcanzable y, con registrar_llamadas, se obtiene el orden en que expande
los nodos. Tras las primeras expansiones, cada nodo queda en uno de tres grupos:
explorados (ya expandidos; llevan su número de orden), frontera (generados pero aún
sin expandir: los extremos de los caminos que se están considerando) y sin explorar.
=============================================================================#
# Árbol aleatorio de profundidad `prof`: cada nodo (un entero) tiene 1, 2 o 3 hijos (casi siempre 2)
function arbol_aleatorio(prof)
    hijos = Dict{Int,Vector{Int}}()
    ultimo = 1
    pendientes = [(1, 0)]                       # (nodo, profundidad)
    while !isempty(pendientes)
        n, d = popfirst!(pendientes)
        d == prof && continue
        k = rand([1, 2, 2, 2, 3])
        hijos[n] = collect(ultimo+1:ultimo+k)
        for h in hijos[n]
            push!(pendientes, (h, d + 1))
        end
        ultimo += k
    end
    return hijos
end

if quiero("frontera")
    Random.seed!(4)
    hijos_fr = arbol_aleatorio(3)
    hijos_arbol(n) = get(hijos_fr, n, Int[])
    vecinos_reg, expandidos = registrar_llamadas(hijos_arbol)
    BFS(vecinos_reg, 1, 0)                     # 0 no está en el árbol: lo recorre entero
    explorados = expandidos[1:6]
    frontera = [h for n in explorados for h in hijos_arbol(n) if !(h in explorados)]
    grupo(n) = n == 1 ? "inicial" : n in explorados ? "explorado" : n in frontera ? "frontera" : "sin explorar"
    COLOR_GRUPO = Dict("inicial" => :seagreen, "explorado" => :gray25, "frontera" => :crimson,
                       "sin explorar" => :lightskyblue)
    etiqueta(n) = n in explorados ? string(findfirst(==(n), explorados)) : ""
    p = dibujar_arbol(1, hijos_arbol; etiqueta, color = n -> COLOR_GRUPO[grupo(n)], max_profundidad = 3,
                      tam_nodo = 16, tam_texto = 10, ancho = 720, alto = 380,
                      titulo = "BFS tras 6 expansiones")
    for g in ("inicial", "explorado", "frontera", "sin explorar")
        nombre = g == "explorado" ? "explorados (n.º = orden)" : g == "frontera" ? "frontera (por expandir)" : g
        scatter!(p, [NaN], [NaN], markercolor = COLOR_GRUPO[g], markerstrokecolor = :gray30,
                 markersize = 8, label = nombre)
    end
    plot!(p, legend = :outerbottom, legend_columns = 2, legendfontsize = 10)
    guardar(p, "frontera_busqueda.png")
end
