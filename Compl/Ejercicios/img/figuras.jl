#=
FIGURAS DE LOS EJERCICIOS PROPUESTOS
====================================

Genera las figuras propias de los enunciados de Compl/Ejercicios/index.html con
las librerías del libro: Vis.jl (dibujar_grafo, dibujar_tablero, dibujar_sudoku,
dibujar_puzzle, dibujar_secuencia, juntar, animar) y MDP.jl (iteracion_valor, para
el mundo hexagonal). Cada figura contiene EXACTAMENTE los datos que necesita su
enunciado (nodos, costes, heurísticas, tableros). Todo es determinista.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda un par de minutos):

    julia --project=. Compl/Ejercicios/img/figuras.jl

Escribe en esta misma carpeta (img/):

  Restricciones (CSP)
    csp_grafo_restricciones.png  grafo de restricciones v1..v5 (aristas ≠)
    europa_fronteras.png         grafo de fronteras de Europa central (k-coloreado)
    sudoku_inicial.png           el sudoku de partida (pistas)
    reinas_vuelta_atras.gif      vuelta atrás en las 6 reinas, paso a paso
    fill_a_pix.png               un Fill-a-Pix inventado: el tablero con sus pistas
  Espacios de estados
    humanos_zombis.png           humanos y zombis: estado inicial, objetivo y
                                 viajes posibles de la canoa (sin el espacio de estados)
    ocho_puzzle.png              el estado 3 7 1 / 4 2 8 / 5 6 _
    hanoi_pasos.png              los 7 movimientos de las torres de Hanói (N = 3)
    grafo_anchura.png            grafo dirigido A..W (inicial A; finales K y E)
    grafo_rumania.png            mapa de carreteras con estaciones de recarga
    astar_grafo_AH.png           grafo dirigido A..H con pesos
    astar_grafo_az_1.png         grafo a..z con pesos y h (admisibilidad)
    astar_grafo_az_2.png         grafo a..z con pesos y h (A* detallado)
    red_infinita.png             la red 2D regular alrededor de (0, 0)
    astar_grafo_h1h2.png         grafo A..G (heurísticas h1 y h2 en el texto)
    astar_grafo_SG.png           grafo S, A, B, C, D, G con pesos y h
    astar_grafo_dirigido_SG.png  grafo dirigido S..G (la heurística, en el texto)
    circuito.png                 tramos del circuito SALIDA..G con su longitud
    caballos_guarini.png         los caballos de Guarini: inicial y objetivo
  Adversarios
    minimax_arbol.png            árbol de juego MAX/MIN con 14 hojas
  Procesos de decisión de Markov
    hex_transicion.png           efecto estocástico de una acción en el mundo hexagonal
    hex_mundo.png                el mundo hexagonal: mapa, y valores y política óptimos
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "MDP.jl"))

const CARPETA = @__DIR__

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end

# Un grafo no dirigido dado como lista de aristas con peso: (u, v, w).
# Devuelve las adyacencias (para dibujar_grafo) y la función de peso.
function grafo_con_pesos(aristas; dirigido = false)
    G = Dict{Any, Vector{Any}}()
    W = Dict{Any, Any}()
    for (u, v, w) in aristas
        push!(get!(G, u, []), v)
        W[(u, v)] = w
        if !dirigido
            W[(v, u)] = w
        end
    end
    return G, (u, v) -> W[(u, v)]
end

# Escribe "h = valor" debajo de cada nodo (en naranja, como en los enunciados
# clásicos) y amplía el margen inferior para que quepa
function escribir_h!(p, coords, h; desplazamiento = 0.32)
    for (v, valor) in h
        x, y = coords[v]
        annotate!(p, x, y - desplazamiento, text("h = $valor", 9, :darkorange3, :center))
    end
    ys = [c[2] for c in values(coords)]
    xs = [c[1] for c in values(coords)]
    mx = 0.12 * max(maximum(xs) - minimum(xs), 1)
    plot!(p, ylims = (minimum(ys) - desplazamiento - 0.25, maximum(ys) + 0.3),
          xlims = (minimum(xs) - mx, maximum(xs) + mx))
    return p
end


##
#= 1. RESTRICCIONES ==========================================================#

# --- Grafo de restricciones v1..v5: cada arista es una restricción vi ≠ vj ---
G, _ = grafo_con_pesos([(:v1, :v2, ""), (:v1, :v4, ""), (:v2, :v4, ""), (:v2, :v3, ""),
                        (:v3, :v4, ""), (:v4, :v5, ""), (:v3, :v5, "")])
coords = Dict(:v1 => (2.2, 3.4), :v2 => (0.7, 2.0), :v4 => (3.7, 2.0),
              :v3 => (2.2, 0.6), :v5 => (5.2, 0.6))
p = dibujar_grafo(G, coords; peso = (u, v) -> "≠", tam_nodo = 20)
plot!(p, size = (520, 360))
guardar(p, "csp_grafo_restricciones.png")

# --- Fronteras de Europa central: un vértice por país, una arista por frontera ---
fronteras = [("España", "Francia"), ("Francia", "Bélgica"), ("Francia", "Luxem-\nburgo"),
             ("Francia", "Alemania"), ("Francia", "Suiza"), ("Francia", "Italia"),
             ("Bélgica", "Países\nBajos"), ("Bélgica", "Luxem-\nburgo"), ("Bélgica", "Alemania"),
             ("Luxem-\nburgo", "Alemania"), ("Países\nBajos", "Alemania"), ("Alemania", "Suiza"),
             ("Alemania", "Austria"), ("Alemania", "Chequia"), ("Alemania", "Polonia"),
             ("Suiza", "Austria"), ("Suiza", "Italia"), ("Austria", "Italia"),
             ("Austria", "Chequia"), ("Chequia", "Polonia"), ("Austria", "Eslo-\nvenia"),
             ("Italia", "Eslo-\nvenia")]
G = Dict{String, Vector{String}}("Reino\nUnido" => String[])    # sin fronteras terrestres
for (u, v) in fronteras
    push!(get!(G, u, String[]), v)
end
# Posiciones parecidas a las del mapa, separadas lo justo para que ninguna arista
# pase por encima de otro país
coords = Dict("España" => (0.0, 0.0), "Francia" => (2.0, 2.2), "Bélgica" => (2.6, 5.0),
              "Países\nBajos" => (3.8, 6.6), "Luxem-\nburgo" => (3.8, 3.9), "Alemania" => (6.0, 5.0),
              "Suiza" => (5.0, 2.2), "Italia" => (6.2, 0.0), "Austria" => (7.6, 3.2),
              "Chequia" => (8.2, 4.6), "Polonia" => (9.8, 6.3), "Eslo-\nvenia" => (8.6, 1.0),
              "Reino\nUnido" => (0.5, 6.0))
p = dibujar_grafo(G, coords; tam_nodo = 26)
plot!(p, size = (640, 520))
guardar(p, "europa_fronteras.png")

# --- Sudoku de partida ---
# Es el sudoku de la figura antigua del ejercicio, corregido: aquella tenía dos 9
# en la primera columna (no tenía solución). Se ha cambiado ese 9 por un 3 y se han
# añadido 4 pistas para que la solución sea única.
SUDOKU = [4 7 0 3 1 0 0 5 0
          0 1 5 0 8 0 3 0 0
          9 0 0 5 0 0 0 8 1
          5 0 3 6 0 0 2 0 0
          2 0 0 1 0 9 0 0 4
          0 0 7 0 0 8 9 0 6
          3 6 0 4 0 5 0 0 7
          7 0 0 0 6 0 0 0 0
          0 2 0 0 9 0 0 0 0]
guardar(dibujar_sudoku(SUDOKU), "sudoku_inicial.png")


##
#= 2. LAS N REINAS: VUELTA ATRÁS =============================================
Colocamos las reinas columna a columna. Cada intento es un fotograma: si la
reina nueva está amenazada se dibuja en rojo y en el siguiente fotograma se
retira (y se prueba la fila siguiente, o se vuelve atrás).
=============================================================================#

function vuelta_atras_reinas(n)
    fotogramas = []                     # (filas colocadas, ¿la última está amenazada?)
    filas = Int[]
    amenazada(filas) = any(filas[c] == filas[end] || abs(filas[c] - filas[end]) == length(filas) - c
                           for c in 1:length(filas)-1)
    function colocar()
        length(filas) == n && return true
        for f in 1:n
            push!(filas, f)
            mal = amenazada(filas)
            push!(fotogramas, (copy(filas), mal))
            if !mal && colocar()
                return true
            end
            pop!(filas)
        end
        return false
    end
    colocar()
    return fotogramas
end

function dibujar_intento((filas, mal), n)
    M = zeros(Int, n, n)
    for (c, f) in enumerate(filas)
        M[f, c] = (c == length(filas) && mal) ? 2 : 1
    end
    p = dibujar_tablero(M; ajedrez = true, texto = v -> v == 0 ? "" : "♛",
                        color_texto = v -> v == 2 ? :red : :black,
                        tam_texto = 20, ancho = 300)
    return p
end

N_REINAS = 6
intentos = vuelta_atras_reinas(N_REINAS)
println("Reinas: ", length(intentos), " intentos")
animar(intentos, s -> dibujar_intento(s, N_REINAS); fps = 4, pasos = false, pausa_final = 8,
       archivo = joinpath(CARPETA, "reinas_vuelta_atras.gif"))
println("Escrita: ", joinpath(CARPETA, "reinas_vuelta_atras.gif"))


##
#= 3. FILL-A-PIX ==============================================================
Un tablero inventado (una casa de 10 × 10). Las pistas se calculan a partir del
dibujo y se quitan las que sobran mientras la solución siga siendo única (lo
comprueba un pequeño resolutor con propagación + vuelta atrás). La figura solo
muestra el tablero con las pistas: ni deducciones ni solución.
=============================================================================#

CASA = ["....##....",
        "...####...",
        "..######..",
        ".########.",
        "##########",
        ".#......#.",
        ".#.##.#.#.",
        ".#.##...#.",
        ".########.",
        ".........."]
const NF = length(CASA)
SOLUCION = [CASA[i][j] == '#' for i in 1:NF, j in 1:NF]

bloque(i, j) = [(a, b) for a in max(1, i-1):min(NF, i+1), b in max(1, j-1):min(NF, j+1)]

# Propagación: estado = matriz con 1 (negra), 0 (blanca) o -1 (desconocida).
# Para cada pista, si ya tiene todas sus negras, el resto es blanco; si las
# desconocidas son justo las que faltan, todas son negras. Devuelve false si
# encuentra una contradicción. `rondas` limita las pasadas.
function propagar!(E, pistas; rondas = typemax(Int))
    for _ in 1:rondas
        cambio = false
        for ((i, j), n) in pistas
            casillas = bloque(i, j)
            negras = count(c -> E[c...] == 1, casillas)
            dudosas = [c for c in casillas if E[c...] == -1]
            (negras > n || negras + length(dudosas) < n) && return false
            isempty(dudosas) && continue
            if negras == n
                foreach(c -> E[c...] = 0, dudosas); cambio = true
            elseif negras + length(dudosas) == n
                foreach(c -> E[c...] = 1, dudosas); cambio = true
            end
        end
        cambio || break
    end
    return true
end

# Cuenta las soluciones (hasta `limite`) con propagación y vuelta atrás
function contar_soluciones(pistas; limite = 2)
    function buscar(E)
        propagar!(E, pistas) || return 0
        k = findfirst(==(-1), E)
        k === nothing && return 1
        total = 0
        for v in (1, 0)
            F = copy(E); F[k] = v
            total += buscar(F)
            total >= limite && return total
        end
        return total
    end
    return buscar(fill(-1, NF, NF))
end

pistas_de(casillas) = Dict(c => count(b -> SOLUCION[b...], bloque(c...)) for c in casillas)
# Empezamos con todas las pistas y quitamos, en un orden fijo (de una semilla), las
# que no hacen falta para que la solución sea única
using Random
casillas = shuffle(MersenneTwister(7), [(i, j) for i in 1:NF for j in 1:NF])
PISTAS = pistas_de(casillas)
for c in casillas
    prueba = copy(PISTAS)
    delete!(prueba, c)
    if contar_soluciones(prueba) == 1
        global PISTAS = prueba
    end
end
println("Fill-a-Pix: ", length(PISTAS), " pistas")

function dibujar_fill(E; titulo = "")
    fondo = [E[i, j] == 1 ? :black : (E[i, j] == 0 ? :gray88 : :white) for i in 1:NF, j in 1:NF]
    texto = fill("", NF, NF)
    tinta = fill(:black, NF, NF)
    for i in 1:NF, j in 1:NF
        if haskey(PISTAS, (i, j))
            texto[i, j] = string(PISTAS[(i, j)])
            tinta[i, j] = E[i, j] == 1 ? :white : :black
        elseif E[i, j] == 0
            texto[i, j] = "×"
            tinta[i, j] = :gray55
        end
    end
    return dibujar_tablero(texto; color = fondo, texto = identity, color_texto = tinta,
                           titulo, ancho = 360)
end

p = dibujar_fill(fill(-1, NF, NF))
plot!(p, size = (400, 400))
guardar(p, "fill_a_pix.png")


##
#= 4. ESPACIOS DE ESTADOS =====================================================#

# --- Humanos y zombis: solo el planteamiento ---
# La figura NO muestra el espacio de estados (eso es lo que pide el ejercicio, y
# el grafo completo ya deja ver la solución): el estado inicial, el objetivo y
# los cinco viajes que admite la canoa (una o dos personas).
function dibujar_persona!(p, x, y, tipo)
    color = tipo == 'H' ? :lightskyblue : :yellowgreen
    plot!(p, Shape([x + 0.32 * cos(t) for t in range(0, 2π, length = 30)],
                   [y + 0.32 * sin(t) for t in range(0, 2π, length = 30)]),
          color = color, linecolor = :gray30)
    annotate!(p, x, y, text(string(tipo), 9))
end
function dibujar_canoa!(p, x, y; ocupantes = "")
    plot!(p, Shape([x - 0.9, x + 0.9, x + 0.6, x - 0.6], [y, y, y - 0.4, y - 0.4]),
          color = :burlywood3, linecolor = :saddlebrown)
    for (k, tipo) in enumerate(ocupantes)
        dibujar_persona!(p, x + (k - (length(ocupantes) + 1) / 2) * 0.7, y + 0.3, tipo)
    end
end
# Una orilla a cada lado del río; `izquierda` = quién está en la orilla inicial
function dibujar_orillas(izquierda, derecha, canoa_izq; titulo = "")
    p = plot(legend = false, axis = false, grid = false, ticks = false,
             xlims = (0, 9), ylims = (-0.6, 4.6), aspect_ratio = :equal, title = titulo,
             titlefontsize = 11)
    plot!(p, Shape([0, 3, 3, 0], [0, 0, 4, 4]), color = :wheat, linecolor = :wheat)
    plot!(p, Shape([3, 6, 6, 3], [0, 0, 4, 4]), color = :lightblue1, linecolor = :lightblue1)
    plot!(p, Shape([6, 9, 9, 6], [0, 0, 4, 4]), color = :wheat, linecolor = :wheat)
    annotate!(p, [(1.5, -0.35, text("orilla inicial", 8)), (7.5, -0.35, text("orilla final", 8)),
                  (4.5, -0.35, text("río", 8, :steelblue))])
    for (x0, gente) in ((0.9, izquierda), (6.9, derecha))
        for (k, tipo) in enumerate(gente)
            dibujar_persona!(p, x0 + 0.8 * ((k - 1) % 2), 3.4 - 0.8 * ((k - 1) ÷ 2), tipo)
        end
    end
    dibujar_canoa!(p, canoa_izq ? 3.9 : 5.1, 1.0)
    return p
end
function dibujar_viajes()
    p = plot(legend = false, axis = false, grid = false, ticks = false,
             xlims = (0, 9), ylims = (-0.6, 4.6), aspect_ratio = :equal,
             title = "Viajes posibles de la canoa", titlefontsize = 11)
    for (k, ocupantes) in enumerate(["H", "HH", "Z", "ZZ", "HZ"])
        x, y = k <= 3 ? (1.6 + 2.9 * (k - 1), 3.0) : (3.05 + 2.9 * (k - 4), 1.0)
        dibujar_canoa!(p, x, y; ocupantes)
    end
    return p
end
p = juntar(dibujar_orillas("HHHZZZ", "", true; titulo = "Estado inicial"),
           dibujar_orillas("", "HHHZZZ", false; titulo = "Estado objetivo"),
           dibujar_viajes(); columnas = 3)
plot!(p, size = (1080, 300))
guardar(p, "humanos_zombis.png")

# --- 8-puzzle ---
p = dibujar_puzzle([3 7 1; 4 2 8; 5 6 0])
plot!(p, size = (300, 300))
guardar(p, "ocho_puzzle.png")

# --- Torres de Hanói con N = 3: el estado inicial y los 7 movimientos ---
function movimientos_hanoi(n, desde, hasta, auxiliar, lista = [])
    if n > 0
        movimientos_hanoi(n - 1, desde, auxiliar, hasta, lista)
        push!(lista, (desde, hasta))
        movimientos_hanoi(n - 1, auxiliar, hasta, desde, lista)
    end
    return lista
end
COLORES_DISCO = [:palegreen, :lightskyblue, :lightpink]
function dibujar_hanoi(pilas)
    p = plot(legend = false, axis = false, grid = false, ticks = false,
             xlims = (0, 9), ylims = (-0.9, 4.2), aspect_ratio = :equal)
    plot!(p, [0.2, 8.8], [0, 0], color = :black, linewidth = 2)
    for (k, base) in enumerate(["A", "B", "C"])
        x = 3k - 1.5
        plot!(p, Shape([x - 0.1, x + 0.1, x + 0.1, x - 0.1], [0, 0, 3.6, 3.6]), color = :gray25,
              linecolor = :gray25)
        annotate!(p, x, -0.5, text(base, 10))
        for (altura, d) in enumerate(pilas[k])
            ancho = 0.35 + 0.35 * d
            plot!(p, Shape([x - ancho, x + ancho, x + ancho, x - ancho],
                           [altura - 1, altura - 1, altura - 0.15, altura - 0.15] .+ 0.05),
                  color = COLORES_DISCO[d], linecolor = :gray30)
            annotate!(p, x, altura - 0.5, text(string(d), 8))
        end
    end
    return p
end
pilas = [[3, 2, 1], Int[], Int[]]
estados = [deepcopy(pilas)]
for (desde, hasta) in movimientos_hanoi(3, 1, 3, 2)
    push!(pilas[hasta], pop!(pilas[desde]))
    push!(estados, deepcopy(pilas))
end
p = dibujar_secuencia(estados, dibujar_hanoi; columnas = 4)
plot!(p, size = (1000, 400))
guardar(p, "hanoi_pasos.png")

# --- Grafo dirigido A..W: A inicial, K y E finales ---
G = Dict(:A => [:D, :F, :G], :D => [:H, :C], :F => [:C, :E], :H => [:B], :C => [:K],
         :K => [:B], :E => [:Z, :W])
coords = Dict(:A => (3.6, 5.0), :D => (1.5, 3.4), :F => (3.6, 3.4), :G => (5.1, 3.4),
              :H => (0.3, 1.8), :C => (2.4, 1.8), :E => (4.4, 1.8), :B => (0.3, 0.2),
              :K => (2.4, 0.2), :Z => (3.7, 0.2), :W => (5.1, 0.2))
papel(v) = v == :A ? "inicial" : v in (:K, :E) ? "final" : "intermedio"
p = dibujar_grafo(G, coords; dirigido = true, tam_nodo = 18,
                  colores = v -> papel(v) == "inicial" ? :palegreen : papel(v) == "final" ? :tomato : :lightblue)
plot!(p, legend = false)
plot!(p, size = (420, 400))
guardar(p, "grafo_anchura.png")

# --- Mapa de carreteras (las ciudades con estación de recarga, en negro) ---
G, peso = grafo_con_pesos([(:Z, :O, 71), (:Z, :A, 75), (:O, :S, 151), (:A, :S, 140),
    (:A, :T, 128), (:S, :F, 99), (:S, :R, 80), (:R, :P, 97), (:R, :C, 146), (:P, :C, 138),
    (:P, :B, 101), (:F, :B, 211), (:T, :L, 111), (:L, :M, 70), (:M, :D, 75), (:D, :C, 120),
    (:B, :G, 90), (:B, :U, 85), (:U, :V, 142), (:V, :I, 92), (:I, :N, 87), (:U, :H, 98),
    (:H, :E, 86)])
posiciones = Dict(:O => (133, 133), :Z => (87, 185), :A => (52, 243), :S => (247, 284),
    :F => (403, 300), :R => (294, 350), :P => (419, 408), :T => (54, 366), :L => (157, 424),
    :M => (174, 494), :D => (157, 558), :C => (311, 576), :B => (555, 478), :G => (482, 592),
    :U => (682, 442), :H => (845, 443), :E => (902, 537), :V => (796, 300), :I => (744, 202),
    :N => (648, 150))
coords = Dict(v => (x / 100, -y / 100) for (v, (x, y)) in posiciones)
recarga = (:D, :F, :O, :V)
p = dibujar_grafo(G, coords; peso, tam_nodo = 14,
                  colores = v -> v in recarga ? :black : :wheat)
plot!(p, legend = false)
plot!(p, size = (900, 560))
guardar(p, "grafo_rumania.png")

# --- Grafo dirigido A..H con pesos (A*) ---
G, peso = grafo_con_pesos([(:A, :B, 1), (:A, :D, 1), (:A, :C, 1), (:B, :D, 2), (:C, :D, 1),
    (:C, :F, 2), (:D, :E, 2), (:D, :F, 1), (:E, :F, 1), (:E, :G, 1), (:F, :G, 2), (:F, :H, 3),
    (:G, :H, 2)]; dirigido = true)
coords = Dict(:A => (0.7, 2.1), :B => (2.2, 3.6), :D => (3.75, 2.1), :C => (2.2, 0.6),
              :E => (5.3, 3.6), :F => (5.3, 0.6), :G => (6.8, 2.1), :H => (8.35, 0.6))
p = dibujar_grafo(G, coords; peso, dirigido = true, tam_nodo = 18,
                  colores = v -> v == :A ? :palegreen : v == :H ? :tomato : :lightblue)
plot!(p, legend = false)
plot!(p, size = (640, 380))
guardar(p, "astar_grafo_AH.png")

# --- Grafo a..z con pesos y heurística (admisibilidad) ---
G, peso = grafo_con_pesos([(:a, :b, 5), (:a, :c, 4), (:b, :c, 1), (:b, :d, 5), (:c, :d, 8),
    (:c, :e, 10), (:d, :e, 2), (:d, :z, 6), (:e, :z, 5)])
coords = Dict(:a => (0.3, 1.7), :b => (1.8, 2.5), :d => (3.0, 2.6), :z => (4.3, 2.0),
              :c => (1.5, 1.1), :e => (3.2, 1.3))
p = dibujar_grafo(G, coords; peso, tam_nodo = 18)
escribir_h!(p, coords, Dict(:a => 11, :b => 8, :c => 8, :d => 4, :e => 2); desplazamiento = 0.3)
plot!(p, size = (520, 340))
guardar(p, "astar_grafo_az_1.png")

# --- Grafo a..z con pesos y heurística (A* detallado) ---
G, peso = grafo_con_pesos([(:a, :b, 4), (:a, :c, 3), (:b, :f, 5), (:b, :e, 12), (:f, :z, 16),
    (:c, :e, 10), (:c, :d, 7), (:e, :z, 5), (:d, :e, 2)])
coords = Dict(:a => (0.35, 1.8), :b => (1.9, 2.8), :f => (3.15, 2.8), :z => (4.4, 2.25),
              :c => (1.55, 1.45), :e => (3.3, 1.6), :d => (2.35, 0.3))
p = dibujar_grafo(G, coords; peso, tam_nodo = 18)
escribir_h!(p, coords, Dict(:a => 14, :b => 12, :f => 11, :c => 11, :e => 4, :d => 6);
            desplazamiento = 0.33)
plot!(p, size = (520, 400))
guardar(p, "astar_grafo_az_2.png")

# --- Red 2D regular (infinita) alrededor de (0, 0) ---
p = plot(aspect_ratio = :equal, legend = false, grid = false, framestyle = :none,
         size = (380, 380), xlims = (-3.3, 3.0), ylims = (-3.3, 3.0))
for k in -2:2
    plot!(p, [-2.6, 2.6], [k, k], color = :black, linewidth = 1.5)
    plot!(p, [k, k], [-2.6, 2.6], color = :black, linewidth = 1.5)
    annotate!(p, k, -3.05, text(replace(string(k), "-" => "−"), 10, :navy))
    annotate!(p, -3.05, k, text(replace(string(k), "-" => "−"), 10, :navy))
end
xs = [x for x in -2:2 for y in -2:2]
ys = [y for x in -2:2 for y in -2:2]
scatter!(p, xs, ys, markersize = 9, color = :white, markerstrokecolor = :black)
scatter!(p, [0], [0], markersize = 10, color = :lightblue, markerstrokecolor = :black,
         markerstrokewidth = 3)
annotate!(p, [(2.85, 0, text("⋯", 12)), (0, 2.8, text("⋮", 12))])
guardar(p, "red_infinita.png")

# --- Grafo A..G (las heurísticas h1 y h2 están en una tabla del enunciado) ---
G, peso = grafo_con_pesos([(:A, :B, 1), (:A, :C, 4), (:B, :C, 1), (:B, :D, 5), (:C, :D, 3),
    (:D, :E, 8), (:D, :G, 9), (:D, :F, 3), (:E, :G, 2), (:F, :G, 5)])
coords = Dict(:A => (0.5, 1.5), :B => (1.9, 2.5), :C => (1.9, 0.5), :D => (3.4, 1.5),
              :E => (5.0, 2.5), :F => (5.0, 0.5), :G => (6.4, 1.5))
p = dibujar_grafo(G, coords; peso, tam_nodo = 18)
plot!(p, size = (600, 300))
guardar(p, "astar_grafo_h1h2.png")

# --- Grafo S, A, B, C, D, G con pesos y heurística ---
G, peso = grafo_con_pesos([(:S, :A, 2), (:S, :B, 3), (:S, :D, 5), (:A, :C, 4), (:C, :G, 2),
    (:C, :D, 1), (:G, :D, 5), (:B, :D, 4)])
coords = Dict(:S => (0.7, 2.4), :A => (1.7, 3.6), :G => (4.5, 3.5), :C => (3.2, 2.3),
              :B => (0.7, 0.9), :D => (3.6, 0.9))
p = dibujar_grafo(G, coords; peso, tam_nodo = 18)
escribir_h!(p, coords, Dict(:A => 2, :B => 5, :C => 2, :D => 1); desplazamiento = 0.42)
plot!(p, size = (440, 400))
guardar(p, "astar_grafo_SG.png")

# --- Grafo dirigido S..G (la heurística está en una tabla del enunciado) ---
G, peso = grafo_con_pesos([(:S, :F, 3), (:S, :A, 2), (:S, :B, 1), (:F, :G, 6), (:A, :C, 2),
    (:A, :D, 3), (:C, :G, 4), (:B, :D, 2), (:B, :E, 4), (:D, :G, 4)]; dirigido = true)
coords = Dict(:S => (0.3, 1.5), :F => (2.0, 2.6), :A => (1.3, 1.5), :C => (2.7, 1.5),
              :G => (4.2, 1.5), :B => (1.3, 0.5), :D => (2.7, 0.5), :E => (2.7, -0.5))
p = dibujar_grafo(G, coords; peso, dirigido = true, tam_nodo = 18,
                  colores = v -> v == :S ? :palegreen : v == :G ? :tomato : :lightblue)
plot!(p, legend = false)
plot!(p, size = (560, 420))
guardar(p, "astar_grafo_dirigido_SG.png")

# --- Circuito: tramos con su longitud en metros ---
G, peso = grafo_con_pesos([("SALIDA", "B", 30), ("SALIDA", "A", 60), ("B", "D", 80),
    ("B", "C", 90), ("A", "D", 20), ("D", "E", 40), ("C", "G", 50), ("C", "F", 70),
    ("E", "F", 100), ("F", "G", 10)])
coords = Dict("SALIDA" => (0.7, 4.5), "B" => (3.6, 4.5), "A" => (0.7, 2.4), "D" => (3.6, 2.4),
              "C" => (5.9, 3.3), "G" => (8.0, 1.9), "E" => (3.6, 0.4), "F" => (5.9, 0.4))
p = dibujar_grafo(G, coords; peso, tam_nodo = 26)
plot!(p, size = (600, 380))
guardar(p, "circuito.png")

# --- Los caballos de Guarini: estado inicial y objetivo ---
# 1 = caballo negro, 2 = caballo blanco
function dibujar_caballos(M; titulo = "")
    return dibujar_tablero(M; texto = v -> v == 0 ? "" : "♞",
                           color_texto = v -> v == 1 ? :black : :white,
                           color = v -> v == 0 ? :white : (v == 1 ? :wheat : :gray45),
                           titulo, ancho = 300, tam_texto = 30)
end
p = juntar(dibujar_caballos([1 0 1; 0 0 0; 2 0 2]; titulo = "Inicial"),
           dibujar_caballos([2 0 2; 0 0 0; 1 0 1]; titulo = "Objetivo"); columnas = 2)
plot!(p, size = (600, 320))
guardar(p, "caballos_guarini.png")


##
#= 5. ÁRBOL DE JUEGO PARA MINIMAX ============================================
MAX en círculos, MIN en cuadrados; los números de las hojas son la evaluación.
Las hojas se colocan en 0, 1, 2, ... y cada nodo, centrado sobre sus hijos.
=============================================================================#

# Árbol: raíz MAX → 3 MIN → (3, 2, 2) MAX → 2 hojas cada uno
HOJAS = [7, 6, 8, 5, 2, 3, 0, -2, 6, 2, 5, 8, 9, 2]
ramas_min = [3, 2, 2]                       # hijos MAX de cada nodo MIN
p = plot(legend = false, axis = false, grid = false, ticks = false, size = (760, 330),
         xlims = (-0.7, 13.7), ylims = (-3.7, 0.4))
xs_hojas = collect(0:13)
k = 0
x_max = Float64[]                           # nodos MAX del tercer nivel
for _ in 1:sum(ramas_min)
    global k
    push!(x_max, (xs_hojas[k+1] + xs_hojas[k+2]) / 2)
    for h in 1:2
        plot!(p, [x_max[end], xs_hojas[k+h]], [-2, -3], color = :black)
    end
    k += 2
end
x_min = Float64[]
j = 0
for r in ramas_min
    global j
    push!(x_min, (x_max[j+1] + x_max[j+r]) / 2)
    for h in 1:r
        plot!(p, [x_min[end], x_max[j+h]], [-1, -2], color = :black)
    end
    j += r
end
x_raiz = (x_min[1] + x_min[end]) / 2
for x in x_min
    plot!(p, [x_raiz, x], [0, -1], color = :black)
end
scatter!(p, [x_raiz], [0], markersize = 16, markershape = :circle, color = :white, markerstrokecolor = :black)
scatter!(p, x_min, fill(-1, 3), markersize = 15, markershape = :rect, color = :white, markerstrokecolor = :black)
scatter!(p, x_max, fill(-2, length(x_max)), markersize = 13, markershape = :circle, color = :white, markerstrokecolor = :black)
scatter!(p, xs_hojas, fill(-3, 14), markersize = 13, markershape = :rect, color = :white, markerstrokecolor = :black)
annotate!(p, [(x, -3.5, text(replace(string(v), "-" => "−"), 11, :darkred)) for (x, v) in zip(xs_hojas, HOJAS)])
annotate!(p, [(-0.6, 0, text("MAX", 9, :gray30, :left)), (-0.6, -1, text("MIN", 9, :gray30, :left)),
              (-0.6, -2, text("MAX", 9, :gray30, :left)), (-0.6, -3, text("MIN", 9, :gray30, :left))])
guardar(p, "minimax_arbol.png")


##
#= 6. EL MUNDO HEXAGONAL (MDP) ===============================================
Baldosas en coordenadas AXIALES (q, r): los seis vecinos de (q, r) están en
(q ± 1, r), (q, r ± 1), (q + 1, r − 1) y (q − 1, r + 1). En el dibujo, la baldosa
(q, r) está en x = q + r/2, y = −r·√3/2 (hexágonos con un vértice arriba).

Una acción intenta ir en una de las seis direcciones: lo consigue con
probabilidad 0,7 y se desvía a cada una de las dos direcciones contiguas con
probabilidad 0,15. Chocar con el borde deja al agente donde estaba con una
recompensa de −1. En las baldosas con recompensa, la única acción es :salir,
que da esa recompensa y lleva al estado absorbente :fin. γ = 0,9.
=============================================================================#

DIRECCIONES = [:E, :NE, :NO, :O, :SO, :SE]          # en orden circular
DESPLAZAMIENTO = Dict(:E => (1, 0), :NE => (1, -1), :NO => (0, -1), :O => (-1, 0),
                      :SO => (-1, 1), :SE => (0, 1))
FLECHA_HEX = Dict(:E => "→", :NE => "↗", :NO => "↖", :O => "←", :SO => "↙", :SE => "↘")

BALDOSAS = vcat([(q, 0) for q in 0:9], [(q, 1) for q in (0, 1, 2, 5, 8, 9)],
                [(q, 2) for q in (-1, 0, 1, 2, 4, 5, 6, 8)])
RECOMPENSAS = Dict((0, 1) => 5.0, (1, 2) => -10.0, (8, 2) => 10.0)

function mundo_hexagonal(baldosas, recompensas; γ = 0.9)
    casillas = Set(baldosas)
    acciones(s) = s == :fin ? Symbol[] : haskey(recompensas, s) ? [:salir] : DIRECCIONES
    function destino(s, d)
        dq, dr = DESPLAZAMIENTO[d]
        t = (s[1] + dq, s[2] + dr)
        return t in casillas ? t : s           # si choca, se queda donde estaba
    end
    function T(s, a)
        a == :salir && return [:fin => 1.0]
        k = findfirst(==(a), DIRECCIONES)
        izquierda = DIRECCIONES[mod1(k + 1, 6)]
        derecha = DIRECCIONES[mod1(k - 1, 6)]
        return [destino(s, a) => 0.7, destino(s, izquierda) => 0.15, destino(s, derecha) => 0.15]
    end
    function R(s, a)
        a == :salir && return recompensas[s]
        # recompensa esperada: −1 por la probabilidad de chocar
        return -sum(p for (t, p) in T(s, a) if t == s; init = 0.0)
    end
    return MDP(vcat(baldosas, [:fin]), acciones, T, R, γ)
end

hex_xy((q, r)) = (q + r / 2, -r * sqrt(3) / 2)
function hexagono(x, y; radio = 0.577)
    angulos = [π / 6 + k * π / 3 for k in 0:5]
    return Shape(x .+ radio .* cos.(angulos), y .+ radio .* sin.(angulos))
end

# Dibuja las baldosas: `color(s)`, `texto(s)` y `tinta(s)` deciden cada una
function dibujar_hexagonos(baldosas; color, texto, tinta = s -> :black, tam = 9, titulo = "")
    p = plot(aspect_ratio = :equal, legend = false, axis = false, grid = false, ticks = false,
             title = titulo, titlefontsize = 11)
    for s in baldosas
        x, y = hex_xy(s)
        plot!(p, hexagono(x, y), fillcolor = color(s), linecolor = :steelblue4, linewidth = 1.2)
        t = texto(s)
        t == "" || annotate!(p, x, y, text(t, tam, tinta(s), :center))
    end
    return p
end

mdp_hex = mundo_hexagonal(BALDOSAS, RECOMPENSAS)
sol = iteracion_valor(mdp_hex)
escala = cgrad([:tomato, :white, :steelblue])            # −10 rojo, 0 blanco, +10 azul
color_valor(v) = escala[clamp((v + 10) / 20, 0, 1)]
fmt(v) = replace(string(round(v, digits = 1)), "." => ",", "-" => "−")

mapa = dibujar_hexagonos(BALDOSAS; titulo = "Mapa: baldosas con recompensa",
    color = s -> haskey(RECOMPENSAS, s) ? color_valor(RECOMPENSAS[s]) : :white,
    texto = s -> haskey(RECOMPENSAS, s) ? fmt(RECOMPENSAS[s]) : "", tam = 10)
valores = dibujar_hexagonos(BALDOSAS; titulo = "Valores U* y política óptima (γ = 0,9)",
    color = s -> color_valor(sol.U[s]),
    texto = s -> fmt(sol.U[s]) * "\n" * (sol.π[s] == :salir ? "salir" : FLECHA_HEX[sol.π[s]]),
    tinta = s -> abs(sol.U[s]) > 7 ? :white : :black, tam = 7)
p = plot(mapa, valores, layout = (2, 1), size = (760, 620))
guardar(p, "hex_mundo.png")

# --- El efecto de una acción (intentar ir al este) ---
p = plot(aspect_ratio = :equal, legend = false, axis = false, grid = false, ticks = false,
         size = (320, 240), xlims = (-0.7, 2.4), ylims = (-1.1, 1.1))
plot!(p, hexagono(0, 0), fillcolor = :steelblue, linecolor = :steelblue4, linewidth = 1.5)
annotate!(p, 0, 0, text("→", 16, :white))
for (d, prob) in [(:E, "0,7"), (:NE, "0,15"), (:SE, "0,15")]
    x, y = hex_xy(DESPLAZAMIENTO[d])
    plot!(p, [0.55 * x, 0.95 * x], [0.55 * y, 0.95 * y], arrow = arrow(:closed, :head, 0.3, 0.3),
          color = :steelblue4, linewidth = 2)
    annotate!(p, 0.95 * x + 0.12, 0.95 * y, text("P = $prob", 10, :left))
end
guardar(p, "hex_transicion.png")
