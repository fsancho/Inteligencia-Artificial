#=
FIGURAS DEL TEMA "PROBLEMAS DE SATISFACCIÓN DE RESTRICCIONES"
==============================================================

Genera las figuras propias del tema (Temas/Satisfaccion_de_Restricciones/index.html)
con las librerías del libro: CSP.jl (definición de CSP, backtracking con
comprobación anticipada) y Vis.jl (dibujar_grafo_restricciones, dibujar_grafo,
dibujar_sudoku, dibujar_reinas, juntar). No hay nada aleatorio.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda menos de un minuto):

    julia --project=. Temas/Satisfaccion_de_Restricciones/img/figuras.jl

Escribe en esta misma carpeta (img/):

    ejemplos_csp.png          tres CSP clásicos: coloreado de un mapa, sudoku y 4 reinas
    australia_grafo.png       el grafo de restricciones del coloreado de Australia
    sudoku_csp.png            un sudoku con las filas (A-I) y columnas (1-9) que dan
                              nombre a sus 81 variables
    reinas8.png               una solución de las 8 reinas (con BT + comprobación anticipada)
    backtracking_ramas.png    dos ramas de búsqueda en el coloreado de Australia: sin
                              comprobar restricciones hasta el final y con backtracking
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "CSP.jl"))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))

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


##
#= LOS CSP DE EJEMPLO (los mismos que en el tema y en SatRestricciones.jl) ===
=============================================================================#

# Coloreado de Australia: una variable por región y una restricción ≠ por frontera
const FRONTERAS = [(:WA, :NT), (:WA, :SA), (:NT, :SA), (:NT, :Q), (:SA, :Q),
                   (:SA, :NSW), (:SA, :V), (:Q, :NSW), (:NSW, :V)]
function csp_australia(colores = ["Rojo", "Verde", "Azul"])
    variables = [:WA, :NT, :SA, :Q, :NSW, :V, :T]
    dominios = Dict(r => Any[colores...] for r in variables)
    restricciones = [Constraint([a, b], A -> A[a] != A[b], "$a ≠ $b") for (a, b) in FRONTERAS]
    return CSP(variables, dominios, restricciones)
end
# Posiciones aproximadas de las regiones en el mapa
const POS_AUSTRALIA = Dict(:WA => (0.0, 0.0), :NT => (2.0, 1.5), :SA => (2.5, -0.5),
                           :Q => (4.5, 1.0), :NSW => (5.0, -1.0), :V => (4.0, -2.2),
                           :T => (4.5, -3.5))

# N reinas: la reina de la columna i está en la fila ri
function csp_reinas(n)
    variables = [Symbol("r$i") for i in 1:n]
    dominios = Dict(v => Any[1:n...] for v in variables)
    restricciones = Constraint[]
    for i in 1:n, j in (i+1):n
        a, b = variables[i], variables[j]
        push!(restricciones, Constraint([a, b], A -> A[a] != A[b] && abs(A[a] - A[b]) != j - i,
                                        "$a, $b sin amenaza"))
    end
    return CSP(variables, dominios, restricciones)
end

# Un sudoku de partida (0 = casilla vacía)
const SUDOKU = [0 6 0 1 0 4 0 5 0
                0 0 8 3 0 5 6 0 0
                2 0 0 0 0 0 0 0 1
                8 0 0 4 0 7 0 0 6
                0 0 6 0 0 0 3 0 0
                7 0 0 9 0 1 0 0 4
                5 0 0 0 0 0 0 0 2
                0 0 7 2 0 6 9 0 0
                0 4 0 5 0 8 0 7 0]

# Grafo (lista de adyacencias) de Australia, para dibujar asignaciones parciales
const G_AUSTRALIA = Dict(r => Symbol[] for r in [:WA, :NT, :SA, :Q, :NSW, :V, :T])
for (a, b) in FRONTERAS
    push!(G_AUSTRALIA[a], b)
    push!(G_AUSTRALIA[b], a)
end
const COLOR_ES = Dict("Rojo" => :tomato, "Verde" => :palegreen3, "Azul" => :lightskyblue)

# Dibuja una asignación PARCIAL del coloreado (las regiones sin asignar, en blanco)
function dibujar_parcial(A; titulo = "")
    p = dibujar_grafo(G_AUSTRALIA, POS_AUSTRALIA; titulo, tam_nodo = 15,
                      colores = r -> haskey(A, r) ? COLOR_ES[A[r]] : :white)
    plot!(p, legend = false, titlefontsize = 10)
    # Fronteras que incumplen la restricción (dos vecinas del mismo color), en rojo
    for (a, b) in FRONTERAS
        if haskey(A, a) && haskey(A, b) && A[a] == A[b]
            # (recortada por los extremos para que no tape los vértices)
            (x1, y1), (x2, y2) = POS_AUSTRALIA[a], POS_AUSTRALIA[b]
            t1, t2 = 0.22, 0.78
            plot!(p, [x1 + t1 * (x2 - x1), x1 + t2 * (x2 - x1)], [y1 + t1 * (y2 - y1), y1 + t2 * (y2 - y1)],
                  color = :red, linewidth = 3, linestyle = :dash, label = "")
        end
    end
    return p
end


##
#= 1. TRES CSP CLÁSICOS ========================================================
El coloreado de Australia (resuelto con backtracking), un sudoku y las 4 reinas.
=============================================================================#
if quiero("ejemplos_csp")
    sol_aus = solve_BT(csp_australia())
    p1 = dibujar_grafo_restricciones(csp_australia(); asignacion = sol_aus, coords = POS_AUSTRALIA,
                                     titulo = "Colorear un mapa")
    plot!(p1, legend = false)
    p2 = dibujar_sudoku(SUDOKU; titulo = "Sudoku")
    p3 = dibujar_reinas(solve_BT(csp_reinas(4)); titulo = "4 reinas")
    p = plot(p1, p2, p3, layout = (1, 3), size = (1150, 400))
    guardar(p, "ejemplos_csp.png")
end

##
#= 2. EL GRAFO DE RESTRICCIONES DE AUSTRALIA =================================
Un vértice por región (variable) y una arista por frontera (restricción ≠).
Tasmania (T) no tiene fronteras: es un vértice aislado.
=============================================================================#
if quiero("australia")
    p = dibujar_grafo_restricciones(csp_australia(); coords = POS_AUSTRALIA,
                                    titulo = "Grafo de restricciones del mapa de Australia")
    annotate!(p, -0.3, -2.9, text("WA: Australia Occidental\nNT: Territorio del Norte\nSA: Australia Meridional\nQ: Queensland\nNSW: Nueva Gales del Sur\nV: Victoria\nT: Tasmania",
                                  8, :gray25, :left))
    plot!(p, size = (560, 460), ylims = (-4.0, 2.0))
    guardar(p, "australia_grafo.png")
end

##
#= 3. EL SUDOKU COMO CSP ========================================================
La casilla de la fila A y la columna 1 es la variable A1, etc.
=============================================================================#
if quiero("sudoku_csp")
    p = dibujar_sudoku(SUDOKU)
    for i in 1:9
        annotate!(p, -0.35, 9 - i + 0.5, text(string('A' + i - 1), 11, :firebrick, :center))
        annotate!(p, i - 0.5, 9.35, text(string(i), 11, :firebrick, :center))
    end
    plot!(p, xlims = (-0.7, 9.1), ylims = (-0.1, 9.7), size = (430, 450))
    guardar(p, "sudoku_csp.png")
end

##
#= 4. UNA SOLUCIÓN DE LAS 8 REINAS ==============================================
Backtracking con comprobación anticipada (forward checking) de CSP.jl.
=============================================================================#
if quiero("reinas8")
    sol = solve_BT_FC(csp_reinas(8))
    p = dibujar_reinas(sol; titulo = "Una solución de las 8 reinas")
    guardar(p, "reinas8.png")
end

##
#= 5. DOS RAMAS DE LA BÚSQUEDA EN EL COLOREADO DE AUSTRALIA ====================
Arriba, "generar y probar": se asignan valores sin mirar las restricciones y solo
se comprueban con la asignación completa (todas rojas: inválida, y hay que probar
otra de las 3⁷ asignaciones). Abajo, backtracking: cada valor se comprueba en
cuanto se asigna, así que nunca se extiende una asignación parcial inconsistente.
=============================================================================#
if quiero("backtracking_ramas")
    orden = [:WA, :NT, :SA, :Q, :NSW, :V, :T]
    todas_rojas = [Dict(orden[k] => "Rojo" for k in 1:m) for m in (1, 2, 3, 7)]
    titulos_arriba = ["WA = rojo", "NT = rojo (no se comprueba)", "SA = rojo (no se comprueba)",
                      "Completa: ✗ incumple 9 restricciones"]
    bt = [Dict(:WA => "Rojo"),
          Dict(:WA => "Rojo", :NT => "Verde"),
          Dict(:WA => "Rojo", :NT => "Verde", :SA => "Azul"),
          Dict(:WA => "Rojo", :NT => "Verde", :SA => "Azul", :Q => "Rojo", :NSW => "Verde",
               :V => "Rojo", :T => "Rojo")]
    titulos_abajo = ["WA = rojo ✓", "NT = verde ✓ (rojo ya choca)", "SA = azul ✓", "Completa: ✓ solución"]
    figuras = vcat([dibujar_parcial(A; titulo = t) for (A, t) in zip(todas_rojas, titulos_arriba)],
                   [dibujar_parcial(A; titulo = t) for (A, t) in zip(bt, titulos_abajo)])
    p = plot(figuras..., layout = (2, 4), size = (1300, 560),
             plot_title = "Arriba: generar y probar (se comprueba al final) · Abajo: backtracking (se comprueba en cada paso)",
             plot_titlefontsize = 11)
    guardar(p, "backtracking_ramas.png")
end
