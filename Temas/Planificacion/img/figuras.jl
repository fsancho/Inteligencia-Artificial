#=
FIGURAS DEL TEMA "PLANIFICACIÓN"
================================

Genera las figuras propias del tema (Temas/Planificacion/index.html) con las
librerías del libro: Planificacion.jl (lee el dominio en PDDL, planifica con BFS
y devuelve los estados del plan; `pilas_bloques`) y Vis.jl (dibujar_bloques).
No hay nada aleatorio.

CÓMO EJECUTARLO (desde la carpeta raíz del libro):

    julia --project=. Temas/Planificacion/img/figuras.jl

Escribe en esta misma carpeta (img/):

    bloques_plan.png    un problema del mundo de bloques (dominio de
                        Julia/Practicas/Planificacion/pddl/blocksworld.pddl): el estado
                        inicial y los estados tras cada acción del plan que encuentra BFS
    granjero_rio.png    el problema del granjero, el lobo, la cabra y la col: el
                        estado inicial (todo en la orilla izquierda) y el objetivo
                        (todo en la derecha); el plan es lo que falta entre ambos
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Planificacion.jl"))   # incluye Search.jl
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))

const CARPETA = @__DIR__

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end


##
#= 1. UN PLAN EN EL MUNDO DE BLOQUES ============================================
Seis bloques en tres pilas; el objetivo solo pide que e quede sobre r (y libre) y r
sobre la mesa. El plan más corto (BFS) tiene dos acciones: unstack(e, d) y stack(e, r).
=============================================================================#
bloques = leer_dominio(joinpath(RAIZ_LIBRO, "Julia", "Practicas", "Planificacion", "pddl", "blocksworld.pddl"))
problema = problema_pddl("""
    (define (problem bw-problema)
      (:domain blocksworld)
      (:objects a d e r p w - block)
      (:init (handempty)
             (ontable d) (on e d) (clear e)
             (ontable r) (clear r)
             (ontable w) (on p w) (on a p) (clear a))
      (:goal (and (ontable r) (on e r) (clear e))))
    """, bloques)

sol = planificar(problema, BFS)
titulos = vcat(["Estado inicial"], ["$(k). $(a)" for (k, a) in enumerate(sol.plan)])
figuras = [dibujar_bloques(pilas_bloques(s); titulo = t) for (s, t) in zip(sol.estados, titulos)]
p = plot(figuras..., layout = (1, length(figuras)), size = (330 * length(figuras), 320))
guardar(p, "bloques_plan.png")


##
#= 2. EL GRANJERO, EL LOBO, LA CABRA Y LA COL ===================================
Un dibujo esquemático (círculos con nombre, no figurativo) de los dos estados que da
el enunciado: el inicial, con todo en la orilla izquierda, y el objetivo, con todo en
la derecha. Lo que pide la planificación es la sucesión de viajes que lleva de uno
al otro (en la barca caben el granjero y, como mucho, uno más; el lobo no puede
quedarse solo con la cabra, ni la cabra con la col).
=============================================================================#
rectangulo(x1, x2, y1, y2) = Shape([x1, x2, x2, x1], [y1, y1, y2, y2])

const PERSONAJES = [("Granjero", :steelblue), ("Lobo", :gray35), ("Cabra", :darkgoldenrod2), ("Col", :forestgreen)]

# Dibuja el río con todo (granjero, lobo, cabra, col y barca) en la orilla indicada
function dibujar_orillas(orilla; titulo = "")
    p = plot(xlims = (0, 10), ylims = (0, 5), aspect_ratio = :equal, axis = false, grid = false,
             legend = false, ticks = false, title = titulo, titlefontsize = 11)
    plot!(p, rectangulo(0, 3.6, 0, 5), color = "#e3efd6", linecolor = :darkolivegreen, linewidth = 1)
    plot!(p, rectangulo(3.6, 6.4, 0, 5), color = "#cfe3f5", linecolor = nothing)
    plot!(p, rectangulo(6.4, 10, 0, 5), color = "#e3efd6", linecolor = :darkolivegreen, linewidth = 1)
    # Olas del río
    for y in (0.7, 2.2, 3.7)
        xs = range(4.0, 6.0, length = 40)
        plot!(p, xs, y .+ 0.08 .* sin.(6 .* xs), color = :steelblue, alpha = 0.5, linewidth = 1)
    end
    annotate!(p, 5.0, 4.6, text("río", 9, :steelblue, :center))
    annotate!(p, 1.8, 4.6, text("orilla izquierda", 9, :darkolivegreen, :center))
    annotate!(p, 8.2, 4.6, text("orilla derecha", 9, :darkolivegreen, :center))
    # La barca, junto a la orilla en la que está el granjero
    xb = orilla == :izquierda ? 3.75 : 5.05
    plot!(p, Shape([xb, xb + 1.2, xb + 1.0, xb + 0.2], [2.6, 2.6, 2.1, 2.1]),
          color = "#a1887f", linecolor = "#5d4037", linewidth = 1.5)
    annotate!(p, xb + 0.6, 1.85, text("barca", 8, "#5d4037", :center))
    # Los cuatro personajes, uno debajo de otro
    x0 = orilla == :izquierda ? 0.55 : 6.95
    for (k, (nombre, color)) in enumerate(PERSONAJES)
        y = 4.0 - 0.95 * (k - 1)
        scatter!(p, [x0], [y], markersize = 13, color = color, markerstrokecolor = :white)
        annotate!(p, x0, y, text(nombre[1:1], 9, :white, :center))
        annotate!(p, x0 + 0.45, y, text(nombre, 9, :black, :left))
    end
    return p
end

p_ini = dibujar_orillas(:izquierda; titulo = "Estado inicial")
p_obj = dibujar_orillas(:derecha; titulo = "Estado objetivo")
p = plot(p_ini, p_obj, layout = (2, 1), size = (520, 560))
guardar(p, "granjero_rio.png")
