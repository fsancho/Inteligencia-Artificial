#=
FIGURAS DEL TEMA "PROCESOS DE DECISIÓN DE MARKOV"
=================================================

Genera las figuras propias del tema (Temas/Procesos_Decision_Markov/index.html)
con las librerías del libro: MDP.jl (el MDP de cuatro estados del ejemplo) y
Vis.jl (`dibujar_grafo` para colocar los estados).

CÓMO EJECUTARLO (desde la carpeta raíz del libro):

    julia --project=. Temas/Procesos_Decision_Markov/img/figuras.jl

Escribe en esta misma carpeta (img/):

    agente_entorno.png      el ciclo agente-entorno: estado, acción y recompensa
    mdp_cuatro_estados.png  el grafo del MDP de cuatro estados del ejemplo

Además escribe en la consola las tablas de recompensas y de transiciones del
ejemplo, en formato de tabla de markdown, calculadas a partir del MDP de MDP.jl
(son las que aparecen en el tema).
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "MDP.jl"))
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
#= 1. EL CICLO AGENTE-ENTORNO ==================================================
El agente, en el estado sₜ, elige una acción aₜ; el entorno responde con el
nuevo estado sₜ₊₁ y la recompensa rₜ₊₁, que el agente usa en el paso siguiente.
=============================================================================#
function caja!(p, x, y, ancho, alto, texto)
    plot!(p, Shape([x - ancho / 2, x + ancho / 2, x + ancho / 2, x - ancho / 2],
                   [y - alto / 2, y - alto / 2, y + alto / 2, y + alto / 2]),
          fillcolor = :aliceblue, linecolor = :gray30, linewidth = 1.5, label = "")
    annotate!(p, x, y, text(texto, 13))
end
# Polilínea con flecha al final
camino!(p, xs, ys; color = :black, ancho = 2.5) =
    plot!(p, xs, ys, arrow = arrow(:closed, :head, 0.6, 0.6), color = color, linewidth = ancho, label = "")

fig = plot(legend = false, axis = false, grid = false, ticks = false, size = (560, 300),
           xlims = (-0.2, 10.2), ylims = (-0.3, 5.2))
caja!(fig, 5, 4.2, 3.2, 1.1, "Agente")
caja!(fig, 5, 0.8, 3.2, 1.1, "Entorno")
# Acción: del agente al entorno, por la derecha
camino!(fig, [6.6, 8.6, 8.6, 6.6], [4.2, 4.2, 0.8, 0.8])
annotate!(fig, 8.75, 2.5, text("acción aₜ", 12, :left))
# Estado (por fuera) y recompensa (por dentro): del entorno al agente, por la izquierda
camino!(fig, [3.4, 0.9, 0.9, 3.4], [0.6, 0.6, 4.4, 4.4])
camino!(fig, [3.4, 1.9, 1.9, 3.4], [1.0, 1.0, 4.0, 4.0]; color = :darkorange, ancho = 2)
annotate!(fig, 0.75, 2.6, text("estado\nsₜ₊₁", 11, :right))
annotate!(fig, 2.05, 2.6, text("recompensa\nrₜ₊₁", 11, :darkorange, :left))
plot!(fig, xlims = (-1.3, 10.6))
guardar(fig, "agente_entorno.png")


##
#= 2. EL MDP DE CUATRO ESTADOS ==================================================
Las acciones disponibles dependen del estado; la recompensa solo depende del
estado al que se llega (1 en s₃, 0 en el resto). Lo construimos con MDP.jl y lo
dibujamos a partir de su función de transición: los estados con `dibujar_grafo`
y, encima, una flecha por cada transición posible (s → s′) con las acciones que
la producen y su probabilidad.
=============================================================================#
transiciones = Dict(
    (:s1, :a1) => [:s1 => 0.2, :s2 => 0.8], (:s1, :a2) => [:s1 => 0.2, :s4 => 0.8],
    (:s2, :a2) => [:s2 => 0.2, :s3 => 0.8], (:s2, :a3) => [:s2 => 0.2, :s1 => 0.8],
    (:s3, :a4) => [:s2 => 1.0],             (:s3, :a3) => [:s4 => 1.0],
    (:s4, :a1) => [:s4 => 0.1, :s3 => 0.9], (:s4, :a4) => [:s4 => 0.2, :s1 => 0.8])
r_estado = Dict(:s1 => 0, :s2 => 0, :s3 => 1, :s4 => 0)
estados = [:s1, :s2, :s3, :s4]
acciones_de(s) = sort([a for (t, a) in keys(transiciones) if t == s])
mdp = MDP(estados, acciones_de, (s, a) -> transiciones[(s, a)], (s, a) -> r_estado[s], 0.9)

# Las tablas del tema (en markdown), calculadas desde el MDP
sub(x) = replace(string(x), "1" => "_1", "2" => "_2", "3" => "_3", "4" => "_4")
println("\n| \$s\$ | \$r(s)\$ |\n|:---:|:---:|")
for s in estados
    println("| \$$(sub(s))\$ | \$$(r_estado[s])\$ |")
end
println("\n| \$s\$ | \$a\$ | \$s'\$ | \$T(s' \\mid s,a)\$ |\n|:---:|:---:|:---:|:---:|")
for s in estados, a in acciones(mdp, s), (s2, p) in mdp.T(s, a)
    println("| \$$(sub(s))\$ | \$$(sub(a))\$ | \$$(sub(s2))\$ | \$$(p == 1 ? "1" : string(p))\$ |")
end
println()

# Arcos s → s′ con su rótulo ("a₁: 0.8"); los bucles (s → s) se juntan en un rótulo
indice(x) = Dict(:s1 => "s₁", :s2 => "s₂", :s3 => "s₃", :s4 => "s₄",
                 :a1 => "a₁", :a2 => "a₂", :a3 => "a₃", :a4 => "a₄")[x]
rotulos = Dict{Tuple{Symbol, Symbol}, Vector{String}}()
for s in estados, a in acciones(mdp, s), (s2, p) in mdp.T(s, a)
    push!(get!(rotulos, (s, s2), String[]), "$(indice(a)): $(p == 1 ? "1" : string(p))")
end

coords = Dict(:s1 => (0.0, 0.0), :s2 => (0.0, 2.0), :s3 => (2.6, 2.0), :s4 => (2.6, 0.0))
nombres = Dict(indice(s) => coords[s] for s in estados)
fig = dibujar_grafo(Dict(indice(s) => String[] for s in estados), nombres; tam_nodo = 26,
                    titulo = "Un MDP con cuatro estados (recompensa 1 al llegar a s₃)")
radio = 0.3
for ((u, v), textos) in rotulos
    (x1, y1), (x2, y2) = coords[u], coords[v]
    if u == v
        # Bucle: un círculo pequeño hacia fuera del cuadrado, con el rótulo al lado
        hacia = (sign(x1 - 1.3), sign(y1 - 1.0))
        cx, cy = x1 + 0.3 * hacia[1], y1 + 0.3 * hacia[2]
        ts = range(0, 2π, length = 60)
        plot!(fig, cx .+ 0.2 .* cos.(ts), cy .+ 0.2 .* sin.(ts), color = :gray30, linewidth = 1.5, label = "")
        annotate!(fig, cx + 0.32 * hacia[1], cy + 0.05 * hacia[2], text(join(textos, "\n"), 10,
                  hacia[1] < 0 ? :right : :left))
    else
        # Arco recto, desplazado a su derecha para que no se monte con el de vuelta
        largo = hypot(x2 - x1, y2 - y1)
        dx, dy = (x2 - x1) / largo, (y2 - y1) / largo
        nx, ny = dy, -dx                               # normal "a la derecha"
        d = 0.09
        a = (x1 + radio * dx + d * nx, y1 + radio * dy + d * ny)
        b = (x2 - radio * dx + d * nx, y2 - radio * dy + d * ny)
        plot!(fig, [a[1], b[1]], [a[2], b[2]], arrow = arrow(:closed, :head, 0.6, 0.6),
              color = :gray30, linewidth = 1.5, label = "")
        lado = nx > 0.5 ? :left : nx < -0.5 ? :right : :center
        annotate!(fig, (x1 + x2) / 2 + 0.2 * nx, (y1 + y2) / 2 + 0.22 * ny,
                  text(join(textos, ", "), 10, lado))
    end
end
plot!(fig, xlims = (-1.3, 3.9), ylims = (-0.85, 2.85), size = (560, 440))
guardar(fig, "mdp_cuatro_estados.png")
