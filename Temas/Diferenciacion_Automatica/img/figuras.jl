#=
FIGURAS DEL CAPÍTULO "DIFERENCIACIÓN AUTOMÁTICA"
================================================

Genera las figuras propias del capítulo (Temas/Diferenciacion_Automatica/index.html)
con Plots, Vis.jl y Diferenciacion.jl. Antes estaban en el figuras.jl de Optimización,
cuando la diferenciación automática era una sección de ese capítulo.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda unos segundos):

    julia --project=. Temas/Diferenciacion_Automatica/img/figuras.jl

Escribe en esta misma carpeta (img/):

    derivada_secante.gif      la secante se convierte en la tangente al reducir h
    grafo_sin_x_mas_xy.png    el grafo de computación de f(x, y) = sin(x) + x·y,
                              dibujado con dibujar_grafo_computacion
    grafo_hacia_adelante.png  grafo de computación con los valores (paso hacia adelante)
    grafo_hacia_atras.png     el mismo grafo con las derivadas (paso hacia atrás)
    grafo_x_por_x_mas_y.png   el grafo de f(x, y) = x·(x + y) con los dos pasos
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Diferenciacion.jl"))    # incluye Vis.jl
using Printf

const CARPETA = @__DIR__

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end

# Guarda una animación (los GIF, con la resolución de pantalla, para que pesen poco)
function guardar_gif(estados, dibujar, nombre; fps = 4)
    ruta = joinpath(CARPETA, nombre)
    animar(estados, dibujar; fps = fps, archivo = ruta, pasos = false, pausa_final = 4)
    println("Escrita: ", ruta, " (", round(filesize(ruta) / 1024, digits = 1), " KB)")
end

# Número con coma decimal, para los títulos
coma(x; d = 2) = replace(@sprintf("%.*f", d, x), "." => ",")


##
#= 1. DE LA SECANTE A LA TANGENTE (ANIMACIÓN) ==================================
f(x) = x²/2 + 1/2 en x₀ = 1: la pendiente de la secante entre x₀ y x₀ + h,
que es 1 + h/2, se acerca a f′(1) = 1 cuando h → 0.
=============================================================================#
fd(x) = x^2 / 2 + 1 / 2
dfd(x) = x
x₀ = 1.0
function fotograma_secante(h)
    xs = range(-1, 4.2, length = 200)
    p = plot(xs, fd.(xs), color = :royalblue, linewidth = 2.5, label = "f(x)", grid = false,
             xlabel = "x", ylabel = "f(x)", legend = :topleft, ylims = (-1, 10), size = (520, 380),
             title = "h = $(coma(h; d = 3)):  pendiente de la secante = $(coma((fd(x₀ + h) - fd(x₀)) / h; d = 3))",
             titlefontsize = 10)
    plot!(p, xs, fd(x₀) .+ dfd(x₀) .* (xs .- x₀), color = :gray50, linestyle = :dash,
          label = "tangente (pendiente f′(1) = $(coma(dfd(x₀); d = 3)))")
    m = (fd(x₀ + h) - fd(x₀)) / h
    plot!(p, xs, fd(x₀) .+ m .* (xs .- x₀), color = :darkorange, linewidth = 2, label = "secante")
    scatter!(p, [x₀, x₀ + h], [fd(x₀), fd(x₀ + h)], color = :crimson, markersize = 6, label = "")
    annotate!(p, x₀ + h + 0.15, fd(x₀ + h) - 0.6, text("x₀ + h", 9))
    annotate!(p, x₀ + 0.1, fd(x₀) - 0.7, text("x₀", 9))
    return p
end
guardar_gif([2.8 * 0.7^k for k in 0:12], fotograma_secante, "derivada_secante.gif"; fps = 2)


##
#= 2. EL GRAFO DE f(x, y) = sin(x) + x·y, CON LA CINTA =========================
Se calcula la función con números que se apuntan en la cinta (Diferenciacion.jl)
y se dibuja el grafo que queda guardado, con las derivadas del paso hacia atrás.
=============================================================================#
x, y = entrada(2.0, "x"), entrada(3.0, "y")
salida = sin(x) + x * y
retropropagar!(salida)
guardar(dibujar_grafo_computacion(salida; titulo = "f(x, y) = sin(x) + x·y en (2, 3)"), "grafo_sin_x_mas_xy.png")


##
#= 3. GRAFOS DE COMPUTACIÓN ====================================================
Cajas (nodos) y flechas dibujadas con Plots. Cada nodo tiene una posición (su
centro), un texto y, opcionalmente, una segunda línea en rojo con la derivada de
la salida respecto de él. Las flechas van de borde a borde de las cajas.
=============================================================================#
const ANCHO_CAJA = 2.6
alto_caja(con_segunda) = con_segunda ? 0.9 : 0.55

function caja!(p, (x, y), texto; segunda = "", relleno = :aliceblue)
    a, h = ANCHO_CAJA / 2, alto_caja(segunda != "") / 2
    plot!(p, Shape([x - a, x + a, x + a, x - a], [y - h, y - h, y + h, y + h]),
          fillcolor = relleno, linecolor = :gray30, linewidth = 1.5, label = "")
    if segunda == ""
        annotate!(p, x, y, text(texto, 11))
    else
        annotate!(p, x, y + 0.17, text(texto, 11))
        annotate!(p, x, y - 0.2, text(segunda, 10, :crimson))
    end
end

# Punto del borde de la caja de centro c (y alto h) en la dirección del punto q
function borde(c, q, h)
    dx, dy = q[1] - c[1], q[2] - c[2]
    t = min(dx == 0 ? Inf : (ANCHO_CAJA / 2) / abs(dx), dy == 0 ? Inf : (h / 2) / abs(dy))
    return (c[1] + t * dx, c[2] + t * dy)
end

# Flecha de la caja u a la caja v (centros), desplazada `separar` en perpendicular;
# la etiqueta se escribe en `donde` (posición absoluta) si se da
function flecha!(p, u, v; h = 0.55, color = :black, estilo = :solid, separar = 0.0,
                 etiqueta = "", donde = nothing)
    largo = hypot(v[1] - u[1], v[2] - u[2])
    n = (-(v[2] - u[2]) / largo, (v[1] - u[1]) / largo)        # normal unitaria
    a, b = borde(u, v, h), borde(v, u, h)
    a = (a[1] + separar * n[1], a[2] + separar * n[2])
    b = (b[1] + separar * n[1], b[2] + separar * n[2])
    plot!(p, [a[1], b[1]], [a[2], b[2]], arrow = arrow(:closed, :head, 0.6, 0.6), color = color,
          linewidth = 1.8, linestyle = estilo, label = "")
    if etiqueta != ""
        annotate!(p, donde[1], donde[2], text(etiqueta, 9, color))
    end
end

lienzo(titulo; size = (900, 420)) = plot(legend = false, axis = false, grid = false, ticks = false,
                                         size = size, title = titulo, titlefontsize = 11)

# --- f(x₁, x₂, x₃) = 3·(x₁² + x₂·x₃) en (2, 3, 4) ---
pos = Dict(:x1 => (0.0, 3.0), :x2 => (0.0, 1.5), :x3 => (0.0, 0.0), :x4 => (4.6, 3.0),
           :x5 => (4.6, 0.75), :x6 => (9.0, 1.9), :x7 => (13.0, 1.9))
textos = Dict(:x1 => "x₁ = 2", :x2 => "x₂ = 3", :x3 => "x₃ = 4", :x4 => "x₄ = x₁² = 4",
              :x5 => "x₅ = x₂·x₃ = 12", :x6 => "x₆ = x₄ + x₅ = 16", :x7 => "x₇ = 3·x₆ = 48")
aristas = [(:x1, :x4), (:x2, :x5), (:x3, :x5), (:x4, :x6), (:x5, :x6), (:x6, :x7)]
# Derivada local de cada arista (∂destino/∂origen), con la posición de su rótulo,
# y derivada de f respecto de cada nodo (regla de la cadena, de derecha a izquierda)
locales = Dict((:x1, :x4) => ("∂x₄/∂x₁ = 2x₁ = 4", (2.3, 3.75)),
               (:x2, :x5) => ("∂x₅/∂x₂ = x₃ = 4", (2.3, 1.72)),
               (:x3, :x5) => ("∂x₅/∂x₃ = x₂ = 3", (2.3, -0.05)),
               (:x4, :x6) => ("∂x₆/∂x₄ = 1", (7.0, 2.85)),
               (:x5, :x6) => ("∂x₆/∂x₅ = 1", (7.0, 0.95)),
               (:x6, :x7) => ("∂x₇/∂x₆ = 3", (11.0, 2.25)))
gradientes = Dict(:x7 => "∂f/∂x₇ = 1", :x6 => "∂f/∂x₆ = 3·1 = 3", :x4 => "∂f/∂x₄ = 3·1 = 3",
                  :x5 => "∂f/∂x₅ = 3·1 = 3", :x1 => "∂f/∂x₁ = 3·4 = 12",
                  :x2 => "∂f/∂x₂ = 3·4 = 12", :x3 => "∂f/∂x₃ = 3·3 = 9")

fig = lienzo("Paso hacia adelante: f(x₁, x₂, x₃) = 3·(x₁² + x₂·x₃) en (2, 3, 4)")
for (u, v) in aristas
    flecha!(fig, pos[u], pos[v])
end
for (v, c) in pos
    caja!(fig, c, textos[v])
end
plot!(fig, xlims = (-1.4, 14.4), ylims = (-0.6, 3.6))
guardar(fig, "grafo_hacia_adelante.png")

fig = lienzo("Paso hacia atrás: derivada local en cada arista y ∂f respecto de cada nodo (en rojo)";
             size = (900, 470))
for (u, v) in aristas
    texto, donde = locales[(u, v)]
    flecha!(fig, pos[v], pos[u]; h = 0.9, color = :crimson, etiqueta = texto, donde = donde)
end
for (v, c) in pos
    caja!(fig, c, textos[v]; segunda = gradientes[v], relleno = :mistyrose)
end
plot!(fig, xlims = (-1.4, 14.4), ylims = (-0.8, 4.0))
guardar(fig, "grafo_hacia_atras.png")

# --- f(x, y) = x·(x + y) en (2, 3): el ejemplo desarrollado en el tema ---
pos = Dict(:x => (0.0, 2.4), :y => (0.0, 0.0), :a => (4.2, 0.0), :z => (8.4, 1.6))
textos = Dict(:x => "x = 2", :y => "y = 3", :a => "a = x + y = 5", :z => "z = x·a = 10")
gradientes = Dict(:z => "∂z/∂z = 1", :a => "∂z/∂a = 1·2 = 2", :x => "∂z/∂x = 5 + 2 = 7",
                  :y => "∂z/∂y = 2·1 = 2")
fig = lienzo("f(x, y) = x·(x + y): valores hacia adelante (negro), derivadas hacia atrás (rojo)";
             size = (820, 400))
for (u, v, local_uv, donde) in [(:x, :a, "∂a/∂x = 1", (1.55, 0.95)), (:y, :a, "∂a/∂y = 1", (2.1, -0.35)),
                                (:x, :z, "∂z/∂x = a = 5", (4.2, 2.45)), (:a, :z, "∂z/∂a = x = 2", (6.95, 0.5))]
    flecha!(fig, pos[u], pos[v]; h = 0.9, separar = 0.07)
    flecha!(fig, pos[v], pos[u]; h = 0.9, separar = 0.07, color = :crimson, estilo = :dash,
            etiqueta = local_uv, donde = donde)
end
for (v, c) in pos
    caja!(fig, c, textos[v]; segunda = gradientes[v])
end
plot!(fig, xlims = (-1.3, 9.7), ylims = (-0.7, 3.0))
guardar(fig, "grafo_x_por_x_mas_y.png")
