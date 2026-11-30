#=
FIGURAS DE LOS APÉNDICES DE JULIA (Gráficos con Plots; Instalar Julia, paquetes y entornos)
=========================================================================================

Genera las figuras propias de los apéndices «Gráficos con Plots» (Temas/Graficos_con_Plots)
y «Instalar Julia, paquetes y entornos» (Temas/Instalar_Julia). El de Plots enseña con paquetes que NO están en el entorno del libro
(LaTeXStrings, StatsPlots, Distributions), así que sus bloques se muestran con su
resultado. Aquí obtenemos ese mismo resultado SOLO con Plots (y la biblioteca
estándar): la densidad normal se escribe con su fórmula, y el violín y la caja
se dibujan a mano. Todo lo aleatorio lleva semilla fija.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda unos segundos):

    julia --project=. Temas/Graficos_con_Plots/img/figuras.jl

Escribe en esta misma carpeta (img/), salvo la última, que va a Temas/Instalar_Julia/img/:

    plots_loglog_latex.png     gráfica log-log de 1/(1+x) con textos en LaTeX
                               (GR entiende las cadenas entre $...$)
    plots_tabla_lineas.png     las columnas b y c de una tabla frente a la columna a
    plots_tabla_dispersion.png la columna b frente a la a, como nube de puntos
    plots_normal.png           densidad de la normal N(3, 5)
    plots_violin.png           gráfico de violín de cuatro series aleatorias
    plots_violin_caja.png      el mismo violín con un diagrama de caja encima
    pkg_grafo_dependencias.png grafo de dependencias de MacroTools (Manifest.toml)
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

using Plots, Random, Statistics, DataFrames

const CARPETA = @__DIR__
guardar(p, nombre) = (savefig(p, joinpath(CARPETA, nombre)); println("  ", nombre))

println("Generando las figuras de los apéndices de Julia en ", CARPETA)

## ─── 1. Log-log con LaTeX ────────────────────────────────────────────────
x = 10 .^ range(0, 4, length = 100)
y = @. 1 / (1 + x)
p = plot(x, y, label = "\$1/(1+x)\$", lw = 2)
plot!(p, xscale = :log10, yscale = :log10, minorgrid = true)
xlims!(p, 1e+0, 1e+4)
ylims!(p, 1e-5, 1e+0)
title!(p, "Gráfica log-log de \$1/(1+x)\$")
xlabel!(p, "\$x\$")
ylabel!(p, "\$y\$")
guardar(p, "plots_loglog_latex.png")

## ─── 2. Una tabla: líneas y dispersión ───────────────────────────────────
# Lo mismo que `@df df plot(:a, [:b :c])` de StatsPlots: las columnas a mano
Random.seed!(1)
df = DataFrame(a = 1:10, b = 10 * rand(10), c = 10 * rand(10))
p = plot(df.a, [df.b df.c], label = ["b" "c"], lw = 2, xlabel = "a")
guardar(p, "plots_tabla_lineas.png")

p = scatter(df.a, df.b, label = "b", title = "Nube de puntos de mi tabla", xlabel = "a")
guardar(p, "plots_tabla_dispersion.png")

## ─── 3. La normal N(3, 5) ────────────────────────────────────────────────
# Lo que dibuja `plot(Normal(3, 5))`: la densidad en μ ± 4σ
μ, σ = 3, 5
densidad_normal(t) = exp(-((t - μ) / σ)^2 / 2) / (σ * sqrt(2π))
t = range(μ - 4σ, μ + 4σ, length = 300)
p = plot(t, densidad_normal.(t), lw = 3, label = "N(3, 5)")
guardar(p, "plots_normal.png")

## ─── 4. Violín y caja, dibujados a mano ──────────────────────────────────
# Un violín es la estimación de la densidad (con núcleos gaussianos) dibujada
# en vertical y reflejada a los dos lados. La caja marca los cuartiles, la
# mediana y los "bigotes" (hasta 1,5 veces el rango intercuartílico).
function densidad_nucleos(datos, ts)
    n = length(datos)
    h = 1.06 * std(datos) * n^(-1 / 5)            # regla de Silverman
    return [sum(exp(-((t - d) / h)^2 / 2) for d in datos) / (n * h * sqrt(2π)) for t in ts]
end

function violin!(p, posicion, datos; ancho = 0.4, color = :steelblue)
    ts = range(minimum(datos), maximum(datos), length = 100)
    dens = densidad_nucleos(datos, ts)
    dens = ancho .* dens ./ maximum(dens)
    xs = vcat(posicion .- dens, reverse(posicion .+ dens))
    ys = vcat(ts, reverse(ts))
    plot!(p, Shape(xs, ys), color = color, alpha = 0.6, linecolor = :black, label = "")
end

function caja!(p, posicion, datos; ancho = 0.15)
    q1, med, q3 = quantile(datos, [0.25, 0.5, 0.75])
    rango = q3 - q1
    abajo = minimum(d for d in datos if d >= q1 - 1.5rango)
    arriba = maximum(d for d in datos if d <= q3 + 1.5rango)
    plot!(p, Shape([posicion - ancho, posicion + ancho, posicion + ancho, posicion - ancho],
                   [q1, q1, q3, q3]), color = :white, alpha = 0.8, linecolor = :black, label = "")
    plot!(p, [posicion - ancho, posicion + ancho], [med, med], color = :black, lw = 2, label = "")
    plot!(p, [posicion, posicion], [q3, arriba], color = :black, label = "")
    plot!(p, [posicion, posicion], [q1, abajo], color = :black, label = "")
    atipicos = [d for d in datos if d < abajo || d > arriba]
    isempty(atipicos) || scatter!(p, fill(posicion, length(atipicos)), atipicos,
                                  color = :black, markersize = 3, label = "")
end

Random.seed!(2)
datos = rand(100, 4)
nombres = ["Serie 1", "Serie 2", "Serie 3", "Serie 4"]
colores = [:steelblue, :darkorange, :seagreen, :firebrick]

function dibujar_violines(; con_caja = false)
    p = plot(xticks = (1:4, nombres), xlims = (0.4, 4.6), legend = false)
    for k in 1:4
        violin!(p, k, datos[:, k]; color = colores[k])
        con_caja && caja!(p, k, datos[:, k])
    end
    return p
end
guardar(dibujar_violines(), "plots_violin.png")
guardar(dibujar_violines(con_caja = true), "plots_violin_caja.png")

## ─── 5. Grafo de dependencias de MacroTools ──────────────────────────────
# Los campos `deps` del Manifest.toml de la guía: MacroTools (paquete externo,
# con versión) depende de Markdown y Random (bibliotecas estándar), etc.
posiciones = Dict("MacroTools v0.5.9" => (2.0, 3.0),
                  "Markdown" => (1.0, 2.0), "Random" => (3.0, 2.0),
                  "Base64" => (1.0, 1.0), "SHA v0.7.0" => (2.6, 1.0), "Serialization" => (3.9, 1.0))
aristas = [("MacroTools v0.5.9", "Markdown"), ("MacroTools v0.5.9", "Random"),
           ("Markdown", "Base64"), ("Random", "SHA v0.7.0"), ("Random", "Serialization")]
externos = ["MacroTools v0.5.9"]

function elipse(cx, cy, a, b)
    θ = range(0, 2π, length = 60)
    return Shape(cx .+ a .* cos.(θ), cy .+ b .* sin.(θ))
end

p = plot(xlims = (0.2, 4.8), ylims = (0.6, 3.4), axis = false, ticks = false, grid = false,
         legend = false, size = (620, 330))
a, b = 0.62, 0.22                   # semiejes de cada nodo
for (u, v) in aristas
    (x1, y1), (x2, y2) = posiciones[u], posiciones[v]
    # La flecha empieza y acaba en el borde de las elipses (aprox.: ± b en vertical)
    largo = hypot(x2 - x1, y2 - y1)
    plot!(p, [x1, x2 - (x2 - x1) * b / largo * 1.2], [y1 - b, y2 + b * 1.05],
          arrow = arrow(:closed, :head, 0.4, 0.4), color = :black, lw = 1.2)
end
for (nombre, (x, y)) in posiciones
    color = nombre in externos ? :lightsteelblue : :tomato
    plot!(p, elipse(x, y, a, b), color = color, linecolor = :black)
    annotate!(p, x, y, text(nombre, 11, :black))
end
savefig(p, joinpath(CARPETA, "..", "..", "Instalar_Julia", "img", "pkg_grafo_dependencias.png")); println("  pkg_grafo_dependencias.png (en Temas/Instalar_Julia/img)")

println("Hecho.")
