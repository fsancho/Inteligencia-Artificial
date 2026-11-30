#=
FIGURAS DEL TEMA "MODELOS BÁSICOS"
==================================

Genera las figuras propias del tema (Temas/Modelos_Basicos/index.html) con las
librerías del libro: ML_Basicos.jl (kNN y k-medias) y Vis.jl (dibujar_puntos,
dibujar_frontera, juntar). Los datos se generan aquí mismo con semilla fija, así
que el resultado es siempre el mismo.

Las figuras de clustering que este tema comparte con el de Clusterización
(la densidad con núcleos, ¿dos grupos o cuatro?, k-medias paso a paso) las
genera Temas/Clustering/img/figuras.jl, y la página las enlaza desde allí.

CÓMO EJECUTARLO (desde la carpeta raíz del libro):

    julia --project=. Temas/Modelos_Basicos/img/figuras.jl

Escribe en esta misma carpeta (img/):

    knn_ponderado.png       kNN con k = 3: voto por mayoría frente a voto ponderado
    knn_fronteras_k.png     la frontera de decisión de kNN con k = 1, 3 y 9
    kmedias_tres_nubes.png  k-medias con K = 3 sobre tres nubes de puntos
    regresion_lineal.png    la recta de mínimos cuadrados, h_W(x) = W₀ + W₁x
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "ML_Basicos.jl"))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))
using Random

const CARPETA = @__DIR__

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end

# Nube de n puntos alrededor de un centro, con desviación s
nube(centro, n, s) = [centro .+ s .* randn(2) for _ in 1:n]


##
#= 1. kNN PONDERADO ===========================================================
Un punto x y siete ejemplos de dos clases (cuadrados y triángulos). Con k = 3,
los vecinos son un cuadrado muy cercano y dos triángulos más lejanos: por
mayoría gana "triángulo" (2 votos contra 1), pero si cada voto pesa
w = 1/d², gana "cuadrado".
=============================================================================#
X_w = [-0.5 0.62; -1.75 -0.7; 2.0 0.05;          # los 3 vecinos más cercanos
       -2.2 1.9; 1.4 2.6; -2.6 -2.3; 2.3 -2.0]
y_w = ["cuadrado", "triángulo", "triángulo", "triángulo", "cuadrado", "cuadrado", "cuadrado"]
x = [0.0, 0.0]
k = 3
d = [eucl(x, X_w[i, :]) for i in 1:size(X_w, 1)]
vecinos = sortperm(d)[1:k]
w = Dict(i => 1 / d[i]^2 for i in vecinos)
suma(clase) = sum(w[i] for i in vecinos if y_w[i] == clase; init = 0.0)
con_coma(v) = replace(string(round(v, digits = 2)), "." => ",")     # 1.58 -> "1,58"
println("kNN (k = 3) sin ponderar: ", knn(k, X_w, y_w, x))
for i in vecinos
    println("  vecino $(y_w[i]): d = $(round(d[i], digits = 2)), w = 1/d² = $(round(w[i], digits = 2))")
end
println("  suma de pesos: cuadrado ", round(suma("cuadrado"), digits = 2),
        ", triángulo ", round(suma("triángulo"), digits = 2))
@assert knn(k, X_w, y_w, x) == "triángulo" && suma("cuadrado") > suma("triángulo")

forma = Dict("cuadrado" => :rect, "triángulo" => :utriangle)
color = Dict("cuadrado" => :royalblue, "triángulo" => :darkorange)
radio = maximum(d[vecinos]) + 0.15
t = range(0, 2π, length = 100)
paneles = []
for ponderado in (false, true)
    titulo = ponderado ?
        "(b) Ponderado: cuadrado $(con_coma(suma("cuadrado"))), triángulo $(con_coma(suma("triángulo")))" :
        "(a) Por mayoría: 2 triángulos y 1 cuadrado"
    p = plot(title = titulo, titlefontsize = 10, legend = false, aspect_ratio = :equal,
             xlims = (-3.1, 3.1), ylims = (-2.9, 3.1), ticks = false, framestyle = :box,
             background_color_inside = :gray95)
    plot!(p, radio .* cos.(t), radio .* sin.(t), seriestype = :shape, color = :white,
          linecolor = :gray30, linewidth = 1.5)
    if ponderado        # segmentos de x a cada vecino, con su peso
        for i in vecinos
            plot!(p, [x[1], X_w[i, 1]], [x[2], X_w[i, 2]], color = :gray40, linestyle = :dot, linewidth = 2)
            # el texto, en el centro del segmento (el del vecino más cercano, junto a él)
            m = i == vecinos[1] ? X_w[i, :] .+ [0.95, 0.05] : (x .+ X_w[i, :]) ./ 2 .- [0.0, 0.32]
            annotate!(p, m[1], m[2], text("w = $(con_coma(w[i]))", 9))
        end
    end
    for c in ("cuadrado", "triángulo")
        idx = findall(==(c), y_w)
        scatter!(p, X_w[idx, 1], X_w[idx, 2], markershape = forma[c], color = color[c],
                 markersize = 9, markerstrokecolor = :black)
    end
    scatter!(p, [x[1]], [x[2]], markershape = :xcross, color = :black, markersize = 9, markerstrokewidth = 3)
    annotate!(p, x[1] + 0.3, x[2] + 0.3, text("x", 11))
    push!(paneles, p)
end
guardar(plot(paneles..., layout = (1, 2), size = (820, 400)), "knn_ponderado.png")


##
#= 2. LA FRONTERA DE kNN SEGÚN k ===============================================#
Random.seed!(3)
D_a, D_b = nube([0.0, 0.0], 25, 1.0), nube([1.8, 1.4], 25, 1.0)
X_f = como_matriz(vcat(D_a, D_b))
y_f = vcat(fill("A", 25), fill("B", 25))
figs = [dibujar_frontera(Xm -> knn(k, X_f, y_f, Xm), X_f, y_f; resolucion = 120, titulo = "k = $k")
        for k in (1, 3, 9)]
fig = juntar(figs...)
plot!(fig, legend = false, size = (1000, 340), xlabel = "", ylabel = "")
guardar(fig, "knn_fronteras_k.png")


##
#= 3. K-MEDIAS CON K = 3 =======================================================#
Random.seed!(5)
D_km = vcat(nube([0.0, 0.0], 50, 0.6), nube([3.0, 0.8], 50, 0.6), nube([1.2, 3.0], 50, 0.6))
global mejor = nothing
for _ in 1:10        # el mejor de 10 intentos (el de menor potencial final)
    C, Cls, pots = k_medias(D_km, 3)
    if mejor === nothing || pots[end] < mejor[3][end]
        global mejor = (C, Cls, pots)
    end
end
C, Cls, pots = mejor
fig = dibujar_puntos(como_matriz(D_km), asignaciones(Cls, length(D_km)); centros = C,
                     titulo = "K-medias con K = 3")
plot!(fig, legend = false, size = (420, 380), aspect_ratio = :equal)
guardar(fig, "kmedias_tres_nubes.png")


##
#= 4. REGRESIÓN LINEAL =========================================================
50 puntos de y = 2x + 1 con ruido y la recta de mínimos cuadrados, con la
notación del tema: h_W(x) = W₀ + W₁x.
=============================================================================#
Random.seed!(3)
x_r = 2 .* rand(50) .- 1
y_r = 2 .* x_r .+ 1 .+ 0.3 .* randn(50)
W = [ones(50) x_r] \ y_r                              # mínimos cuadrados: (W₀, W₁)
println("Regresión lineal: W₀ = ", round(W[1], digits = 2), ", W₁ = ", round(W[2], digits = 2))
fig = scatter(x_r, y_r, label = "Datos", alpha = 0.7, xlabel = "x", ylabel = "y",
              title = "Regresión lineal", legend = :topleft)
xs = range(minimum(x_r), maximum(x_r), length = 2)
plot!(fig, xs, W[1] .+ W[2] .* xs, label = "h_W(x) = W₀ + W₁x", linewidth = 2)
guardar(fig, "regresion_lineal.png")
