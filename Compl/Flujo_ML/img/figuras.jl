#=
FIGURAS DE LA LECTURA "FLUJO DE TRABAJO DE ML"
==============================================

Genera las figuras propias de Compl/Flujo_ML/index.html con las librerías del
libro: ML_Basicos.jl (knn, k_medias), Clust.jl (dbscan), Reduccion.jl (pca) y
Vis.jl (dibujar_arbol, dibujar_puntos, juntar). Todo usa semillas fijas, así que
el resultado es siempre el mismo.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda menos de un minuto):

    julia --project=. Compl/Flujo_ML/img/figuras.jl

Escribe en esta misma carpeta (img/):

    arbol_decision.png     un árbol de decisión (¿jugamos al golf por encima o por
                           debajo del par?) con sus partes: raíz, ramas y hojas
    svm_margen.png         dos clases separables, el hiperplano de margen máximo,
                           las rectas del margen y los vectores soporte
    red_neuronal.png       una red 3-4-4-2: entrada, dos capas ocultas y salida
    kmedias_iris.png       k-medias (K = 3) sobre los pétalos de iris
    knn_vecinos.png        un punto nuevo, sus k = 5 vecinos y la clase que se le asigna
    kmedias_dbscan.png     k-medias frente a DBSCAN en lunas y en círculos concéntricos
    pca_direcciones.png    una nube de puntos correlacionada y sus dos componentes principales
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Clust.jl"))        # incluye ML_Basicos y ML_Utils
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Reduccion.jl"))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))
using Random, LinearAlgebra, Statistics

const CARPETA = @__DIR__

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end


##
#= 1. UN ÁRBOL DE DECISIÓN Y SUS PARTES ======================================
El árbol es una tupla (pregunta, [(respuesta, subárbol), ...]); las hojas son
textos. dibujar_arbol coloca las hojas en x = 0, 1, 2, ... y cada nodo sobre
sus hijos, a la altura −profundidad: con eso sabemos dónde poner los rótulos.
=============================================================================#

ARBOL = ("¿Con\namigos?", [
            ("sí", ("¿Hace\nviento?", [("sí", "Sobre\npar"),
                                       ("no", ("¿Hace\nfrío?", [("sí", "Sobre\npar"), ("no", "Bajo\npar")]))])),
            ("no", ("¿A pie o\nen coche?", [("a pie", "Sobre\npar"),
                                           ("coche", ("¿Hace\nfrío?", [("sí", "Bajo\npar"), ("no", "Sobre\npar")]))]))])

hijos_arbol(n) = n isa Tuple ? [h for (_, h) in n[2]] : []
etiqueta_nodo(n) = n isa Tuple ? n[1] : n
function respuesta(padre, hijo)
    for (r, h) in padre[2]
        h === hijo && return r
    end
    return ""
end
color_nodo(n) = n isa Tuple ? :lightcyan : (startswith(n, "Bajo") ? :palegreen : :navajowhite)

p = dibujar_arbol(ARBOL, hijos_arbol; etiqueta = etiqueta_nodo, color = color_nodo,
                  etiqueta_arista = respuesta, max_profundidad = 5, tam_texto = 8,
                  ancho = 760, alto = 520)
# Rótulos de las partes (posiciones calculadas como lo hace dibujar_arbol:
# hojas en 0..5; la raíz está centrada sobre sus hijos)
plot!(p, xlims = (-2.4, 6.6), ylims = (-3.8, 0.45))
annotate!(p, [(1.6, 0.0, text("nodo raíz →", 9, :gray25, :right)),
              (4.4, -1.0, text("← nodo de decisión", 9, :gray25, :left)),
              (2.5, -3.68, text("hojas: la decisión (la clase)", 9, :gray25, :center)),
              (-2.3, -1.9, text("una rama\n(subárbol)", 9, :gray25, :left))])
plot!(p, [-0.6, 2.45, 2.45, -0.6, -0.6], [-0.55, -0.55, -3.45, -3.45, -0.55],
      linestyle = :dash, color = :gray50, label = "")
guardar(p, "arbol_decision.png")


##
#= 2. MÁQUINA DE VECTORES SOPORTE ============================================
Para dos clases separables, el hiperplano (aquí, una recta) de MARGEN MÁXIMO se
puede encontrar probando direcciones: para cada vector unitario w, el margen es
la mitad del hueco entre la proyección más baja de una clase y la más alta de
la otra. Nos quedamos con la dirección de mayor hueco; los puntos que tocan las
rectas del margen son los VECTORES SOPORTE.
=============================================================================#

rng = MersenneTwister(3)
A = randn(rng, 20, 2) .* 0.45 .+ [1.0 3.0]
B = randn(rng, 20, 2) .* 0.45 .+ [3.4 1.0]
mejor = (hueco = -Inf, w = [0.0, 0.0], b = 0.0)
for θ in range(0, 2π, length = 7200)
    w = [cos(θ), sin(θ)]
    hueco = minimum(A * w) - maximum(B * w)          # la clase A queda del lado positivo
    if hueco > mejor.hueco
        global mejor = (hueco = hueco, w = w, b = -(minimum(A * w) + maximum(B * w)) / 2)
    end
end
w, b, margen = mejor.w, mejor.b, mejor.hueco / 2
soporte_A = findall(x -> abs(x - margen) < 1e-3, A * w .+ b)
soporte_B = findall(x -> abs(x + margen) < 1e-3, B * w .+ b)
println("SVM: margen = ", round(margen, digits = 3), ", vectores soporte: ",
        length(soporte_A) + length(soporte_B))

# Recta w·x + b = c  →  x₂ = (c − b − w₁ x₁) / w₂
recta(c, xs) = (c - b .- w[1] .* xs) ./ w[2]
xs = range(-0.5, 5.0, length = 2)
p = plot(size = (520, 460), legend = :bottomleft, xlabel = "x₁", ylabel = "x₂",
         aspect_ratio = :equal, xlims = (-0.5, 5.0), ylims = (-0.8, 4.8), grid = false)
plot!(p, xs, recta(0, xs), color = :black, linewidth = 2, label = "hiperplano")
plot!(p, xs, recta(margen, xs), color = :gray50, linestyle = :dash, label = "margen")
plot!(p, xs, recta(-margen, xs), color = :gray50, linestyle = :dash, label = "")
# Los vectores soporte, rodeados por un anillo (se dibuja antes, debajo de los puntos)
S = vcat(A[soporte_A, :], B[soporte_B, :])
scatter!(p, S[:, 1], S[:, 2], color = :white, markerstrokecolor = :black, markerstrokewidth = 2,
         markersize = 10, label = "vectores soporte")
scatter!(p, A[:, 1], A[:, 2], color = :royalblue, markerstrokecolor = :white, markersize = 6, label = "clase A")
scatter!(p, B[:, 1], B[:, 2], color = :darkorange, markerstrokecolor = :white, markersize = 6, label = "clase B")
guardar(p, "svm_margen.png")


##
#= 3. UNA RED NEURONAL 3-4-4-2 ===============================================#

capas = [3, 4, 4, 2]
nombres = ["Entrada", "Oculta 1", "Oculta 2", "Salida"]
colores = [:lightskyblue, :palegreen, :palegreen, :navajowhite]
posicion(c, k) = (2.0 * (c - 1), (capas[c] + 1) / 2 - k)
p = plot(legend = false, axis = false, grid = false, ticks = false, size = (520, 380),
         xlims = (-0.8, 6.8), ylims = (-2.9, 2.4))
for c in 1:length(capas)-1, i in 1:capas[c], j in 1:capas[c+1]
    (x1, y1), (x2, y2) = posicion(c, i), posicion(c + 1, j)
    plot!(p, [x1, x2], [y1, y2], color = :gray70, linewidth = 1)
end
for c in 1:length(capas)
    pts = [posicion(c, k) for k in 1:capas[c]]
    scatter!(p, first.(pts), last.(pts), markersize = 16, color = colores[c], markerstrokecolor = :gray30)
    annotate!(p, 2.0 * (c - 1), -2.6, text(nombres[c], 10))
end
guardar(p, "red_neuronal.png")


##
#= 4. K-MEDIAS SOBRE IRIS ====================================================#

iris = leer_dataset(joinpath(RAIZ_LIBRO, "Julia", "Practicas", "datasets", "iris.csv"))
X = Matrix{Float64}(iris[:, [:pl, :pw]])
D = [X[i, :] for i in 1:size(X, 1)]
Random.seed!(1)
C, Cls, _ = k_medias(D, 3)
grupos = asignaciones(Cls, length(D))
p = dibujar_puntos(X, grupos; centros = C, titulo = "K-medias (K = 3) sobre iris",
                   xlabel = "largo del pétalo (cm)", ylabel = "ancho del pétalo (cm)")
plot!(p, size = (560, 420))
guardar(p, "kmedias_iris.png")


##
#= 5. K VECINOS MÁS CERCANOS =================================================#

rng = MersenneTwister(5)
centros_c = [1.0 3.2; 4.2 3.0; 2.4 0.8]
X = vcat([randn(rng, 12, 2) .* 0.6 .+ centros_c[c:c, :] for c in 1:3]...)
y = vcat(fill("A", 12), fill("B", 12), fill("C", 12))
nuevo = [2.7, 2.3]
k = 5
clase = knn(k, X, y, nuevo)
vecinos = sortperm([eucl(X[i, :], nuevo) for i in 1:size(X, 1)])[1:k]
p = dibujar_puntos(X, y; titulo = "k = $k vecinos: el punto nuevo es de la clase $clase")
for i in vecinos
    plot!(p, [nuevo[1], X[i, 1]], [nuevo[2], X[i, 2]], arrow = true, color = :gray30, label = "")
end
scatter!(p, [nuevo[1]], [nuevo[2]], markershape = :star5, markersize = 14, color = :gold,
         markerstrokecolor = :black, label = "nuevo")
plot!(p, size = (560, 440))
guardar(p, "knn_vecinos.png")


##
#= 6. K-MEDIAS FRENTE A DBSCAN ===============================================#

rng = MersenneTwister(11)
function lunas(n, ruido)
    t = range(0, π, length = n)
    arriba = hcat(cos.(t), sin.(t))
    abajo = hcat(1 .- cos.(t), 0.5 .- sin.(t))
    return vcat(arriba, abajo) .+ ruido .* randn(rng, 2n, 2)
end
function circulos(n, ruido)
    t = range(0, 2π, length = n + 1)[1:n]
    return vcat(hcat(cos.(t), sin.(t)), 0.45 .* hcat(cos.(t), sin.(t))) .+ ruido .* randn(rng, 2n, 2)
end
conjuntos = [("Lunas", lunas(200, 0.06), 0.2), ("Círculos", circulos(200, 0.04), 0.15)]
figuras = []
for (nombre, X, ϵ) in conjuntos
    puntos = [X[i, :] for i in 1:size(X, 1)]
    Random.seed!(2)
    _, grupos_km, _ = k_medias(puntos, 2)
    push!(figuras, dibujar_puntos(X, asignaciones(grupos_km, length(puntos)); titulo = "$nombre · k-medias (K = 2)"))
    push!(figuras, dibujar_puntos(X, dbscan(puntos, ϵ, 5); ruido = RUIDO, titulo = "$nombre · DBSCAN"))
end
for f in figuras
    plot!(f, legend = false, xlabel = "", ylabel = "", aspect_ratio = :equal)
end
p = plot(figuras..., layout = (2, 2), size = (900, 680))
guardar(p, "kmedias_dbscan.png")


##
#= 7. LAS DIRECCIONES PRINCIPALES (PCA) ======================================#

rng = MersenneTwister(4)
Σ = [3.0 1.6; 1.6 1.2]
X = randn(rng, 300, 2) * cholesky(Σ).U .+ [5.0 3.0]
modelo = pca(X)
p = scatter(X[:, 1], X[:, 2], color = :royalblue, markerstrokecolor = :white, markersize = 4,
            alpha = 0.7, label = "", aspect_ratio = :equal, size = (560, 440), grid = false,
            xlabel = "x₁", ylabel = "x₂", title = "Componentes principales")
m = modelo.media
for (j, color) in zip(1:2, (:crimson, :darkorange))
    v = modelo.W[:, j] .* 2 .* sqrt(modelo.valores[j])        # dos desviaciones típicas
    plot!(p, [m[1], m[1] + v[1]], [m[2], m[2] + v[2]], arrow = true, color = color, linewidth = 3,
          label = "CP$j ($(round(Int, 100 * varianza_explicada(modelo)[j])) % de la varianza)")
end
guardar(p, "pca_direcciones.png")
