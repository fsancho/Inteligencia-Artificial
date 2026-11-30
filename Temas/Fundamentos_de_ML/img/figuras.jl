#=
FIGURAS DEL TEMA "FUNDAMENTOS DE MACHINE LEARNING"
==================================================

Genera las figuras propias del tema (Temas/Fundamentos_de_ML/index.html) con las
librerías del libro: ML.jl (que incluye ML_Utils.jl y Vis.jl: modelos lineales,
regresión logística, curvas ROC, matriz de confusión, dibujar_frontera...) y
ML_Basicos.jl (kNN). Los datos son los del libro (iris.csv) o se generan aquí
mismo con semilla fija, así que el resultado es siempre el mismo.

CÓMO EJECUTARLO (desde la carpeta raíz del libro):

    julia --project=. Temas/Fundamentos_de_ML/img/figuras.jl

Escribe en esta misma carpeta (img/):

    tipos_problemas.png        regresión, clasificación binaria y multiclase
    espacio_hipotesis.png      el espacio de hipótesis H dentro de todas las funciones
    infra_sobreajuste.png      infraajuste, buen ajuste y sobreajuste (fronteras)
    separabilidad_lineal.png   datos linealmente separables y no separables (XOR)
    perdida_residuos.png       la pérdida cuadrática de dos rectas: los residuos
    matriz_confusion_iris.png  matriz de confusión de kNN sobre iris
    curvas_roc_auc.png         cuatro curvas ROC con AUC de 1 a 0,5
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "ML.jl"))          # incluye ML_Utils y Vis
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "ML_Basicos.jl"))  # kNN

const CARPETA = @__DIR__

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end

porcentaje(x) = replace(string(round(100x, digits = 1)), "." => ",") * " %"

# iris con nombres de clase cortos (setosa, versicolor, virginica)
function iris()
    X, y, nombres = cargar_datos("iris")
    return X, [replace(c, "Iris-" => "") for c in y], nombres
end


##
#= 1. TRES TIPOS DE PROBLEMA ================================================
Regresión (predecir un número), clasificación binaria (dos clases) y
clasificación multiclase (aquí, las tres especies de iris por sus pétalos).
=============================================================================#

x, yr = generar_datos(t -> 1.5 * sin(2.5 * t) + t, 40; ruido = 0.25, seed = 2)
W3 = ajustar_polinomio(x, yr, 3)
p1 = dibujar_ajuste(x, yr, t -> predecir_polinomio(t, W3); nombres = ["modelo"],
                    titulo = "Regresión: predecir un número")
plot!(p1, legend = :topleft, titlefontsize = 11)

Xb, yb = generar_clasificacion_2d(120; separacion = 2.5, seed = 5)
Wb, _ = regresion_logistica_gd(Xb, yb; lr = 0.5, max_iter = 500)
p2 = dibujar_frontera(Xm -> clasificar(Xm, Wb), Xb, yb; titulo = "Clasificación binaria")

Xi, yi, _ = iris()
petalos = Xi[:, 3:4]
p3 = dibujar_frontera(Xm -> knn(5, petalos, yi, Xm), petalos, yi; resolucion = 100,
                      titulo = "Clasificación multiclase (iris)",
                      xlabel = "largo del pétalo", ylabel = "ancho del pétalo")
fig = juntar(p1, p2, p3; columnas = 3)
plot!(fig, size = (1380, 430), left_margin = 7Plots.mm, bottom_margin = 6Plots.mm)
guardar(fig, "tipos_problemas.png")


##
#= 2. EL ESPACIO DE HIPÓTESIS ================================================
Todas las funciones de X en Y (el rectángulo) y, dentro, el espacio de hipótesis
H que explora un método. f* es la función real; h*, la mejor de H; ĥ, la que
encontramos con los datos. Lo que separa f* de h* es el error de aproximación
(culpa de H); lo que separa h* de ĥ, el error de estimación (culpa de los datos).
=============================================================================#

t = range(0, 2π, length = 200)
fig = plot(Shape([0, 10, 10, 0], [0, 0, 11, 11]), fillcolor = :gray35, linecolor = :gray35,
           legend = false, axis = false, grid = false, ticks = false, aspect_ratio = :equal,
           xlims = (0, 10), ylims = (0, 11), size = (380, 420))
plot!(fig, Shape(4.4 .+ 3.6 .* cos.(t), 6.0 .+ 4.0 .* sin.(t)), fillcolor = :gray96, linecolor = :gray96)
plot!(fig, [3.4, 6.0], [5.3, 8.0], color = :crimson, linewidth = 3, arrow = arrow(:closed, :both))
plot!(fig, [6.0, 8.9], [8.0, 8.3], color = :darkorange, linewidth = 3, arrow = arrow(:closed, :both))
scatter!(fig, [8.9, 6.0, 3.4], [8.3, 8.0, 5.3], color = :black, markersize = 6)
annotate!(fig, [(9.0, 8.95, text("f*", 19, :white, :center)),
                (6.0, 8.75, text("h*", 19, :black, :center)),
                (2.85, 5.25, text("ĥ", 19, :black, :center)),
                (2.9, 7.4, text("error de\nestimación", 14, :crimson, :center)),
                (7.6, 10.05, text("error de\naproximación", 14, :darkorange, :center)),
                (4.6, 3.6, text("espacio de\nhipótesis H", 16, :black, :center)),
                (5.0, 0.9, text("todas las funciones Yˣ", 15, :white, :center))])
guardar(fig, "espacio_hipotesis.png")


##
#= 3. INFRAAJUSTE, BUEN AJUSTE Y SOBREAJUSTE =================================
Los mismos datos (clase +1 dentro de un círculo descentrado, con un 8 % de etiquetas
cambiadas al azar) con tres espacios de hipótesis: rectas (demasiado pequeño),
cónicas (adecuado) y kNN con k = 1 (demasiado flexible: memoriza el ruido).
Se mide el acierto en los datos de entrenamiento y en 2000 datos nuevos.
=============================================================================#

function datos_circulo(n; ruido = 0.08, semilla = 1)
    Random.seed!(semilla)
    X = 3 .* rand(n, 2) .- 1.5
    # círculo descentrado: con uno centrado, ninguna recta sirve para nada (acierta menos que
    # decir siempre la clase mayoritaria) y el infraajuste no se aprecia bien
    y = [(X[i, 1] + 0.5)^2 + (X[i, 2] + 0.4)^2 < 1.3 ? 1 : -1 for i in 1:n]
    cambiar = rand(n) .< ruido
    y[cambiar] .= -y[cambiar]
    return X, y
end
cuadraticas(X) = hcat(X, X[:, 1] .^ 2, X[:, 2] .^ 2, X[:, 1] .* X[:, 2])

Xc, yc = datos_circulo(120; semilla = 2)
Xn, yn = datos_circulo(2000; semilla = 99)

W_lin, _ = regresion_logistica_gd(Xc, yc; lr = 0.5, max_iter = 2000)
W_cuad, _ = regresion_logistica_gd(cuadraticas(Xc), yc; lr = 1.0, max_iter = 3000)
modelos = [("Infraajuste: rectas", Xm -> clasificar(Xm, W_lin)),
           ("Buen ajuste: cónicas", Xm -> clasificar(cuadraticas(Xm), W_cuad)),
           ("Sobreajuste: kNN con k = 1", Xm -> knn(1, Xc, yc, Xm))]
paneles = []
for (nombre, f) in modelos
    entrenamiento = accuracy(yc, f(Xc))
    nuevos = accuracy(yn, f(Xn))
    println(rpad(nombre, 30), " entrenamiento ", porcentaje(entrenamiento), " · datos nuevos ", porcentaje(nuevos))
    p = dibujar_frontera(f, Xc, yc; resolucion = 120,
                         titulo = "$nombre\nentrenamiento $(porcentaje(entrenamiento)) · nuevos $(porcentaje(nuevos))")
    plot!(p, legend = false, titlefontsize = 10)
    push!(paneles, p)
end
fig = juntar(paneles...; columnas = 3)
plot!(fig, size = (1200, 450), top_margin = 4Plots.mm, bottom_margin = 6Plots.mm, left_margin = 4Plots.mm)
guardar(fig, "infra_sobreajuste.png")


##
#= 4. SEPARABILIDAD LINEAL ===================================================
Dos nubes que una recta separa (regresión logística) frente al XOR, que ninguna
recta separa: hace falta una frontera no lineal (aquí, kNN con k = 5).
=============================================================================#

Xs, ys = generar_clasificacion_2d(100; separacion = 4.5, seed = 8)
Ws, _ = regresion_logistica_gd(Xs, ys; lr = 0.5, max_iter = 1000)
println("Separable: acierto de la recta = ", porcentaje(accuracy(ys, clasificar(Xs, Ws))))
pa = dibujar_frontera(Xm -> clasificar(Xm, Ws), Xs, ys; resolucion = 120,
                      titulo = "Linealmente separable")
Xx, yx = generar_xor(160; seed = 3)
px = dibujar_frontera(Xm -> knn(5, Xx, yx, Xm), Xx, yx; resolucion = 120,
                      titulo = "No linealmente separable (XOR)")
for p in (pa, px)
    plot!(p, legend = false)
end
fig = juntar(pa, px; columnas = 2)
plot!(fig, size = (820, 400))
guardar(fig, "separabilidad_lineal.png")


##
#= 5. LA PÉRDIDA CUADRÁTICA: RESIDUOS ========================================
Para cada dato, la pérdida mide la distancia vertical (el residuo) entre la
etiqueta y y la predicción h(x). Una recta mala (horizontal, demasiado baja)
deja residuos grandes; la de mínimos cuadrados, pequeños.
=============================================================================#

xr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
yr2 = [3.2, 3.9, 5.1, 3.6, 6.3, 5.8, 7.4]
modelo_malo(t) = 1.5 .+ 0.0 .* t
W_r = regresion_lineal(xr, yr2)
modelo_bueno(t) = predecir(t, W_r)
paneles = []
for (nombre, h) in [("Recta mala", modelo_malo), ("Recta de mínimos cuadrados", modelo_bueno)]
    pred = h(xr)
    ecm = mse(yr2, pred)
    p = plot(0:0.1:8, h(collect(0:0.1:8)), color = :royalblue, linewidth = 3, label = "",
             xlims = (0, 8), ylims = (0, 8.5), xlabel = "x", ylabel = "y",
             title = "$nombre: pérdida media = $(replace(string(round(ecm, digits = 2)), "." => ","))",
             titlefontsize = 10)
    for i in eachindex(xr)
        plot!(p, [xr[i], xr[i]], [yr2[i], pred[i]], color = :crimson, linewidth = 2, label = "")
    end
    scatter!(p, xr, yr2, color = :navajowhite, markerstrokecolor = :gray30, markersize = 7, label = "")
    push!(paneles, p)
    println(nombre, ": ECM = ", round(ecm, digits = 3))
end
fig = juntar(paneles...; columnas = 2)
plot!(fig, size = (900, 360), left_margin = 3Plots.mm, bottom_margin = 4Plots.mm)
guardar(fig, "perdida_residuos.png")


##
#= 6. MATRIZ DE CONFUSIÓN DE IRIS ============================================
kNN (k = 5) con las cuatro medidas de iris: 70 % para entrenar y 30 % para
probar. Filas: clase real; columnas: clase predicha.
=============================================================================#

Xtr, ytr, Xte, yte = train_test_split(Xi, yi, 0.7; semilla = 1)
cm = matriz_confusion(yte, knn(5, Xtr, ytr, Xte))
println(cm)
guardar(dibujar_matriz_confusion(cm; titulo = "kNN (k = 5) sobre iris"), "matriz_confusion_iris.png")


##
#= 7. CURVAS ROC =============================================================
Puntuaciones simuladas: los positivos salen de una normal de media d y los
negativos de una de media 0. Cuanto más separadas, mayor el AUC (para dos
normales de varianza 1, AUC = Φ(d/√2)).
=============================================================================#

Random.seed!(6)
n = 300
y_roc = vcat(ones(Int, n), zeros(Int, n))
paneles = []
for (nombre, d) in [("Perfecto", 8.0), ("Bueno", 1.81), ("Flojo", 0.55), ("Aleatorio", 0.0)]
    scores = vcat(d .+ randn(n), randn(n))
    r = roc_auc(y_roc, scores)
    println(nombre, ": AUC = ", round(r.auc, digits = 3))
    p = dibujar_roc(r; nombres = ["modelo"], titulo = "Clasificador $(lowercase(nombre))")
    plot!(p, legend = :bottomright, titlefontsize = 10, guidefontsize = 8)
    push!(paneles, p)
end
fig = juntar(paneles...; columnas = 2)
plot!(fig, size = (720, 680))
guardar(fig, "curvas_roc_auc.png")
