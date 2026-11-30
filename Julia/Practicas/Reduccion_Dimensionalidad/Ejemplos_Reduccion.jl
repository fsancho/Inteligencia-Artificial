#============================================================================

Ejemplos_Reduccion.jl — Reducción de dimensionalidad: PCA, LDA, MDS y t-SNE

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `Reduccion.jl`, con:
  * `pca`, `proyectar`, `reconstruir`, `varianza_explicada`, `error_reconstruccion`;
  * `lda` (la proyección supervisada, que usa las clases);
  * `distancias` y `mds` (mapas a partir de distancias);
  * `tsne` (la proyección no lineal para visualizar).
Como en todo el bloque de ML, X es una matriz con un ejemplo por FILA.

ÍNDICE
  0. Preparación
  1. La maldición de la dimensionalidad
  2. PCA en el plano: las componentes principales
  3. Los vinos: normalizar, interpretar y elegir k
  4. El iris: PCA y LDA
  5. MNIST: dígitos propios, compresión y reconstrucción
  6. PCA antes de kNN
  7. MDS: el mapa de España a partir de las distancias
  8. Métodos no lineales: el rollo suizo y t-SNE
  9. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Reduccion.jl")    # reducción de dimensionalidad (carga ML_Utils.jl)
include("../../IALib/ML_Basicos.jl")   # kNN
include("../../IALib/Vis.jl")          # visualización (carga también Plots)
using Random


## ═══ 1. LA MALDICIÓN DE LA DIMENSIONALIDAD ════════════════════════════════

#=
En dimensión alta, las distancias de un punto a su vecino más cercano y a su
vecino más lejano son casi iguales: las distancias "se concentran".
=#

Random.seed!(1)
dimensiones = [2, 5, 10, 50, 100, 500, 1000]
contraste = Float64[]
for d in dimensiones
    X = rand(500, d)
    dists = [eucl(X[1, :], X[i, :]) for i in 2:500]
    push!(contraste, (maximum(dists) - minimum(dists)) / minimum(dists))
end
dibujar_curvas(contraste; x = dimensiones, escala_log_x = true, xlabel = "dimensión d",
               ylabel = "(Dmax − Dmin) / Dmin", titulo = "Concentración de las distancias")

# La proporción del cubo [-1,1]^d que ocupa la bola de radio 1 inscrita en él.
# El volumen de la bola de radio 1 cumple V(d) = 2π/d · V(d − 2), con V(0) = 1 y V(1) = 2.
volumen_bola(d) = d == 0 ? 1.0 : (d == 1 ? 2.0 : 2π / d * volumen_bola(d - 2))
proporcion_bola(d) = volumen_bola(d) / 2^d
[(d, round(proporcion_bola(d), digits = 5)) for d in [1, 2, 3, 5, 10, 20]]


## ═══ 2. PCA EN EL PLANO: LAS COMPONENTES PRINCIPALES ══════════════════════

Random.seed!(2)
ángulo = π / 6
rotacion = [cos(ángulo) sin(ángulo); -sin(ángulo) cos(ángulo)]
X = (randn(300, 2) .* [3 0.5]) * rotacion .+ [5 2]

modelo = pca(X)
modelo.W                       # las componentes, por columnas
varianza_explicada(modelo)     # proporción de la varianza de cada una

fig = dibujar_puntos(X; titulo = "Las componentes principales")
for (j, color) in [(1, :crimson), (2, :darkorange)]
    extremo = modelo.media .+ 2 * sqrt(modelo.valores[j]) .* modelo.W[:, j]
    plot!(fig, [modelo.media[1], extremo[1]], [modelo.media[2], extremo[2]], color = color, linewidth = 4, label = "PC$j")
end
plot!(fig, aspect_ratio = :equal)

# Proyectar sobre la primera componente y reconstruir: los puntos caen sobre la recta
m1 = pca(X; k = 1)
X̂ = reconstruir(m1, proyectar(m1, X))
fig = dibujar_puntos(X; titulo = "Reconstrucción con 1 componente")
scatter!(fig, X̂[:, 1], X̂[:, 2], color = :crimson, markersize = 3, label = "reconstruidos")
plot!(fig, aspect_ratio = :equal)


## ═══ 3. LOS VINOS: NORMALIZAR, INTERPRETAR Y ELEGIR k ═════════════════════

X_vino, y_vino, nombres_vino = cargar_datos("wine"; objetivo = :Class)

# Sin normalizar, la prolina (con valores de cientos) se lleva toda la varianza
m_crudo = pca(X_vino)
varianza_explicada(m_crudo)[1:3]
nombres_vino[argmax(abs.(m_crudo.W[:, 1]))]

# Normalizados
Xn = normalizar(X_vino, ajustar_normalizador(X_vino))
m_norm = pca(Xn; k = 2)
juntar(dibujar_puntos(proyectar(m_crudo, X_vino; k = 2), y_vino; titulo = "Sin normalizar"),
       dibujar_puntos(proyectar(m_norm, Xn), y_vino; titulo = "Normalizados"))

# Interpretación: los pesos de cada característica en las dos primeras componentes
for j in 1:2
    orden = sortperm(abs.(m_norm.W[:, j]), rev = true)
    println("PC$j: ", join(["$(nombres_vino[i]) ($(round(m_norm.W[i, j], digits = 2)))" for i in orden[1:5]], ", "))
end

# ¿Cuántas componentes? Varianza explicada y error de reconstrucción
ve = varianza_explicada(pca(Xn))
dibujar_curvas(["por componente" => ve, "acumulada" => cumsum(ve)]; marcadores = true, umbral = 0.9,
               xlabel = "Componente", ylabel = "Proporción de la varianza")
errores = [error_reconstruccion(pca(Xn; k = k), Xn) for k in 1:13]
dibujar_curvas(errores; marcadores = true, xlabel = "Componentes (k)", ylabel = "Error de reconstrucción")


## ═══ 4. EL IRIS: PCA Y LDA ════════════════════════════════════════════════

#=
El dataset de Fisher: 150 flores de 3 especies, con 4 medidas cada una.
LDA, que usa la especie, separa casi perfectamente las tres; PCA no la usa.
=#

X_iris, y_iris, _ = cargar_datos("iris")
Xi = normalizar(X_iris, ajustar_normalizador(X_iris))
juntar(dibujar_puntos(proyectar(pca(Xi; k = 2), Xi), y_iris; titulo = "Iris con PCA"),
       dibujar_puntos(proyectar(lda(Xi, y_iris), Xi), y_iris; titulo = "Iris con LDA"))

# LDA como clasificador: la clase cuya media proyectada esté más cerca
m_lda = lda(Xi, y_iris)
Z = proyectar(m_lda, Xi)
clases = sort(unique(y_iris))
medias = Dict(c => vec(mean(Z[y_iris .== c, :], dims = 1)) for c in clases)
predicciones = [clases[argmin([eucl(Z[i, :], medias[c]) for c in clases])] for i in 1:size(Z, 1)]
println("Acierto (sobre los mismos datos): ", accuracy(y_iris, predicciones))


## ═══ 5. MNIST: DÍGITOS PROPIOS, COMPRESIÓN Y RECONSTRUCCIÓN ═══════════════

X_mnist, y_mnist = cargar_mnist(2000)
m_mnist = pca(X_mnist; k = 200)

# La media y los primeros dígitos propios
dibujar_imagenes(permutedims(hcat(m_mnist.media, m_mnist.W[:, 1:15])); columnas = 8, color = :RdBu,
                 titulos = vcat(["media"], ["PC$j" for j in 1:15]))

# Varianza acumulada y error de reconstrucción según k
ks = [1, 2, 5, 10, 20, 50, 100, 200]
juntar(dibujar_curvas(cumsum(varianza_explicada(m_mnist))[1:200]; xlabel = "k", ylabel = "Varianza acumulada", umbral = 0.9),
       dibujar_curvas([error_reconstruccion(m_mnist, X_mnist; k = k) for k in ks]; x = ks, marcadores = true,
                      xlabel = "k", ylabel = "Error de reconstrucción"))

# Un dígito reconstruido con más y más componentes
i = 7
dibujar_imagenes(permutedims(hcat(X_mnist[i, :],
                                  [vec(reconstruir(m_mnist, proyectar(m_mnist, X_mnist[i:i, :]; k = k))) for k in ks]...));
                 columnas = 9, titulos = vcat(["original"], ["k = $k" for k in ks]))


## ═══ 6. PCA ANTES DE kNN ══════════════════════════════════════════════════

Xtr, ytr = X_mnist[1:1500, :], y_mnist[1:1500]
Xte, yte = X_mnist[1501:2000, :], y_mnist[1501:2000]
aciertos = Float64[]
ks_knn = [2, 5, 10, 20, 35, 50, 100, 200]
for k in ks_knn
    m_k = pca(Xtr; k = k)                    # solo con los datos de entrenamiento
    push!(aciertos, accuracy(yte, knn(3, proyectar(m_k, Xtr), ytr, proyectar(m_k, Xte))))
end
acierto_784 = accuracy(yte, knn(3, Xtr, ytr, Xte))
dibujar_curvas(aciertos; x = ks_knn, marcadores = true, umbral = acierto_784,
               xlabel = "Componentes principales", ylabel = "Acierto de 3-NN",
               titulo = "kNN tras PCA (línea: con los 784 píxeles)")


## ═══ 7. MDS: EL MAPA DE ESPAÑA A PARTIR DE LAS DISTANCIAS ═════════════════

#=
Solo con las distancias entre ciudades, MDS reconstruye su posición en el
mapa (salvo un giro o una simetría: las distancias no dicen dónde está el
norte). Las distancias se calculan aquí a partir de las coordenadas, pero en
la práctica podrían ser distancias por carretera o tiempos de viaje.
=#

ciudades = ["Madrid", "Barcelona", "Valencia", "Sevilla", "Bilbao", "A Coruña", "Zaragoza",
            "Málaga", "Murcia", "Valladolid", "Badajoz", "Salamanca", "Granada", "Oviedo"]
latlon = [40.42 -3.70; 41.39 2.17; 39.47 -0.38; 37.39 -5.98; 43.26 -2.93; 43.36 -8.41; 41.65 -0.88;
          36.72 -4.42; 37.99 -1.13; 41.65 -4.72; 38.88 -6.97; 40.97 -5.66; 37.18 -3.60; 43.36 -5.85]
# Distancia aproximada en km (sobre un plano tangente: suficiente a esta escala)
function km(a, b)
    φ = deg2rad((a[1] + b[1]) / 2)
    return 111.2 * sqrt((a[1] - b[1])^2 + ((a[2] - b[2]) * cos(φ))^2)
end
Δ = [km(latlon[i, :], latlon[j, :]) for i in eachindex(ciudades), j in eachindex(ciudades)]
round.(Int, Δ[1:5, 1:5])

Y = mds(Δ, 2)
fig = dibujar_puntos(Y; titulo = "Mapa reconstruido con MDS (solo con las distancias)")
annotate!(fig, [(Y[i, 1], Y[i, 2] + 25, text(ciudades[i], 8)) for i in eachindex(ciudades)])
fig
# Compáralo con el mapa real: dibujar_puntos(hcat(latlon[:, 2], latlon[:, 1]))


## ═══ 8. MÉTODOS NO LINEALES: EL ROLLO SUIZO Y t-SNE ═══════════════════════

#=
Puntos sobre una hoja enrollada en el espacio. PCA, que es lineal, aplasta las
vueltas unas sobre otras; t-SNE, que solo conserva los vecindarios, consigue
desenrollar (al menos en parte) la hoja. El color es la posición a lo largo de
la espiral: si se conserva el degradado, la hoja se ha desenrollado.
=#

Random.seed!(4)
n = 600
t = 1.5π .* (1 .+ 2 .* rand(n))
altura = 20 .* rand(n)
rollo = hcat(t .* cos.(t), altura, t .* sin.(t))

juntar(dibujar_puntos(proyectar(pca(rollo; k = 2), rollo), t; titulo = "Rollo suizo con PCA"),
       dibujar_puntos(tsne(rollo; perplejidad = 30, iteraciones = 500).Y, t; titulo = "Rollo suizo con t-SNE"))

# t-SNE con los dígitos de MNIST (primero, PCA a 30 dimensiones)
Xs, ys = X_mnist[1:500, :], y_mnist[1:500]
resultado = tsne(proyectar(pca(Xs; k = 30), Xs); perplejidad = 30)
dibujar_curvas(resultado.kl; x = 25:25:500, xlabel = "Iteración", ylabel = "KL(P‖Q)")
dibujar_puntos(resultado.Y, ys; titulo = "MNIST con t-SNE")


## ═══ 9. PROPUESTAS ════════════════════════════════════════════════════════

#=
  1. Aplica PCA a los datos de viviendas de California (`cargar_datos("california_housing")`):
     ¿cuántas componentes hacen falta para el 90 % de la varianza? ¿Qué
     características pesan más en cada una?
  2. Usa PCA como preprocesado de la regresión lineal de `ML.jl` (regresión
     sobre componentes principales): ¿cómo cambia el error con k?
  3. Comprueba con MNIST que el error de reconstrucción con k componentes es
     (casi) la suma de los autovalores descartados (`m_mnist.valores`).
  4. Entrena LDA con la mitad de los vinos y clasifica la otra mitad con la
     regla de la media más cercana. Compáralo con kNN sobre las 2 primeras
     componentes principales.
  5. En el mapa de España, añade ruido a las distancias (por ejemplo, ±10 %):
     ¿cuánto se deforma el mapa? ¿Y si usas distancias por carretera?
  6. Ejecuta t-SNE con datos SIN estructura (puntos al azar en 50 dimensiones)
     y perplejidad 2: ¿aparecen "grupos"? ¿Qué pasa con perplejidad 50?
=#
