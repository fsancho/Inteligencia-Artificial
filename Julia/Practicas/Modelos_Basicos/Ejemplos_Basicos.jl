#============================================================================

Ejemplos_Basicos.jl — Modelos Básicos: kNN y K-medias

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `ML_Basicos.jl`, con:
  * `knn(k, X, y, x)`             → clasificación con los k vecinos más cercanos
  * `knn_regresion(k, X, y, x)`   → regresión (media ponderada de los vecinos)
  * `k_medias(D, K)`              → clustering con K-medias
  * utilidades (`centroide`, `como_matriz`, `asignaciones`)
`ML_Basicos.jl` carga a su vez la caja de herramientas común de ML,
`../../IALib/ML_Utils.jl` (lectura de datos, normalización, distancias `eucl`,
`eucl2`, `manh`, accuracy, matriz de confusión...). Para VER los resultados
se usa la librería de visualización del libro, `Vis.jl` (puntos,
fronteras de decisión, matrices de confusión, curvas, animaciones...).

Convenio de datos para kNN (el de todas las prácticas de ML): una matriz X
con un ejemplo por FILA y un vector y con la clase (o valor) de cada ejemplo.

ÍNDICE
  0. Preparación
  1. kNN: clasificación
       1.1 Puntos en el plano          1.4 Iris: accuracy según k
       1.2 Actividad física            1.5 Iris: puntos poco fiables
       1.3 Iris: matriz de confusión   1.6 Iris: fronteras de decisión
  2. kNN: regresión
       2.1 Precio de viviendas         2.2 Consumo de energía
  3. K-medias
       3.1 Puntos en el plano          3.4 Método del codo
       3.2 Una dimensión               3.5 K-medias frente a las especies de Iris
       3.3 Las iteraciones, paso a paso
  4. K-medias + kNN: discretizar Iris
  5. Aplicaciones de K-medias
       5.1 Reducción de colores de una imagen
       5.2 Agrupación de textos cortos
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ML_Basicos.jl") # kNN y K-medias (carga también ML_Utils.jl)
include("../../IALib/Vis.jl")     # Visualización (carga también Plots)
using Statistics, LinearAlgebra, DataFrames

#=
kNN usa distancias, así que una característica con valores grandes (p. ej.
pulsaciones, ~100) dominaría sobre otra con valores pequeños (p. ej. una
proporción, ~0.5). Por eso normalizamos cada característica a media 0 y
desviación típica 1 (z-score) ANTES de aplicar kNN. Lo hacen dos funciones
de ML_Utils.jl:
  - `norm = ajustar_normalizador(X)` calcula la media y la desviación de cada
    columna de X (SOLO con los datos de entrenamiento),
  - `normalizar(X, norm)` las aplica a una matriz o a un punto suelto (un
    punto nuevo nunca debe cambiar la normalización).
=#


#============================================================================
1. kNN: CLASIFICACIÓN

Para clasificar un punto x, kNN busca los k ejemplos de entrenamiento más
cercanos a x y devuelve la clase más votada entre ellos (si hay empate, la
de los vecinos más cercanos en media). No hay fase de entrenamiento: el
"modelo" son los propios datos.
============================================================================#

## ─── 1.1 Puntos en el plano ─────────────────────────────────────────────

# Cada FILA de X es un punto (x₁, x₂); y[i] es la clase del punto X[i, :]
X_puntos = [
    1.0 1.0; 1.5 1.2; 0.8 1.5; 1.2 0.9;     # Grupo A (esquina inferior izquierda)
    9.0 9.0; 8.8 9.2; 9.2 8.9; 8.9 9.1;     # Grupo B (esquina superior derecha)
    9.0 1.0; 8.9 1.1; 9.1 0.9               # Grupo C (esquina inferior derecha)
]
y_puntos = ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C"]

norm_puntos = ajustar_normalizador(X_puntos)
X_puntos_norm = normalizar(X_puntos, norm_puntos)

puntos_a_clasificar = [
    [1.1, 1.3],
    [9.0, 9.1],
    [8.95, 1.05],
    [5.0, 5.0]  # Punto en el medio (ambiguo)
]

for punto in puntos_a_clasificar
    punto_norm = normalizar(punto, norm_puntos)
    clase = knn(3, X_puntos_norm, y_puntos, punto_norm)
    println("Punto $punto → Clase: $clase")
end

#=
Para VER el clasificador completo dibujamos su FRONTERA DE DECISIÓN: el fondo
muestra la clase que kNN asignaría a cada punto del plano.
`dibujar_frontera(f, X, y)` necesita una función `f` que reciba una matriz
(una fila por punto) y devuelva la clase de cada fila: es justo lo que hace
`knn` cuando recibe una matriz (antes, normalizamos los puntos).
=#

clasificador_puntos(k) = Xm -> knn(k, X_puntos_norm, y_puntos, normalizar(Xm, norm_puntos))

plot(dibujar_frontera(clasificador_puntos(1), X_puntos, y_puntos; titulo = "k = 1"),
     dibujar_frontera(clasificador_puntos(5), X_puntos, y_puntos; titulo = "k = 5"),
     layout = (1, 2), size = (1200, 450))

# Pregunta: con k = 5, ¿por qué la zona de C es más pequeña que con k = 1?
# (Pista: C solo tiene 3 ejemplos.)

## ─── 1.2 Actividad física ───────────────────────────────────────────────

# Características: [frecuencia cardíaca (bpm), VO2 (ml/kg/min)]
X_actividad = [ 60 35;   65 37;  62 34;
               100 50;  105 52; 102 49;
               150 70;  155 72; 152 68]
y_actividad = ["Sedentario", "Sedentario", "Sedentario",
               "Entrenamiento moderado", "Entrenamiento moderado", "Entrenamiento moderado",
               "Entrenamiento intenso", "Entrenamiento intenso", "Entrenamiento intenso"]
norm_actividad = ajustar_normalizador(X_actividad)
X_actividad_norm = normalizar(X_actividad, norm_actividad)

personas = [
    ([63, 36], "¿Persona 1?"),
    ([103, 51], "¿Persona 2?"),
    ([153, 71], "¿Persona 3?"),
    ([85, 42], "¿Persona 4 (intermedio)?")
]

for (vitales, persona) in personas
    vitales_norm = normalizar(vitales, norm_actividad)
    clase = knn(3, X_actividad_norm, y_actividad, vitales_norm)
    println("$persona → $clase")
end

dibujar_frontera(Xm -> knn(1, X_actividad_norm, y_actividad, normalizar(Xm, norm_actividad)),
                 X_actividad, y_actividad; titulo = "Actividad física (k = 1): bpm (x₁) y VO2 (x₂)")

## ─── 1.3 Iris: matriz de confusión ──────────────────────────────────────

# cargar_datos (ML_Utils.jl) lee Julia/Practicas/datasets/iris.csv y separa las
# 4 medidas (matriz X, 150×4) de la especie (vector y, última columna)
X_flores, etiquetas_flores, nombres_iris = cargar_datos("iris")
norm_flores = ajustar_normalizador(X_flores)
X_flores_norm = normalizar(X_flores, norm_flores)

# Clasificar una nueva flor
nueva_flor = [6.5, 3.1, 5.0, 1.8]
nueva_flor_norm = normalizar(nueva_flor, norm_flores)
println("Nueva flor → ", knn(3, X_flores_norm, etiquetas_flores, nueva_flor_norm))

#=
Para medir lo bien que funciona usamos validación LEAVE-ONE-OUT: cada flor se
clasifica con las otras 149 (si no, ella misma sería su vecino más cercano y
con k = 1 acertaríamos siempre).
=#
function knn_loo(k, X, y)
    m = size(X, 1)
    predicciones = similar(y)
    for i in 1:m
        otras = [1:i-1; i+1:m]            # índices de todas las filas menos la i
        predicciones[i] = knn(k, X[otras, :], y[otras], X[i, :])
    end
    return predicciones
end

pred_k3 = knn_loo(3, X_flores_norm, etiquetas_flores)
cm_k3 = matriz_confusion(etiquetas_flores, pred_k3)
println(cm_k3)
println(metricas_por_clase(cm_k3))
dibujar_matriz_confusion(cm_k3; titulo = "kNN iris (k = 3)")

## ─── 1.4 Iris: accuracy según k ─────────────────────────────────────────

# Valores impares de k (con 2 clases evita empates; con 3 los reduce)
ks = 1:2:41
preds = Dict(k => knn_loo(k, X_flores_norm, etiquetas_flores) for k in ks)
accs = [accuracy(etiquetas_flores, preds[k]) for k in ks]

println("\n  k   accuracy")
for (k, a) in zip(ks, accs)
    println(lpad(k, 3), "   ", round(a, digits = 4))
end

dibujar_curvas(accs; x = ks, xlabel = "k", ylabel = "Accuracy (leave-one-out)",
               titulo = "kNN en iris: accuracy según k")

## ─── 1.5 Iris: puntos poco fiables ──────────────────────────────────────

# Fiabilidad de cada flor: fracción de valores de k con los que se clasifica bien
correcto = [preds[k][i] == etiquetas_flores[i] for i in eachindex(etiquetas_flores), k in ks]
fiabilidad = vec(mean(correcto, dims = 2))

println("\nPuntos clasificados siempre bien: ", count(==(1.0), fiabilidad))
println("Puntos poco fiables (acierto < 100 % de los k):")
for i in findall(<(1.0), fiabilidad)
    println("  flor $i ($(etiquetas_flores[i])): acierto en $(round(100*fiabilidad[i], digits=1)) % de los k")
end

#=
Iris tiene 4 características: para dibujarlo lo PROYECTAMOS en 2D con PCA
(las dos direcciones en las que los datos varían más). La proyección solo
sirve para mirar: kNN sigue trabajando con las 4 medidas.
=#
X_iris = X_flores_norm
V_pca = svd(X_iris .- mean(X_iris, dims = 1)).V[:, 1:2]
Z_iris = X_iris * V_pca

# (a) Mapa de fiabilidad (color = fracción de k con acierto)
p_fiab = scatter(Z_iris[:, 1], Z_iris[:, 2], zcolor = fiabilidad, c = :RdYlGn, clims = (0, 1),
                 markersize = 6, label = "", colorbar_title = "Fiabilidad",
                 xlabel = "PC1", ylabel = "PC2", title = "Fiabilidad de cada punto (todos los k)")

# (b) Errores para distintos k: cada flor se colorea por su especie real y
#     se marcan con una cruz las que kNN clasifica mal
function panel_errores(k)
    mal = findall(preds[k] .!= etiquetas_flores)
    p = dibujar_puntos(Z_iris, etiquetas_flores; xlabel = "PC1", ylabel = "PC2",
                       titulo = "k = $k  (errores: $(length(mal)))")
    scatter!(p, Z_iris[mal, 1], Z_iris[mal, 2], markershape = :xcross, markersize = 9,
             color = :black, label = "error")
    return p
end
plot(p_fiab, panel_errores(1), panel_errores(15), panel_errores(41),
     layout = (2, 2), size = (1300, 900), left_margin = 5Plots.mm)

## ─── 1.6 Iris: fronteras de decisión ────────────────────────────────────

#=
Para ver el efecto de k sobre la FORMA de la frontera, aplicamos kNN
directamente sobre las 2 componentes PCA (perdemos algo de información,
pero así la frontera se puede dibujar). Con k = 1 la frontera sigue cada
punto (sobreajuste); con k grande se suaviza.
=#
# Ahora los datos de kNN son Z_iris (150×2): cada fila, una flor proyectada
frontera_iris(k) = dibujar_frontera(Xm -> knn(k, Z_iris, etiquetas_flores, Xm),
                                    Z_iris, etiquetas_flores; resolucion = 100, titulo = "k = $k")
plot(frontera_iris(1), frontera_iris(15), layout = (1, 2), size = (1400, 500))

## ─── 1.7 Iris: matrices de confusión para k extremos ────────────────────

plot([dibujar_matriz_confusion(matriz_confusion(etiquetas_flores, preds[k]); titulo = "k = $k")
      for k in (1, 15, 41)]..., layout = (1, 3), size = (1500, 400))


#============================================================================
2. kNN: REGRESIÓN

Si lo que queremos predecir es un NÚMERO, kNN devuelve la media de los
valores de los k vecinos, ponderada para que los más cercanos pesen más.
============================================================================#

## ─── 2.1 Precio de viviendas (California Housing) ───────────────────────

# Datos del censo de California de 1990: un ejemplo por distrito (20 640).
# Características: longitud, latitud, edad mediana de las viviendas, número
# total de habitaciones, población, número de hogares y renta mediana.
# Valor: mediana del precio de las viviendas del distrito (en miles de dólares).
# (La columna total_bedrooms tiene valores faltantes y ocean_proximity es
# categórica: no las usamos aquí.)
casas = leer_dataset("california_housing")
columnas_viv = [:longitude, :latitude, :housing_median_age, :total_rooms,
                :population, :households, :median_income]

# kNN compara cada ejemplo nuevo con TODOS los de entrenamiento: para que sea
# rápido, trabajamos con una muestra de 3000 distritos elegidos al azar
muestra_viv, _ = train_test_split(casas, 3000 / nrow(casas); semilla = 1)
X_viviendas = Matrix{Float64}(muestra_viv[:, columnas_viv])
y_viviendas = muestra_viv.median_house_value ./ 1000

# 80 % para entrenar y 20 % para test
Xtr_viv, ytr_viv, Xts_viv, yts_viv = train_test_split(X_viviendas, y_viviendas, 0.8; semilla = 42)

# Normalizamos con las medias y desviaciones del ENTRENAMIENTO
norm_viviendas = ajustar_normalizador(Xtr_viv)
Xtr_viv_norm = normalizar(Xtr_viv, norm_viviendas)
Xts_viv_norm = normalizar(Xts_viv, norm_viviendas)

# Predicciones para todas las viviendas de test (una por fila)
predecir_viviendas(k) = knn_regresion(k, Xtr_viv_norm, ytr_viv, Xts_viv_norm)

reales = yts_viv
predichos = predecir_viviendas(3)

println("\n=== Predicción de precio de vivienda (k = 3) ===")
for i in 1:10
    println("  Valor real: $(round(reales[i], digits=1)) → Precio predicho: $(round(predichos[i], digits=1)) miles de dólares")
end
println("  ... error absoluto medio en test: ", round(mae(reales, predichos), digits = 2))
println("  (prediciendo siempre la media del entrenamiento: ",
        round(mae(reales, fill(mean(ytr_viv), length(reales))), digits = 2), ")")

# Valor real frente a predicho: si la predicción fuera perfecta, todos los
# puntos estarían sobre la diagonal (línea discontinua)
p_viv = scatter(reales, predichos; xlabel = "Valor real", ylabel = "Valor predicho",
                label = "viviendas de test", alpha = 0.6, legend = :bottomright,
                title = "kNN regresión (k = 3) en test")
plot!(p_viv, [0, 500], [0, 500]; linestyle = :dash, color = :red, label = "predicción perfecta")

## ─── 2.2 Error según k ──────────────────────────────────────────────────

ks_reg = 1:25
errores_k = [mae(reales, predecir_viviendas(k)) for k in ks_reg]
println("Mejor k: ", ks_reg[argmin(errores_k)], " (MAE = ", round(minimum(errores_k), digits = 2), ")")
dibujar_curvas(errores_k; x = ks_reg, xlabel = "k", ylabel = "Error absoluto medio (test)",
               titulo = "kNN regresión: error según k")

## ─── 2.3 Consumo de energía ─────────────────────────────────────────────

# Características: [temperatura media (°C), horas de luz solar, día laborable (0/1)]
# Valor: consumo de energía en kWh
X_energia = [15  8 1;
             16  8 1;
             14  7 0;
             20 10 1;
             22 10 1;
             25 11 1;
             28 12 1;
             30 12 1;
             32 12 0]
y_energia = [45.0, 46.0, 40.0, 50.0, 52.0, 58.0, 65.0, 70.0, 68.0]
norm_energia = ajustar_normalizador(X_energia)
X_energia_norm = normalizar(X_energia, norm_energia)

condiciones_energia = [
    ([18, 9, 1], "Día laborable templado"),
    ([27, 11, 1], "Día laborable cálido"),
    ([35, 12, 0], "Fin de semana caluroso"),
]

for (condicion, descripcion) in condiciones_energia
    condicion_norm = normalizar(condicion, norm_energia)
    consumo = knn_regresion(3, X_energia_norm, y_energia, condicion_norm)
    println("  $descripcion → Consumo predicho: $(round(consumo, digits=1)) kWh")
end

# Pregunta: el "fin de semana caluroso" está FUERA del rango de los datos
# (35 °C). ¿Puede kNN predecir un consumo mayor que el máximo observado?


#============================================================================
3. K-MEDIAS

Aprendizaje NO supervisado: los puntos no tienen etiqueta. K-medias busca K
grupos (clusters) repitiendo dos pasos hasta que los centroides no cambian:
  1. asignar cada punto al centroide más cercano,
  2. mover cada centroide al centro (media) de sus puntos.
`k_medias(D, K)` devuelve (C, Cls, pots): centroides, clusters (índices de
los puntos) y el potencial tras cada iteración.
============================================================================#

## ─── 3.1 Puntos en el plano ─────────────────────────────────────────────

datos_kmedias_2d = [
    [1.0, 1.0], [1.2, 0.8], [0.8, 1.3], [1.1, 1.4],
    [8.0, 8.0], [8.3, 7.8], [7.7, 8.2], [8.1, 8.4],
]

C_2d, Cls_2d, pots_2d = k_medias(datos_kmedias_2d, 2)

println("\n=== K-medias en 2D (K = 2) ===")
for k in eachindex(C_2d)
    puntos_cluster = [datos_kmedias_2d[i] for i in Cls_2d[k]]
    println("Cluster $k: centroide $(round.(C_2d[k], digits=2)), puntos $puntos_cluster")
end
println("Potencial final: ", round(pots_2d[end], digits=3), " (iteraciones: $(length(pots_2d)))")

# dibujar_puntos necesita una matriz (un punto por fila) y el cluster de cada punto
dibujar_puntos(como_matriz(datos_kmedias_2d), asignaciones(Cls_2d, length(datos_kmedias_2d));
               centros = C_2d, titulo = "K-medias en 2D")

## ─── 3.2 Una dimensión ──────────────────────────────────────────────────

datos_kmedias_1d = [[1.0], [1.2], [1.4], [5.0], [5.2], [5.4], [9.0], [9.2], [9.4]]
C_1d, Cls_1d, pots_1d = k_medias(datos_kmedias_1d, 3)

println("\n=== K-medias en 1D (K = 3) ===")
for k in eachindex(C_1d)
    println("Cluster $k: centroide $(round(C_1d[k][1], digits=2)), índices $(Cls_1d[k])")
end
println("Potencial final: ", round(pots_1d[end], digits=3))

# Ejecuta la celda varias veces: como los centroides iniciales son aleatorios,
# a veces K-medias acaba en un mínimo LOCAL (p. ej. juntando dos grupos).

## ─── 3.3 Las iteraciones, paso a paso ───────────────────────────────────

#=
Dataset `blob.csv`: 4000 puntos en el plano (columnas 2 y 3).

Para ver CÓMO se mueven los centroides no hace falta tocar `k_medias`: le
pasamos una distancia "espía". `registrar_llamadas(eucl2)` devuelve una función
que calcula lo mismo que eucl2 pero apunta cada llamada `(punto, centroide)`.
En cada iteración k_medias calcula la distancia de cada punto (N) a cada
centroide (K), en orden: las K primeras llamadas de cada bloque de N·K nos
dan los centroides de esa iteración.
=#
df_blob = leer_dataset("blob"; header = false)       # tabla (DataFrame) sin cabecera
D_blob = [collect(df_blob[j, 2:3]) for j in 1:size(df_blob, 1)]
X_blob = como_matriz(D_blob)

dist_espia, llamadas = registrar_llamadas(eucl2)
C_blob, Cls_blob, pots_blob = k_medias(D_blob, 4; dist = dist_espia)

N_blob, K_blob = length(D_blob), 4
n_iter = length(pots_blob)
centroides_iter = [[llamadas[(t - 1) * N_blob * K_blob + k][2] for k in 1:K_blob] for t in 1:n_iter]
println("K-medias ha convergido en $n_iter iteraciones")

# Dibuja la iteración t: puntos coloreados según su centroide más cercano
function dibujar_iteracion_kmedias(t)
    C = centroides_iter[t]
    grupos = [argmin([eucl2(p, c) for c in C]) for p in D_blob]
    return dibujar_puntos(X_blob, grupos; centros = C, titulo = "Iteración $t de $n_iter")
end

dibujar_curvas(pots_blob; ylabel = "Potencial", titulo = "K-medias: el potencial decrece en cada iteración")

## ─── 3.3b Animación de las iteraciones ──────────────────────────────────

# (Genera kmedias.gif en la carpeta actual; tarda unos segundos)
animar(1:n_iter, dibujar_iteracion_kmedias; fps = 1, archivo = "kmedias.gif", pasos = false)

## ─── 3.4 Método del codo ────────────────────────────────────────────────

#=
¿Cuántos clusters hay? Un procedimiento (no muy bueno) es calcular, para cada
K, el potencial de una clusterización con K-medias, y buscar el "codo" de la
curva. Como K-medias depende de la inicialización, para cada K hacemos varias
ejecuciones y nos quedamos con la media.

Antes de ejecutar, intenta responder de forma razonada:
  1. ¿Cuánto vale el potencial si K = |D|?
  2. ¿Cómo se comporta respecto a K (crece, decrece...)?
=#

# D: dataset de puntos; K_max: se prueba K = 1..K_max; rep: repeticiones por K
function potencial_por_K(D, K_max, rep)
    potenciales = zeros(K_max)
    for K in 1:K_max
        suma = 0.0
        for _ in 1:rep
            C, Cls, pots = k_medias(D, K)
            suma = suma + pots[end]
        end
        potenciales[K] = suma / rep
    end
    return potenciales
end

# Normalizamos la matriz X_blob y volvemos a un vector de puntos (filas)
X_blob_norm, _ = normalizar(X_blob, :z_score)
D_blob_norm = [X_blob_norm[i, :] for i in 1:size(X_blob_norm, 1)]

pot_original = potencial_por_K(D_blob, 10, 10)
pot_normalizado = potencial_por_K(D_blob_norm, 10, 10)
dibujar_curvas(["Datos originales" => pot_original, "Datos normalizados" => pot_normalizado];
               xlabel = "Número de clusters (K)", ylabel = "Potencial", titulo = "Método del codo")

## ─── 3.5 K-medias frente a las especies de Iris ─────────────────────────

#=
¿Agrupa K-medias las flores de Iris (4 medidas, sin mirar la especie) en
clusters que coincidan con las especies?

Se usan las cuatro características NORMALIZADAS: K-medias usa distancias y,
sin normalizar, las medidas con más variabilidad dominarían la agrupación.
(Normalizar no es una regla universal: cambia qué significa "cerca".)

Como la inicialización es aleatoria, nos quedamos con el mejor (menor
potencial) de 20 reinicios. Los números de cluster NO se corresponden con
los nombres de las especies: hay que buscar la mejor correspondencia.
=#
# K-medias trabaja con un vector de puntos: cada fila de X_flores_norm es uno
D_iris = [X_flores_norm[i, :] for i in 1:size(X_flores_norm, 1)]
especies_iris = unique(etiquetas_flores)
K_iris = length(especies_iris)

resultados_iris = [k_medias(D_iris, K_iris) for _ in 1:20]
idx_mejor_iris = argmin([resultado[3][end] for resultado in resultados_iris])
C_iris, Cls_iris, pots_iris = resultados_iris[idx_mejor_iris]
asignaciones_iris = asignaciones(Cls_iris, length(D_iris))

# Tabla de contingencia: filas = especies reales; columnas = clusters encontrados
contingencia_iris = zeros(Int, K_iris, K_iris)
indice_especie_iris = Dict(especie => i for (i, especie) in enumerate(especies_iris))
for i in eachindex(etiquetas_flores)
    fila = indice_especie_iris[etiquetas_flores[i]]
    contingencia_iris[fila, asignaciones_iris[i]] += 1
end
tabla_iris_clusters = DataFrame(Especie = string.(especies_iris))
for k in 1:K_iris
    tabla_iris_clusters[!, Symbol("Cluster $k")] = contingencia_iris[:, k]
end

# Mejor correspondencia uno-a-uno entre clusters y especies: probamos las
# K! = 6 permutaciones y nos quedamos con la que suma más aciertos
permutaciones_iris = ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))
aciertos_por_permutacion = [sum(contingencia_iris[permutacion[k], k] for k in 1:K_iris)
                            for permutacion in permutaciones_iris]
mejor_permutacion_iris = permutaciones_iris[argmax(aciertos_por_permutacion)]
aciertos_iris = maximum(aciertos_por_permutacion)

println("\n=== K-medias en Iris (4 características, K = $K_iris) ===")
println("Tabla de contingencia (filas = especie, columnas = cluster):")
display(tabla_iris_clusters)
for k in 1:K_iris
    println("Cluster $k corresponde mejor a $(especies_iris[mejor_permutacion_iris[k]])")
end
println("Coincidencia tras la mejor correspondencia: $aciertos_iris / $(length(etiquetas_flores)) ",
        "($(round(100 * aciertos_iris / length(etiquetas_flores), digits=1)) %)")

# Lo vemos en la proyección PCA: especies reales frente a clusters de K-medias.
# Cada cluster se nombra con la especie que le corresponde ("≈ especie"), así
# los colores coinciden en los dos dibujos. Los centroides, que viven en 4D, se
# proyectan igual que los puntos (y se ordenan como las especies).
nombre_cluster = ["≈ " * string(especies_iris[mejor_permutacion_iris[k]]) for k in 1:K_iris]
cluster_de_especie = [findfirst(==(s), mejor_permutacion_iris) for s in 1:K_iris]
centros_pca = como_matriz(C_iris[cluster_de_especie]) * V_pca
plot(dibujar_puntos(Z_iris, etiquetas_flores; xlabel = "PC1", ylabel = "PC2", titulo = "Especies reales"),
     dibujar_puntos(Z_iris, [nombre_cluster[a] for a in asignaciones_iris]; centros = centros_pca,
                    xlabel = "PC1", ylabel = "PC2", titulo = "Clusters de K-medias (K = 3)"),
     layout = (1, 2), size = (1400, 520))


#============================================================================
4. K-MEDIAS + kNN: DISCRETIZAR IRIS

(a) Para cada una de las 4 medidas, K-medias en 1D con 3 clusters convierte el
    valor continuo en un código 1, 2 o 3 (bajo, medio, alto). ¿Sigue kNN
    clasificando bien con estas 4 medidas discretas?
(b) Lo mismo, pero agrupando en 2D las dos medidas de los sépalos y las dos de
    los pétalos: pasamos a solo 2 características discretas.
============================================================================#

## ─── 4.1 Discretización de cada medida por separado ─────────────────────

# Las columnas de X_flores son sl, sw, pl, pw (los nombres los dio cargar_datos)
nombres_medidas_iris = nombres_iris
K_bins_iris = 3
columnas_discretizadas = Vector{Vector{Int}}()

for j in 1:4
    datos_univariantes = [[X_flores[i, j]] for i in 1:size(X_flores, 1)]
    # Mejor de 20 ejecuciones de K-medias (menor potencial)
    resultados = [k_medias(datos_univariantes, K_bins_iris) for _ in 1:20]
    C_medida, Cls_medida, _ = resultados[argmin([r[3][end] for r in resultados])]
    # Los códigos 1, 2, 3 siguen el orden de los centroides (de menor a mayor),
    # así la distancia entre códigos respeta el orden de los valores
    orden_centros = sortperm([centro[1] for centro in C_medida])
    codigos = zeros(Int, length(datos_univariantes))
    for (codigo, cluster) in enumerate(orden_centros)
        for i in Cls_medida[cluster]
            codigos[i] = codigo
        end
    end
    push!(columnas_discretizadas, codigos)
    println("$(nombres_medidas_iris[j]): centroides de los bins = ",
            round.([C_medida[k][1] for k in orden_centros], digits=2))
end

# Nueva matriz X: las 4 columnas de códigos, una junto a otra (150×4)
X_flores_discretas = hcat(columnas_discretizadas...)
display(first(DataFrame(sl = columnas_discretizadas[1], sw = columnas_discretizadas[2],
                        pl = columnas_discretizadas[3], pw = columnas_discretizadas[4],
                        especie = string.(etiquetas_flores)), 10))

preds_discretos = Dict(k => knn_loo(k, X_flores_discretas, etiquetas_flores) for k in ks)
accs_discretos = [accuracy(etiquetas_flores, preds_discretos[k]) for k in ks]

## ─── 4.2 Discretización 2D: sépalos y pétalos ───────────────────────────

# Se estandariza cada par para que una medida no domine a la otra
nombres_pares_iris = ["Sépalos (sl, sw)", "Pétalos (pl, pw)"]
X_pares_iris = [X_flores[:, 1:2], X_flores[:, 3:4]]     # columnas (sl, sw) y (pl, pw)
K_clusters_par = 3
clusters_pares_iris = Vector{Vector{Int}}()

for (nombre, X_par) in zip(nombres_pares_iris, X_pares_iris)
    X_par_norm, norm_par = normalizar(X_par, :z_score)
    D_par_norm = [X_par_norm[i, :] for i in 1:size(X_par_norm, 1)]
    resultados_par = [k_medias(D_par_norm, K_clusters_par) for _ in 1:20]
    C_par, Cls_par, _ = resultados_par[argmin([r[3][end] for r in resultados_par])]
    for cluster in 1:K_clusters_par
        # deshacer el z-score (norm_par.a = medias, norm_par.b = desviaciones)
        centro_original = C_par[cluster] .* norm_par.b .+ norm_par.a
        println("$nombre, cluster $cluster: centroide ", round.(centro_original, digits=2))
    end
    push!(clusters_pares_iris, asignaciones(Cls_par, length(D_par_norm)))
end

#=
Los identificadores de cluster son CATEGORÍAS sin orden (el cluster 3 no está
"más lejos" del 1 que el 2). Para usar kNN con distancia euclídea los
codificamos one-hot: cada cluster es un vector [1,0,0], [0,1,0] o [0,0,1], y
dos clusters distintos siempre están a la misma distancia.
`onehot(v, clases)` (ML_Utils.jl) devuelve una matriz con una fila por flor
y una columna por cluster; juntamos las de sépalos y pétalos (150×6).
=#
X_flores_2d_codificadas = hcat(onehot(clusters_pares_iris[1], 1:K_clusters_par),
                               onehot(clusters_pares_iris[2], 1:K_clusters_par))
preds_2d_discretos = Dict(k => knn_loo(k, X_flores_2d_codificadas, etiquetas_flores) for k in ks)
accs_2d_discretos = [accuracy(etiquetas_flores, preds_2d_discretos[k]) for k in ks]

println("Accuracy leave-one-out con k = 3:")
println("  4 medidas continuas:                  ", round(accs[2], digits=4))
println("  4 medidas discretizadas por separado: ", round(accs_discretos[2], digits=4))
println("  2 clusters bidimensionales:           ", round(accs_2d_discretos[2], digits=4))

dibujar_curvas(["4 continuas normalizadas" => accs, "4 discretas" => accs_discretos,
                "2 clusters 2D" => accs_2d_discretos];
               x = ks, xlabel = "k", ylabel = "Accuracy (leave-one-out)",
               titulo = "kNN en Iris: datos continuos vs. discretizados")


#============================================================================
5. APLICACIONES DE K-MEDIAS
============================================================================#

## ─── 5.1 Reducción de colores de una imagen ─────────────────────────────

#=
Una imagen es una matriz de píxeles, cada uno con un color RGB (3 números).
Si agrupamos los colores con K-medias y sustituimos cada píxel por el
centroide de su cluster, la imagen queda pintada con solo K colores.
Para que sea rápido, los centroides se calculan con una muestra de 10000
píxeles repartida por la imagen, y luego se recolorean todos.
=#
using Colors, FileIO, ImageIO       # leer y guardar imágenes

ruta_imagen = joinpath(@__DIR__, "img_robot", "sensores.png")
imagen_rgb = FileIO.load(ruta_imagen)
pixeles = vec(imagen_rgb)

K_colores = 8
n_pixeles_muestra = min(10_000, length(pixeles))
indices_muestra = unique(round.(Int, range(1, length(pixeles); length = n_pixeles_muestra)))

vector_rgb(pixel) = [Float64(red(pixel)), Float64(green(pixel)), Float64(blue(pixel))]
datos_muestra_rgb = [vector_rgb(pixeles[i]) for i in indices_muestra]

C_rgb, Cls_rgb, pots_rgb = k_medias(datos_muestra_rgb, K_colores; iter = 50)

# Cada píxel se sustituye por el centroide RGB más cercano
color_reducido(pixel) = RGB(C_rgb[argmin([eucl2(vector_rgb(pixel), c) for c in C_rgb])]...)
imagen_reducida = reshape([color_reducido(p) for p in pixeles], size(imagen_rgb))

println("\n=== Reducción de colores con K-medias ===")
println("Dimensiones: $(size(imagen_rgb, 2)) × $(size(imagen_rgb, 1))")
println("Colores distintos antes: $(length(Set(pixeles))), después: $K_colores")

# (para guardarla: FileIO.save("sensores_reducida.png", imagen_reducida))
plot(plot(imagen_rgb; axis = nothing, ticks = nothing, title = "Original"),
     plot(imagen_reducida; axis = nothing, ticks = nothing, title = "$K_colores colores"),
     layout = (1, 2), size = (1000, 400))

## ─── 5.2 Agrupación de textos cortos ────────────────────────────────────

#=
¿Cómo usar K-medias para agrupar textos por su contenido? Hay que convertir
cada texto en un VECTOR:
  1. Se separan las palabras, se quitan las muy frecuentes ("de", "la"...) y se
     reducen a su raíz (stemming con Snowball: "jugando", "jugar" → "jug").
  2. TF-IDF: cada texto es un vector con un peso por palabra del vocabulario
     (más peso si la palabra aparece mucho en el texto y poco en el resto).
  3. LSA: con la descomposición SVD se reduce a pocas dimensiones que agrupan
     palabras que suelen aparecer juntas.
  4. K-medias sobre esos vectores.
(Snowball hace stemming, no una lematización completa; LSA detecta palabras que
aparecen juntas, pero no "entiende" sinónimos ni el significado de las frases.)
=#
using Snowball

const STEMMER_ESPANOL = Stemmer("spanish")
raiz_snowball(token::AbstractString) = stem(STEMMER_ESPANOL, lowercase(token))

"""
    kmedias_textos(ruta, K; iter=100, reinicios=20, dimensiones_latentes=20)

Lee un texto corto por línea, lo representa con TF-IDF + LSA y agrupa los
textos con K-medias (el mejor de `reinicios` ejecuciones).
"""
function kmedias_textos(ruta::AbstractString, K::Int; iter::Int = 100, reinicios::Int = 20,
                        dimensiones_latentes::Int = 20)
    textos = [strip(linea) for linea in eachline(ruta) if !isempty(strip(linea))]
    isempty(textos) && throw(ArgumentError("El fichero no contiene textos."))
    1 <= K <= length(textos) ||
        throw(ArgumentError("K debe estar entre 1 y el número de textos ($(length(textos)))."))

    # 1. Palabras → raíces, sin palabras vacías
    palabras_vacias = Set([
        raiz_snowball(palabra) for palabra in split(
            "a al algo algunas algunos ante antes como con contra cual cuando de del desde " *
            "donde durante e el ella ellas ellos en entre era es esa esas ese eso esos esta " *
            "estaba estaban estas este esto estos fue fueron ha hasta hay la las le les lo " *
            "los mas me mi mis mucho muy no nos o otra otras otro otros para pero por porque " *
            "que quien se sin sobre su sus te tu tus un una unas uno unos y ya")
    ])
    tokens_por_texto = [
        [raiz_snowball(token) for token in split(lowercase(texto), r"[^\p{L}\p{N}]+")
         if !isempty(token) && !(raiz_snowball(token) in palabras_vacias)]
        for texto in textos
    ]
    any(isempty, tokens_por_texto) &&
        throw(ArgumentError("Cada línea no vacía debe contener al menos una palabra."))

    vocabulario = sort!(collect(Set(Iterators.flatten(tokens_por_texto))))
    indice_vocabulario = Dict(token => i for (i, token) in enumerate(vocabulario))

    # 2. TF-IDF: frecuencia del término × log(inversa de la frecuencia documental)
    n_textos = length(textos)
    frecuencias_documentales = zeros(Int, length(vocabulario))
    for tokens in tokens_por_texto, token in unique(tokens)
        frecuencias_documentales[indice_vocabulario[token]] += 1
    end
    idf = [log((n_textos + 1) / (frecuencia + 1)) + 1 for frecuencia in frecuencias_documentales]

    matriz_tfidf = zeros(Float64, n_textos, length(vocabulario))
    for (i, tokens) in enumerate(tokens_por_texto), token in tokens
        matriz_tfidf[i, indice_vocabulario[token]] += 1
    end
    matriz_tfidf .*= reshape(idf, 1, length(idf))
    for i in 1:n_textos
        norma = norm(matriz_tfidf[i, :])
        norma > 0 && (matriz_tfidf[i, :] ./= norma)
    end

    # 3. LSA: nos quedamos con las primeras dimensiones de la SVD
    rango = min(dimensiones_latentes, size(matriz_tfidf, 1), size(matriz_tfidf, 2))
    descomposicion = svd(matriz_tfidf; full = false)
    matriz_latente = descomposicion.U[:, 1:rango] * Diagonal(descomposicion.S[1:rango])
    vectores_latentes = [matriz_latente[i, :] for i in 1:n_textos]
    vectores_latentes = [norm(v) > 0 ? v ./ norm(v) : v for v in vectores_latentes]  # longitud 1

    # 4. K-medias (mejor de varios reinicios)
    resultados = [k_medias(vectores_latentes, K; iter = iter) for _ in 1:reinicios]
    C, Cls, pots = resultados[argmin([r[3][end] for r in resultados])]

    return (textos = textos, grupos = asignaciones(Cls, n_textos), centroides = C,
            potenciales = pots, vocabulario = vocabulario, dimensiones_latentes = rango)
end

# Fichero de ejemplo: una frase por línea. Cambia la ruta y K para otros textos.
ruta_textos = joinpath(@__DIR__, "textos_ejemplo2.txt")
K_textos = 10
resultado_textos = kmedias_textos(ruta_textos, K_textos)

println("\n=== Agrupación de textos con K-medias ===")
println("Vocabulario: $(length(resultado_textos.vocabulario)) términos")
println("Dimensiones tras LSA: $(resultado_textos.dimensiones_latentes)")
for cluster in 1:K_textos
    indices = findall(==(cluster), resultado_textos.grupos)
    println("\nCluster $cluster ($(length(indices)) textos):")
    for i in indices
        println("  - ", resultado_textos.textos[i])
    end
end
