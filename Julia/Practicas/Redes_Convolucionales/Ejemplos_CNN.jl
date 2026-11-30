#============================================================================

Ejemplos_CNN.jl — REDES CONVOLUCIONALES, PASO A PASO CON JULIA

Complemento práctico del tema "Redes Neuronales Convolucionales". Usa la
librería NN.jl (el mismo módulo de las redes densas), que incluye las capas
convolucionales de NN_Conv.jl: Imagen, Conv, MaxPool y Aplanar. Los datos y
las métricas vienen de ML_Utils.jl y los dibujos de Vis.jl.

CÓMO USARLO EN VS CODE (extensión Julia):
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Ejecuta las celdas EN ORDEN: algunas reutilizan variables anteriores.
  - Lee el comentario ANTES de ejecutar cada celda e intenta prever la salida.
    Luego compara con la salida real.
  - Las líneas marcadas con `# EJERCICIO` son preguntas para pensar o para
    ampliar el código.
  - El entrenamiento de la sección 5 tarda unos 20 segundos (todo está
    escrito en Julia puro; la convolución, con productos de matrices: ver
    «La convolución como un producto de matrices» en el capítulo).

CORRESPONDENCIA ENTRE LA NOTACIÓN DEL TEMA Y EL CÓDIGO

  Teoría                                Código
  ────────────────────────────────────  ─────────────────────────────────────────
  correlación cruzada a ⋆ W             convolucion2d(a, W; stride, padding)
  kernel / filtro W (k×k)               W[:, :, c_in, c_out] de una capa Conv
  stride s, padding p                   Conv(...; stride = s, padding = p)
  capa convolucional z = W ⋆ a + b      Conv(C_in, C_out, k; activation = relu)
  mapa de características a_c           A[:, :, c, e]  (fila, columna, canal, ejemplo)
  max-pooling m×m                       MaxPool(m)
  aplanado (flattening)                 Aplanar()
  capa totalmente conectada (FC)        Dense(n_entrada, n_salida, softmax_act)
  δ = ∂C/∂z, retropropagación           backward!(capa, dA)  (lo llama fit!)

ÍNDICE
  1. La convolución a mano: filtros de bordes
  2. Una capa Conv con filtros fijos, y el max-pooling
  3. Construir una CNN
  4. ¿Está bien la retropropagación? Comprobación del gradiente
  5. Entrenar con MNIST
  6. Evaluar: matriz de confusión y errores
  7. Qué ha aprendido la red: filtros y mapas de características
  8. Comparación con una red densa
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ML_Utils.jl")  # cargar_mnist, onehot, train_test_split, matriz_confusion
include("../../IALib/Vis.jl")       # dibujar_imagenes, dibujar_curvas, dibujar_matriz_confusion
include("../../IALib/NN.jl")        # redes neuronales (densas y convolucionales)
using .NN
Random.seed!(2026)

# Unas pocas imágenes de MNIST para los primeros experimentos.
# X tiene una imagen por FILA (784 píxeles, por filas de la imagen, en [0, 1]).
X_muestra, y_muestra = cargar_mnist(16)
dibujar_imagenes(X_muestra; titulos = string.(y_muestra), titulo = "Algunos dígitos de MNIST")


#============================================================================
1. LA CONVOLUCIÓN A MANO: FILTROS DE BORDES
============================================================================#

## ─── 1.1 Un filtro que detecta bordes verticales ─────────────────────────

# Una imagen como matriz 28×28 (fila 1 arriba)
imagen = permutedims(reshape(X_muestra[1, :], 28, 28))

# Filtros de Sobel (visión clásica): responden mucho donde la intensidad
# cambia de izquierda a derecha (bordes verticales) o de arriba abajo
# (bordes horizontales). Un filtro de "media" emborrona la imagen.
sobel_vertical = [-1.0 0.0 1.0;
                  -2.0 0.0 2.0;
                  -1.0 0.0 1.0]
sobel_horizontal = permutedims(sobel_vertical)
media = fill(1 / 9, 3, 3)

# Correlación cruzada: (a ⋆ W)ᵢⱼ = Σₚ Σ_q a[i+p-1, j+q-1] · W[p, q]
bordes_v = convolucion2d(imagen, sobel_vertical)
bordes_h = convolucion2d(imagen, sobel_horizontal)
borrosa = convolucion2d(imagen, media)

println("Tamaño de la imagen: ", size(imagen), "   tamaño de la salida: ", size(bordes_v))
# Sin relleno, la salida "encoge": h_out = h - k + 1 = 28 - 3 + 1 = 26

# Valores positivos (claro) = la imagen se aclara en esa dirección;
# negativos (oscuro) = se oscurece.
dibujar_imagenes([imagen, bordes_v, bordes_h, borrosa];
                 titulos = ["original", "Sobel vertical", "Sobel horizontal", "media 3×3"],
                 columnas = 4)

# EJERCICIO: inventa un filtro 3×3 que detecte bordes DIAGONALES y pruébalo.

## ─── 1.2 Padding y stride: el tamaño de la salida ─────────────────────────

# h_out = ⌊(h + 2p - k)/s⌋ + 1
for (s, p) in [(1, 0), (1, 1), (2, 0), (2, 1)]
    salida = convolucion2d(imagen, sobel_vertical; stride = s, padding = p)
    println("stride = $s, padding = $p  →  salida ", size(salida),
            "   (fórmula: ", div(28 + 2p - 3, s) + 1, ")")
end
# Con k = 3, p = 1 y s = 1 se conserva el tamaño; con s = 2 se reduce a la mitad.


#============================================================================
2. UNA CAPA CONV CON FILTROS FIJOS, Y EL MAX-POOLING
============================================================================#

## ─── 2.1 Una capa Conv es lo mismo, con canales, sesgo y activación ───────

# Una CNN no recibe matrices, sino la MISMA X que una red densa (una imagen
# por fila). La capa Imagen la convierte en un tensor (alto, ancho, canales, m).
# Montamos una "red" de 2 capas y le ponemos a mano los filtros de Sobel:
#   z = W ⋆ a + b,   a = ReLU(z)   (ReLU se queda solo con los valores positivos)
red_sobel = Network([Imagen(28, 28, 1),
                     Conv(1, 2, 3; activation = relu),     # 2 filtros 3×3
                     MaxPool(2),
                     Aplanar(),
                     Dense(2 * 13 * 13, 1)])               # (sin entrenar: no la usamos)
capa_sobel = red_sobel.capas[2]
capa_sobel.W[:, :, 1, 1] .= sobel_vertical       # W[p, q, canal de entrada, filtro]
capa_sobel.W[:, :, 1, 2] .= sobel_horizontal
capa_sobel.b .= 0

mapas_sobel = mapas_caracteristicas(red_sobel, X_muestra[1, :], 2)   # salida de la capa 2
println("Mapas de la capa Conv: ", length(mapas_sobel), " de tamaño ", size(mapas_sobel[1]))
dibujar_imagenes(vcat([imagen], mapas_sobel); columnas = 3,
                 titulos = ["original", "filtro 1 + ReLU", "filtro 2 + ReLU"])

## ─── 2.2 Max-pooling 2×2 ──────────────────────────────────────────────────

# MaxPool(2) se queda con el MÁXIMO de cada ventana 2×2 (sin solaparse):
# la imagen se reduce a la mitad, pero los bordes detectados siguen ahí.
mapas_pool = mapas_caracteristicas(red_sobel, X_muestra[1, :], 3)    # salida de la capa 3
println("Tras el max-pooling: ", size(mapas_pool[1]))      # 26×26 → 13×13
dibujar_imagenes([mapas_sobel; mapas_pool]; columnas = 4,
                 titulos = ["filtro 1", "filtro 2", "filtro 1 + pool", "filtro 2 + pool"])

## ─── 2.3 El max-pooling a mano, hacia delante y hacia atrás ─────────────

# Un ejemplo pequeño, para comprobarlo a mano (tensor 4×4×1×1)
A = reshape(Float32[1 2 0 1; 3 4 1 0; 0 1 5 6; 2 1 7 8], 4, 4, 1, 1)
pool = MaxPool(2)
display(forward!(pool, A)[:, :, 1, 1])     # [4 1; 2 8]
# En la retropropagación, el gradiente de cada ventana va SOLO a su máximo:
display(backward!(pool, ones(Float32, 2, 2, 1, 1))[:, :, 1, 1])

# EJERCICIO: ¿qué pasaría con la salida del pooling si la imagen se moviera
# un píxel a la derecha? (pista: muchas veces el máximo sigue en la misma ventana)


#============================================================================
3. CONSTRUIR UNA CNN
============================================================================#

## ─── 3.1 La arquitectura del tema: conv → pool → conv → pool → FC ────────

# Igual que una red densa: una LISTA DE CAPAS. La última, una Dense con
# softmax (el coste por defecto es entonces la entropía cruzada).
#   28×28×1 → Conv(1→16, 3×3, p=1) → 28×28×16 → MaxPool → 14×14×16
#           → Conv(16→32, 3×3, p=1) → 14×14×32 → MaxPool →  7×7×32
#           → Aplanar → 7·7·32 = 1568 → Dense → 10
Random.seed!(1)
cnn = Network([Imagen(28, 28, 1),
               Conv(1, 16, 3; padding = 1),
               MaxPool(2),
               Conv(16, 32, 3; padding = 1),
               MaxPool(2),
               Aplanar(),
               Dense(7 * 7 * 32, 10, softmax_act)])

# Las capas conocen sus tamaños de entrada/salida cuando han visto algún
# dato: pasamos una imagen (predecir) y luego mostramos el resumen.
predecir(cnn, X_muestra[1:1, :])
resumen(cnn)
# Parámetros de una capa Conv: k²·C_in·C_out + C_out
#   Conv1: 9·1·16 + 16 = 160      Conv2: 9·16·32 + 32 = 4640
#   Dense: 1568·10 + 10 = 15690   Total: 20 490
# EJERCICIO: ¿cuántos parámetros tendría una capa Dense 784 → 16·28·28?


#============================================================================
4. ¿ESTÁ BIEN LA RETROPROPAGACIÓN? COMPROBACIÓN DEL GRADIENTE
============================================================================#

## ─── 4.1 Gradiente analítico (backward!) frente a numérico ───────────────

# En una red pequeña, con pocos ejemplos aleatorios, comparamos el gradiente
# que calculan los backward! de las capas con el de diferencias finitas
#     ∂C/∂θ ≈ [C(θ + ε) - C(θ - ε)] / (2ε)
# OJO: ReLU y max-pooling tienen "picos" (no son derivables en todos los
# puntos). Si al mover θ en ±ε cambia el signo de algún z, o cambia cuál es
# el máximo de alguna ventana, la diferencia finita no coincide con la
# derivada. Por eso se usa un ε pequeño.
Random.seed!(3)
red_pequeña = Network([Imagen(6, 6, 1), Conv(1, 2, 3), MaxPool(2), Aplanar(), Dense(8, 3, softmax_act)])
X_azar = rand(5, 36)
Y_azar = onehot([1, 2, 3, 1, 2])
resumen(red_pequeña)
gradient_check(red_pequeña, X_azar, Y_azar; epsilon = 1e-3, muestras = 50)


#============================================================================
5. ENTRENAR CON MNIST
============================================================================#

## ─── 5.1 Datos ────────────────────────────────────────────────────────────

# 6000 imágenes: 5000 para entrenar y 1000 para el test.
X, y = cargar_mnist(6000)
X_tr, y_tr, X_te, y_te = train_test_split(X, y, 5000 / 6000; semilla = 1)
Y_tr, Y_te = onehot(y_tr, 0:9), onehot(y_te, 0:9)     # una columna por dígito
println("Entrenamiento: ", size(X_tr), "   test: ", size(X_te))

## ─── 5.2 Entrenamiento ────────────────────────────────────────────────────

# Exactamente el mismo fit! que con una red densa. Adam suele ir mejor que
# SGD con CNN. Apartamos un 10% de los datos de entrenamiento para validar.
Random.seed!(1)
tiempo_cnn = @elapsed historial = fit!(cnn, X_tr, Y_tr; epochs = 3, batch_size = 32,
                                      optimizer = Adam(eta = 0.001), validation_split = 0.1)
println("Tiempo de entrenamiento: ", round(tiempo_cnn, digits = 1), " s")

## ─── 5.3 Curvas de aprendizaje ───────────────────────────────────────────

juntar(dibujar_curvas(["entrenamiento" => historial["loss"], "validación" => historial["val_loss"]];
                      titulo = "Pérdida (entropía cruzada)", xlabel = "Época", marcadores = true),
       dibujar_curvas(["entrenamiento" => historial["acc"], "validación" => historial["val_acc"]];
                      titulo = "Acierto", xlabel = "Época", marcadores = true))
# EJERCICIO: entrena unas épocas más (vuelve a ejecutar fit! con la misma red,
# sigue desde donde estaba). ¿Llega a sobreajustar?


#============================================================================
6. EVALUAR: MATRIZ DE CONFUSIÓN Y ERRORES
============================================================================#

## ─── 6.1 Acierto en test y matriz de confusión ───────────────────────────

y_pred = clasificar(cnn, X_te; clases = 0:9)
acierto_cnn = accuracy(y_te, y_pred)        # la de ML_Utils (etiquetas)
println("Acierto de la CNN en test: ", round(100 * acierto_cnn, digits = 2), " %")
dibujar_matriz_confusion(matriz_confusion(y_te, y_pred; clases = 0:9); titulo = "CNN en test")

## ─── 6.2 Imágenes mal clasificadas ───────────────────────────────────────

errores = findall(y_pred .!= y_te)
println("Errores: ", length(errores), " de ", length(y_te))
mostrar = errores[1:min(16, length(errores))]
dibujar_imagenes(X_te[mostrar, :]; titulos = ["real $(y_te[i]) → $(y_pred[i])" for i in mostrar])   # real → predicho
# EJERCICIO: ¿te parecen errores "razonables"? ¿Los cometerías tú?


#============================================================================
7. QUÉ HA APRENDIDO LA RED: FILTROS Y MAPAS DE CARACTERÍSTICAS
============================================================================#

## ─── 7.1 Filtros de la primera capa ──────────────────────────────────────

# Cada filtro W[:, :, 1, c] es una pequeña imagen 3×3: el patrón que busca.
# Algunos se parecen a detectores de bordes como los de la sección 1; otros,
# a filtros de suavizado que reproducen el trazo completo.
conv1 = cnn.capas[2]
dibujar_imagenes(filtros(conv1); titulos = ["filtro $c" for c in 1:16],
                 color = :RdBu)     # cada filtro con su escala: azul = sus pesos mayores, rojo = los menores

## ─── 7.2 Mapas de características de una imagen ──────────────────────────

# La salida de la primera Conv (16 mapas 28×28): cada uno resalta partes
# distintas del dígito (bordes de cierta orientación, trazos...).
i_ejemplo = 1
mapas1 = mapas_caracteristicas(cnn, X_te[i_ejemplo, :], 2)
dibujar_imagenes(mapas1; columnas = 8,
                 titulo = "Capa Conv 1 (dígito $(y_te[i_ejemplo]))")

## ─── 7.3 Más adentro: la segunda capa convolucional ──────────────────────

# Tras el primer pooling y la segunda Conv: 32 mapas de 14×14. Son más
# "abstractos": combinan los mapas de la capa anterior.
mapas2 = mapas_caracteristicas(cnn, X_te[i_ejemplo, :], 4)
dibujar_imagenes(mapas2; columnas = 8, titulo = "Capa Conv 2 (dígito $(y_te[i_ejemplo]))")


#============================================================================
8. COMPARACIÓN CON UNA RED DENSA
============================================================================#

## ─── 8.1 Una red densa con un número parecido de parámetros ──────────────

# 784 → 30 → 10 (la forma de la del capítulo anterior, aquí con ReLU y softmax): 784·30 + 30 + 30·10 + 10 = 23 860
# parámetros, algo MÁS que la CNN (20 490). Mismos datos, optimizador y épocas.
Random.seed!(1)
densa = Network([Dense(784, 30, relu; init = "he"), Dense(30, 10, softmax_act)])
resumen(densa)
tiempo_densa = @elapsed historial_densa = fit!(densa, X_tr, Y_tr; epochs = 3, batch_size = 32,
                                               optimizer = Adam(eta = 0.001), validation_split = 0.1)
acierto_densa = accuracy(y_te, clasificar(densa, X_te; clases = 0:9))

println("\n                     parámetros   acierto test   tiempo")
println("Red densa 784-30-10    23 860       ", round(100 * acierto_densa, digits = 2), " %      ",
        round(tiempo_densa, digits = 1), " s")
println("CNN                    20 490       ", round(100 * acierto_cnn, digits = 2), " %      ",
        round(tiempo_cnn, digits = 1), " s")
# EJERCICIO: la red densa es tan rápida que podemos darle muchas más épocas
# (p. ej. 30) en menos tiempo que la CNN. ¿Llega entonces a su acierto?

## ─── 8.2 Curvas de validación de las dos redes ───────────────────────────

dibujar_curvas(["CNN" => historial["val_acc"], "densa" => historial_densa["val_acc"]];
               titulo = "Acierto en validación", xlabel = "Época", marcadores = true)
# Con menos parámetros, la CNN acierta más: los pesos COMPARTIDOS (el mismo
# filtro en todas las posiciones) y la localidad son un buen "sesgo" para
# imágenes. A cambio, cada época es mucho más lenta (muchas más operaciones
# por parámetro).

## ─── 8.3 Desplazar las imágenes ──────────────────────────────────────────

# Movemos todos los dígitos de test 3 píxeles a la derecha. ¿Cuál de las
# dos redes lo nota más?
function desplazar(X, columnas)
    Xd = zeros(size(X))
    for e in 1:size(X, 1)
        img = permutedims(reshape(X[e, :], 28, 28))
        movida = zeros(28, 28)
        movida[:, columnas+1:28] .= img[:, 1:28-columnas]
        Xd[e, :] = vec(permutedims(movida))     # de nuevo, píxeles por filas
    end
    return Xd
end
X_movidas = desplazar(X_te, 3)
println("Acierto con las imágenes desplazadas:")
println("  CNN:   ", round(100 * accuracy(y_te, clasificar(cnn, X_movidas; clases = 0:9)), digits = 2), " %")
println("  densa: ", round(100 * accuracy(y_te, clasificar(densa, X_movidas; clases = 0:9)), digits = 2), " %")
dibujar_imagenes(X_movidas[1:8, :]; columnas = 8, titulo = "Dígitos desplazados 3 píxeles")
# EJERCICIO: prueba con otros desplazamientos (1, 2, 5 píxeles). ¿Hasta dónde
# aguanta cada red?
