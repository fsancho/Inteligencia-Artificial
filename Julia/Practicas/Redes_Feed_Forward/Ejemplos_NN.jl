#============================================================================

Ejemplos_NN.jl — REDES NEURONALES FEED-FORWARD, PASO A PASO CON JULIA

Complemento práctico del tema "Redes Neuronales Feed-Forward". Sigue el orden
del tema: la neurona y las capas (feed forward), el Teorema de Aproximación
Universal, las funciones de coste, la retropropagación, el descenso del
gradiente (estocástico, con momento y Adam) y, como problemas completos, la
clasificación de flores (iris) y de dígitos manuscritos (MNIST).

Usa tres librerías del libro:
  · NN.jl (esta carpeta) ........ la red: capas, costes, retropropagación,
                                  optimizadores y entrenamiento (`fit!`).
  · ../../IALib/ML_Utils.jl ........ datos y métricas: cargar_datos, cargar_mnist,
                                  train_test_split, normalizar, onehot,
                                  matriz_confusion...
  · ../../IALib/Vis.jl ............. dibujos: dibujar_curvas, dibujar_frontera,
                                  dibujar_matriz_confusion, dibujar_imagenes...

CÓMO USARLO EN VS CODE (extensión Julia):
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Ejecuta las celdas EN ORDEN: algunas reutilizan variables anteriores.
  - Lee el comentario ANTES de ejecutar cada celda e intenta prever la salida.
    Luego compara con la salida real.
  - Las líneas marcadas con `# EJERCICIO` son preguntas para pensar o para
    ampliar el código.
  - El fichero completo tarda unos pocos minutos (la parte de MNIST es la más
    lenta: usa las 10000 imágenes del fichero de test de MNIST).

CORRESPONDENCIA ENTRE LA NOTACIÓN DEL TEMA Y EL CÓDIGO

  Teoría                              Código (NN.jl)
  ──────────────────────────────────  ─────────────────────────────────────────
  capa l: W⁽ˡ⁾, 𝐛⁽ˡ⁾, σ               Dense(n_entrada, n_salida, σ): campos W, b, activation
  preactivación 𝐳⁽ˡ⁾ = W⁽ˡ⁾𝐚⁽ˡ⁻¹⁾+𝐛⁽ˡ⁾  capa.Z   (tras forward!)
  activación 𝐚⁽ˡ⁾ = σ(𝐳⁽ˡ⁾)           capa.A
  σ y su derivada σ'                  sigmoid.f, sigmoid.d (también relu, tanh_act, lineal, softmax_act)
  red = composición de capas          Network([capa1, capa2, ...]) o Network(dims, activaciones)
  feed forward                        forward!(red, X)  ·  predecir(red, X)
  coste C (cuadrático, entropía)      quadratic_cost, cross_entropy, softmax_cross_entropy
  δ⁽ᴸ⁾ (error de la capa de salida)   red.cost.delta(Z, A, Y, σ)
  δ⁽ˡ⁾ y ∂C/∂W, ∂C/∂𝐛                 backward!(red, Y)  → quedan en capa.dW, capa.db
  paso de descenso  p ← p - η∇C       step!(SGD(η), red)   (o Momentum, Adam)
  épocas, mini-lotes                  fit!(red, X, Y; epochs, batch_size, optimizer)

  CONVENIO DE DATOS: como en el resto de prácticas de ML, X tiene un ejemplo
  por FILA. Dentro de la red (y en las fórmulas del tema) cada ejemplo es una
  COLUMNA: `fit!`, `predecir`, etc. trasponen solas. Solo cuando llamamos
  directamente a `forward!`/`backward!` (secciones 1 y 3) trabajamos con
  columnas, igual que en la teoría.

ÍNDICE
  0. Preparación
  1. La neurona y el feed forward: puertas lógicas, XOR y capas ocultas
  2. Aproximación de funciones (Teorema de Aproximación Universal)
  3. Retropropagación paso a paso y comprobación del gradiente
  4. Clasificación multiclase: iris (softmax, validación, matriz de confusión)
  5. Reconocimiento de dígitos: MNIST con una red densa
  6. Comparación de optimizadores: SGD, Momentum y Adam
  7. Regularización: sobreajuste, L2, dropout y parada temprana
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/NN.jl")       # el módulo NN (redes neuronales)
using .NN                       # para escribir Dense en vez de NN.Dense
include("../../IALib/ML_Utils.jl") # datos, normalización, onehot, métricas
include("../../IALib/Vis.jl")      # dibujos (solo Plots)
using Random, Statistics, Printf

Random.seed!(2026)


#============================================================================
1. LA NEURONA Y EL FEED FORWARD
============================================================================#

## ─── 1.1 Una neurona calculada a mano ─────────────────────────────────────

#=
Una neurona hace dos cosas (ver la animación del tema):
  1. suma ponderada de sus entradas más el sesgo:   z = w₁x₁ + w₂x₂ + b
  2. función de activación:                         a = σ(z)
Una capa densa hace lo mismo con VARIAS neuronas a la vez, en forma matricial:
    𝐳 = W·𝐱 + 𝐛,   𝐚 = σ(𝐳)
En NN.jl, `Dense(2, 1, sigmoid)` es una capa con 2 entradas y 1 neurona.
Vamos a fijar sus pesos a mano para que calcule la puerta lógica AND.
=#

neurona_and = Network([Dense(2, 1, sigmoid)])
capa = neurona_and.capas[1]
capa.W .= [10.0 10.0]       # W: 1 neurona × 2 entradas
capa.b .= [-15.0]           # sesgo: solo supera 0 si x₁ = x₂ = 1

# Feed forward A MANO para x = (1, 1), igual que en la fórmula del tema
x = [1.0, 1.0]
z = capa.W * x + capa.b                 # suma ponderada
a = 1 ./ (1 .+ exp.(-z))                # sigmoide
println("z = ", z, "   a = σ(z) = ", a)

# Lo mismo con la librería, para las 4 entradas posibles a la vez.
# FUERA de la red, un ejemplo por fila:
X_logica = [0 0; 0 1; 1 0; 1 1]
println("Salidas de la neurona AND: ", round.(predecir(neurona_and, X_logica), digits = 3))
println("Clases (umbral 0.5):       ", clasificar(neurona_and, X_logica))

# EJERCICIO 1.1: cambia W y b para que la neurona calcule OR, y luego NAND.

## ─── 1.2 Una neurona APRENDE la puerta AND ────────────────────────────────

#=
En vez de fijar los pesos, los aprendemos a partir de los 4 ejemplos con
descenso del gradiente (`fit!`). Usamos la entropía cruzada como coste: con
salida sigmoide es la elección natural (el tema explica por qué en la sección
de costes: δ⁽ᴸ⁾ = 𝐚 - 𝐲, sin el factor σ'(z) que frena el aprendizaje).
=#

Random.seed!(1)
y_and = [0, 0, 0, 1]
red_and = Network([Dense(2, 1, sigmoid)]; cost = cross_entropy)
fit!(red_and, X_logica, y_and; epochs = 2000, batch_size = 4, optimizer = SGD(1.0), verbose = false)

println("Pesos aprendidos: W = ", red_and.capas[1].W, "   b = ", red_and.capas[1].b)
println("Salidas: ", round.(predecir(red_and, X_logica), digits = 3))

# Una sola neurona sigmoide separa el plano con una RECTA (w₁x₁ + w₂x₂ + b = 0)
dibujar_frontera(Xm -> clasificar(red_and, Xm), Float64.(X_logica), y_and;
                 titulo = "Una neurona aprende AND")

## ─── 1.3 XOR: lo que una neurona no puede hacer ───────────────────────────

#=
XOR (1 si x₁ ≠ x₂) no es linealmente separable: no hay ninguna recta que deje
(0,1) y (1,0) a un lado y (0,0) y (1,1) al otro. Por mucho que entrenemos, una
sola neurona falla al menos en uno de los cuatro casos.

Para verlo mejor usamos una "nube" XOR: puntos al azar en [-1,1]², de clase 1
si x₁ y x₂ tienen signos distintos.
=#

Random.seed!(2)
X_xor = 2 .* rand(300, 2) .- 1
y_xor = [X_xor[i, 1] * X_xor[i, 2] < 0 ? 1 : 0 for i in 1:300]

red_1neurona = Network([Dense(2, 1, sigmoid)]; cost = cross_entropy)
fit!(red_1neurona, X_xor, y_xor; epochs = 200, batch_size = 16, optimizer = SGD(0.5), verbose = false)
@printf("Acierto de UNA neurona en XOR: %.1f %%\n", 100 * NN.accuracy(red_1neurona, X_xor, y_xor))

dibujar_frontera(Xm -> clasificar(red_1neurona, Xm), X_xor, y_xor;
                 titulo = "XOR con una sola neurona: una recta no basta")

## ─── 1.4 XOR con una capa oculta ──────────────────────────────────────────

#=
Añadimos una capa OCULTA de 8 neuronas. Cada neurona oculta traza su propia
recta, y la neurona de salida COMBINA esas rectas: así aparecen fronteras no
lineales. La red es 2 → 8 → 1:
    𝐚⁽¹⁾ = tanh(W⁽¹⁾𝐱 + 𝐛⁽¹⁾)        𝐚⁽²⁾ = σ(W⁽²⁾𝐚⁽¹⁾ + 𝐛⁽²⁾)
=#

Random.seed!(3)
red_xor = Network([Dense(2, 8, tanh_act),
                   Dense(8, 1, sigmoid)]; cost = cross_entropy)
resumen(red_xor)
historial_xor = fit!(red_xor, X_xor, y_xor; epochs = 300, batch_size = 16,
                     optimizer = SGD(0.5), verbose = true, cada = 100)
@printf("Acierto de la red 2 → 8 → 1 en XOR: %.1f %%\n", 100 * NN.accuracy(red_xor, X_xor, y_xor))

dibujar_frontera(Xm -> clasificar(red_xor, Xm), X_xor, y_xor;
                 titulo = "XOR con una capa oculta de 8 neuronas")

## ─── 1.5 La salida "continua" de la red ───────────────────────────────────

#=
`clasificar` discretiza la salida con el umbral 0.5 (ver "Interpretando la
salida" en el tema). Si dibujamos la salida SIN discretizar (`predecir`, la
activación de la neurona de salida, un número en (0,1)), vemos la "confianza"
de la red en cada zona del plano: el fondo es un degradado.
=#

dibujar_frontera(Xm -> predecir(red_xor, Xm), X_xor, y_xor;
                 titulo = "Salida de la red (antes del umbral 0.5)")

# EJERCICIO 1.5: prueba con 2 y con 3 neuronas ocultas. ¿Cuál es el mínimo
# que resuelve XOR? Cambia tanh_act por sigmoid en la capa oculta.


#============================================================================
2. APROXIMACIÓN DE FUNCIONES
============================================================================#

## ─── 2.1 f(x) = x² con una capa oculta ────────────────────────────────────

#=
El Teorema de Aproximación Universal dice que una red con UNA capa oculta
suficientemente grande puede aproximar cualquier función continua en un
compacto. Lo comprobamos con funciones de una variable.

Es un problema de REGRESIÓN: la salida es un número real cualquiera, así que
la neurona de salida usa la activación `lineal` (identidad), como la
combinación lineal φ(x) = Σ vᵢ σ(𝐰ᵢ·x + bᵢ) del teorema, y el coste es el
cuadrático. Con salida lineal no hace falta normalizar la y a [0, 1].
=#

Random.seed!(4)
xs = collect(range(-1, 1, length = 60))
X_f = reshape(xs, :, 1)                     # una fila por ejemplo, 1 columna
y_f1 = xs .^ 2

red_f1 = Network([1, 10, 1], [tanh_act, lineal])     # 1 → 10 → 1
hist_f1 = fit!(red_f1, X_f, y_f1; epochs = 1000, batch_size = 10,
               optimizer = SGD(0.1), validation_split = 0.2, verbose = false)
@printf("Error cuadrático medio: %.5f\n", mse(y_f1, predecir(red_f1, X_f)))

dibujar_curvas(["f(x) = x²" => y_f1, "red 1 → 10 → 1" => predecir(red_f1, X_f)];
               x = xs, xlabel = "x", ylabel = "f(x)", titulo = "Aproximación de x²")

## ─── 2.2 Curvas de aprendizaje ────────────────────────────────────────────

#=
`fit!` devuelve un historial con la pérdida de cada época en los datos de
entrenamiento ("loss") y en los de validación ("val_loss": el 20 % de los
ejemplos, que la red NO usa para ajustar los pesos). Si la pérdida de
validación subiera mientras la de entrenamiento baja, habría SOBREAJUSTE.
=#

dibujar_curvas(["entrenamiento" => hist_f1["loss"], "validación" => hist_f1["val_loss"]];
               escala_log = true, xlabel = "Época", ylabel = "Coste cuadrático",
               titulo = "Curvas de aprendizaje para x²")

## ─── 2.3 Una función más complicada ───────────────────────────────────────

#=
f(x) = sen(3x) + 0.3·x³ en [-2, 2]. Más "curvas" requieren más neuronas
ocultas y más épocas. Comparamos una red pequeña con una más grande.
(La red pequeña solo puede combinar 3 "trozos" de tanh: no le da para seguir
todas las ondulaciones. La curva de la red grande tapa casi por completo la
de f(x).)
=#

Random.seed!(5)
xs2 = collect(range(-2, 2, length = 120))
X_f2 = reshape(xs2, :, 1)
y_f2 = sin.(3 .* xs2) .+ 0.3 .* xs2 .^ 3

red_pequeña = Network([1, 3, 1], [tanh_act, lineal])
red_grande = Network([1, 30, 1], [tanh_act, lineal])
for red in (red_pequeña, red_grande)
    # Adam (sección 6) converge aquí mucho antes que SGD. Cada red necesita su
    # propio optimizador: Adam guarda información de los parámetros que mueve.
    fit!(red, X_f2, y_f2; epochs = 3000, batch_size = 16, optimizer = Adam(eta = 0.02), verbose = false)
end
@printf("ECM con 3 neuronas ocultas:  %.4f\n", mse(y_f2, predecir(red_pequeña, X_f2)))
@printf("ECM con 30 neuronas ocultas: %.4f\n", mse(y_f2, predecir(red_grande, X_f2)))

dibujar_curvas(["f(x)" => y_f2, "red 1 → 3 → 1" => predecir(red_pequeña, X_f2),
                "red 1 → 30 → 1" => predecir(red_grande, X_f2)];
               x = xs2, xlabel = "x", ylabel = "f(x)", titulo = "Más neuronas, mejor aproximación")

## ─── 2.4 Una función discontinua: el escalón ──────────────────────────────

#=
El teorema pide funciones continuas, pero la prueba (esquema del tema) se
basa en construir ESCALONES con neuronas sigmoides de pesos grandes. Aquí la
red tiene que aprender el escalón 1 en [0, 1] y 0 fuera: el resultado es un
escalón "suavizado".
=#

Random.seed!(6)
xs3 = collect(range(-1, 2, length = 100))
X_f3 = reshape(xs3, :, 1)
y_f3 = [0 <= x <= 1 ? 1.0 : 0.0 for x in xs3]

red_escalon = Network([1, 10, 1], [sigmoid, sigmoid])
fit!(red_escalon, X_f3, y_f3; epochs = 2000, batch_size = 10, optimizer = Adam(eta = 0.01), verbose = false)

dibujar_curvas(["escalón" => y_f3, "red 1 → 10 → 1" => predecir(red_escalon, X_f3)];
               x = xs3, xlabel = "x", ylabel = "f(x)", titulo = "Aproximación de un escalón")

# EJERCICIO 2.4: mira los pesos de la capa oculta (red_escalon.capas[1].W).
# ¿Son grandes? ¿Por qué tienen que serlo para producir un salto brusco?
# EJERCICIO 2.5: aproxima f(x, y) = (x³ + x·y + y²)/3 en [-1,1]² (red 2 → n → 1).


#============================================================================
3. RETROPROPAGACIÓN PASO A PASO
============================================================================#

## ─── 3.1 Las ecuaciones fundamentales, a mano ─────────────────────────────

#=
Tomamos una red pequeña 2 → 3 → 1 (sigmoide, coste cuadrático) y UN ejemplo
(x, y). Calculamos a mano, con las fórmulas del tema:
  feed forward:  𝐳⁽ˡ⁾ = W⁽ˡ⁾𝐚⁽ˡ⁻¹⁾ + 𝐛⁽ˡ⁾,   𝐚⁽ˡ⁾ = σ(𝐳⁽ˡ⁾)
  (retro1)  δ⁽ᴸ⁾ = ∂C/∂𝐚⁽ᴸ⁾ ⊙ σ'(𝐳⁽ᴸ⁾) = (𝐚⁽ᴸ⁾ - 𝐲) ⊙ σ'(𝐳⁽ᴸ⁾)
  (retro2)  δ⁽ˡ⁾ = ((W⁽ˡ⁺¹⁾)ᵀ δ⁽ˡ⁺¹⁾) ⊙ σ'(𝐳⁽ˡ⁾)
  (retro3)  ∂C/∂W⁽ˡ⁾ = δ⁽ˡ⁾ (𝐚⁽ˡ⁻¹⁾)ᵀ,     ∂C/∂𝐛⁽ˡ⁾ = δ⁽ˡ⁾
y comparamos con lo que calcula `backward!` (que deja el resultado en los
campos dW y db de cada capa).
Dentro de la red los ejemplos son COLUMNAS, como en la teoría.
=#

Random.seed!(7)
red_bp = Network([2, 3, 1], [sigmoid, sigmoid])    # coste cuadrático por defecto
W1, b1 = red_bp.capas[1].W, red_bp.capas[1].b
W2, b2 = red_bp.capas[2].W, red_bp.capas[2].b
σ, dσ = sigmoid.f, sigmoid.d                        # la función y su derivada

x = reshape(Float32[0.5, -1.0], 2, 1)              # un ejemplo (columna)
y = reshape(Float32[1.0], 1, 1)

# Paso hacia delante
z1 = W1 * x .+ b1;   a1 = σ(z1)
z2 = W2 * a1 .+ b2;  a2 = σ(z2)

# Paso hacia atrás
δ2 = (a2 .- y) .* dσ(z2)            # (retro1)
δ1 = (W2' * δ2) .* dσ(z1)           # (retro2)
dW2 = δ2 * a1';  db2 = vec(δ2)      # (retro3)
dW1 = δ1 * x';   db1 = vec(δ1)

# Lo mismo con la librería
forward!(red_bp, x)
backward!(red_bp, y)
println("∂C/∂W⁽¹⁾ a mano:\n", dW1, "\n∂C/∂W⁽¹⁾ backward!:\n", red_bp.capas[1].dW)
println("¿Coinciden todos los gradientes? ",
        dW1 ≈ red_bp.capas[1].dW && db1 ≈ red_bp.capas[1].db &&
        dW2 ≈ red_bp.capas[2].dW && db2 ≈ red_bp.capas[2].db)

## ─── 3.2 Un paso de descenso del gradiente ────────────────────────────────

#=
Con los gradientes calculados, un paso de descenso del gradiente es
    W ← W - η·∂C/∂W,    𝐛 ← 𝐛 - η·∂C/∂𝐛
que es exactamente lo que hace `step!(SGD(η), red)`. El coste de este
ejemplo debe BAJAR un poco tras el paso.
=#

coste_antes = perdida(red_bp, permutedims(x), vec(y))     # (fuera: ejemplo por fila)
step!(SGD(0.5), red_bp)
coste_despues = perdida(red_bp, permutedims(x), vec(y))
@printf("Coste antes del paso: %.5f   después: %.5f\n", coste_antes, coste_despues)

## ─── 3.3 Comprobación numérica del gradiente ──────────────────────────────

#=
¿Cómo sabemos que la retropropagación está bien programada? La derivada se
puede aproximar numéricamente, moviendo un poco UN parámetro θ:
    ∂C/∂θ ≈ [C(θ + ε) - C(θ - ε)] / (2ε)
Es lentísimo (dos evaluaciones de la red POR PARÁMETRO, frente a una pasada
hacia delante y otra hacia atrás para TODOS), pero sirve para comprobar.
`gradient_check` lo hace con parámetros elegidos al azar de cada capa.
=#

Random.seed!(8)
X_gc = randn(10, 4)                               # 10 ejemplos, 4 características
Y_gc = onehot(rand(1:3, 10), 1:3)                 # 3 clases
red_gc = Network([4, 6, 5, 3], [tanh_act, sigmoid, softmax_act])
println("¿Retropropagación correcta? ", gradient_check(red_gc, X_gc, Y_gc))

## ─── 3.4 La comprobación detecta errores ──────────────────────────────────

#=
Programamos una activación con la derivada MAL (decimos que σ'(z) = 1). La
red sigue "entrenando" sin dar ningún error... pero con gradientes falsos.
`gradient_check` lo descubre.
=#

sigmoide_mal = Activation("σ (derivada errónea)", sigmoid.f, Z -> one.(Z))
red_mal = Network([4, 6, 3], [sigmoide_mal, softmax_act])
println("¿Retropropagación correcta? ", gradient_check(red_mal, X_gc, Y_gc))

# EJERCICIO 3.4: comprueba el gradiente de una red con relu y con coste
# cuadrático. (Ojo: lee en la ayuda de gradient_check qué pasa con ReLU en z = 0.)


#============================================================================
4. CLASIFICACIÓN MULTICLASE: IRIS
============================================================================#

## ─── 4.1 Preparar los datos ───────────────────────────────────────────────

#=
150 flores, 4 medidas (longitud y anchura de sépalo y pétalo) y 3 especies.
Pasos habituales (los mismos que en el tema de MNIST):
  1. Separar entrenamiento (80 %) y test (20 %).
  2. Normalizar las características (con la media y la desviación del
     ENTRENAMIENTO, para no "espiar" el test).
  3. Codificar la clase en one-hot: una neurona de salida por clase.
=#

X_iris, y_iris, nombres_iris = cargar_datos("iris")
Xtr, ytr, Xte, yte = train_test_split(X_iris, y_iris, 0.8; semilla = 1)

normalizador = ajustar_normalizador(Xtr)
Xtr_n = normalizar(Xtr, normalizador)
Xte_n = normalizar(Xte, normalizador)

clases_iris = sort(unique(y_iris))
Ytr = onehot(ytr, clases_iris)
println("Clases: ", clases_iris)
println("Primeras etiquetas y su one-hot:")
for i in 1:3
    println("  ", rpad(ytr[i], 16), " → ", Ytr[i, :])
end

## ─── 4.2 Red con salida softmax ───────────────────────────────────────────

#=
La capa de salida tiene 3 neuronas con activación SOFTMAX:
    softmax(𝐳)ᵢ = e^(zᵢ) / Σⱼ e^(zⱼ)
que convierte las 3 salidas en una distribución de probabilidad (suman 1).
Con softmax, el coste natural es la entropía cruzada categórica (`Network` la
elige sola), y de nuevo δ⁽ᴸ⁾ = 𝐚 - 𝐲.
`validation_split = 0.2` aparta el 20 % del entrenamiento para validar.
=#

Random.seed!(9)
red_iris = Network([4, 8, 3], [relu, softmax_act]; init = "he")
resumen(red_iris)
hist_iris = fit!(red_iris, Xtr_n, Ytr; epochs = 150, batch_size = 8,
                 optimizer = SGD(0.05), validation_split = 0.2, verbose = true, cada = 30)

juntar(dibujar_curvas(["entrenamiento" => hist_iris["loss"], "validación" => hist_iris["val_loss"]];
                      xlabel = "Época", ylabel = "Entropía cruzada", titulo = "Pérdida"),
       dibujar_curvas(["entrenamiento" => hist_iris["acc"], "validación" => hist_iris["val_acc"]];
                      xlabel = "Época", ylabel = "Acierto", titulo = "Acierto"))

## ─── 4.3 Evaluación en test ───────────────────────────────────────────────

#=
`clasificar` elige la neurona de salida con mayor activación y la traduce a
su clase (`clases`). Con las predicciones, las métricas de ML_Utils.
=#

pred_iris = clasificar(red_iris, Xte_n; clases = clases_iris)
cm_iris = matriz_confusion(yte, pred_iris)
println(cm_iris)
println(metricas_por_clase(cm_iris))
dibujar_matriz_confusion(cm_iris; titulo = "Iris (test)")

## ─── 4.4 Probabilidades de una flor nueva ─────────────────────────────────

#=
La salida softmax se puede leer como la probabilidad que la red asigna a
cada especie. Ojo: la flor nueva hay que normalizarla igual que los datos
de entrenamiento.
=#

flor = [5.1 3.5 1.4 0.2]                      # sl, sw, pl, pw (en cm)
probabilidades = predecir(red_iris, normalizar(flor, normalizador))
for (clase, p) in zip(clases_iris, probabilidades)
    @printf("  %-16s %.3f\n", clase, p)
end

## ─── 4.5 Frontera de decisión con dos medidas ─────────────────────────────

#=
Para poder dibujarla, entrenamos otra red solo con las medidas del pétalo
(pl, pw). La frontera entre especies ya no es una recta.
=#

Random.seed!(10)
X_petalo = Xtr_n[:, 3:4]
red_petalo = Network([2, 8, 3], [relu, softmax_act]; init = "he")
fit!(red_petalo, X_petalo, Ytr; epochs = 150, batch_size = 8, optimizer = SGD(0.05), verbose = false)

dibujar_frontera(Xm -> clasificar(red_petalo, Xm; clases = clases_iris), X_petalo, ytr;
                 titulo = "Iris: red 2 → 8 → 3 (pétalo normalizado)",
                 xlabel = "pl (normalizada)", ylabel = "pw (normalizada)")

# EJERCICIO 4.5: entrena sin normalizar los datos. ¿Qué pasa con la pérdida?
# ¿Y si usas η = 1?


#============================================================================
5. RECONOCIMIENTO DE DÍGITOS: MNIST
============================================================================#

## ─── 5.1 Cargar y ver los datos ───────────────────────────────────────────

#=
Cada imagen es de 28×28 = 784 píxeles. `cargar_mnist(n)` devuelve una matriz
n × 784 (una imagen por fila, valores ya normalizados en [0, 1]) y el vector
de dígitos. Usamos las 10000 imágenes del fichero de test de MNIST (8000
para entrenar y 2000 para el test); con las 60000 de `conjunto = :train` el
acierto sube, pero tarda bastante más.
=#

X_mnist, y_mnist = cargar_mnist(10000)
println("X: ", size(X_mnist), "   píxeles entre ", extrema(X_mnist))
dibujar_imagenes(X_mnist[1:24, :]; columnas = 12, titulos = string.(y_mnist[1:24]),
                 titulo = "Primeras imágenes de MNIST")

## ─── 5.2 Preparar y entrenar la red 784 → 64 → 10 ─────────────────────────

#=
Como en el tema: 784 neuronas de entrada (una por píxel), una capa oculta y
10 neuronas de salida (una por dígito, codificación one-hot). Usamos ReLU en
la capa oculta y softmax en la salida.
=#

Xm_tr, ym_tr, Xm_te, ym_te = train_test_split(X_mnist, y_mnist, 0.8; semilla = 42)
digitos = 0:9
Ym_tr = onehot(ym_tr, digitos)
println("Etiqueta ", ym_tr[1], " → one-hot ", Ym_tr[1, :])

Random.seed!(123)
red_mnist = Network([784, 64, 10], [relu, softmax_act]; init = "he")
resumen(red_mnist)
tiempo = @elapsed hist_mnist = fit!(red_mnist, Xm_tr, Ym_tr; epochs = 20, batch_size = 32,
                                    optimizer = SGD(0.1), validation_split = 0.1, cada = 5)
@printf("Entrenamiento: %.1f s\n", tiempo)

## ─── 5.3 Curvas de aprendizaje ────────────────────────────────────────────

#=
El acierto de entrenamiento sigue subiendo casi hasta el 100 %, pero el de
validación se estanca antes: la red empieza a memorizar (sobreajuste suave).
=#

juntar(dibujar_curvas(["entrenamiento" => hist_mnist["loss"], "validación" => hist_mnist["val_loss"]];
                      xlabel = "Época", ylabel = "Entropía cruzada", titulo = "Pérdida"),
       dibujar_curvas(["entrenamiento" => hist_mnist["acc"], "validación" => hist_mnist["val_acc"]];
                      xlabel = "Época", ylabel = "Acierto", titulo = "Acierto"))

## ─── 5.4 Evaluación en test: matriz de confusión ──────────────────────────

pred_mnist = clasificar(red_mnist, Xm_te; clases = digitos)
@printf("Acierto en entrenamiento: %.2f %%\n", 100 * accuracy(ym_tr, clasificar(red_mnist, Xm_tr; clases = digitos)))
@printf("Acierto en test:          %.2f %%\n", 100 * accuracy(ym_te, pred_mnist))
cm_mnist = matriz_confusion(ym_te, pred_mnist; clases = digitos)
dibujar_matriz_confusion(cm_mnist; titulo = "MNIST (test)")

# EJERCICIO 5.4: ¿qué pares de dígitos se confunden más? ¿Tiene sentido?

## ─── 5.5 Ejemplos mal clasificados ────────────────────────────────────────

#=
Mirar los errores ayuda a entender el modelo: algunos son dígitos ambiguos
incluso para una persona, pero muchos otros son claros, errores que una
persona no cometería.
=#

errores = findall(pred_mnist .!= ym_te)
println("Errores en test: ", length(errores), " de ", length(ym_te))
muestra = errores[1:min(24, length(errores))]
dibujar_imagenes(Xm_te[muestra, :]; columnas = 8,
                 titulos = ["real $(ym_te[i]) → $(pred_mnist[i])" for i in muestra],
                 titulo = "Imágenes mal clasificadas")

## ─── 5.6 Inspeccionar una predicción ──────────────────────────────────────

#=
La salida softmax de una imagen: la red "duda" cuando varias neuronas tienen
probabilidades parecidas.
=#

i = errores[1]
probs = predecir(red_mnist, Xm_te[i:i, :])          # i:i → matriz de 1 fila
println("Real: ", ym_te[i], "   predicho: ", pred_mnist[i])
for (d, p) in zip(digitos, probs)
    @printf("  %d: %5.3f %s\n", d, p, repeat("█", round(Int, 40p)))
end

## ─── 5.7 ¿Qué ha aprendido la capa oculta? ────────────────────────────────

#=
Cada neurona oculta tiene 784 pesos, uno por píxel: los podemos dibujar como
una imagen de 28×28 (azul: pesos positivos, el píxel encendido EXCITA a la
neurona; rojo: pesos negativos, la INHIBE; blanco: pesos cercanos a 0). Para
que el color diga el signo, todas las imágenes usan la misma escala, centrada
en 0 (`clims`). Son "detectores" de trazos que la capa de salida combina.
=#

W_oculta = red_mnist.capas[1].W                     # 64 × 784: una fila por neurona
escala = maximum(abs, W_oculta[1:16, :])            # escala común, centrada en 0
fig_pesos = dibujar_imagenes(W_oculta[1:16, :]; columnas = 8, color = :RdBu,
                             titulos = ["neurona $k" for k in 1:16], titulo = "Pesos de la capa oculta")
plot!(fig_pesos; clims = (-escala, escala))         # blanco = peso 0, azul > 0, rojo < 0

# EJERCICIO 5.7: guarda la red (save_weights(red_mnist, "mnist.bin")) y
# cárgala en otra red con la misma arquitectura (load_weights!).
# EJERCICIO 5.8: repite con la red del tema, 784 → 30 → 10 con sigmoide y
# coste cuadrático (Network([784, 30, 10], [sigmoid, sigmoid])). ¿Qué η necesita?


#============================================================================
6. COMPARACIÓN DE OPTIMIZADORES
============================================================================#

## ─── 6.1 SGD, Momentum y Adam sobre el mismo problema ─────────────────────

#=
Los tres optimizadores usan el MISMO gradiente (el de backward!); cambia cómo
se aprovecha para mover los parámetros:
  · SGD:       θ ← θ - η·g
  · Momentum:  v ← β·v + g,   θ ← θ - η·v           (inercia: acelera en las
                                                      direcciones constantes)
  · Adam:      momento + un tamaño de paso propio para cada parámetro
               (divide por la raíz de la media de g²)
Para que la comparación sea justa, las tres redes empiezan con los MISMOS
pesos (`deepcopy` de una red inicial) y ven los mismos datos de MNIST.
=#

Random.seed!(11)
red_inicial = Network([784, 64, 10], [relu, softmax_act]; init = "he")
optimizadores = ["SGD (η = 0.01)" => SGD(0.01),
                 "Momentum (η = 0.01, β = 0.9)" => Momentum(eta = 0.01, beta = 0.9),
                 "Adam (η = 0.001)" => Adam(eta = 0.001)]

historiales = Dict{String, Any}()
for (nombre, opt) in optimizadores
    red = deepcopy(red_inicial)
    Random.seed!(12)                                    # mismos mini-lotes
    t = @elapsed historiales[nombre] = fit!(red, Xm_tr, Ym_tr; epochs = 10, batch_size = 32,
                                            optimizer = opt, validation_split = 0.1, verbose = false)
    @printf("%-30s val_acierto final: %.2f %%  (%.1f s)\n", nombre,
            100 * historiales[nombre]["val_acc"][end], t)
end

juntar(dibujar_curvas([nombre => historiales[nombre]["loss"] for (nombre, _) in optimizadores];
                      escala_log = true, xlabel = "Época", ylabel = "Entropía cruzada",
                      titulo = "Pérdida de entrenamiento"),
       dibujar_curvas([nombre => historiales[nombre]["val_acc"] for (nombre, _) in optimizadores];
                      xlabel = "Época", ylabel = "Acierto", titulo = "Acierto en validación"))

## ─── 6.2 La tasa de aprendizaje η ─────────────────────────────────────────

#=
Con SGD, la tasa de aprendizaje lo es todo: si es muy pequeña la red apenas
avanza; si es demasiado grande, los pasos "saltan" por encima del mínimo y el
coste oscila o se dispara (ver la animación de descenso del gradiente del
tema). Usamos la red XOR de la sección 1 por ser muy rápida.
=#

curvas_eta = Pair{String, Vector{Float32}}[]
for η in (0.01, 0.1, 1.0, 10.0)
    Random.seed!(3)
    red = Network([Dense(2, 8, tanh_act), Dense(8, 1, sigmoid)]; cost = cross_entropy)
    h = fit!(red, X_xor, y_xor; epochs = 100, batch_size = 16, optimizer = SGD(η), verbose = false)
    push!(curvas_eta, "η = $η" => h["loss"])
end
dibujar_curvas(curvas_eta; escala_log = true, xlabel = "Época", ylabel = "Entropía cruzada",
               titulo = "XOR con SGD: efecto de la tasa de aprendizaje")

# EJERCICIO 6.2: repite la comparación 6.1 con η = 0.1 para SGD. ¿Sigue
# ganando Adam? ¿Y si cambias β en Momentum a 0.5 o a 0.99?


#============================================================================
7. REGULARIZACIÓN: SOBREAJUSTE, L2, DROPOUT Y PARADA TEMPRANA
============================================================================#

## ─── 7.1 Provocar el sobreajuste ──────────────────────────────────────────

#=
Con pocos datos y una red grande, la red puede MEMORIZAR el entrenamiento:
el acierto de entrenamiento llega al 100 % mientras el de validación se
queda muy por debajo (y la pérdida de validación se estanca y sube ligeramente). Usamos
solo 500 imágenes de MNIST para entrenar, con una red 784 → 256 → 10.
=#

Xp_tr, Yp_tr = Xm_tr[1:500, :], Ym_tr[1:500, :]
crear_red_grande() = Network([Dense(784, 256, relu; init = "he"), Dense(256, 10, softmax_act)])

Random.seed!(7)
red_base = crear_red_grande()
hist_base = fit!(red_base, Xp_tr, Yp_tr; epochs = 60, batch_size = 32, optimizer = SGD(0.1),
                 validation_split = 0.2, verbose = false)
@printf("Sin regularizar: acierto entrenamiento %.1f %%, validación %.1f %%\n",
        100 * hist_base["acc"][end], 100 * hist_base["val_acc"][end])
dibujar_curvas(["entrenamiento" => hist_base["loss"], "validación" => hist_base["val_loss"]];
               xlabel = "Época", ylabel = "Entropía cruzada", titulo = "Sobreajuste: la pérdida de validación se estanca")

## ─── 7.2 Tres formas de regularizar ───────────────────────────────────────

#=
- `lambda`: regularización L2. Penaliza los pesos grandes (a cada gradiente
  de los pesos se le suma λ·W).
- `Dropout(p)`: una capa que, durante el entrenamiento, apaga al azar cada
  activación con probabilidad p.
- `paciencia`: parada temprana. Si la pérdida de validación no mejora durante
  `paciencia` épocas, se para y se recuperan los parámetros de la mejor época.
Comparamos la pérdida y el acierto en TEST (las imágenes que la red no ha visto).
=#

function entrenar_y_evaluar(red; kwargs...)
    Random.seed!(7)
    h = fit!(red, Xp_tr, Yp_tr; epochs = 60, batch_size = 32, optimizer = SGD(0.1),
             validation_split = 0.2, verbose = false, kwargs...)
    acierto_test = accuracy(ym_te, clasificar(red, Xm_te; clases = digitos))
    perdida_test = perdida(red, Xm_te, onehot(ym_te, digitos))
    return h, acierto_test, perdida_test
end

Random.seed!(7); red_sin = crear_red_grande()
Random.seed!(7); red_l2 = crear_red_grande()
Random.seed!(7); red_dropout = Network([Dense(784, 256, relu; init = "he"), Dropout(0.5),
                                        Dense(256, 10, softmax_act)])
Random.seed!(7); red_parada = crear_red_grande()

resultados = ["Sin regularizar"         => entrenar_y_evaluar(red_sin),
              "L2 (λ = 0.01)"           => entrenar_y_evaluar(red_l2; lambda = 0.01),
              "Dropout (p = 0.5)"       => entrenar_y_evaluar(red_dropout),
              "Parada temprana (5 ép.)" => entrenar_y_evaluar(red_parada; paciencia = 5)]
for (nombre, (h, acc, perd)) in resultados
    @printf("%-25s épocas: %2d   pérdida test: %.3f   acierto test: %.1f %%\n",
            nombre, length(h["loss"]), perd, 100 * acc)
end

dibujar_curvas([nombre => h["val_loss"] for (nombre, (h, _, _)) in resultados];
               xlabel = "Época", ylabel = "Entropía cruzada (validación)",
               titulo = "Pérdida de validación con y sin regularización")

# EJERCICIO 7.2: prueba otros valores de λ (0.001, 0.1) y de p (0.2, 0.8).
# ¿Qué pasa si regularizas demasiado? Combina dropout y parada temprana.
