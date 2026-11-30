#============================================================================

Ejemplos_Generativas.jl — APRENDIZAJE DE REPRESENTACIONES Y MODELOS GENERATIVOS

Complemento práctico del tema "Redes Neuronales Generativas" (Temas/Redes_Generativas/index.html).
Usa la librería de redes neuronales NN.jl (que incluye NN_Generativas.jl), las
utilidades de datos de ML_Utils.jl y los dibujos de Vis.jl.

CÓMO USARLO EN VS CODE (extensión Julia):
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Ejecuta las celdas EN ORDEN: algunas reutilizan variables anteriores.
  - Lee el comentario ANTES de ejecutar cada celda e intenta prever la salida.
    Luego compara con la salida real.
  - Las líneas marcadas con `# EJERCICIO` son preguntas para pensar o para
    ampliar el código.
  - Todo el fichero tarda unos pocos minutos (lo más lento: el VAE).

CORRESPONDENCIA ENTRE LA NOTACIÓN DEL TEMA Y EL CÓDIGO

  Teoría                               Código
  ───────────────────────────────────  ──────────────────────────────────────
  encoder g: x ↦ z                     codificar(ae, X)
  decoder h: z ↦ x̂                     decodificar(ae, Z)
  reconstrucción x̂ = h(g(x))           reconstruir(ae, X)
  bottleneck (cuello), dimensión k     ae.cuello (índice de capa), dims del cuello
  coste de reconstrucción ½‖x - x̂‖²    quadratic_cost (por defecto en Autoencoder)
  denoising: x̃ = x + ruido             añadir_ruido, entrenar_denoising!
  q(z|x) = N(μ(x), σ²(x))              salida del codificador del VAE: [μ; log σ²]
  z = μ + σ ⊙ ε, ε ~ N(0, I)           paso_vae! (reparametrización)
  -ELBO = reconstrucción + KL          perdida_vae, entrenar_vae! ("coste")
  generador G, discriminador D         GAN(G, D, dim_latente)
  min_G max_D V(D, G)                  paso_discriminador!, paso_generador!
  embedding de una palabra             vector_palabra(w2v, "rey")

ÍNDICE
  1. Autoencoder con iris: un espacio latente de 2 dimensiones
  2. Autoencoder con MNIST: comprimir y reconstruir dígitos
  3. Autoencoder con eliminación de ruido (denoising)
  4. Autoencoder variacional (VAE): generar dígitos nuevos
  5. Red generativa antagónica (GAN): aprender una distribución 2D
  6. Word2Vec: representaciones de palabras
  7. Las piezas de los modelos actuales: atención y difusión
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ML_Utils.jl")  # cargar_datos, cargar_mnist, normalizar...
include("../../IALib/Vis.jl")       # dibujar_puntos, dibujar_imagenes, dibujar_curvas...
include("../../IALib/NN.jl")        # la librería de redes neuronales
using .NN
Random.seed!(2026)


#============================================================================
1. AUTOENCODER CON IRIS: UN ESPACIO LATENTE DE 2 DIMENSIONES

Un autoencoder es una red normal entrenada para devolver su propia entrada:
    x (4 medidas) → [codificador] → z (2 números) → [decodificador] → x̂ (4 medidas)
Como el cuello solo deja pasar 2 números, la red tiene que aprender a resumir
cada flor en 2 valores de los que se pueda recuperar todo lo demás. Y 2
números se pueden DIBUJAR: el espacio latente es una "foto" de los datos.
Las etiquetas (la especie) NO se usan para entrenar: solo para colorear.
============================================================================#

## ─── 1.1 Datos y red ───────────────────────────────────────────────────────

X_iris, y_iris, _ = cargar_datos("iris")
X_iris_n, _ = normalizar(X_iris, :z_score)       # cada medida con media 0 y desviación 1

# 4 → 8 → 2 → 8 → 4. Salida LINEAL: los datos normalizados pueden ser negativos
ae_iris = Autoencoder([4, 8, 2, 8, 4]; activacion = tanh_act, salida = lineal)
resumen(ae_iris.red)
println("La capa del cuello es la ", ae_iris.cuello, "ª: su salida es el código z")

## ─── 1.2 ¿Está bien la retropropagación? ──────────────────────────────────
# El autoencoder es una red normal, así que vale la comprobación del núcleo:
# gradiente de backward! frente a diferencias finitas. La "etiqueta" es X.

gradient_check(ae_iris.red, X_iris_n[1:10, :], X_iris_n[1:10, :])

## ─── 1.3 Entrenamiento: la etiqueta de cada flor es ella misma ────────────

perdidas_iris = entrenar_autoencoder!(ae_iris, X_iris_n; epochs = 300, batch_size = 16,
                                      optimizer = Adam(eta = 0.005), cada = 50)
dibujar_curvas(perdidas_iris; titulo = "Autoencoder de iris", xlabel = "Época",
               ylabel = "Coste de reconstrucción", escala_log = true)

## ─── 1.4 El espacio latente ───────────────────────────────────────────────
# Cada flor, convertida en su código z = (z₁, z₂). ¿Se separan las especies
# aunque la red no ha visto nunca la especie?

Z_iris = codificar(ae_iris, X_iris_n)
dibujar_puntos(Z_iris, y_iris; titulo = "Espacio latente del autoencoder (iris)",
               xlabel = "z₁", ylabel = "z₂")

# EJERCICIO: compara con dibujar_puntos(X_iris_n[:, 3:4], y_iris) (dos de las
#            medidas originales). ¿Qué ha ganado el autoencoder?

## ─── 1.5 Reconstrucción ───────────────────────────────────────────────────

println("Original      : ", round.(X_iris_n[1, :], digits = 2))
println("Reconstruida  : ", round.(reconstruir(ae_iris, X_iris_n[1:1, :])[1, :], digits = 2))
println("Código z      : ", round.(Z_iris[1, :], digits = 2))


#============================================================================
2. AUTOENCODER CON MNIST: COMPRIMIR Y RECONSTRUIR DÍGITOS

Cada imagen tiene 28×28 = 784 píxeles en [0, 1]. El autoencoder la comprime a
k = 32 números y la reconstruye. La salida es SIGMOIDE (píxeles en [0, 1]).
============================================================================#

## ─── 2.1 Datos ─────────────────────────────────────────────────────────────

X_mnist, y_mnist = cargar_mnist()                  # 10 000 imágenes (una por fila)
X_tr, y_tr = X_mnist[1:9000, :], y_mnist[1:9000]   # para entrenar
X_te, y_te = X_mnist[9001:end, :], y_mnist[9001:end]  # imágenes que la red no verá
dibujar_imagenes(X_te[1:16, :]; titulos = string.(y_te[1:16]), titulo = "Algunos dígitos de test")

## ─── 2.2 Entrenar: 784 → 128 → 32 → 128 → 784 ─────────────────────────────

ae_mnist = Autoencoder([784, 128, 32, 128, 784])
resumen(ae_mnist.red)
perdidas_mnist = entrenar_autoencoder!(ae_mnist, X_tr; epochs = 10, batch_size = 64,
                                       optimizer = Adam(eta = 0.002))
println("Coste de reconstrucción en test: ", round(perdida(ae_mnist.red, X_te, X_te), digits = 3))

## ─── 2.3 Originales (arriba) y reconstrucciones (abajo) ───────────────────
# Las imágenes de test no se han usado para entrenar.

R_te = reconstruir(ae_mnist, X_te[1:10, :])
dibujar_imagenes(vcat(X_te[1:10, :], R_te); columnas = 10,
                 titulo = "Arriba: originales. Abajo: reconstruidas desde 32 números")

# EJERCICIO: repite con un cuello de 8 y de 2 números. ¿Cómo cambian el coste
#            de test y la nitidez de las reconstrucciones? (compromiso entre
#            fidelidad y compresión del tema)

## ─── 2.4 ¿Sirve el decodificador para generar? ────────────────────────────
# Inventamos códigos al azar (con la media y la desviación de los códigos
# reales) y los decodificamos. Como explica el tema, el espacio latente de un
# autoencoder normal tiene "huecos": la mayoría de las imágenes no parecen dígitos.

Z_mnist = codificar(ae_mnist, X_tr)
media_z = mean(Z_mnist, dims = 1)
desv_z = std(Z_mnist, dims = 1)
Z_azar = media_z .+ desv_z .* randn(16, 32)
dibujar_imagenes(decodificar(ae_mnist, Z_azar); titulo = "Autoencoder: códigos inventados al azar")


#============================================================================
3. AUTOENCODER CON ELIMINACIÓN DE RUIDO (DENOISING)

Entrada: la imagen con ruido x̃ = x + ruido. Etiqueta: la imagen LIMPIA x.
La red no puede limitarse a copiar: debe aprender cómo son los dígitos para
"adivinar" qué píxeles son ruido.
============================================================================#

## ─── 3.1 Entrenamiento ─────────────────────────────────────────────────────

ae_ruido = Autoencoder([784, 128, 32, 128, 784])
perdidas_ruido = entrenar_denoising!(ae_ruido, X_tr; nivel = 0.4, limites = (0, 1),
                                     epochs = 10, batch_size = 64, optimizer = Adam(eta = 0.002))

## ─── 3.2 Con ruido / limpiadas por el denoising / por el autoencoder normal ─

X_sucias = añadir_ruido(X_te[1:10, :], 0.4; limites = (0, 1))
dibujar_imagenes(vcat(X_sucias, reconstruir(ae_ruido, X_sucias), reconstruir(ae_mnist, X_sucias));
                 columnas = 10,
                 titulo = "Con ruido / limpiadas por el denoising AE / por el AE normal")

# EJERCICIO: prueba con nivel = 0.6 al limpiar (sin reentrenar). ¿Cuál de los
#            dos autoencoders aguanta mejor?


#============================================================================
4. AUTOENCODER VARIACIONAL (VAE): GENERAR DÍGITOS NUEVOS

El codificador ya no da un punto z, sino una distribución N(μ(x), σ²(x)), y
z se MUESTREA: z = μ + σ ⊙ ε (reparametrización). Se entrena maximizando el
ELBO, es decir, minimizando
      -ELBO = reconstrucción + KL(N(μ, σ²) ‖ N(0, I))
La KL empuja todos los códigos hacia N(0, I): el espacio latente queda
"relleno" y sin huecos, y se puede muestrear de él para generar.
Usamos un espacio latente de 2 dimensiones para poder dibujarlo.
============================================================================#

## ─── 4.1 Red y comprobación del gradiente ─────────────────────────────────
# Codificador 784 → 256 → 4 (= μ₁, μ₂, log σ₁², log σ₂²)
# Decodificador 2 → 256 → 784
# Comprobamos con pocos ejemplos que el gradiente que calcula paso_vae! (con
# la reparametrización y la KL derivadas a mano) coincide con el numérico de
# perdida_vae. Con SGD(0) el paso no cambia los parámetros. Fijamos ε para que
# las dos funciones vean el mismo muestreo.

Random.seed!(1)
vae_prueba = VAE(784, [16], 2)
Xp = NN.a_columnas(X_tr[1:5, :])
εp = randn(Float32, 2, 5)
paso_vae!(vae_prueba, Xp, SGD(0), SGD(0); ε = εp)
peor = 0.0
for red in (vae_prueba.codificador, vae_prueba.decodificador)
    for (θ, g) in parametros(red), i in rand(1:length(θ), 10)
        original = θ[i]
        θ[i] = original + 1f-2;  c_mas = perdida_vae(vae_prueba, Xp, εp)[1]
        θ[i] = original - 1f-2;  c_menos = perdida_vae(vae_prueba, Xp, εp)[1]
        θ[i] = original
        numerico = (c_mas - c_menos) / 2f-2
        global peor = max(peor, abs(numerico - g[i]) / max(abs(numerico) + abs(g[i]), 1e-2))
    end
end
println("VAE: mayor error relativo entre el gradiente analítico y el numérico = ", peor)

## ─── 4.2 Entrenamiento (el paso más lento del fichero: 1-2 minutos) ───────

Random.seed!(2026)
vae = VAE(784, [256], 2)
hist_vae = entrenar_vae!(vae, X_tr; epochs = 25, batch_size = 64,
                         optimizer = Adam(eta = 0.002), cada = 5)
dibujar_curvas(["-ELBO (coste)" => hist_vae["coste"],
                "reconstrucción" => hist_vae["reconstruccion"],
                "KL" => hist_vae["kl"]];
               titulo = "VAE: el coste es -ELBO = reconstrucción + KL", xlabel = "Época")

## ─── 4.3 El espacio latente del VAE ───────────────────────────────────────
# Cada imagen de test, en su media μ(x). Compara con el tema: regiones por
# dígito, contiguas y concentradas alrededor del origen (efecto de la KL).

dibujar_puntos(codificar(vae, X_te), string.(y_te); titulo = "Espacio latente del VAE (test)",
               xlabel = "z₁", ylabel = "z₂")

## ─── 4.4 Recorrer el espacio latente: una rejilla de códigos ──────────────
# Decodificamos los puntos de una rejilla de [-2, 2] × [-2, 2]: el "mapa" de
# lo que el decodificador ha aprendido. Los dígitos cambian de forma gradual.

valores = range(-2, 2, length = 10)
# 100 × 2, una fila por punto: de arriba (z₂ = 2) abajo y de izquierda a derecha
Z_rejilla = reduce(vcat, [[z₁ z₂] for z₂ in reverse(valores) for z₁ in valores])
dibujar_imagenes(decodificar(vae, Z_rejilla); columnas = 10,
                 titulo = "Decodificador del VAE sobre una rejilla de z")

## ─── 4.5 Generar dígitos nuevos: z ~ N(0, I) ──────────────────────────────

dibujar_imagenes(generar(vae, 24); titulo = "Dígitos generados por el VAE")

## ─── 4.6 Interpolación entre dos dígitos ──────────────────────────────────
# Del código de un dígito al de otro en línea recta. En el VAE el camino pasa
# por otros dígitos "de verdad" (las regiones del espacio latente que hay entre
# el 0 y el 7); en el autoencoder normal, las imágenes intermedias son más bien
# una mezcla borrosa de los dos dígitos.

a, b = findfirst(==(0), y_te), findfirst(==(7), y_te)
dibujar_imagenes(vcat(interpolar(vae, X_te[a, :], X_te[b, :]; pasos = 10),
                      interpolar(ae_mnist, X_te[a, :], X_te[b, :]; pasos = 10));
                 columnas = 10, titulo = "Interpolación 0 → 7: VAE (arriba) y autoencoder (abajo)")

# EJERCICIO: entrena un VAE con beta = 0 (sin KL: un autoencoder "con ruido")
#            y otro con beta = 4. Compara sus espacios latentes y sus muestras.


#============================================================================
5. RED GENERATIVA ANTAGÓNICA (GAN): APRENDER UNA DISTRIBUCIÓN 2D

Los datos reales son puntos de un anillo (radio 1). El generador G convierte
ruido z ~ N(0, I) de 2 dimensiones en puntos del plano; el discriminador D
intenta distinguir los puntos del anillo de los de G. Nadie le dice a G cómo
es un anillo: lo descubre a base de intentar engañar a D.
============================================================================#

## ─── 5.1 Datos reales y las dos redes ─────────────────────────────────────

Random.seed!(2026)
angulos = 2π .* rand(2000)
radios = 1 .+ 0.05 .* randn(2000)
X_anillo = hcat(radios .* cos.(angulos), radios .* sin.(angulos))

G = Network([Dense(2, 32, relu; init = "he"), Dense(32, 32, relu; init = "he"),
             Dense(32, 2, lineal)])
D = Network([Dense(2, 32, relu; init = "he"), Dense(32, 32, relu; init = "he"),
             Dense(32, 1, sigmoid)]; cost = cross_entropy)
gan = GAN(G, D, 2)

dibujar_puntos(vcat(X_anillo[1:500, :], generar(gan, 500)),
               vcat(fill("real", 500), fill("generado", 500));
               titulo = "Antes de entrenar: G produce cualquier cosa")

## ─── 5.2 Entrenamiento alterno de D y G ───────────────────────────────────

hist_gan = entrenar_gan!(gan, X_anillo; iteraciones = 4000, batch_size = 64, cada = 500)
dibujar_puntos(vcat(X_anillo[1:500, :], generar(gan, 500)),
               vcat(fill("real", 500), fill("generado", 500));
               titulo = "Después de entrenar la GAN")

## ─── 5.3 El juego: D(real) y D(falso) ─────────────────────────────────────
# Al principio D(real) queda algo por encima de D(falso) (fíjate en la escala:
# como G aprende a la vez que D, D nunca llega a distinguirlos con claridad).
# Cuando G mejora, las dos salidas se juntan en 0.5: D ya no sabe qué es real
# (el equilibrio teórico del juego). Media móvil de 50 iteraciones para ver la
# tendencia.

media_movil(v, k) = [mean(v[max(1, i - k + 1):i]) for i in eachindex(v)]
dibujar_curvas(["D(real)" => media_movil(hist_gan["D_real"], 50),
                "D(falso)" => media_movil(hist_gan["D_falso"], 50)];
               titulo = "GAN: salida media del discriminador", umbral = 0.5)

# EJERCICIO: cambia el anillo por dos manchas separadas (dos gaussianas). ¿Genera
#            G puntos en las dos, o se queda en una (colapso de modo)?


#============================================================================
6. WORD2VEC: REPRESENTACIONES DE PALABRAS

Skip-gram aprende un vector por palabra tal que palabras que aparecen en
contextos parecidos tienen vectores parecidos. Usamos un corpus artificial,
pequeño pero con estructura: personas de la realeza y del pueblo, de género
masculino y femenino, y algunos animales con su comida.
============================================================================#

## ─── 6.1 El corpus ─────────────────────────────────────────────────────────

Random.seed!(2026)
# (artículo, persona, ¿realeza?, ¿joven?)
personas = [("el", "rey", true, false), ("la", "reina", true, false),
            ("el", "príncipe", true, true), ("la", "princesa", true, true),
            ("el", "hombre", false, false), ("la", "mujer", false, false),
            ("el", "niño", false, true), ("la", "niña", false, true)]
lugar = Dict(true => ["vive en el palacio", "lleva una corona"],          # realeza
             false => ["vive en la aldea", "va al mercado"])             # pueblo
actividad = Dict((true, false) => ["gobierna el reino", "recibe a los nobles"],
                 (true, true) => ["estudia con su tutor", "aprende a bailar"],
                 (false, false) => ["trabaja en el campo", "vende pan"],
                 (false, true) => ["juega en la plaza", "va a la escuela"])
animales = ["el perro come carne", "el gato come pescado", "el perro bebe agua",
            "el gato bebe leche", "el caballo come hierba", "el caballo bebe agua"]

lineas = String[]
for _ in 1:300
    art, quien, realeza, joven = rand(personas)
    adjetivo = (joven ? "pequeñ" : "alt") * (art == "el" ? "o" : "a")   # concordancia de género
    push!(lineas, rand(["$art $quien $(rand(lugar[realeza]))",
                        "$art $quien $(rand(actividad[(realeza, joven)]))",
                        "$art $quien es muy $adjetivo"]))
    push!(lineas, rand(animales))
end
frases = tokenizar.(lineas)
println(length(frases), " frases. Ejemplos: ", join(lineas[1:4], " | "))

## ─── 6.2 Entrenamiento ─────────────────────────────────────────────────────

# Embeddings de 20 dimensiones; contexto = hasta 2 palabras a cada lado.
# La pérdida no llega a 0 (ni debe): el contexto de una palabra no es
# predecible del todo ("el rey ..." puede seguir de muchas formas).
w2v = Word2Vec(frases; dim = 20, ventana = 2, negativas = 5)
println("Vocabulario (", length(w2v.vocabulario), " palabras): ", join(w2v.vocabulario, ", "))
perdidas_w2v = entrenar_skipgram!(w2v, frases; epochs = 100, eta = 0.05, cada = 20)
# EJERCICIO: prueba con ventana = 1. ¿Por qué "perro" y "gato" acaban teniendo
#            casi el mismo vector? (pista: mira sus vecinos inmediatos)
dibujar_curvas(perdidas_w2v; titulo = "Word2Vec (skip-gram)", xlabel = "Época",
               ylabel = "Pérdida media por par")

## ─── 6.3 Palabras parecidas (similitud coseno) ────────────────────────────

for palabra in ["rey", "niña", "perro", "carne"]
    println(rpad(palabra, 8), " → ", join(["$w ($(round(s, digits = 2)))"
                                         for (w, s) in mas_parecidas(w2v, palabra; n = 3)], ", "))
end

## ─── 6.4 Analogías: b - a + c ─────────────────────────────────────────────
# "hombre es a rey como mujer es a ¿?"  →  rey - hombre + mujer

for (a, b, c) in [("hombre", "rey", "mujer"), ("niño", "príncipe", "niña"),
                  ("rey", "reina", "hombre"), ("perro", "carne", "gato")]
    candidatas = ["$w ($(round(s, digits = 2)))" for (w, s) in analogia(w2v, a, b, c; n = 2)]
    println("$a es a $b como $c es a ... ", join(candidatas, ", "))
end

## ─── 6.5 Los embeddings, proyectados en 2D ────────────────────────────────
# Los vectores tienen 20 dimensiones: para verlos los proyectamos sobre sus dos
# direcciones principales (PCA, con la descomposición en valores singulares).

palabras = ["rey", "reina", "príncipe", "princesa", "hombre", "mujer", "niño", "niña",
            "perro", "gato", "caballo", "carne", "pescado", "hierba"]
V = reduce(vcat, [permutedims(vector_palabra(w2v, p)) for p in palabras])
V = V .- mean(V, dims = 1)
P = V * svd(V).V[:, 1:2]
grupo = vcat(fill("realeza", 4), fill("pueblo", 4), fill("animal", 3), fill("comida", 3))
fig = dibujar_puntos(P, grupo; titulo = "Embeddings de Word2Vec (PCA)", xlabel = "PC1", ylabel = "PC2")
# (annotate! es de Plots: escribe el nombre de cada palabra junto a su punto)
annotate!(fig, [(P[i, 1], P[i, 2] + 0.04 * (maximum(P[:, 2]) - minimum(P[:, 2])),
                 text(palabras[i], 8)) for i in eachindex(palabras)])
fig

# EJERCICIO: añade al corpus frases sobre "duque"/"duquesa" y comprueba si
#            caen junto a la realeza y respetan la analogía de género.


#============================================================================
7. LAS PIEZAS DE LOS MODELOS ACTUALES: ATENCIÓN Y DIFUSIÓN

Los Transformers (y los LLM) se basan en la AUTOATENCIÓN: cada token calcula
una consulta, una clave y un valor, y su salida es una media ponderada de los
valores de los tokens a los que "atiende". Los modelos de difusión añaden
ruido a los datos poco a poco y aprenden a quitarlo. Aquí solo calculamos las
dos piezas (no entrenamos ningún modelo): es el código del final del tema.
============================================================================#

## ─── 7.1 Autoatención con máscara causal ───────────────────────────────────

# Softmax de cada FILA de una matriz (restamos el máximo para no desbordar exp)
function softmax_filas(S)
    E = exp.(S .- maximum(S, dims = 2))
    return E ./ sum(E, dims = 2)
end

# Autoatención con máscara causal. X: n×d, una FILA por token.
# WQ, WK, WV: matrices d×dₖ que se aprenden durante el entrenamiento.
function autoatencion(X, WQ, WK, WV; causal = true)
    Q = X * WQ                      # consultas: qué busca cada token
    K = X * WK                      # claves:    qué ofrece cada token
    V = X * WV                      # valores:   qué información aporta
    dk = size(K, 2)
    S = Q * K' ./ sqrt(dk)          # S[i, j]: relevancia del token j para el token i
    if causal                       # el token i solo puede mirar a los tokens j ≤ i
        n = size(S, 1)
        for i in 1:n, j in (i+1):n
            S[i, j] = -Inf
        end
    end
    A = softmax_filas(S)            # pesos de atención: cada fila suma 1
    return A * V, A                 # cada salida es una media ponderada de los valores
end

Random.seed!(1)
n, d, dk = 4, 8, 4                  # 4 tokens, embeddings de dimensión 8
X_tokens = randn(n, d)
WQ, WK, WV = (randn(d, dk) ./ sqrt(d) for _ in 1:3)   # pesos pequeños, como al inicializar
salida, A = autoatencion(X_tokens, WQ, WK, WV)
round.(A, digits = 2)               # triangular inferior (máscara causal); cada fila suma 1

# EJERCICIO: usa como X los embeddings de Word2Vec de la sección 6 para la
#            frase "el rey come carne" (con WQ = WK = WV = matriz identidad).
#            ¿A qué palabras atiende cada una? ¿Por qué?

## ─── 7.2 El proceso de difusión hacia delante ──────────────────────────────

T = 1000
β = range(1e-4, 0.02, length = T)          # varianza del ruido añadido en cada paso
ᾱ = cumprod(1 .- β)                        # ᾱ_t = ∏ (1 - β_s): cuánta señal queda
difundir(x0, t) = sqrt(ᾱ[t]) .* x0 .+ sqrt(1 - ᾱ[t]) .* randn(size(x0)...)

# Un dígito de MNIST (sección 2) tras 1, 100, 250, 500 y 1000 pasos de ruido
digito = X_mnist[1, :]
pasos_ruido = [1, 100, 250, 500, 1000]
dibujar_imagenes(reduce(vcat, [permutedims(clamp.(difundir(digito, t), 0, 1)) for t in pasos_ruido]);
                 titulos = ["t = $t" for t in pasos_ruido])

# Un modelo de difusión entrenaría una red que, a partir de la imagen con
# ruido (y de t), PREDICE EL RUIDO añadido: como el autoencoder de la
# sección 3, pero para todos los niveles de ruido.
