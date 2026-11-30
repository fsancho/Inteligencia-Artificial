#============================================================================

Ejemplos_Transformer.jl — LA ATENCIÓN Y UN TRANSFORMER PEQUEÑO

Complemento práctico del tema "Transformers" (Temas/Transformers/index.html).
Usa la librería de redes neuronales NN.jl (que incluye NN_Transformer.jl) y los
dibujos de Vis.jl.

CÓMO USARLO EN VS CODE (extensión Julia):
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Ejecuta las celdas EN ORDEN: algunas reutilizan variables anteriores.
  - Lee el comentario ANTES de ejecutar cada celda e intenta prever la salida.
    Luego compara con la salida real.
  - Las líneas marcadas con `# EJERCICIO` son preguntas para pensar o para
    ampliar el código.
  - Todo el fichero tarda menos de un minuto (lo más lento: la sección 5, que
    entrena un modelo de lenguaje pequeño desde cero).

CORRESPONDENCIA ENTRE LA NOTACIÓN DEL TEMA Y EL CÓDIGO

  Teoría                               Código
  ───────────────────────────────────  ──────────────────────────────────────
  secuencia de T fichas, d × T         matriz con una COLUMNA por posición
  ficha one-hot                        onehot_indices(fichas, V)
  embeddings                           la primera capa, Dense(V, d, lineal)
  vector de posición                   Posicion(d, T_max)
  Q = W_Q X, K = W_K X, V = W_V X      Atencion(d, d_k): campos W_Q, W_K, W_V
  pesos de atención a_ij               pesos_atencion(red, X) (fila i: quién mira)
  atención multicabeza                 MultiCabeza(d, h)
  X ← X + f(X)                         Residual([...])
  normalización de capa                Norma(d)
  el Transformer                       transformer(V; d, cabezas, bloques, T_max)
  modelo de lenguaje: p(siguiente)     probabilidades_siguiente(red, v, texto)
  generar con temperatura              generar_texto(red, v, inicio, n; temperatura)

ÍNDICE
  0. Preparación
  1. Una cabeza de atención
  2. Comprobar la retropropagación
  3. Ver la atención: invertir (y copiar) una secuencia
  4. El Transformer del libro (pesos ya entrenados)
  5. Entrenar un modelo de lenguaje pequeño desde cero
  6. Ejercicios propuestos
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/NN.jl")    # redes neuronales (con NN_Transformer.jl)
using .NN
include("../../IALib/Vis.jl")   # dibujos (carga también Plots)
using Random, Serialization


#============================================================================
1. UNA CABEZA DE ATENCIÓN

Una secuencia es una matriz d × T, con una columna por posición. La cabeza
calcula consultas, claves y valores (Q = W_Q·X, ...), y cada posición i hace
la media de los valores de las posiciones j ≤ i, ponderada por lo bien que
encaja su consulta con cada clave (softmax de q_i · k_j / √d_k).
============================================================================#

## ─── 1.1 Los pesos antes de entrenar ────────────────────────────────────

Random.seed!(1)
cabeza = Atencion(8, 4)                  # d = 8, d_k = 4, causal
X = randn(Float32, 8, 6)                 # 6 posiciones
Y = forward!(cabeza, X)
A = permutedims(cabeza.P)                # fila i: cuánto mira la posición i a cada j
display(round.(A, digits = 2))
println("Cada fila suma: ", round.(sum(A, dims = 2), digits = 3))
# Triangular inferior: la posición i no mira el futuro. Con pesos al azar, el
# reparto es casi uniforme entre las posiciones permitidas.

## ─── 1.2 Sin máscara causal ─────────────────────────────────────────────

cabeza_libre = Atencion(8, 4; causal = false)
forward!(cabeza_libre, X)
display(round.(permutedims(cabeza_libre.P), digits = 2))
# EJERCICIO: ¿para qué tarea tendría sentido una atención NO causal? (Piensa en
#            traducir una frase ya escrita entera, o en clasificar un texto.)

## ─── 1.3 ¿Por qué dividir por √d_k? ─────────────────────────────────────

#=
Si las componentes de q y k son números al azar de varianza 1, su producto
escalar tiene varianza d_k: con d_k grande, los valores son grandes y el
softmax se SATURA (casi todo el peso en una posición). Lo comprobamos.
=#
for d_k in (4, 64, 1024)
    q, K = randn(d_k), randn(d_k, 10)
    s = K' * q
    p_sin = exp.(s .- maximum(s)); p_sin ./= sum(p_sin)
    s2 = s ./ sqrt(d_k)
    p_con = exp.(s2 .- maximum(s2)); p_con ./= sum(p_con)
    println("d_k = $d_k: mayor peso sin dividir ", round(maximum(p_sin), digits = 3),
            ", dividiendo por √d_k ", round(maximum(p_con), digits = 3))
end


#============================================================================
2. COMPROBAR LA RETROPROPAGACIÓN

Toda la retropropagación de la atención, la normalización, la posición y las
residuales está escrita a mano: hay que comprobarla con el gradiente numérico.
============================================================================#

## ─── 2.1 Gradiente numérico frente a backward! ──────────────────────────

Random.seed!(2)
V, T = 7, 6
red_pequena = transformer(V; d = 8, cabezas = 2, bloques = 2, T_max = 10, semilla = 2)
fichas = rand(1:V, T + 1)
Xs, Ys = onehot_indices(fichas[1:T], V), onehot_indices(fichas[2:end], V)
for ε in (1e-1, 1e-2, 1e-3, 1e-4)
    print("ε = $ε: ")
    comprobar_gradiente_secuencia(red_pequena, Xs, Ys; epsilon = ε, muestras = 30)
end
# Con Float32 no hay un ε bueno del todo: si es grande, la aproximación de la
# derivada empeora; si es pequeño, el redondeo se come los dígitos. El tema
# explica cómo saber que la retropropagación es correcta (con Float64).


#============================================================================
3. VER LA ATENCIÓN: INVERTIR UNA SECUENCIA

Secuencias de N dígitos, un separador y los mismos dígitos al revés:
"314159|951413". Tras el separador, para escribir el k-ésimo dígito hay que
MIRAR el k-ésimo empezando por el final: la atención debería formar una
diagonal invertida.
============================================================================#

## ─── 3.1 Entrenar (unos segundos) ───────────────────────────────────────

digitos = vocabulario("0123456789|")
N = 6
function secuencia_invertir(rng = Random.default_rng())
    d = rand(rng, '0':'9', N)
    return a_indices(digitos, String(d) * "|" * String(reverse(d)))
end
println(a_texto(digitos, secuencia_invertir()))

red_inv = transformer(length(digitos); d = 32, cabezas = 1, bloques = 1, T_max = 2N, semilla = 1)
entrenar_lenguaje!(red_inv, () -> secuencia_invertir(); T = 2N, pasos = 1500, lote = 16,
                   eta = 0.003, semilla = 1, cada = 250)

## ─── 3.2 Acierto tras el separador ──────────────────────────────────────

"Proporción de dígitos acertados tras el separador, con `n` secuencias nuevas de `generador(rng)`."
function acierto_tras_separador(red, generador; n = 200, semilla = 99)
    rng = MersenneTwister(semilla)
    bien = 0
    for _ in 1:n
        s = generador(rng)
        A = forward!(red, onehot_indices(s[1:end-1], length(digitos)))
        bien += count([argmax(A[:, t]) for t in N+1:2N] .== s[N+2:2N+1])
    end
    return bien / (n * N)
end
println("Acierto al invertir: ", acierto_tras_separador(red_inv, secuencia_invertir))

## ─── 3.3 La atención ────────────────────────────────────────────────────

s = secuencia_invertir(MersenneTwister(5))
_, _, A_inv = pesos_atencion(red_inv, onehot_indices(s[1:end-1], length(digitos)))[1]
dibujar_atencion(A_inv, a_texto(digitos, s[1:end-1]); titulo = "Atención al invertir")

## ─── 3.4 Copiar en lugar de invertir ────────────────────────────────────

# EJERCICIO: antes de ejecutar, dibuja en un papel la matriz de atención que
#            esperas para la tarea de COPIAR ("314159|314159").
function secuencia_copiar(rng = Random.default_rng())
    d = String(rand(rng, '0':'9', N))
    return a_indices(digitos, d * "|" * d)
end
red_copia = transformer(length(digitos); d = 32, cabezas = 1, bloques = 1, T_max = 2N, semilla = 1)
entrenar_lenguaje!(red_copia, () -> secuencia_copiar(); T = 2N, pasos = 1500, lote = 16,
                   eta = 0.003, semilla = 1, cada = 500)
println("Acierto al copiar: ", acierto_tras_separador(red_copia, secuencia_copiar))
s = secuencia_copiar(MersenneTwister(5))
_, _, A_copia = pesos_atencion(red_copia, onehot_indices(s[1:end-1], length(digitos)))[1]
dibujar_atencion(A_copia, a_texto(digitos, s[1:end-1]); titulo = "Atención al copiar")


#============================================================================
4. EL TRANSFORMER DEL LIBRO

Un modelo de lenguaje de CARACTERES entrenado con el texto de este libro
(Julia/Practicas/datasets/texto_libro.txt) por el script
modelos/entrenar_transformer.jl, que guarda sus pesos (unos minutos).
============================================================================#

## ─── 4.1 Cargar el modelo y su historial ────────────────────────────────

texto = read(joinpath(@__DIR__, "..", "datasets", "texto_libro.txt"), String)
v = vocabulario(texto)
println(length(texto), " caracteres; vocabulario de ", length(v), ": ", String(v.fichas))

carpeta_modelos = joinpath(@__DIR__, "..", "modelos")
red_libro = transformer(length(v); d = 64, cabezas = 4, bloques = 3, T_max = 64)
load_weights!(red_libro, joinpath(carpeta_modelos, "transformer_libro.bin"))
historial = open(deserialize, joinpath(carpeta_modelos, "transformer_libro_historial.jls"))
dibujar_curvas(["entrenamiento" => (historial.pasos, historial.perdida),
                "validación" => (historial.pasos, historial.validacion)];
               xlabel = "paso", ylabel = "nats por carácter", titulo = "El Transformer del libro")

## ─── 4.2 Generar con distintas temperaturas ─────────────────────────────

for temperatura in (0.2, 0.6, 1.0, 1.5)
    println("Temperatura $temperatura:\n", generar_texto(red_libro, v, "la red ", 200; temperatura, semilla = 1), "\n")
end
# EJERCICIO: ¿qué pasa con temperatura muy baja (0.05)? ¿Y muy alta (3)?

## ─── 4.3 Qué espera el modelo ───────────────────────────────────────────

for inicio in ("el algoritmo a", "la función de ", "los agentes ", "aprendizaje por refuer")
    mejores = probabilidades_siguiente(red_libro, v, inicio)[1:5]
    println(rpad("«$inicio»", 26), " → ", join(["«$(c == ' ' ? '␣' : c)» $(round(p, digits = 2))" for (c, p) in mejores], "  "))
end

## ─── 4.4 La atención de cada cabeza ─────────────────────────────────────

frase = "la búsqueda en anchura explora"
X_frase = onehot_indices(a_indices(v, frase), length(v))
pesos = pesos_atencion(red_libro, X_frase)
juntar([dibujar_atencion(A, frase; titulo = "bloque $b, cabeza $h") for (b, h, A) in pesos if b == 1]...; columnas = 2)
# EJERCICIO: dibuja también las cabezas de los bloques 2 y 3. ¿Alguna mira
#            siempre la posición anterior? ¿Alguna, el principio de la palabra?


#============================================================================
5. ENTRENAR UN MODELO DE LENGUAJE PEQUEÑO DESDE CERO

Un Transformer más pequeño (d = 32, 2 bloques) entrenado durante 1500 pasos
con el mismo texto (cerca de un minuto). Compara su pérdida y su texto con los
del modelo del libro, entrenado más tiempo y con más parámetros.
============================================================================#

## ─── 5.1 Entrenar ───────────────────────────────────────────────────────

fichas_libro = a_indices(v, texto)
corte = round(Int, 0.9 * length(fichas_libro))
red_corta = transformer(length(v); d = 32, cabezas = 4, bloques = 2, T_max = 32, semilla = 1)
resumen(red_corta)
h_corta = entrenar_lenguaje!(red_corta, fichas_libro[1:corte]; T = 32, pasos = 1500, lote = 16, eta = 0.003,
                             semilla = 1, cada = 250, validacion = fichas_libro[corte+1:end])

## ─── 5.2 Comparar ───────────────────────────────────────────────────────

println("Pequeño, 1500 pasos: ", generar_texto(red_corta, v, "la red ", 200; temperatura = 0.6, semilla = 1))
println("\nEl del libro:        ", generar_texto(red_libro, v, "la red ", 200; temperatura = 0.6, semilla = 1))
# EJERCICIO: ¿qué ha aprendido ya el modelo pequeño (palabras cortas, espacios,
#            terminaciones) y qué no?


#============================================================================
6. EJERCICIOS PROPUESTOS

1. Atención y posición: entrena la red de la sección 3 SIN la capa Posicion
   (quítala de `red_inv.capas` después de crearla). ¿Puede aprender a invertir?
   ¿Por qué? Mira su matriz de atención.

2. Más difícil que invertir: ORDENAR los dígitos ("314159|113459"). ¿Basta un
   bloque con una cabeza? Prueba con más bloques y cabezas y mira la atención.

3. Escala: entrena modelos de lenguaje con d = 16, 32 y 64 (y los mismos pasos)
   y dibuja la pérdida de validación final frente al número de parámetros.

4. Un corpus propio: entrena el modelo con otro texto (los poemas o las letras
   de canciones que quieras, en un fichero de texto). ¿Cuántos caracteres hacen
   falta para que empiece a escribir palabras reales?

5. Compara el modelo del libro con el modelo de Markov de palabras de LLM.jl
   (`ModeloMarkov`, capítulo de Agentes basados en LLM): ¿qué hace mejor cada uno?
============================================================================#
