#============================================================================

NN_Generativas.jl — Aprendizaje de representaciones y modelos generativos
(tema "Redes Neuronales Generativas", Temas/Redes_Generativas/index.html)

NO se carga por separado: lo incluye NN.jl DENTRO del módulo NN, así que todo
lo que hay aquí usa directamente las piezas del núcleo (Network, Dense,
forward!, backward!, backward_desde_salida!, step!, fit!, los optimizadores...).

    include("../../IALib/NN.jl")
    using .NN

La idea que recorre todo el fichero: NINGÚN modelo de este fichero necesita
una retropropagación nueva. Todos se construyen con redes `Network` normales y
lo único que cambia es (1) qué se usa como "etiqueta" y (2) de dónde sale el
gradiente con el que empieza la retropropagación:

  · Autoencoder ...... una red normal entrenada con Y = X (la etiqueta de cada
                       ejemplo es él mismo). Se usa `fit!` tal cual.
  · Denoising AE ..... igual, pero la entrada lleva ruido y la etiqueta no.
  · VAE .............. dos redes (codificador y decodificador) unidas por un
                       muestreo z = μ + σ⊙ε. El gradiente atraviesa ese
                       muestreo "a mano" (truco de la reparametrización) y
                       entra en el codificador con `backward_desde_salida!`.
  · GAN .............. dos redes enfrentadas. El gradiente del generador se
                       obtiene ATRAVESANDO el discriminador: `backward!` del
                       discriminador devuelve ∂C/∂(su entrada), que es
                       ∂C/∂(salida del generador).
  · Word2Vec ......... aquí la "red" es tan sencilla (dos tablas de vectores y
                       un producto escalar) que se escribe directamente con sus
                       matrices, para ver la idea sin capas por medio.

CONVENIO (el mismo que el núcleo): FUERA, un ejemplo por FILA; DENTRO, uno por
COLUMNA (`a_columnas`/`a_filas` hacen el cambio), números Float32 (`F`).

NOTA sobre los gradientes que recibe `backward_desde_salida!`: igual que el
`delta` de los costes del núcleo, dA debe ser el gradiente de la pérdida de
CADA ejemplo (una columna por ejemplo) SIN dividir por m: las capas densas ya
dividen por m al calcular dW y db (hacen la media del lote).

CONTENIDO
  1. Autoencoder ......... Autoencoder, codificar, decodificar, reconstruir,
                           entrenar_autoencoder!, añadir_ruido, entrenar_denoising!,
                           interpolar
  2. Word2Vec (skip-gram)  Word2Vec, tokenizar, entrenar_skipgram!, vector_palabra,
                           similitud_coseno, mas_parecidas, analogia
  3. GAN ................. GAN, paso_discriminador!, paso_generador!, entrenar_gan!,
                           generar
  4. VAE ................. VAE, perdida_vae, paso_vae!, entrenar_vae!
                           (codificar, decodificar, reconstruir, generar e
                           interpolar también funcionan con un VAE)
============================================================================#

export Autoencoder, codificar, decodificar, reconstruir, entrenar_autoencoder!,
       añadir_ruido, entrenar_denoising!, interpolar,
       Word2Vec, tokenizar, entrenar_skipgram!, vector_palabra, similitud_coseno,
       mas_parecidas, analogia,
       GAN, paso_discriminador!, paso_generador!, entrenar_gan!, generar,
       VAE, perdida_vae, paso_vae!, entrenar_vae!


#============================================================================
1. AUTOENCODER
============================================================================#

"""
    Autoencoder(dims; activacion = relu, salida = sigmoid, cost = quadratic_cost, init = "he")
    Autoencoder(red, cuello)

Un autoencoder es una red normal  x → [codificador] → z → [decodificador] → x̂
que se entrena para que x̂ ≈ x. Se guarda la red completa y el índice `cuello`
de la capa cuya salida es el código z (la última capa del codificador).

Con `dims` (p. ej. `[784, 128, 32, 128, 784]`) el cuello es la capa más
estrecha (aquí la 2ª, 128 → 32) y las activaciones son:
  · `activacion` en las capas ocultas (ReLU por defecto),
  · `lineal` en la capa del cuello (el código puede tomar cualquier valor real,
    lo que da un espacio latente más "libre" para dibujarlo),
  · `salida` en la última capa: sigmoide si los datos están en [0, 1]
    (imágenes), `lineal` si son valores reales cualesquiera (datos normalizados).
El coste por defecto es el cuadrático, C = (1/2m) Σ ‖x - x̂‖², el coste de
reconstrucción del tema.
"""
struct Autoencoder
    red::Network
    cuello::Int      # capa cuya salida es el código z (última del codificador)
end

function Autoencoder(dims::Vector{Int}; activacion::Activation = relu, salida::Activation = sigmoid,
                     cost::Cost = quadratic_cost, init::String = "he")
    dims[1] == dims[end] || error("En un autoencoder la salida debe tener el tamaño de la entrada")
    L = length(dims) - 1                    # número de capas
    cuello = argmin(dims[2:end-1])          # capa con la salida más pequeña
    capas = Capa[]
    for l in 1:L
        act = l == L ? salida : (l == cuello ? lineal : activacion)
        push!(capas, Dense(dims[l], dims[l+1], act; init = init))
    end
    return Autoencoder(Network(capas; cost = cost), cuello)
end

# Las tres "mitades" del autoencoder no son redes nuevas: son RANGOS de capas
# de la misma red, que `forward!(red, X, rango)` recorre.
"""
    capas_codificador(ae::Autoencoder) -> rango

El rango de capas de la red del autoencoder que forman el CODIFICADOR (de la
entrada al cuello, cuya salida es el código z). No es una red nueva: se usa
con `forward!(ae.red, X, capas_codificador(ae))`.
"""
capas_codificador(ae::Autoencoder) = 1:ae.cuello
"""
    capas_decodificador(ae::Autoencoder) -> rango

El rango de capas de la red del autoencoder que forman el DECODIFICADOR (del
código z a la reconstrucción x̂). Se usa con
`forward!(ae.red, Z, capas_decodificador(ae))`, p. ej. para generar a partir
de un código elegido a mano.
"""
capas_decodificador(ae::Autoencoder) = ae.cuello+1:length(ae.red.capas)

"""
    codificar(ae, X) -> Z

Código (representación latente) z = g(x) de cada ejemplo (fila) de X: la salida
de la capa del cuello. Devuelve una matriz con un código por fila.
"""
codificar(ae::Autoencoder, X) = a_filas(forward!(ae.red, a_columnas(X), capas_codificador(ae)))

"""
    decodificar(ae, Z) -> X̂

Pasa cada código (fila de Z) por el decodificador h: devuelve x̂ = h(z) por filas.
Sirve para "generar" a partir de códigos inventados (con las limitaciones que
explica el tema: el espacio latente de un AE normal tiene huecos).
"""
decodificar(ae::Autoencoder, Z) = a_filas(forward!(ae.red, a_columnas(Z), capas_decodificador(ae)))

"""
    reconstruir(ae, X) -> X̂

Reconstrucción x̂ = h(g(x)) de cada ejemplo: la red completa.
"""
reconstruir(ae::Autoencoder, X) = a_filas(forward!(ae.red, a_columnas(X)))

"""
    entrenar_autoencoder!(ae, X; epochs = 20, batch_size = 32,
                          optimizer = Adam(eta = 0.001), verbose = true, cada = 1) -> pérdidas

Entrena el autoencoder: es `fit!` con la propia entrada como etiqueta (Y = X).
Se llama a `fit!` época a época para poder mostrar solo el coste de
reconstrucción (el "acierto" que mide fit! no tiene sentido aquí). Devuelve el
coste de cada época.
"""
function entrenar_autoencoder!(ae::Autoencoder, X; epochs::Int = 20, batch_size::Int = 32,
                               optimizer::Optimizer = Adam(eta = 0.001),
                               verbose::Bool = true, cada::Int = 1)
    perdidas = F[]
    for epoca in 1:epochs
        h = fit!(ae.red, X, X; epochs = 1, batch_size = batch_size,
                 optimizer = optimizer, verbose = false)        # ← la etiqueta es X
        push!(perdidas, h["loss"][1])
        (verbose && (epoca % cada == 0 || epoca == epochs)) &&
            @printf("Época %d/%d - coste de reconstrucción: %.4f\n", epoca, epochs, perdidas[end])
    end
    return perdidas
end

"""
    añadir_ruido(X, nivel; limites = nothing)

Copia de X con ruido gaussiano de desviación `nivel` en cada valor:
x̃ = x + nivel·ε, con ε ~ N(0, 1). Con `limites = (0, 1)` se recortan los
valores a ese intervalo (útil con imágenes).
"""
function añadir_ruido(X, nivel::Real; limites = nothing)
    Xr = X .+ nivel .* randn(size(X))
    return limites === nothing ? Xr : clamp.(Xr, limites[1], limites[2])
end

"""
    entrenar_denoising!(ae, X; nivel = 0.3, limites = nothing, epochs = 20, ...) -> pérdidas

Autoencoder con eliminación de ruido (denoising): la ENTRADA es una versión
ruidosa x̃ de cada ejemplo y la ETIQUETA es el ejemplo limpio x. Así la red no
puede limitarse a copiar la entrada: tiene que aprender cómo son los datos
"de verdad" para quitar el ruido. En cada época se genera un ruido NUEVO (si
siempre fuese el mismo, la red podría aprenderse ese ruido concreto).
Los demás argumentos son los de `entrenar_autoencoder!`. La pérdida que se
devuelve es la de reconstruir x a partir de x̃.
"""
function entrenar_denoising!(ae::Autoencoder, X; nivel::Real = 0.3, limites = nothing,
                             epochs::Int = 20, batch_size::Int = 32,
                             optimizer::Optimizer = Adam(eta = 0.001),
                             verbose::Bool = true, cada::Int = 1)
    perdidas = F[]
    for epoca in 1:epochs
        X_ruido = añadir_ruido(X, nivel; limites = limites)     # entrada con ruido...
        h = fit!(ae.red, X_ruido, X; epochs = 1, batch_size = batch_size,
                 optimizer = optimizer, verbose = false)        # ...etiqueta limpia
        push!(perdidas, h["loss"][1])
        (verbose && (epoca % cada == 0 || epoca == epochs)) &&
            @printf("Época %d/%d - coste de reconstrucción (desde la entrada con ruido): %.4f\n",
                    epoca, epochs, perdidas[end])
    end
    return perdidas
end


#============================================================================
2. WORD2VEC (skip-gram con muestreo negativo)
============================================================================#

#=
IDEA. Queremos un vector (embedding) por palabra de forma que palabras que
aparecen en contextos parecidos tengan vectores parecidos. Skip-gram plantea
una tarea "de mentira": dada una palabra central c, predecir las palabras o que
aparecen a su alrededor (a distancia ≤ ventana).

Cada palabra w tiene DOS vectores:
  · E[:, w] su vector cuando hace de palabra CENTRAL (estos son los embeddings
    que nos quedamos al final),
  · C[:, w] su vector cuando hace de CONTEXTO.
La "red" es: puntuación s = C[:, o] ⋅ E[:, c] y probabilidad σ(s) de que o
aparezca de verdad junto a c.

MUESTREO NEGATIVO. En lugar de un softmax sobre todo el vocabulario, cada par
real (c, o) se acompaña de K palabras n₁…n_K tomadas al azar (casi nunca
serán contexto real de c) y se minimiza
      ℓ = -log σ(C_o⋅E_c) - Σₖ log σ(-C_nₖ⋅E_c)
(regresión logística: el par real con etiqueta 1, los inventados con etiqueta 0).
Sus derivadas son muy sencillas (σ'(s) = σ(s)(1-σ(s)) se simplifica, como en
la entropía cruzada):
      ∂ℓ/∂E_c   = (σ(s_o) - 1)·C_o + Σₖ σ(s_nₖ)·C_nₖ
      ∂ℓ/∂C_o   = (σ(s_o) - 1)·E_c
      ∂ℓ/∂C_nₖ  = σ(s_nₖ)·E_c
y se actualiza con descenso del gradiente, par a par (SGD puro).
(El Word2Vec original elige las palabras negativas con probabilidad
proporcional a frecuencia^(3/4); aquí, por sencillez, al azar uniformemente.)
=#

"""
    Word2Vec(frases; dim = 10, ventana = 2, negativas = 5)

Modelo skip-gram. `frases` es un vector de frases y cada frase un vector de
palabras (p. ej. `tokenizar.(lineas_de_texto)`); el vocabulario se construye a
partir de ellas. Los contextos no cruzan de una frase a otra.
  · `dim`: dimensión de los embeddings.
  · `ventana`: distancia máxima entre la palabra central y su contexto.
  · `negativas`: número K de palabras negativas por cada par real.
"""
mutable struct Word2Vec
    vocabulario::Vector{String}      # palabra de cada índice
    indice::Dict{String, Int}        # índice de cada palabra
    E::Matrix{F}                     # dim × V: vectores como palabra CENTRAL (los embeddings)
    C::Matrix{F}                     # dim × V: vectores como CONTEXTO
    ventana::Int
    negativas::Int
end

function Word2Vec(frases::AbstractVector; dim::Int = 10, ventana::Int = 2, negativas::Int = 5)
    vocabulario = sort(unique(reduce(vcat, frases)))
    indice = Dict(w => i for (i, w) in enumerate(vocabulario))
    V = length(vocabulario)
    E = (rand(F, dim, V) .- F(0.5)) ./ dim       # pequeños y al azar
    C = zeros(F, dim, V)                          # (como en el Word2Vec original)
    return Word2Vec(vocabulario, indice, E, C, ventana, negativas)
end

"""
    tokenizar(texto) -> Vector{String}

Separa un texto en palabras en minúsculas (se queda solo con las letras).
"""
tokenizar(texto::AbstractString) =
    [String(p) for p in split(lowercase(texto), c -> !isletter(c)) if !isempty(p)]

"""
    entrenar_skipgram!(w2v, frases; epochs = 50, eta = 0.05, verbose = true, cada = 10) -> pérdidas

Recorre todas las frases (en orden aleatorio) y, para cada palabra central c y
cada palabra o de su ventana, da un paso de descenso del gradiente sobre la
pérdida ℓ con muestreo negativo (ver la explicación de arriba). Devuelve la
pérdida media por par en cada época.
"""
function entrenar_skipgram!(w2v::Word2Vec, frases::AbstractVector; epochs::Int = 50,
                            eta::Real = 0.05, verbose::Bool = true, cada::Int = 10)
    η = F(eta)
    V = length(w2v.vocabulario)
    perdidas = F[]
    for epoca in 1:epochs
        total, n_pares = 0.0, 0
        for f in randperm(length(frases))
            palabras = [w2v.indice[w] for w in frases[f]]
            for i in eachindex(palabras), j in max(1, i - w2v.ventana):min(length(palabras), i + w2v.ventana)
                j == i && continue
                c, o = palabras[i], palabras[j]           # palabra central y de contexto
                Ec = w2v.E[:, c]                          # (copia: E se modifica al final)
                gE = zeros(F, length(Ec))                 # acumula ∂ℓ/∂E_c

                # Par real (c, o), etiqueta 1:  ℓ₊ = -log σ(s)
                s = dot(w2v.C[:, o], Ec)
                g = sigma(s) - 1                          # ∂ℓ₊/∂s
                gE .+= g .* w2v.C[:, o]
                w2v.C[:, o] .-= η .* g .* Ec
                total -= log(sigma(s) + F(1e-8))

                # K pares inventados (c, n), etiqueta 0:  ℓ₋ = -log σ(-s)
                for _ in 1:w2v.negativas
                    n = rand(1:V)
                    (n == o || n == c) && continue
                    s = dot(w2v.C[:, n], Ec)
                    g = sigma(s)                          # ∂ℓ₋/∂s
                    gE .+= g .* w2v.C[:, n]
                    w2v.C[:, n] .-= η .* g .* Ec
                    total -= log(1 - sigma(s) + F(1e-8))
                end

                w2v.E[:, c] .-= η .* gE                   # actualización de la palabra central
                n_pares += 1
            end
        end
        push!(perdidas, F(total / max(n_pares, 1)))
        (verbose && (epoca % cada == 0 || epoca == epochs)) &&
            @printf("Época %d/%d - pérdida media por par: %.4f\n", epoca, epochs, perdidas[end])
    end
    return perdidas
end

"Embedding (vector como palabra central) de `palabra`."
vector_palabra(w2v::Word2Vec, palabra::AbstractString) = w2v.E[:, w2v.indice[palabra]]

"""
    similitud_coseno(u, v)

cos(u, v) = u⋅v / (‖u‖ ‖v‖): 1 si apuntan en la misma dirección, 0 si son
perpendiculares, -1 si son opuestos. No depende de la longitud de los vectores.
"""
similitud_coseno(u, v) = dot(u, v) / (norm(u) * norm(v) + F(1e-8))

# Las n palabras (salvo las de `excluir`) cuyo embedding es más parecido a v
"""
    mas_cercanas(w2v::Word2Vec, v, n, excluir) -> [(palabra, similitud), ...]

Las `n` palabras del vocabulario (salvo las de `excluir`) cuyo embedding tiene
mayor similitud coseno con el vector `v`, de más a menos parecida. La usan
`mas_parecidas` y `analogia`.
"""
function mas_cercanas(w2v::Word2Vec, v, n::Int, excluir)
    candidatas = [(w, similitud_coseno(v, vector_palabra(w2v, w)))
                  for w in w2v.vocabulario if !(w in excluir)]
    sort!(candidatas, by = last, rev = true)
    return candidatas[1:min(n, length(candidatas))]
end

"""
    mas_parecidas(w2v, palabra; n = 5) -> [(palabra, similitud), ...]

Las n palabras del vocabulario con mayor similitud coseno con `palabra`.
"""
mas_parecidas(w2v::Word2Vec, palabra::AbstractString; n::Int = 5) =
    mas_cercanas(w2v, vector_palabra(w2v, palabra), n, [palabra])

"""
    analogia(w2v, a, b, c; n = 1) -> [(palabra, similitud), ...]

"a es a b como c es a ¿?": busca las palabras más parecidas al vector
b - a + c (p. ej. hombre → rey, mujer → ¿? con rey - hombre + mujer ≈ reina).
"""
function analogia(w2v::Word2Vec, a::AbstractString, b::AbstractString, c::AbstractString; n::Int = 1)
    v = vector_palabra(w2v, b) .- vector_palabra(w2v, a) .+ vector_palabra(w2v, c)
    return mas_cercanas(w2v, v, n, [a, b, c])
end


#============================================================================
3. GAN (Generative Adversarial Network)
============================================================================#

"""
    GAN(generador, discriminador, dim_latente)

Dos redes `Network` normales que juegan un juego de suma nula:
  · generador G:     z (ruido, dim_latente) → x̂ = G(z) (un dato inventado),
  · discriminador D: x → D(x) ∈ (0, 1), probabilidad de que x sea REAL. Debe
    terminar en una neurona sigmoide con coste `cross_entropy`.
El juego es  min_G max_D  E[log D(x)] + E[log(1 - D(G(z)))].
"""
struct GAN
    generador::Network
    discriminador::Network
    dim_latente::Int
end

# Ruido de entrada del generador: un vector N(0, I) por columna
"""
    ruido_latente(gan::GAN, m) -> matriz (dim_latente × m)

`m` vectores de ruido z ~ N(0, I) (uno por columna), la entrada del generador:
cada uno se convierte en un dato inventado G(z).
"""
ruido_latente(gan::GAN, m::Int) = randn(F, gan.dim_latente, m)

"""
    paso_discriminador!(gan, X_real, opt_D) -> (D(reales) medio, D(falsos) medio)

Un paso de entrenamiento de D (X_real: un ejemplo por COLUMNA). D es un
clasificador binario normal: los ejemplos reales con etiqueta 1 y los que
fabrica G con etiqueta 0. Minimizar su entropía cruzada es MAXIMIZAR
log D(x) + log(1 - D(G(z))), la parte del juego que le toca a D.
Solo se actualiza D (G se usa, pero no se toca).
"""
function paso_discriminador!(gan::GAN, X_real::AbstractMatrix, opt_D::Optimizer)
    m = size(X_real, 2)
    X_falso = forward!(gan.generador, ruido_latente(gan, m))
    X = hcat(X_real, X_falso)                          # un lote con los dos tipos
    Y = hcat(ones(F, 1, m), zeros(F, 1, m))            # 1 = real, 0 = falso
    A = forward!(gan.discriminador, X)
    backward!(gan.discriminador, Y)                    # gradientes de D (su coste)
    step!(opt_D, gan.discriminador)
    return sum(A[1:m]) / m, sum(A[m+1:end]) / m
end

"""
    paso_generador!(gan, m, opt_G) -> D(falsos) medio

Un paso de entrenamiento de G con m muestras. G quiere que D se equivoque,
es decir, que D(G(z)) sea 1. Se usa la versión "no saturante" del juego:
en lugar de minimizar log(1 - D(G(z))) (cuyo gradiente es casi nulo al
principio, cuando D rechaza fácilmente las falsificaciones) se minimiza
-log D(G(z)), que es la entropía cruzada de D con etiqueta 1.

El gradiente llega a G ATRAVESANDO D (regla de la cadena):
  1. forward: z → G → x̂ → D → D(x̂)
  2. `backward!(D, 1)` calcula ∂C/∂x̂ (y, de paso, gradientes de D, que NO
     se usan: D no se actualiza en este paso),
  3. `backward_desde_salida!(G, ∂C/∂x̂)` continúa la retropropagación dentro
     de G hasta sus parámetros,
  4. solo se actualiza G.
"""
function paso_generador!(gan::GAN, m::Int, opt_G::Optimizer)
    X_falso = forward!(gan.generador, ruido_latente(gan, m))      # 1. x̂ = G(z)
    A = forward!(gan.discriminador, X_falso)                      #    D(x̂)
    dX = backward!(gan.discriminador, ones(F, 1, m))              # 2. ∂C/∂x̂ (etiqueta "real")
    backward_desde_salida!(gan.generador, dX)                     # 3. gradientes de G
    step!(opt_G, gan.generador)                                   # 4. solo se mueve G
    return sum(A) / m
end

"""
    entrenar_gan!(gan, X; iteraciones = 2000, batch_size = 64, k = 1,
                  opt_G = Adam(eta = 0.001, beta1 = 0.5), opt_D = Adam(eta = 0.001, beta1 = 0.5),
                  verbose = true, cada = 500) -> historial

Entrenamiento alterno: en cada iteración, `k` pasos de D (cada uno con un lote
de ejemplos reales de X, uno por FILA) y un paso de G. Devuelve un diccionario
con la evolución de "D_real" y "D_falso" (salida media de D sobre ejemplos
reales y falsos). En el equilibrio ideal, las dos valen 0.5: D ya no distingue.
(beta1 = 0.5 en Adam es la elección habitual para GAN: menos inercia, porque
el "terreno" de cada red cambia constantemente al moverse la otra.)
"""
function entrenar_gan!(gan::GAN, X; iteraciones::Int = 2000, batch_size::Int = 64, k::Int = 1,
                       opt_G::Optimizer = Adam(eta = 0.001, beta1 = 0.5),
                       opt_D::Optimizer = Adam(eta = 0.001, beta1 = 0.5),
                       verbose::Bool = true, cada::Int = 500)
    Xc = a_columnas(X)
    n = n_ejemplos(Xc)
    historial = Dict("D_real" => F[], "D_falso" => F[])
    for it in 1:iteraciones
        d_real, d_falso = F(0), F(0)
        for _ in 1:k
            lote = Xc[:, rand(1:n, batch_size)]
            d_real, d_falso = paso_discriminador!(gan, lote, opt_D)
        end
        paso_generador!(gan, batch_size, opt_G)
        push!(historial["D_real"], d_real)
        push!(historial["D_falso"], d_falso)
        (verbose && (it % cada == 0 || it == iteraciones)) &&
            @printf("Iteración %d/%d - D(real) = %.3f - D(falso) = %.3f\n", it, iteraciones, d_real, d_falso)
    end
    return historial
end

"""
    generar(gan, n) -> matriz n × d

n datos nuevos (uno por fila): G(z) con z ~ N(0, I).
"""
generar(gan::GAN, n::Int) = a_filas(forward!(gan.generador, ruido_latente(gan, n)))


#============================================================================
4. VAE (Variational Autoencoder)
============================================================================#

"""
    VAE(n_entrada, ocultas, dim_latente; activacion = relu, reconstruccion = cross_entropy)
    VAE(codificador, decodificador, dim_latente)

Autoencoder variacional, con dos redes `Network`:
  · codificador: x → [μ; log σ²]  (2·dim_latente salidas, la última capa
    LINEAL: μ y log σ² pueden ser cualquier número real; se usa log σ² y no σ
    porque así no hay que obligar a que sea positivo),
  · decodificador: z → x̂  (salida sigmoide, para datos en [0, 1]).
Entre ambas, el muestreo con reparametrización z = μ + σ ⊙ ε, ε ~ N(0, I).

El COSTE del decodificador es el término de reconstrucción, -log p(x|z):
  · `cross_entropy` (por defecto): datos en [0, 1] vistos como probabilidades
    (verosimilitud de Bernoulli), lo habitual con imágenes;
  · `quadratic_cost`: ½‖x - x̂‖², el error cuadrático del autoencoder
    (verosimilitud gaussiana).
"""
struct VAE
    codificador::Network      # x → [μ; log σ²]
    decodificador::Network    # z → x̂
    dim_latente::Int
end

function VAE(n_entrada::Int, ocultas::Vector{Int}, k::Int; activacion::Activation = relu,
             reconstruccion::Cost = cross_entropy)
    dims_cod = vcat(n_entrada, ocultas, 2k)
    dims_dec = vcat(k, reverse(ocultas), n_entrada)
    cod = Network(dims_cod, vcat(fill(activacion, length(ocultas)), lineal); init = "he")
    dec = Network(dims_dec, vcat(fill(activacion, length(ocultas)), sigmoid); init = "he",
                  cost = reconstruccion)
    return VAE(cod, dec, k)
end

# μ y log σ² (cada uno k × m) a partir de la salida del codificador (2k × m)
"""
    separar_mu_logvar(vae::VAE, H) -> (μ, logσ²)

Separa la salida `H` del codificador del VAE (2k × m) en las dos mitades que
describen la distribución gaussiana de cada código: las medias μ (las k
primeras filas) y los logaritmos de las varianzas log σ² (las k últimas).
"""
function separar_mu_logvar(vae::VAE, H::AbstractMatrix)
    k = vae.dim_latente
    return H[1:k, :], H[k+1:2k, :]
end

"""
    perdida_vae(vae, X, ε; beta = 1) -> (coste, reconstrucción, KL)

Coste del VAE para el lote X (un ejemplo por COLUMNA) con el ruido ε (k × m)
fijado de antemano (así el cálculo es determinista y se puede comprobar el
gradiente numéricamente). Es MENOS el ELBO, medio por ejemplo:
    coste = -ELBO = E[-log p(x|z)] + β · D_KL(q(z|x) ‖ N(0, I))
con
    D_KL = -½ Σᵢ (1 + log σᵢ² - μᵢ² - σᵢ²)
`beta = 1` es el VAE estándar (β-VAE con otro valor).
"""
function perdida_vae(vae::VAE, X::AbstractMatrix, ε::AbstractMatrix; beta::Real = 1)
    m = size(X, 2)
    μ, logσ² = separar_mu_logvar(vae, forward!(vae.codificador, X))
    Z = μ .+ exp.(logσ² ./ 2) .* ε
    reconstruccion = vae.decodificador.cost.f(forward!(vae.decodificador, Z), X)
    kl = -F(0.5) * sum(1 .+ logσ² .- μ .^ 2 .- exp.(logσ²)) / m
    return reconstruccion + F(beta) * kl, reconstruccion, kl
end

"""
    paso_vae!(vae, X, opt_cod, opt_dec; beta = 1) -> (coste, reconstrucción, KL)

Un paso de entrenamiento con el lote X (un ejemplo por COLUMNA). La
retropropagación atraviesa el muestreo gracias a la REPARAMETRIZACIÓN: el azar
está en ε, que no depende de ningún parámetro, y z = μ + σ⊙ε es una función
derivable de μ y de log σ².

Hacia delante:
  1. [μ; log σ²] = codificador(x)
  2. ε ~ N(0, I),   σ = exp(½ log σ²),   z = μ + σ ⊙ ε
  3. x̂ = decodificador(z)
  4. coste = reconstrucción(x̂, x) + β·KL(μ, log σ²)

Hacia atrás (por ejemplo, sin dividir por m: las capas hacen la media):
  5. Decodificador: es una red normal cuya "etiqueta" es x, así que
     `backward!(decodificador, x)` deja sus gradientes y devuelve ∂rec/∂z.
  6. Reparametrización (regla de la cadena por z = μ + σ⊙ε):
        ∂z/∂μ = 1                 ⇒  ∂rec/∂μ     = ∂rec/∂z
        ∂z/∂log σ² = ½ σ ⊙ ε      ⇒  ∂rec/∂log σ² = ∂rec/∂z ⊙ ½ σ ⊙ ε
  7. KL = -½ Σ (1 + log σ² - μ² - exp(log σ²)) se deriva directamente:
        ∂KL/∂μ     = μ
        ∂KL/∂log σ² = ½ (σ² - 1)
     (empuja μ → 0 y σ² → 1: hacia la distribución a priori N(0, I)).
  8. Se juntan: ∂C/∂μ = ∂rec/∂μ + β μ,  ∂C/∂log σ² = ∂rec/∂log σ² + β ½(σ² - 1),
     y `backward_desde_salida!(codificador, [∂C/∂μ; ∂C/∂log σ²])` deja los
     gradientes del codificador.
  9. Se actualizan las dos redes, cada una con su optimizador.
`ε` permite fijar el ruido (para comprobar el gradiente frente a `perdida_vae`,
usando por ejemplo `SGD(0)`, que no cambia los parámetros).
"""
function paso_vae!(vae::VAE, X::AbstractMatrix, opt_cod::Optimizer, opt_dec::Optimizer;
                   beta::Real = 1, ε = nothing)
    β = F(beta)
    m = size(X, 2)
    # --- Hacia delante ---
    μ, logσ² = separar_mu_logvar(vae, forward!(vae.codificador, X))   # 1.
    ε = ε === nothing ? randn(F, size(μ)) : ε                          # 2. (o el ε dado)
    σ = exp.(logσ² ./ 2)
    Z = μ .+ σ .* ε
    X̂ = forward!(vae.decodificador, Z)                                 # 3.
    reconstruccion = vae.decodificador.cost.f(X̂, X)                   # 4.
    kl = -F(0.5) * sum(1 .+ logσ² .- μ .^ 2 .- σ .^ 2) / m
    # --- Hacia atrás ---
    dZ = backward!(vae.decodificador, X)                               # 5. ∂rec/∂z
    dμ = dZ                                                            # 6.
    dlogσ² = dZ .* (F(0.5) .* σ .* ε)
    dμ = dμ .+ β .* μ                                                  # 7-8. + β ∂KL
    dlogσ² = dlogσ² .+ β .* F(0.5) .* (σ .^ 2 .- 1)
    backward_desde_salida!(vae.codificador, vcat(dμ, dlogσ²))          # 8.
    step!(opt_cod, vae.codificador)                                    # 9.
    step!(opt_dec, vae.decodificador)
    return reconstruccion + β * kl, reconstruccion, kl
end

"""
    entrenar_vae!(vae, X; epochs = 20, batch_size = 64, optimizer = Adam(eta = 0.001),
                  beta = 1, verbose = true, cada = 1) -> historial

Entrena el VAE por mini-lotes (X: un ejemplo por FILA). `optimizer` es el
modelo de optimizador: se hace una copia para cada red. Devuelve un
diccionario con la evolución por época (media de los lotes) de "coste"
(= -ELBO), "reconstruccion" y "kl".
"""
function entrenar_vae!(vae::VAE, X; epochs::Int = 20, batch_size::Int = 64,
                       optimizer::Optimizer = Adam(eta = 0.001), beta::Real = 1,
                       verbose::Bool = true, cada::Int = 1)
    Xc = a_columnas(X)
    n = n_ejemplos(Xc)
    opt_cod, opt_dec = deepcopy(optimizer), deepcopy(optimizer)
    historial = Dict("coste" => F[], "reconstruccion" => F[], "kl" => F[])
    for epoca in 1:epochs
        suma = zeros(3)
        n_lotes = 0
        perm = randperm(n)
        for k in 1:batch_size:n
            idx = perm[k:min(k + batch_size - 1, n)]
            suma .+= paso_vae!(vae, Xc[:, idx], opt_cod, opt_dec; beta = beta)
            n_lotes += 1
        end
        coste, rec, kl = suma ./ n_lotes
        push!(historial["coste"], coste)
        push!(historial["reconstruccion"], rec)
        push!(historial["kl"], kl)
        (verbose && (epoca % cada == 0 || epoca == epochs)) &&
            @printf("Época %d/%d - coste (-ELBO): %.3f = reconstrucción %.3f + KL %.3f\n",
                    epoca, epochs, coste, rec, kl)
    end
    return historial
end

"""
    codificar(vae, X) -> μ

Código de cada ejemplo (fila de X): la MEDIA μ(x) de su distribución q(z|x)
(el punto más probable; para dibujar el espacio latente).
"""
codificar(vae::VAE, X) = a_filas(separar_mu_logvar(vae, forward!(vae.codificador, a_columnas(X)))[1])

"Decodifica cada código (fila de Z): x̂ = decodificador(z)."
decodificar(vae::VAE, Z) = a_filas(forward!(vae.decodificador, a_columnas(Z)))

"Reconstrucción de cada ejemplo: decodificar(codificar(x)), sin muestrear."
reconstruir(vae::VAE, X) = decodificar(vae, codificar(vae, X))

"""
    generar(vae, n) -> matriz n × d

n datos nuevos: se muestrea z ~ N(0, I) (la distribución a priori, a la que la
KL ha acercado el espacio latente) y se decodifica.
"""
generar(vae::VAE, n::Int) = decodificar(vae, randn(F, n, vae.dim_latente))

"""
    interpolar(modelo, x_a, x_b; pasos = 8) -> matriz pasos × d

Recorre en línea recta el espacio latente entre los códigos de x_a y x_b
(vectores) y decodifica cada punto intermedio:
    z(t) = (1 - t)·z_a + t·z_b,   t = 0, …, 1
Funciona con un `Autoencoder` o con un `VAE` (en este, el camino pasa por
zonas "pobladas" del espacio latente y las imágenes intermedias tienen sentido).
"""
function interpolar(modelo::Union{Autoencoder, VAE}, x_a::AbstractVector, x_b::AbstractVector;
                    pasos::Int = 8)
    z_a = vec(codificar(modelo, permutedims(x_a)))
    z_b = vec(codificar(modelo, permutedims(x_b)))
    Z = reduce(vcat, [permutedims((1 - t) .* z_a .+ t .* z_b) for t in range(0, 1, length = pasos)])
    return decodificar(modelo, Z)
end
