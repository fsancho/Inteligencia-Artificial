#============================================================================

NN_Transformer.jl — Un Transformer pequeño (tema "Transformers")

NO se carga por separado: lo incluye NN.jl DENTRO del módulo NN, así que usa
directamente las piezas del núcleo (Capa, Dense, Network, forward!, backward!,
step!, Adam, softmax...).

    include("../../IALib/NN.jl")
    using .NN

LA IDEA: un texto es una SECUENCIA de T fichas (aquí, caracteres). Dentro de la
red, la secuencia es una matriz con una COLUMNA POR POSICIÓN (d × T), el mismo
convenio de columnas del núcleo. Por eso casi todo se reutiliza:
  · una capa `Dense` actúa sobre cada columna por separado: sobre una
    secuencia, es una red aplicada a CADA POSICIÓN (la red «posición a
    posición» del Transformer). Y sobre la entrada one-hot (V × T), una `Dense`
    lineal es la tabla de EMBEDDINGS: su columna c es el vector del carácter c;
  · el coste del núcleo hace la media por columnas: aquí, por posiciones.
Lo único nuevo es lo que MEZCLA posiciones, la ATENCIÓN, y tres piezas que la
acompañan en cada bloque: la posición (`Posicion`), la normalización
(`Norma`) y las conexiones residuales (`Residual`).

UN BLOQUE (como en GPT-2: la normalización va antes de cada parte)
    X ← X + MultiCabeza(Norma(X))         (cada posición mira a las anteriores)
    X ← X + Dense(Dense(Norma(X)))        (cada posición se transforma sola)

ENTRENAR UN MODELO DE LENGUAJE: predecir, en cada posición, el carácter
siguiente. La entrada es un trozo del texto (T caracteres) y la salida deseada,
el mismo trozo desplazado una posición. La atención es CAUSAL: la posición i
solo mira las posiciones 1..i, para no ver la respuesta.

CONTENIDO
  1. Capas nuevas ......... Posicion, Norma, Atencion, MultiCabeza, Residual
  2. La red ............... transformer, pesos_atencion
  3. Texto y caracteres ... Vocabulario, vocabulario, a_indices, a_texto, onehot_indices
  4. Entrenamiento ........ entrenar_lenguaje!, por_secuencias!, perdida_lenguaje,
                            comprobar_gradiente_secuencia
  5. Generación ........... probabilidades_siguiente, generar_texto
============================================================================#

export Posicion, Norma, Atencion, MultiCabeza, Residual,
       transformer, pesos_atencion,
       Vocabulario, vocabulario, a_indices, a_texto, onehot_indices,
       entrenar_lenguaje!, por_secuencias!, perdida_lenguaje, comprobar_gradiente_secuencia,
       probabilidades_siguiente, generar_texto


#============================================================================
1. CAPAS NUEVAS (cada una con su forward!, backward! y parametros, como las del núcleo)

Con una secuencia de T posiciones, los gradientes de los parámetros se dividen
por T (la media por posiciones, como `Dense` divide por m), y el gradiente que
se devuelve a la capa anterior, no.
============================================================================#

# ─── Varias secuencias a la vez ───────────────────────────────────────────
# Para entrenar deprisa, entrenar_lenguaje! pasa a la red las secuencias de un
# lote UNA DETRÁS DE OTRA en las columnas de X (d × T·B). Las capas que tratan
# cada posición por separado (Dense, Norma) no notan nada: hacen un solo producto
# de matrices para todas. Solo dos capas necesitan saber dónde empieza cada
# secuencia: Posicion (cada una empieza en la posición 1) y Atencion (una
# posición no puede mirar a otra secuencia). Las dos guardan esa longitud en su
# campo `longitud` (0: todas las columnas son UNA secuencia), que pone por_secuencias!.

"Longitud de cada secuencia: la guardada o, si es 0, todas las columnas."
longitud_secuencia(longitud::Int, n::Int) = longitud == 0 ? n : longitud

"""
    tramos(longitud, n) -> rangos de columnas

Las columnas de cada secuencia cuando llegan `n` columnas con secuencias de
`longitud` posiciones, una detrás de otra (con longitud 0, una sola: 1:n).
"""
function tramos(longitud::Int, n::Int)
    T = longitud_secuencia(longitud, n)
    n % T == 0 || error("$n columnas no son un número entero de secuencias de $T posiciones")
    return [(b - 1) * T + 1 : b * T for b in 1:n ÷ T]
end

"""
    Posicion(d, T_max)

Suma a cada columna de la secuencia (cada posición t) un vector aprendido
`P[:, t]`. Sin ella, la atención no sabría en qué orden van las fichas: mira
los vectores, no su sitio. `T_max` es la longitud máxima de las secuencias.
"""
mutable struct Posicion <: Capa
    P::AbstractMatrix{F}   # d × T_max: un vector por posición
    dP::AbstractMatrix{F}
    longitud::Int          # longitud de cada secuencia si llegan varias seguidas (0: una sola; ver por_secuencias!)
end
Posicion(d::Int, T_max::Int) = Posicion(randn(F, d, T_max) .* F(0.1), zeros(F, d, T_max), 0)

function forward!(c::Posicion, X::AbstractMatrix)
    T = longitud_secuencia(c.longitud, size(X, 2))
    T <= size(c.P, 2) || error("la secuencia tiene $T posiciones y la red admite como mucho $(size(c.P, 2))")
    return X .+ repeat(c.P[:, 1:T], 1, size(X, 2) ÷ T)       # el mismo vector en cada secuencia
end

function backward!(c::Posicion, dA::AbstractMatrix)
    T = longitud_secuencia(c.longitud, size(dA, 2))
    fill!(c.dP, 0)
    for columnas in tramos(c.longitud, size(dA, 2))
        c.dP[:, 1:T] .+= dA[:, columnas]
    end
    c.dP ./= size(dA, 2)                   # la media por posiciones, como las demás capas
    return dA                              # la suma deja pasar el gradiente tal cual
end

parametros(c::Posicion) = [(c.P, c.dP)]
describir(c::Posicion) = @sprintf("Posicion(%d, hasta %d)", size(c.P, 1), size(c.P, 2))

"""
    Norma(d)

Normalización de capa (*layer normalization*): cada COLUMNA (cada posición) se
centra y se escala para que tenga media 0 y varianza 1, y después se multiplica
por γ y se le suma β (aprendidos, uno por componente):
    x̂ = (x - μ) / √(σ² + ε)        y = γ ⊙ x̂ + β
Mantiene los valores en una escala razonable al apilar bloques, lo que hace el
entrenamiento mucho más estable.
"""
mutable struct Norma <: Capa
    γ::Vector{F}
    β::Vector{F}
    dγ::Vector{F}
    dβ::Vector{F}
    X̂::Matrix{F}           # la entrada normalizada del último forward!
    inv_σ::Matrix{F}       # 1/√(σ² + ε) de cada columna (1 × T)
end
Norma(d::Int) = Norma(ones(F, d), zeros(F, d), zeros(F, d), zeros(F, d), zeros(F, 0, 0), zeros(F, 0, 0))

function forward!(c::Norma, X::AbstractMatrix)
    μ  = sum(X, dims = 1) ./ size(X, 1)
    σ² = sum((X .- μ) .^ 2, dims = 1) ./ size(X, 1)
    c.inv_σ = 1 ./ sqrt.(σ² .+ F(1e-5))
    c.X̂ = (X .- μ) .* c.inv_σ
    return c.γ .* c.X̂ .+ c.β
end

# La derivada de la normalización (con x̂ que depende de todas las componentes
# de su columna, a través de μ y σ):
#     dx = (1/d) · inv_σ · (d·dx̂ - Σ dx̂ - x̂ ⊙ Σ(dx̂ ⊙ x̂))      con dx̂ = dy ⊙ γ
function backward!(c::Norma, dA::AbstractMatrix)
    d, T = size(dA)
    c.dγ = vec(sum(dA .* c.X̂, dims = 2)) ./ T
    c.dβ = vec(sum(dA, dims = 2)) ./ T
    dX̂ = dA .* c.γ
    return (c.inv_σ ./ d) .* (d .* dX̂ .- sum(dX̂, dims = 1) .- c.X̂ .* sum(dX̂ .* c.X̂, dims = 1))
end

parametros(c::Norma) = [(c.γ, c.dγ), (c.β, c.dβ)]
describir(c::Norma) = "Norma($(length(c.γ)))"

"""
    Atencion(d, d_k; causal = true)

UNA CABEZA de atención (producto escalar escalado). Con la secuencia X (d × T,
una columna por posición):
    Q = W_Q·X,   K = W_K·X,   V = W_V·X                (d_k × T)
    S = Kᵀ·Q / √d_k            S[j, i] = k_j · q_i: cuánto encaja la posición j con lo que busca la i
    P = softmax de cada columna de S                    (pesos de atención: la columna i suma 1)
    H = V·P                    columna i = Σ_j P[j, i] v_j: la media de los valores, ponderada
    Y = W_O·H                                           (d × T)
Con `causal = true`, la posición i solo puede mirar las posiciones j ≤ i
(se pone S[j, i] = -∞ para j > i antes del softmax). Guarda P del último
forward!: son los pesos que se dibujan (`pesos_atencion`).
Si llegan varias secuencias seguidas (ver `por_secuencias!`), Q, K y V se calculan
para todas a la vez, y la atención, secuencia a secuencia.
"""
mutable struct Atencion <: Capa
    W_Q::AbstractMatrix{F}; W_K::AbstractMatrix{F}; W_V::AbstractMatrix{F}; W_O::AbstractMatrix{F}
    dW_Q::AbstractMatrix{F}; dW_K::AbstractMatrix{F}; dW_V::AbstractMatrix{F}; dW_O::AbstractMatrix{F}
    causal::Bool
    longitud::Int     # longitud de cada secuencia si llegan varias seguidas (0: una sola)
    # lo que guarda el forward! para la retropropagación
    X::AbstractMatrix{F}; Q::AbstractMatrix{F}; K::AbstractMatrix{F}; V::AbstractMatrix{F}
    P::AbstractMatrix{F}; H::AbstractMatrix{F}
end

function Atencion(d::Int, d_k::Int; causal::Bool = true)
    W() = randn(F, d_k, d) .* sqrt(F(1) / d)
    W_O = randn(F, d, d_k) .* sqrt(F(1) / d_k)
    vacia = zeros(F, 0, 0)
    return Atencion(W(), W(), W(), W_O, zeros(F, d_k, d), zeros(F, d_k, d), zeros(F, d_k, d), zeros(F, d, d_k),
                    causal, 0, vacia, vacia, vacia, vacia, vacia, vacia)
end

"""
    atencion_secuencia(Q, K, V, causal) -> (P, H)

La atención de UNA secuencia, con sus consultas, claves y valores (d_k × T):
    S = KᵀQ/√d_k   (con -∞ en las casillas del futuro si es causal)
    P = softmax de cada columna de S      H = V·P
"""
function atencion_secuencia(Q::AbstractMatrix, K::AbstractMatrix, V::AbstractMatrix, causal::Bool)
    d_k, T = size(Q)
    S = (K' * Q) ./ sqrt(F(d_k))                       # S[j, i] = k_j · q_i / √d_k
    if causal
        for i in 1:T, j in i+1:T
            S[j, i] = -Inf32                           # la posición i no ve el futuro
        end
    end
    P = softmax(S)                                     # cada columna suma 1
    return P, V * P                                    # H: medias ponderadas de los valores
end

function forward!(c::Atencion, X::AbstractMatrix)
    c.X = X
    c.Q, c.K, c.V = c.W_Q * X, c.W_K * X, c.W_V * X     # todas las secuencias a la vez
    T = longitud_secuencia(c.longitud, size(X, 2))
    c.P = zeros(F, T, size(X, 2))                      # los pesos de cada secuencia, uno junto a otro
    c.H = zero(c.Q)
    for columnas in tramos(c.longitud, size(X, 2))     # la atención, secuencia a secuencia
        P, H = atencion_secuencia(c.Q[:, columnas], c.K[:, columnas], c.V[:, columnas], c.causal)
        c.P[:, columnas] = P
        c.H[:, columnas] = H
    end
    return c.W_O * c.H
end

"""
    retro_atencion_secuencia(Q, K, V, P, dH) -> (dQ, dK, dV)

La retropropagación de `atencion_secuencia`: deshace H = V·P, el softmax y
S = KᵀQ/√d_k (ver los pasos en el comentario de `backward!`).
"""
function retro_atencion_secuencia(Q::AbstractMatrix, K::AbstractMatrix, V::AbstractMatrix,
                                  P::AbstractMatrix, dH::AbstractMatrix)
    raiz = sqrt(F(size(Q, 1)))
    dV = dH * P'                                       # H = V·P
    dP = V' * dH
    dS = P .* (dP .- sum(P .* dP, dims = 1))           # P = softmax(S), por columnas
    return K * dS ./ raiz, Q * dS' ./ raiz, dV         # S = KᵀQ/√d_k
end

# Retropropagación, de la salida hacia la entrada, deshaciendo cada paso:
#   Y = W_O·H       →  dW_O = dY·Hᵀ,   dH = W_Oᵀ·dY
#   H = V·P         →  dV = dH·Pᵀ,     dP = Vᵀ·dH
#   P = softmax(S)  →  dS = P ⊙ (dP - Σ_j P ⊙ dP)     (por columnas; las casillas
#                                                      tapadas tienen P = 0 y dS = 0)
#   S = KᵀQ/√d_k    →  dQ = K·dS/√d_k,  dK = Q·dSᵀ/√d_k
#   Q, K, V = W·X   →  dW = d(Q, K o V)·Xᵀ,  dX = W_Qᵀ·dQ + W_Kᵀ·dK + W_Vᵀ·dV
# Los pasos de H, P y S se hacen secuencia a secuencia (retro_atencion_secuencia),
# como en el forward!; los demás, con todas las columnas a la vez.
function backward!(c::Atencion, dA::AbstractMatrix)
    n = size(dA, 2)                                    # columnas: las de todas las secuencias
    c.dW_O = dA * c.H' ./ n                            # Y = W_O·H
    dH = c.W_O' * dA
    dQ, dK, dV = zero(c.Q), zero(c.K), zero(c.V)
    for columnas in tramos(c.longitud, n)
        dQ[:, columnas], dK[:, columnas], dV[:, columnas] =
            retro_atencion_secuencia(c.Q[:, columnas], c.K[:, columnas], c.V[:, columnas],
                                     c.P[:, columnas], dH[:, columnas])
    end
    c.dW_Q = dQ * c.X' ./ n                            # Q, K, V = W·X
    c.dW_K = dK * c.X' ./ n
    c.dW_V = dV * c.X' ./ n
    return c.W_Q' * dQ .+ c.W_K' * dK .+ c.W_V' * dV
end

parametros(c::Atencion) = [(c.W_Q, c.dW_Q), (c.W_K, c.dW_K), (c.W_V, c.dW_V), (c.W_O, c.dW_O)]
describir(c::Atencion) = @sprintf("Atencion(%d → %d → %d%s)", size(c.W_Q, 2), size(c.W_Q, 1), size(c.W_O, 1),
                                  c.causal ? ", causal" : "")

"""
    MultiCabeza(d, h; causal = true)

Atención con `h` CABEZAS: h atenciones independientes (cada una con d_k = d/h),
que pueden fijarse en cosas distintas (una en el carácter anterior, otra en el
principio de la palabra...). Su salida es la SUMA de las salidas de las
cabezas, que equivale a juntar las h salidas y proyectarlas con una sola W_O.
"""
mutable struct MultiCabeza <: Capa
    cabezas::Vector{Atencion}
end
function MultiCabeza(d::Int, h::Int; causal::Bool = true)
    d % h == 0 || error("d = $d debe ser múltiplo del número de cabezas h = $h")
    return MultiCabeza([Atencion(d, d ÷ h; causal) for _ in 1:h])
end

forward!(c::MultiCabeza, X::AbstractMatrix) = sum(forward!(cabeza, X) for cabeza in c.cabezas)
backward!(c::MultiCabeza, dA::AbstractMatrix) = sum(backward!(cabeza, dA) for cabeza in c.cabezas)
parametros(c::MultiCabeza) = reduce(vcat, [parametros(cabeza) for cabeza in c.cabezas])
describir(c::MultiCabeza) = @sprintf("MultiCabeza(%d cabezas de %d)", length(c.cabezas), size(c.cabezas[1].W_Q, 1))

"""
    Residual(capas)

CONEXIÓN RESIDUAL: la salida es la entrada MÁS lo que calculan las `capas`,
    Y = X + f(X)
Cada bloque solo tiene que aprender una corrección de lo que ya hay, y el
gradiente llega a las primeras capas por el «atajo» de la suma (en la
retropropagación, dX = dY + lo que devuelve f), así que se pueden apilar
muchos bloques sin que se desvanezca.
"""
mutable struct Residual <: Capa
    capas::Vector{Capa}
end
Residual(capas::Vector) = Residual(Vector{Capa}(capas))

function forward!(c::Residual, X::AbstractMatrix)
    A = X
    for capa in c.capas
        A = forward!(capa, A)
    end
    return X .+ A
end

function backward!(c::Residual, dA::AbstractMatrix)
    d = dA
    for capa in reverse(c.capas)
        d = backward!(capa, d)
    end
    return dA .+ d                         # por el atajo, más por las capas
end

parametros(c::Residual) = reduce(vcat, [parametros(capa) for capa in c.capas]; init = Tuple{AbstractArray{F}, AbstractArray{F}}[])
describir(c::Residual) = "Residual(" * join([describir(capa) for capa in c.capas], ", ") * ")"


"""
    por_secuencias!(net, T)

Avisa a las capas de posición y de atención de la red de que llegan varias
secuencias seguidas, de `T` posiciones cada una (con T = 0, otra vez una sola).
Lo usa `entrenar_lenguaje!` para procesar el lote entero de una vez.
"""
function por_secuencias!(net::Network, T::Int)
    foreach(capa -> por_secuencias!(capa, T), net.capas)
    return net
end
por_secuencias!(c::Capa, T::Int) = nothing
por_secuencias!(c::Posicion, T::Int) = (c.longitud = T)
por_secuencias!(c::Atencion, T::Int) = (c.longitud = T)
por_secuencias!(c::MultiCabeza, T::Int) = foreach(h -> por_secuencias!(h, T), c.cabezas)
por_secuencias!(c::Residual, T::Int) = foreach(capa -> por_secuencias!(capa, T), c.capas)


#============================================================================
2. LA RED
============================================================================#

"""
    transformer(V; d = 32, cabezas = 4, bloques = 2, T_max = 32, ancho = 4d, semilla = nothing) -> Network

Un Transformer (solo decodificador, como GPT) para un vocabulario de `V`
fichas, como una lista de capas del núcleo:

    Dense(V → d, lineal)                embedding de cada ficha (la entrada es one-hot)
    Posicion(d, T_max)                  + el vector de su posición
    bloques × [ Residual(Norma, MultiCabeza)              las posiciones se miran
                Residual(Norma, Dense(d → ancho, ReLU), Dense(ancho → d)) ]   cada una se transforma
    Norma(d)
    Dense(d → V, softmax)               probabilidad de cada ficha siguiente

Se entrena con `entrenar_lenguaje!` y genera texto con `generar_texto`.
"""
function transformer(V::Int; d::Int = 32, cabezas::Int = 4, bloques::Int = 2, T_max::Int = 32,
                     ancho::Int = 4d, semilla = nothing)
    semilla === nothing || Random.seed!(semilla)
    embedding = Dense(V, d, lineal)
    embedding.W .= randn(F, d, V) .* F(0.3)              # (los embeddings, con una escala fija)
    capas = Capa[embedding, Posicion(d, T_max)]
    for _ in 1:bloques
        push!(capas, Residual([Norma(d), MultiCabeza(d, cabezas)]))
        push!(capas, Residual([Norma(d), Dense(d, ancho, relu; init = "he"), Dense(ancho, d, lineal)]))
    end
    push!(capas, Norma(d))
    push!(capas, Dense(d, V, softmax_act))
    return Network(capas; cost = softmax_cross_entropy)
end

"""
    pesos_atencion(net, X) -> Vector de (bloque, cabeza, P)

Pasa la secuencia `X` (one-hot, V × T) por la red y devuelve los pesos de
atención de cada cabeza de cada bloque, con UNA FILA POR POSICIÓN QUE MIRA:
A[i, j] es cuánto mira la posición i a la posición j (cada fila suma 1; es la
traspuesta de la P de `Atencion`, para leerla como en la teoría). Se dibujan
con `dibujar_atencion` de Vis.jl.
"""
function pesos_atencion(net::Network, X::AbstractMatrix)
    forward!(net, X)
    out = Tuple{Int, Int, Matrix{F}}[]
    bloque = 0
    for capa in net.capas
        capa isa Residual || continue
        for c in capa.capas
            if c isa MultiCabeza
                bloque += 1
                for (h, cabeza) in enumerate(c.cabezas)
                    push!(out, (bloque, h, permutedims(cabeza.P)))   # fila i: a quién mira la posición i
                end
            end
        end
    end
    return out
end


#============================================================================
3. TEXTO Y CARACTERES
============================================================================#

"""
    Vocabulario(fichas)

Las fichas (aquí, caracteres) que conoce el modelo, cada una con su número:
`v.fichas[i]` es la ficha i y `v.indice[c]`, el número de la ficha c.
"""
struct Vocabulario
    fichas::Vector{Char}
    indice::Dict{Char, Int}
end

"""
    vocabulario(texto) -> Vocabulario

Los caracteres distintos del texto, ordenados. Es la tokenización más
sencilla posible: cada carácter es una ficha.
"""
function vocabulario(texto::AbstractString)
    fichas = sort(unique(collect(texto)))
    return Vocabulario(fichas, Dict(c => i for (i, c) in enumerate(fichas)))
end

Base.length(v::Vocabulario) = length(v.fichas)

"El texto como vector de números de ficha (los caracteres que no están en el vocabulario se saltan)."
a_indices(v::Vocabulario, texto::AbstractString) = [v.indice[c] for c in texto if haskey(v.indice, c)]

"El texto que forman unos números de ficha."
a_texto(v::Vocabulario, indices) = String([v.fichas[i] for i in indices])

"""
    onehot_indices(indices, V) -> Matrix{Float32}

La secuencia como matriz one-hot V × T: la columna t tiene un 1 en la fila de
la ficha t. Es la entrada (y la salida deseada) de la red.
"""
function onehot_indices(indices::AbstractVector{<:Integer}, V::Int)
    X = zeros(F, V, length(indices))
    for (t, i) in enumerate(indices)
        X[i, t] = 1
    end
    return X
end


#============================================================================
4. ENTRENAMIENTO
============================================================================#

"""
    perdida_lenguaje(net, indices; T = 32, muestras = 50, semilla = 1) -> Float64

La pérdida media (entropía cruzada por carácter, en nats) en `muestras` trozos
de `T + 1` fichas tomados al azar de `indices`: cuánto le sorprende al modelo,
de media, cada carácter siguiente. Un modelo que no sabe nada da log(V).
"""
function perdida_lenguaje(net::Network, indices::AbstractVector{<:Integer}; T::Int = 32, muestras::Int = 50, semilla = 1)
    rng = MersenneTwister(semilla)
    V = size(net.capas[1].W, 2)
    total = 0.0
    for _ in 1:muestras
        k = rand(rng, 1:length(indices) - T)
        trozo = indices[k:k+T]
        A = forward!(net, onehot_indices(trozo[1:T], V))
        total += net.cost.f(A, onehot_indices(trozo[2:T+1], V))
    end
    return total / muestras
end

"""
    entrenar_lenguaje!(net, indices; T = 32, pasos = 2000, lote = 8, eta = 0.003,
                       semilla = nothing, cada = 100, validacion = nothing) -> historial
    entrenar_lenguaje!(net, trozo::Function; ...)

Entrena la red como MODELO DE LENGUAJE: en cada paso toma `lote` trozos de
`T + 1` fichas al azar de `indices` y, en cada uno, la red debe predecir en
cada posición la ficha siguiente (la entrada es el trozo sin su última ficha y
la salida deseada, el trozo sin la primera). Los trozos del lote se pasan a la
red todos a la vez, uno detrás de otro en las columnas (ver `por_secuencias!`),
así que los gradientes ya salen promediados; con ellos se da un paso de Adam. Cada `cada` pasos apunta la pérdida
media (y, si se da, la de los índices de `validacion`). Devuelve un NamedTuple
con `pasos`, `perdida` y `validacion`.

En lugar de un texto, se puede dar una función `trozo()` que devuelva cada
ejemplo (un vector de fichas): así se entrena con secuencias generadas, como
las de una tarea («invertir unos dígitos») en la que cada ejemplo empieza en
su primera ficha.
"""
function entrenar_lenguaje!(net::Network, indices::AbstractVector{<:Integer}; T::Int = 32, kw...)
    trozo() = (k = rand(1:length(indices) - T); indices[k:k+T])
    return entrenar_lenguaje!(net, trozo; T, kw...)
end

function entrenar_lenguaje!(net::Network, trozo::Function; T::Int = 32, pasos::Int = 2000,
                            lote::Int = 8, eta::Real = 0.003, semilla = nothing, cada::Int = 100,
                            validacion = nothing, mostrar::Bool = true)
    semilla === nothing || Random.seed!(semilla)
    V = size(net.capas[1].W, 2)
    opt = Adam(eta = eta)
    historial = (pasos = Int[], perdida = Float64[], validacion = Float64[])
    perdida_tramo = 0.0
    for paso in 1:pasos
        # El lote: `lote` trozos, uno detrás de otro en las columnas de X e Y
        ejemplos = [trozo() for _ in 1:lote]
        X = reduce(hcat, [onehot_indices(e[1:end-1], V) for e in ejemplos])
        Y = reduce(hcat, [onehot_indices(e[2:end], V) for e in ejemplos])
        por_secuencias!(net, length(ejemplos[1]) - 1)
        A = forward!(net, X)
        perdida_tramo += net.cost.f(A, Y)                 # la media de todas las posiciones
        backward!(net, Y)                                 # gradientes medios del lote
        por_secuencias!(net, 0)                           # (de nuevo, una secuencia cada vez)
        step!(opt, net)
        if paso % cada == 0
            push!(historial.pasos, paso)
            push!(historial.perdida, perdida_tramo / cada)
            validacion === nothing || push!(historial.validacion, perdida_lenguaje(net, validacion; T))
            mostrar && @printf("paso %5d   pérdida %.3f%s\n", paso, perdida_tramo / cada,
                               validacion === nothing ? "" : @sprintf("   validación %.3f", historial.validacion[end]))
            perdida_tramo = 0.0
        end
    end
    return historial
end

"""
    comprobar_gradiente_secuencia(net, X, Y; epsilon = 1e-3, muestras = 10) -> mayor error relativo

Como `gradient_check`, pero con una secuencia en el formato de dentro (X e Y,
one-hot, una columna por posición): compara la retropropagación de TODAS las
capas (atención, normalización, posición, residuales...) con el gradiente
numérico en `muestras` parámetros al azar de cada matriz, y devuelve el mayor
error relativo. Devuelve el número, y no un «bien» o «mal», porque con Float32
(la precisión de la librería) no se puede pedir menos de unas centésimas: el
gradiente numérico resta dos costes casi iguales y pierde casi todos sus
dígitos exactos (con `F = Float64` en NN.jl y `epsilon = 1e-6`, el error de
esta librería baja a unas millonésimas).
"""
function comprobar_gradiente_secuencia(net::Network, X::AbstractMatrix, Y::AbstractMatrix;
                                       epsilon::Real = 1e-3, muestras::Int = 10)
    forward!(net, X)
    backward!(net, Y)
    gradientes = [copy(g) for (_, g) in parametros(net)]
    ε = F(epsilon)
    peor = 0.0
    for (k, (θ, _)) in enumerate(parametros(net))
        for i in rand(1:length(θ), min(muestras, length(θ)))
            original = θ[i]
            θ[i] = original + ε;  c_mas = coste_interno(net, X, Y)
            θ[i] = original - ε;  c_menos = coste_interno(net, X, Y)
            θ[i] = original
            numerico = (c_mas - c_menos) / (2ε)
            error_rel = abs(numerico - gradientes[k][i]) / max(abs(numerico) + abs(gradientes[k][i]), 1e-2)
            peor = max(peor, error_rel)
        end
    end
    @printf("Comprobación del gradiente: mayor error relativo = %.2e\n", peor)
    return peor
end


#============================================================================
5. GENERACIÓN
============================================================================#

"""
    probabilidades_siguiente(net, v, texto) -> Vector de (ficha, probabilidad)

La distribución que da el modelo para la ficha que sigue a `texto` (de las
últimas T_max fichas), de la más probable a la menos.
"""
function probabilidades_siguiente(net::Network, v::Vocabulario, texto::AbstractString)
    T_max = size(net.capas[2].P, 2)
    ids = a_indices(v, texto)
    ids = ids[max(1, end - T_max + 1):end]
    p = forward!(net, onehot_indices(ids, length(v)))[:, end]
    orden = sortperm(p, rev = true)
    return [(v.fichas[i], Float64(p[i])) for i in orden]
end

"""
    generar_texto(net, v, inicio, n; temperatura = 1.0, semilla = nothing) -> String

Escribe `n` fichas más tras el texto `inicio`, de una en una: en cada paso la
red da la distribución de la siguiente (mirando las últimas T_max fichas), se
elige una al azar según esas probabilidades y se añade al texto. La
`temperatura` reparte las probabilidades: con valores bajos se elige casi
siempre la más probable (texto repetitivo); con valores altos, más al azar.
"""
function generar_texto(net::Network, v::Vocabulario, inicio::AbstractString, n::Int;
                       temperatura::Real = 1.0, semilla = nothing)
    rng = semilla === nothing ? Random.default_rng() : MersenneTwister(semilla)
    T_max = size(net.capas[2].P, 2)
    ids = a_indices(v, inicio)
    isempty(ids) && error("el inicio no tiene ningún carácter del vocabulario")
    for _ in 1:n
        ventana = ids[max(1, end - T_max + 1):end]
        salida = net.capas[end]
        forward!(net, onehot_indices(ventana, length(v)))
        z = salida.Z[:, end] ./ F(temperatura)           # las preactivaciones de la última posición
        p = exp.(z .- maximum(z)); p ./= sum(p)
        r, acumulada, elegida = rand(rng), 0.0, length(p)
        for i in eachindex(p)                              # muestrear según p
            acumulada += p[i]
            if r <= acumulada
                elegida = i
                break
            end
        end
        push!(ids, elegida)
    end
    return a_texto(v, ids)
end
