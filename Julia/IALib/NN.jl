#============================================================================

NN.jl — Redes neuronales en Julia puro (tema "Redes Neuronales")

Uso:
    include("../../IALib/NN.jl") # carga el módulo NN (y sus ampliaciones)
    using .NN                 # opcional: para escribir Dense en vez de NN.Dense

La librería está repartida en cuatro ficheros, uno por cada capítulo de redes,
pero se cargan juntos con este `include`:
  · NN.jl ............... redes densas (feedforward): capas, costes,
                          retropropagación, optimizadores y entrenamiento.
  · NN_Conv.jl .......... redes convolucionales: capas Imagen, Conv, MaxPool
                          y Aplanar, que se combinan con las de este fichero.
  · NN_Generativas.jl ... aprendizaje de representaciones y modelos
                          generativos: autoencoders, Word2Vec, GAN y VAE.
  · NN_Transformer.jl ... secuencias: la atención y un Transformer pequeño
                          que aprende un modelo de lenguaje de caracteres.

IDEA CENTRAL: una red es una LISTA DE CAPAS. Cada capa sabe hacer dos cosas:
  · forward!(capa, A_prev)  → A        (propagación hacia delante)
  · backward!(capa, dA)     → dA_prev  (retropropagación: recibe ∂C/∂A, su
                                        salida, calcula los gradientes de sus
                                        parámetros y devuelve ∂C/∂A_prev)
La red solo encadena las capas. Por eso una red convolucional se construye
igual que una densa, añadiendo otros tipos de capa, y usa los mismos costes,
optimizadores y `fit!`.

CONVENIO DE DATOS
  · FUERA (lo que ve el usuario, igual que en el resto de prácticas de ML y que
    `ML_Utils.jl`): X es una matriz con un ejemplo por FILA (m × n) e Y una
    matriz con una fila por ejemplo (p. ej. `onehot(y)`), o un vector si la
    red tiene una única salida.
  · DENTRO (en las fórmulas de las capas): un ejemplo por COLUMNA, como en la
    teoría (a = σ(W·x + b) con x vector columna). `fit!`, `predecir`, etc.
    trasponen una vez al entrar (`a_columnas`) y al salir (`a_filas`).
  · Los números son Float32 (`F`), el tipo habitual en aprendizaje profundo.

CONTENIDO
  0. Activaciones ............ Activation, sigmoid, relu, tanh_act, lineal, softmax_act
  1. Costes .................. Cost, quadratic_cost, cross_entropy, softmax_cross_entropy
  2. Capas ................... Capa, Dense, Dropout, parametros, describir
  3. La red .................. Network, forward!, backward!
  4. Optimizadores ........... SGD, Momentum, Adam, step!
  5. Entrenamiento ........... fit! (con regularización L2 y parada temprana)
  6. Uso y evaluación ........ predecir, clasificar, accuracy, perdida
  7. Utilidades docentes ..... resumen, gradient_check, save_weights, load_weights!
============================================================================#

module NN

using LinearAlgebra
using Random
using Printf
using Serialization

# Lo que queda disponible sin el prefijo `NN.` tras `using .NN`. `accuracy` NO
# se exporta para no confundirla con la de ML_Utils: se escribe NN.accuracy.
export Dropout, modo_entrenamiento!, regularizar_L2!
export Activation, sigmoid, relu, tanh_act, lineal, softmax_act,
       Cost, quadratic_cost, cross_entropy, softmax_cross_entropy,
       Capa, Dense, Network, forward!, backward!, backward_desde_salida!, parametros,
       SGD, Momentum, Adam, step!, fit!,
       predecir, clasificar, perdida, resumen, gradient_check, save_weights, load_weights!

# Tipo numérico de toda la librería (Float32: el estándar en Deep Learning)
const F = Float32


#============================================================================
0. FUNCIONES DE ACTIVACIÓN
============================================================================#

"""
Una función de activación y su derivada. Ambas reciben la MATRIZ Z de
preactivaciones entera (así se puede definir también softmax, que mezcla las
componentes de cada columna).
"""
struct Activation
    nombre::String
    f::Function   # Z ↦ A = σ(Z)
    d::Function   # Z ↦ σ'(Z), elemento a elemento
end

# --- Sigmoide: σ(x) = 1/(1+e^(-x)), en (0, 1). Salidas de probabilidad binaria.
"Función sigmoide σ(x) = 1/(1 + e^(-x)), con valores en (0, 1), de UN número (la activación `sigmoid` la aplica elemento a elemento)."
sigma(x) = one(x) / (one(x) + exp(-x))
"Derivada de la sigmoide: σ'(x) = σ(x)(1 - σ(x)). Vale como mucho 1/4 (en x = 0) y casi 0 si la neurona se satura."
sigmad(x) = sigma(x) * (one(x) - sigma(x))            # σ'(x) = σ(x)(1 - σ(x))
const sigmoid = Activation("σ", Z -> sigma.(Z), Z -> sigmad.(Z))

# --- ReLU: max(0, x). La más usada en capas ocultas.
"Función ReLU de UN número: max(0, x) (la activación `relu` la aplica elemento a elemento)."
reluf(x) = max(x, zero(x))
"Derivada de la ReLU: 1 si x > 0 y 0 si no (en x = 0 se toma 0)."
relud(x) = x > zero(x) ? one(x) : zero(x)
const relu = Activation("ReLU", Z -> reluf.(Z), Z -> relud.(Z))

# --- Tangente hiperbólica, en (-1, 1), centrada en 0.
"Derivada de la tangente hiperbólica: tanh'(x) = 1 - tanh(x)²."
tanhd(x) = one(x) - tanh(x)^2
const tanh_act = Activation("tanh", Z -> tanh.(Z), Z -> tanhd.(Z))

# --- Lineal (identidad): para salidas de regresión, sin límites.
const lineal = Activation("lineal", Z -> Z, Z -> one.(Z))

# --- Softmax: convierte cada COLUMNA en una distribución de probabilidad
#     softmax(z)ᵢ = e^(zᵢ) / Σⱼ e^(zⱼ)
#     (restar el máximo no cambia el resultado y evita desbordamientos).
#     Solo se usa en la capa de salida junto con `softmax_cross_entropy`, cuyo
#     gradiente ya incluye el de softmax (por eso su `d` no se usa).
"""
    softmax(Z) -> matriz

Aplica softmax a cada COLUMNA de `Z` (un ejemplo por columna):
softmax(z)ᵢ = e^(zᵢ) / Σⱼ e^(zⱼ). Cada columna pasa a ser una distribución de
probabilidad (valores positivos que suman 1) que conserva el orden de los zᵢ.
Se resta el máximo de cada columna antes de la exponencial, lo que no cambia
el resultado y evita desbordamientos. La activación correspondiente es `softmax_act`.
"""
function softmax(Z)
    E = exp.(Z .- maximum(Z, dims = 1))
    return E ./ sum(E, dims = 1)
end
const softmax_act = Activation("softmax", softmax,
    Z -> error("softmax solo se puede usar en la capa de salida, con softmax_cross_entropy"))


#============================================================================
1. FUNCIONES DE COSTE (A = salida de la red, Y = valores deseados; columnas = ejemplos)
============================================================================#

"""
Una función de coste:
  · f(A, Y)            → coste medio del lote (un número),
  · delta(Z, A, Y, σ)  → ∂C/∂Z de la ÚLTIMA capa (sin dividir por m), el punto
                         de partida de la retropropagación.
"""
struct Cost
    nombre::String
    f::Function
    delta::Function
end

# Coste cuadrático: C = (1/2m) Σ ‖a - y‖²  ⇒  ∂C/∂z = (a - y) ⊙ σ'(z)
const quadratic_cost = Cost("cuadrático",
    (A, Y) -> F(0.5) * sum((A .- Y) .^ 2) / size(Y, 2),
    (Z, A, Y, act) -> (A .- Y) .* act.d(Z))

# Entropía cruzada binaria (salida sigmoide): C = -(1/m) Σ [y log a + (1-y) log(1-a)]
#   Con salida sigmoide, ∂C/∂z se simplifica a (a - y): desaparece σ'(z) y el
#   aprendizaje no se frena cuando la neurona se satura.
const cross_entropy = Cost("entropía cruzada",
    (A, Y) -> -sum(Y .* log.(A .+ F(1e-8)) .+ (1 .- Y) .* log.(1 .- A .+ F(1e-8))) / size(Y, 2),
    (Z, A, Y, act) -> A .- Y)

# Entropía cruzada categórica (salida softmax, varias clases): C = -(1/m) Σ y·log a
#   También aquí ∂C/∂z = a - y.
const softmax_cross_entropy = Cost("entropía cruzada (softmax)",
    (A, Y) -> -sum(Y .* log.(A .+ F(1e-8))) / size(Y, 2),
    (Z, A, Y, act) -> A .- Y)


#============================================================================
2. CAPAS
============================================================================#

"""
Tipo base de todas las capas. Cada tipo de capa define:
  · forward!(capa, A_prev) → A
  · backward!(capa, dA)    → dA_prev
  · parametros(capa)       → [(θ, ∂C/∂θ), ...] (vacío si no aprende nada)
  · describir(capa)        → texto para `resumen`
"""
abstract type Capa end

"""
    parametros(capa) -> [(θ, ∂C/∂θ), ...]
    parametros(net::Network)

Los parámetros que aprende una capa, cada uno junto a su gradiente del último
`backward!` (pares de arrays: el optimizador modifica θ en su sitio con
`step!`). Una `Dense` o una `Conv` tienen dos, los pesos W y los sesgos b; las
capas sin parámetros (`Dropout`, `MaxPool`, `Aplanar`...) devuelven una lista
vacía. Con una red, los de todas sus capas, en orden.
"""
parametros(::Capa) = Tuple{AbstractArray{F}, AbstractArray{F}}[]   # por defecto: sin parámetros

"""
    Dense(n_entrada, n_salida, activacion = sigmoid; init = "xavier")

Capa densa (totalmente conectada): cada neurona recibe todas las entradas.
    Z = W·A_prev .+ b        A = σ(Z)
  · W: pesos (n_salida × n_entrada),  b: sesgos (n_salida).
  · Inicialización de W: "xavier" (sigmoide/tanh, escala √(2/(n_ent+n_sal))),
    "he" (ReLU, escala √(2/n_ent)) u otra (0.01).
Guarda su entrada, Z y A del último forward (las necesita backward!) y los
gradientes dW = ∂C/∂W, db = ∂C/∂b del último backward!.
"""
mutable struct Dense <: Capa
    W::AbstractMatrix{F}         # (AbstractMatrix: cualquier tipo de matriz de números F)
    b::AbstractVector{F}
    activation::Activation
    entrada::AbstractMatrix{F}   # A_prev (n_entrada × m)
    Z::AbstractMatrix{F}         # preactivación (n_salida × m)
    A::AbstractMatrix{F}         # activación (n_salida × m)
    dW::AbstractMatrix{F}
    db::AbstractVector{F}
end

function Dense(n_entrada::Int, n_salida::Int, act::Activation = sigmoid; init::String = "xavier")
    escala = init == "xavier" ? sqrt(F(2) / (n_entrada + n_salida)) :
             init == "he"     ? sqrt(F(2) / n_entrada) : F(0.01)
    W = randn(F, n_salida, n_entrada) .* escala
    b = zeros(F, n_salida)
    vacia = Matrix{F}(undef, 0, 0)
    return Dense(W, b, act, vacia, vacia, vacia, zero(W), zero(b))     # zero(W): ceros como W
end

function forward!(c::Dense, A_prev::AbstractMatrix)
    c.entrada = A_prev
    c.Z = c.W * A_prev .+ c.b          # combinación lineal
    c.A = c.activation.f(c.Z)          # activación
    return c.A
end

# Retropropagación a partir de dZ = ∂C/∂Z (la última capa la empieza así, con
# el `delta` del coste). Con m ejemplos en el lote:
#     dW = (1/m) dZ · A_prevᵀ      db = (1/m) Σ_columnas dZ      dA_prev = Wᵀ · dZ
"""
    backward_dZ!(c::Dense, dZ) -> dA_prev

Retropropagación en una capa densa a partir de dZ = ∂C/∂Z (una columna por
ejemplo, sin dividir por m). Guarda en la capa los gradientes medios del lote,
dW = (1/m) dZ·A_prevᵀ y db = (1/m) Σ dZ, y devuelve dA_prev = Wᵀ·dZ, el
gradiente que se pasa a la capa anterior. La última capa empieza así, con el
`delta` del coste.
"""
function backward_dZ!(c::Dense, dZ::AbstractMatrix)
    m = size(dZ, 2)
    c.dW = dZ * c.entrada' ./ m
    c.db = vec(sum(dZ, dims = 2)) ./ m
    return c.W' * dZ
end

# Capa intermedia: recibe dA = ∂C/∂A y aplica la regla de la cadena por la
# activación: dZ = dA ⊙ σ'(Z)  (la δ⁽ˡ⁾ de la teoría).
"""
    backward!(capa, dA) -> dA_prev

Retropropagación en UNA capa (tras su `forward!`): recibe dA = ∂C/∂(su salida),
calcula y guarda los gradientes de sus parámetros (ver `parametros`) y
devuelve ∂C/∂(su entrada), que se pasa a la capa anterior. En una `Dense`,
aplica primero la regla de la cadena por la activación, dZ = dA ⊙ σ'(Z) (la δ
de la teoría), y sigue con `backward_dZ!`. Cada tipo de capa (`Dropout`,
`Conv`, `MaxPool`, `Aplanar`, `Imagen`) define su propio método.
"""
backward!(c::Dense, dA::AbstractMatrix) = backward_dZ!(c, dA .* c.activation.d(c.Z))

parametros(c::Dense) = [(c.W, c.dW), (c.b, c.db)]

"""
    describir(capa) -> String

Texto breve que describe una capa, el que muestra `resumen` en cada línea:
p. ej. "Dense(784 → 30, ReLU)" o "Conv(1 → 8, 3×3, ReLU)". Las capas
convolucionales añaden los tamaños de entrada y salida si ya han visto datos.
"""
describir(c::Dense) = @sprintf("Dense(%d → %d, %s)", size(c.W, 2), size(c.W, 1), c.activation.nombre)


"""
    Dropout(p)

Capa de REGULARIZACIÓN. Durante el entrenamiento, en cada forward! "apaga"
(pone a 0) cada activación con probabilidad `p`, elegida al azar en cada
lote, y multiplica las demás por 1/(1-p) para que el valor medio no cambie
(*inverted dropout*). Así ninguna neurona puede depender de que otra concreta
esté presente, y la red aprende representaciones más robustas.
Fuera del entrenamiento (al predecir) no hace nada: deja pasar A tal cual.
`fit!` activa y desactiva el modo de entrenamiento automáticamente.
No tiene parámetros. No puede ser la última capa de la red.
"""
mutable struct Dropout <: Capa
    p::F                   # probabilidad de apagar cada activación
    entrenando::Bool       # true solo dentro de fit!
    mascara::Array{F}      # 0 (apagada) o 1/(1-p) (activa), del último forward!
end
Dropout(p::Real) = Dropout(F(p), false, zeros(F, 0))

function forward!(c::Dropout, A_prev::AbstractArray)
    if !c.entrenando
        return A_prev
    end
    c.mascara = (rand(F, size(A_prev)) .>= c.p) ./ (1 - c.p)
    return A_prev .* c.mascara
end

# Solo pasa el gradiente por las activaciones que no se apagaron
backward!(c::Dropout, dA::AbstractArray) = c.entrenando ? dA .* c.mascara : dA

describir(c::Dropout) = @sprintf("Dropout(p = %.2f)", c.p)

# Modo entrenamiento / predicción: solo afecta a las capas que lo necesitan
"""
    modo_entrenamiento!(capa_o_red, entrenando::Bool)

Pone una capa (o todas las de una red) en modo ENTRENAMIENTO (`true`) o
PREDICCIÓN (`false`). Solo afecta a las capas que se comportan distinto en
cada caso, como `Dropout`, que solo apaga neuronas al entrenar. `fit!` lo
hace automáticamente.
"""
modo_entrenamiento!(::Capa, ::Bool) = nothing
modo_entrenamiento!(c::Dropout, entrenando::Bool) = (c.entrenando = entrenando)


#============================================================================
3. LA RED
============================================================================#

"""
    Network(capas; cost)                       # cualquier lista de capas
    Network(dims, activaciones; cost, init)    # atajo para redes densas

Una red es una lista de capas y una función de coste. Ejemplos:

    Network([Dense(2, 8, relu; init = "he"), Dense(8, 1, sigmoid)])
    Network([4, 10, 3], [relu, softmax_act])        # 4 → 10 → 3

Si no se indica el coste: entropía cruzada si la salida es softmax, coste
cuadrático en otro caso.
"""
mutable struct Network
    capas::Vector{Capa}
    cost::Cost
end

"La función de coste que se usa si no se indica: entropía cruzada (`softmax_cross_entropy`) si la salida es softmax; si no, la cuadrática."
coste_por_defecto(capas) = capas[end].activation === softmax_act ? softmax_cross_entropy : quadratic_cost

Network(capas::Vector; cost::Cost = coste_por_defecto(capas)) = Network(Vector{Capa}(capas), cost)

function Network(dims::Vector{Int}, acts::Vector{Activation}; cost = nothing, init::String = "xavier")
    length(acts) == length(dims) - 1 || error("Hace falta una activación por cada capa ($(length(dims) - 1))")
    capas = [Dense(dims[i], dims[i+1], acts[i]; init = init) for i in 1:length(dims)-1]
    return Network(capas; cost = isnothing(cost) ? coste_por_defecto(capas) : cost)
end

"""
    forward!(net, X, rango = todas)

Propagación hacia delante de X (un ejemplo por COLUMNA) por las capas `rango`
(por defecto, todas). Devuelve la salida de la última capa del rango.
"""
function forward!(net::Network, X::AbstractArray, rango = 1:length(net.capas))
    A = X
    for l in rango
        A = forward!(net.capas[l], A)
    end
    return A
end

"""
    backward!(net, Y) -> ∂C/∂X

Retropropagación tras un `forward!`: calcula los gradientes de todos los
parámetros (quedan guardados en cada capa) y devuelve el gradiente del coste
respecto a la ENTRADA de la red (lo necesita, por ejemplo, una GAN).
  1. Última capa:  δ⁽ᴸ⁾ = delta del coste.
  2. Hacia atrás:  cada capa recibe ∂C/∂(su salida) y devuelve ∂C/∂(su entrada).
"""
function backward!(net::Network, Y::AbstractMatrix)
    ultima = net.capas[end]
    dZ = net.cost.delta(ultima.Z, ultima.A, Y, ultima.activation)
    dA = backward_dZ!(ultima, dZ)
    for l in length(net.capas)-1:-1:1
        dA = backward!(net.capas[l], dA)
    end
    return dA
end

"""
    backward_desde_salida!(net, dA, rango = todas) -> ∂C/∂(entrada del rango)

Retropropagación cuando el coste NO es una de las funciones `Cost` de la red y
lo que conocemos es directamente dA = ∂C/∂(salida de la última capa del rango),
por ejemplo en una GAN o en un VAE. Recorre las capas `rango` hacia atrás
(dejando sus gradientes calculados) y devuelve el gradiente respecto a la
entrada de la primera.
IMPORTANTE: dA es el gradiente de cada ejemplo (una columna por ejemplo), SIN
dividir por m, igual que el `delta` de los costes: las capas ya dividen por m
al calcular los gradientes de sus parámetros.
"""
function backward_desde_salida!(net::Network, dA::AbstractArray, rango = 1:length(net.capas))
    for l in reverse(rango)
        dA = backward!(net.capas[l], dA)
    end
    return dA
end

# Todos los parámetros de la red (y sus gradientes), capa a capa
parametros(net::Network) = reduce(vcat, [parametros(c) for c in net.capas])

# Pone todas las capas en modo entrenamiento (true) o predicción (false)
modo_entrenamiento!(net::Network, entrenando::Bool) =
    foreach(c -> modo_entrenamiento!(c, entrenando), net.capas)

# Regularización L2 (*weight decay*): al coste se le suma (λ/2)·Σ W², así que a
# cada gradiente de los PESOS de las capas densas se le suma λ·W (los sesgos
# no se penalizan). Empuja los pesos hacia valores pequeños.
"""
    regularizar_L2!(net::Network, lambda)

Regularización L2 (*weight decay*): suma λ·W al gradiente de los PESOS de cada
capa densa (tras `backward!`), lo que equivale a añadir (λ/2)·Σ W² al coste.
Los sesgos no se penalizan. Empuja los pesos hacia valores pequeños y reduce
el sobreajuste. `fit!` la aplica con la opción `lambda`.
"""
function regularizar_L2!(net::Network, lambda::Real)
    for c in net.capas
        if c isa Dense
            c.dW .+= F(lambda) .* c.W
        end
    end
end

# Del convenio de fuera (un ejemplo por fila) al de dentro (uno por columna), y al revés
"""
    a_columnas(X) -> Matrix{Float32}

Pasa los datos del convenio de fuera (un ejemplo por FILA, como en todo ML) al
de dentro de la red (un ejemplo por COLUMNA), en Float32. Un vector se toma
como una sola salida: una matriz de 1 fila.
"""
a_columnas(X::AbstractMatrix) = permutedims(F.(X))
a_columnas(y::AbstractVector) = reshape(F.(y), 1, :)      # una sola salida
"De la salida de la red (un ejemplo por columna) al convenio de fuera (un ejemplo por fila): la inversa de `a_columnas`."
a_filas(A::AbstractMatrix) = permutedims(A)

"""
    forward_por_lotes(net, X; lote = 500)

Como `forward!(net, X)` (X en formato interno, un ejemplo por columna), pero
pasando los ejemplos de `lote` en `lote` y juntando las salidas. Da el mismo
resultado; solo sirve para no llenar la memoria cuando hay muchos ejemplos
(cada capa guarda sus Z y A del último forward!, y en una red convolucional
son tensores muy grandes).
"""
function forward_por_lotes(net::Network, X::AbstractMatrix; lote::Int = 500)
    n = size(X, 2)
    n <= lote && return forward!(net, X)
    return reduce(hcat, [forward!(net, X[:, k:min(k + lote - 1, n)]) for k in 1:lote:n])
end

# Coste medio de la red sobre (X, Y) en formato interno (columnas)
"El coste medio de la red (su función `cost`) sobre los datos `Xc`, `Yc` en formato interno (un ejemplo por columna)."
function coste_interno(net::Network, Xc, Yc)
    return net.cost.f(forward!(net, Xc), Yc)
end


#============================================================================
4. OPTIMIZADORES (cómo se usan los gradientes para actualizar los parámetros)
============================================================================#

"""
    Optimizer

Tipo base de los optimizadores (`SGD`, `Momentum`, `Adam`): deciden cómo se
usan los gradientes para actualizar los parámetros. Cada uno define
`step!(opt, net)`.
"""
abstract type Optimizer end

"""
    SGD(eta)

Descenso del gradiente (estocástico, porque se aplica a cada mini-lote):
    θ ← θ - η · ∂C/∂θ
"""
struct SGD <: Optimizer
    eta::F
end
SGD(eta::Real) = SGD(F(eta))

"""
    step!(opt::Optimizer, net::Network)

Un paso de optimización: actualiza EN SU SITIO todos los parámetros de la red
(`parametros(net)`) con los gradientes calculados en el último `backward!`,
según la regla del optimizador (SGD: θ ← θ - η·∂C/∂θ; ver `Momentum` y `Adam`).
`fit!` lo llama una vez por mini-lote.
"""
function step!(opt::SGD, net::Network)
    for (θ, g) in parametros(net)
        θ .-= opt.eta .* g
    end
end

"""
    Momentum(; eta = 0.01, beta = 0.9)

Descenso con momento: acumula una "velocidad" con los gradientes anteriores,
    v ← β·v + ∂C/∂θ        θ ← θ - η·v
que suaviza las oscilaciones y acelera en las direcciones consistentes.
OJO: guarda la velocidad de cada parámetro de la red con la que se usa; para
entrenar otra red, crea otro `Momentum` (lo mismo con `Adam`).
"""
mutable struct Momentum <: Optimizer
    eta::F
    beta::F
    v::Vector{AbstractArray{F}}   # una velocidad por parámetro (se crean en el 1er paso)
end
Momentum(; eta = 0.01, beta = 0.9) = Momentum(F(eta), F(beta), AbstractArray{F}[])

function step!(opt::Momentum, net::Network)
    ps = parametros(net)
    isempty(opt.v) && (opt.v = [zero(θ) for (θ, _) in ps])       # zero(θ): ceros como θ
    for (i, (θ, g)) in enumerate(ps)
        opt.v[i] .= opt.beta .* opt.v[i] .+ g
        θ .-= opt.eta .* opt.v[i]
    end
end

"""
    Adam(; eta = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8)

Adam combina el momento (media de los gradientes, m) con una tasa de
aprendizaje propia de cada parámetro (media de los gradientes al cuadrado, v):
    m ← β₁·m + (1-β₁)·g          v ← β₂·v + (1-β₂)·g²
    m̂ = m / (1-β₁ᵗ)              v̂ = v / (1-β₂ᵗ)      (corrección del sesgo inicial)
    θ ← θ - η · m̂ / (√v̂ + ε)
Como `Momentum`, guarda un estado por parámetro: usa un `Adam` nuevo para cada red.
"""
mutable struct Adam <: Optimizer
    eta::F
    beta1::F
    beta2::F
    epsilon::F
    t::Int                    # número de pasos dados (para la corrección del sesgo)
    m::Vector{AbstractArray{F}}   # primer momento de cada parámetro
    v::Vector{AbstractArray{F}}   # segundo momento de cada parámetro
end
Adam(; eta = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8) =
    Adam(F(eta), F(beta1), F(beta2), F(epsilon), 0, AbstractArray{F}[], AbstractArray{F}[])

function step!(opt::Adam, net::Network)
    ps = parametros(net)
    if isempty(opt.m)
        opt.m = [zero(θ) for (θ, _) in ps]
        opt.v = [zero(θ) for (θ, _) in ps]
    end
    opt.t += 1
    for (i, (θ, g)) in enumerate(ps)
        opt.m[i] .= opt.beta1 .* opt.m[i] .+ (1 - opt.beta1) .* g
        opt.v[i] .= opt.beta2 .* opt.v[i] .+ (1 - opt.beta2) .* g .^ 2
        m̂ = opt.m[i] ./ (1 - opt.beta1^opt.t)
        v̂ = opt.v[i] ./ (1 - opt.beta2^opt.t)
        θ .-= opt.eta .* m̂ ./ (sqrt.(v̂) .+ opt.epsilon)
    end
end


#============================================================================
5. ENTRENAMIENTO
============================================================================#

# Acierto en formato interno: con una salida, umbral 0.5; con varias, la
# neurona de mayor valor (argmax) de cada columna.
"""
    acierto_interno(A, Yc) -> Float32

Proporción de aciertos de las salidas `A` frente a los valores deseados `Yc`,
en formato interno (un ejemplo por columna): con una sola salida, umbral 0,5;
con varias, se compara la neurona de mayor valor (argmax) de cada columna.
"""
function acierto_interno(A, Yc)
    if size(Yc, 1) == 1
        return F(sum((A .>= F(0.5)) .== (Yc .>= F(0.5))) / length(Yc))
    end
    return F(sum(argmax(A[:, j]) == argmax(Yc[:, j]) for j in 1:size(Yc, 2)) / size(Yc, 2))
end

# Las columnas `idx` de un lote (matriz) o los últimos índices de un tensor (imágenes)
"Los ejemplos `idx` de un lote en formato interno: las columnas `idx` de una matriz o los últimos índices de un tensor de imágenes."
columnas(X::AbstractMatrix, idx) = X[:, idx]
columnas(X::AbstractArray{T, 4}, idx) where T = X[:, :, :, idx]
"Número de ejemplos de un lote en formato interno (el tamaño de su última dimensión)."
n_ejemplos(X::AbstractArray) = size(X, ndims(X))

"""
    fit!(net, X, Y; epochs = 100, batch_size = 32, optimizer = SGD(0.01),
         validation_split = 0.0, lambda = 0.0, paciencia = 0,
         verbose = true, cada = 1) -> historial

Entrena la red con descenso del gradiente por mini-lotes.
  · X: un ejemplo por FILA; Y: una fila por ejemplo (p. ej. `onehot(y)`) o un
    vector si la red tiene una sola salida.
  · En cada época: se barajan los ejemplos, se recorren en lotes de
    `batch_size` y, para cada lote, forward! → backward! → step!.
  · `validation_split`: fracción de ejemplos que se aparta para validar.
  · `lambda`: regularización L2 de los pesos de las capas densas (0 = sin ella).
  · `paciencia`: PARADA TEMPRANA (requiere validación). Si la pérdida de
    validación no mejora durante `paciencia` épocas seguidas, se para y se
    recuperan los parámetros de la mejor época (0 = sin parada temprana).
  · `verbose`: muestra el progreso cada `cada` épocas.
Devuelve un diccionario con la evolución por época de "loss" y "acc" (y de
"val_loss" y "val_acc" si hay validación). "acc" solo tiene sentido en
clasificación.
"""
function fit!(net::Network, X, Y; epochs::Int = 100, batch_size::Int = 32,
              optimizer::Optimizer = SGD(0.01), validation_split::Real = 0.0,
              lambda::Real = 0.0, paciencia::Int = 0,
              verbose::Bool = true, cada::Int = 1)
    Xc, Yc = a_columnas(X), a_columnas(Y)
    n = n_ejemplos(Xc)
    historial = Dict("loss" => F[], "acc" => F[], "val_loss" => F[], "val_acc" => F[])

    # Separar validación (si se pide)
    Xtr, Ytr, Xval, Yval = Xc, Yc, nothing, nothing
    if validation_split > 0
        perm = randperm(n)
        n_tr = floor(Int, n * (1 - validation_split))
        Xtr, Ytr = columnas(Xc, perm[1:n_tr]), Yc[:, perm[1:n_tr]]
        Xval, Yval = columnas(Xc, perm[n_tr+1:end]), Yc[:, perm[n_tr+1:end]]
    end

    # Para la parada temprana: la mejor pérdida de validación y sus parámetros
    mejor_val = F(Inf)
    mejores_parametros = [copy(θ) for (θ, _) in parametros(net)]
    epocas_sin_mejora = 0

    for epoca in 1:epochs
        # 1. Barajar y recorrer los mini-lotes (en modo entrenamiento: Dropout activo)
        modo_entrenamiento!(net, true)
        perm = randperm(n_ejemplos(Xtr))
        for k in 1:batch_size:length(perm)
            idx = perm[k:min(k + batch_size - 1, length(perm))]
            Xb, Yb = columnas(Xtr, idx), Ytr[:, idx]
            forward!(net, Xb)          # propagación hacia delante
            backward!(net, Yb)         # retropropagación: gradientes
            if lambda > 0
                regularizar_L2!(net, lambda)   # gradiente de la penalización L2
            end
            step!(optimizer, net)      # actualización de los parámetros
        end
        modo_entrenamiento!(net, false)

        # 2. Métricas de la época
        A = forward_por_lotes(net, Xtr)
        push!(historial["loss"], net.cost.f(A, Ytr))
        push!(historial["acc"], acierto_interno(A, Ytr))
        texto = @sprintf("Época %d/%d - pérdida: %.4f - acierto: %.2f%%",
                         epoca, epochs, historial["loss"][end], 100 * historial["acc"][end])
        if Xval !== nothing
            Av = forward_por_lotes(net, Xval)
            push!(historial["val_loss"], net.cost.f(Av, Yval))
            push!(historial["val_acc"], acierto_interno(Av, Yval))
            texto *= @sprintf(" - val_pérdida: %.4f - val_acierto: %.2f%%",
                              historial["val_loss"][end], 100 * historial["val_acc"][end])
        end
        (verbose && (epoca % cada == 0 || epoca == epochs)) && println(texto)

        # 3. Parada temprana: ¿ha mejorado la pérdida de validación?
        if paciencia > 0 && Xval !== nothing
            if historial["val_loss"][end] < mejor_val
                mejor_val = historial["val_loss"][end]
                mejores_parametros = [copy(θ) for (θ, _) in parametros(net)]
                epocas_sin_mejora = 0
            else
                epocas_sin_mejora += 1
                if epocas_sin_mejora >= paciencia
                    verbose && println("Parada temprana en la época $epoca: se recuperan ",
                                       "los parámetros de la época $(epoca - paciencia)")
                    break
                end
            end
        end
    end

    # Con parada temprana, la red se queda con los parámetros de la mejor época
    if paciencia > 0 && Xval !== nothing
        for ((θ, _), mejor) in zip(parametros(net), mejores_parametros)
            θ .= mejor
        end
    end
    return historial
end


#============================================================================
6. USO Y EVALUACIÓN DE LA RED ENTRENADA (X con un ejemplo por fila)
============================================================================#

"""
    predecir(net, X)

Salida de la red para cada ejemplo (fila) de X: una matriz con una fila por
ejemplo, o un vector si la red tiene una sola salida (regresión, binaria).
"""
function predecir(net::Network, X)
    S = a_filas(forward_por_lotes(net, a_columnas(X)))
    return size(S, 2) == 1 ? vec(S) : S
end

"""
    clasificar(net, X; clases = nothing)

Clase predicha para cada ejemplo de X:
  · con una salida: 1 si la salida ≥ 0.5 y 0 si no (o `clases[2]`/`clases[1]`);
  · con varias: la posición de la salida mayor (o `clases[posición]`).
`clases` suele ser la lista que devuelve `codificar_etiquetas` de ML_Utils, o
p. ej. `0:9` para MNIST.
"""
function clasificar(net::Network, X; clases = nothing)
    S = predecir(net, X)
    if S isa AbstractVector
        pos = [s >= 0.5 ? 2 : 1 for s in S]
        return isnothing(clases) ? pos .- 1 : [clases[p] for p in pos]
    end
    pos = [argmax(S[i, :]) for i in 1:size(S, 1)]
    return isnothing(clases) ? pos : [clases[p] for p in pos]
end

"Proporción de aciertos de la red sobre (X, Y), con Y como en `fit!`."
accuracy(net::Network, X, Y) = acierto_interno(forward_por_lotes(net, a_columnas(X)), a_columnas(Y))

"Valor de la función de coste de la red sobre (X, Y), con Y como en `fit!`."
perdida(net::Network, X, Y) = net.cost.f(forward_por_lotes(net, a_columnas(X)), a_columnas(Y))


#============================================================================
7. UTILIDADES DOCENTES
============================================================================#

"""
    resumen(net)

Muestra las capas de la red, cuántos parámetros tiene cada una y el total.
"""
function resumen(net::Network)
    total = 0
    println("═"^64)
    for (i, capa) in enumerate(net.capas)
        n = sum((length(θ) for (θ, _) in parametros(capa)); init = 0)
        total += n
        @printf("Capa %-2d  %-38s  parámetros: %d\n", i, describir(capa), n)
    end
    println("─"^64)
    @printf("Coste: %s.   Total de parámetros entrenables: %d\n", net.cost.nombre, total)
    println("═"^64)
end

"""
    gradient_check(net, X, Y; epsilon = 1e-2, muestras = 20) -> Bool

Comprueba la retropropagación comparando, en `muestras` parámetros elegidos al
azar de cada capa, el gradiente que calcula backward! con el gradiente
numérico (diferencias centradas):
    ∂C/∂θ ≈ [C(θ + ε) - C(θ - ε)] / (2ε)
Muestra el mayor error RELATIVO y devuelve true si es pequeño (< 1e-2; con
Float32 no se puede pedir mucha más precisión). Úsalo con pocos datos.
OJO con ReLU: en z = 0 no es derivable. Si algún ejemplo da exactamente z = 0
(p. ej. una entrada (0, 0) con los sesgos iniciales a 0), la diferencia finita
"cruza el pico" y no coincide con la derivada: no es un error de backward!.
"""
function gradient_check(net::Network, X, Y; epsilon::Real = 1e-2, muestras::Int = 20)
    Xc, Yc = a_columnas(X), a_columnas(Y)
    forward!(net, Xc)
    backward!(net, Yc)
    gradientes = [copy(g) for (_, g) in parametros(net)]
    ε = F(epsilon)
    peor = 0.0
    for (k, (θ, _)) in enumerate(parametros(net))
        for i in rand(1:length(θ), min(muestras, length(θ)))
            original = θ[i]
            θ[i] = original + ε;  c_mas = coste_interno(net, Xc, Yc)
            θ[i] = original - ε;  c_menos = coste_interno(net, Xc, Yc)
            θ[i] = original
            numerico = (c_mas - c_menos) / (2ε)
            analitico = gradientes[k][i]
            # error relativo (para gradientes diminutos, < 0.01, se mide en absoluto)
            error_rel = abs(numerico - analitico) / max(abs(numerico) + abs(analitico), 1e-2)
            peor = max(peor, error_rel)
        end
    end
    @printf("Comprobación del gradiente: mayor error relativo = %.2e\n", peor)
    return peor < 1e-2
end

"Guarda los parámetros de la red en un fichero."
function save_weights(net::Network, fichero::String)
    open(io -> serialize(io, [copy(θ) for (θ, _) in parametros(net)]), fichero, "w")
end

"Carga en `net` (con la misma arquitectura) los parámetros guardados con save_weights."
function load_weights!(net::Network, fichero::String)
    guardados = open(deserialize, fichero, "r")
    for ((θ, _), valor) in zip(parametros(net), guardados)
        θ .= valor
    end
    return net
end


#============================================================================
AMPLIACIONES (mismo módulo, en ficheros aparte)
============================================================================#

include("NN_Conv.jl")          # redes convolucionales
include("NN_Generativas.jl")   # autoencoders, Word2Vec, GAN, VAE
include("NN_Transformer.jl")   # atención y un Transformer pequeño (modelo de lenguaje)

end # module NN
