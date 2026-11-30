#============================================================================

NN_Conv.jl — Redes neuronales convolucionales (tema "Redes Convolucionales")

Este fichero NO se carga por separado: lo incluye NN.jl DENTRO del módulo NN,
así que todo lo que aquí se define convive con Dense, Network, fit!, los
optimizadores, etc.

    include("../../IALib/NN.jl");  using .NN
    cnn = Network([Imagen(28, 28, 1),                  # vector de 784 → imagen 28×28
                   Conv(1, 16, 3; padding = 1),        # 16 filtros 3×3   → 28×28×16
                   MaxPool(2),                         # max-pooling 2×2  → 14×14×16
                   Conv(16, 32, 3; padding = 1),       # 32 filtros 3×3   → 14×14×32
                   MaxPool(2),                         #                  →  7×7×32
                   Aplanar(),                          # tensor → vector de 7·7·32 = 1568
                   Dense(1568, 10, softmax_act)])      # clasificador final
    fit!(cnn, X, onehot(y); epochs = 3, optimizer = Adam())

Igual que en una red densa, cada capa define forward! y backward!; por eso la
red, los costes, los optimizadores y el entrenamiento son exactamente los
mismos de NN.jl.

TENSORES (arrays de 4 dimensiones)
Dentro de la red, una capa convolucional recibe y devuelve un TENSOR
    A[i, j, c, e]  =  valor en la fila i, columna j, canal c, del ejemplo e
de tamaño (alto, ancho, canales, m). En la teoría se escribe a_{c,ij} (el
canal primero); en el código el canal va detrás de la fila y la columna porque
así cada mapa de características A[:, :, c, e] es una matriz normal (y Julia
guarda juntos en memoria los valores de cada mapa), y el ejemplo va el último,
igual que en las capas densas (un ejemplo por columna).

Los pesos de una capa convolucional son W[p, q, c_in, c_out]: el peso de la
posición (p, q) del filtro c_out sobre el canal de entrada c_in. Así,
W[:, :, c_in, c_out] es un filtro k×k que se puede dibujar como una imagen.

NOTACIÓN (la del tema)
    k  tamaño del filtro (k×k)     s  paso (stride)     p  relleno (padding)
    z  preactivación               a = σ(z)  activación
    δ = ∂C/∂z                      ventana de la salida (i, j):
                                   filas (i-1)s+1 : (i-1)s+k, columnas (j-1)s+1 : (j-1)s+k
    Tamaño de la salida:  h_out = ⌊(h + 2p - k)/s⌋ + 1   (y lo mismo para el ancho)

CONTENIDO
  1. Convolución de una imagen ... convolucion2d (un canal, una imagen: para experimentar)
  2. Capas ....................... Imagen, Conv, MaxPool, Aplanar
                                  (Conv con un producto de matrices: ventanas_en_columnas;
                                  la misma cuenta con bucles: convolucion_bucles, gradientes_bucles)
  3. Utilidades .................. filtros, mapas_caracteristicas
============================================================================#

export Imagen, Conv, MaxPool, Aplanar, convolucion2d, filtros, mapas_caracteristicas,
       convolucion_bucles, gradientes_bucles, ventanas_en_columnas

# Tamaño (alto o ancho) de la salida de una convolución:  ⌊(h + 2p - k)/s⌋ + 1
"""
    lado_salida(h, k, s, p) -> Int

Tamaño (alto o ancho) de la salida de una convolución con entrada de lado `h`,
filtro de lado `k`, paso (stride) `s` y relleno (padding) `p`:
⌊(h + 2p - k)/s⌋ + 1. Por ejemplo, 28 con k = 3, s = 1, p = 1 da 28.
"""
lado_salida(h, k, s, p) = div(h + 2p - k, s) + 1

# Tensor vacío (para las capas que aún no han visto datos)
const TENSOR_VACIO = Array{F, 4}(undef, 0, 0, 0, 0)

# Tamaños en forma de texto, p. ej. "28×28×16" (sin el nº de ejemplos)
"Tamaño de un tensor de imágenes como texto, p. ej. \"28×28×16\" (alto×ancho×canales, sin el número de ejemplos)."
texto_tamaño(alto, ancho, canales) = "$(alto)×$(ancho)×$(canales)"


#============================================================================
1. CONVOLUCIÓN (CORRELACIÓN CRUZADA) DE UNA IMAGEN CON UN FILTRO
============================================================================#

"""
    convolucion2d(a, W; stride = 1, padding = 0) -> matriz

Correlación cruzada (la "convolución" de las CNN) de una imagen `a` (matriz
h×w) con un filtro `W` (matriz k×k):

    (a ⋆ W)ᵢⱼ = Σₚ Σ_q ã[(i-1)s + p, (j-1)s + q] · W[p, q]

donde ã es la imagen rellenada con `padding` filas/columnas de ceros por cada
lado. Es la operación de una capa `Conv` para UNA imagen y UN canal, sin
sesgo ni activación: sirve para probar filtros a mano (bordes, desenfoque...).
"""
function convolucion2d(a::AbstractMatrix, W::AbstractMatrix; stride::Int = 1, padding::Int = 0)
    h, w = size(a)
    k = size(W, 1)
    s, relleno = stride, padding

    # 1. Relleno con ceros: ã es (h + 2p) × (w + 2p) y la imagen queda en el centro
    ã = zeros(Float64, h + 2relleno, w + 2relleno)
    ã[relleno+1:relleno+h, relleno+1:relleno+w] .= a

    # 2. Tamaño de la salida
    h_out = lado_salida(h, k, s, relleno)
    w_out = lado_salida(w, k, s, relleno)

    # 3. Deslizar el filtro: en cada posición (i, j), producto escalar entre
    #    la ventana de la imagen y el filtro
    salida = zeros(Float64, h_out, w_out)
    for i in 1:h_out, j in 1:w_out
        suma = 0.0
        for p in 1:k, q in 1:k
            suma += ã[(i-1)*s + p, (j-1)*s + q] * W[p, q]
        end
        salida[i, j] = suma
    end
    return salida
end


#============================================================================
2. CAPAS
============================================================================#

# ─── 2.1 Imagen: de vector de píxeles a tensor ────────────────────────────

"""
    Imagen(alto, ancho, canales = 1)

Primera capa de una CNN. No aprende nada: solo cambia la FORMA de los datos.
Recibe el lote como lo recibe una red densa (una columna de alto·ancho·canales
números por ejemplo, con los píxeles POR FILAS de la imagen, que es el formato
de `cargar_mnist`; si hay varios canales, primero todos los píxeles del canal
1, luego los del 2, etc.) y devuelve el tensor (alto, ancho, canales, m) con

    A[i, j, c, e] = píxel de la fila i, columna j y canal c del ejemplo e.

Gracias a ella, una CNN recibe la MISMA matriz X (un ejemplo por fila) que una
red densa, y se entrena con el mismo `fit!`.
"""
struct Imagen <: Capa
    alto::Int
    ancho::Int
    canales::Int
end
Imagen(alto::Int, ancho::Int) = Imagen(alto, ancho, 1)

# Posición, dentro de la columna de un ejemplo, del píxel (i, j) del canal c
# (píxeles por filas, un canal detrás de otro)
"""
    posicion_pixel(c::Imagen, i, j, canal) -> Int

Posición, dentro del vector (columna) de un ejemplo, del píxel de la fila `i`
y la columna `j` del canal `canal`: los píxeles van por filas y los canales,
uno detrás de otro (el formato de MNIST).
"""
posicion_pixel(c::Imagen, i, j, canal) = (canal - 1) * c.alto * c.ancho + (i - 1) * c.ancho + j

function forward!(c::Imagen, A_prev::AbstractMatrix)
    n, m = size(A_prev)
    n == c.alto * c.ancho * c.canales ||
        error("Imagen($(c.alto), $(c.ancho), $(c.canales)) espera $(c.alto * c.ancho * c.canales) valores por ejemplo, no $n")
    A = zeros(F, c.alto, c.ancho, c.canales, m)
    for e in 1:m, canal in 1:c.canales, j in 1:c.ancho, i in 1:c.alto
        A[i, j, canal, e] = A_prev[posicion_pixel(c, i, j, canal), e]
    end
    return A
end

# Hacia atrás se deshace la conversión: cada ∂C/∂(píxel) vuelve a su sitio en la columna
function backward!(c::Imagen, dA::AbstractArray{<:Real, 4})
    m = size(dA, 4)
    dA_prev = zeros(F, c.alto * c.ancho * c.canales, m)
    for e in 1:m, canal in 1:c.canales, j in 1:c.ancho, i in 1:c.alto
        dA_prev[posicion_pixel(c, i, j, canal), e] = dA[i, j, canal, e]
    end
    return dA_prev
end

describir(c::Imagen) = "Imagen(" * texto_tamaño(c.alto, c.ancho, c.canales) * ")"


# ─── 2.2 Capa convolucional ───────────────────────────────────────────────

"""
    Conv(C_in, C_out, k; stride = 1, padding = 0, activation = relu, init = "he")

Capa convolucional con `C_out` filtros de tamaño k×k sobre `C_in` canales:

    z[i, j, c_out] = b[c_out] + Σ_{c_in} Σₚ Σ_q W[p, q, c_in, c_out] · ã[(i-1)s + p, (j-1)s + q, c_in]
    a = σ(z)

(ã = entrada rellenada con `padding` ceros por cada lado).
  · W: pesos (k, k, C_in, C_out);  b: un sesgo por filtro (C_out).
  · Número de parámetros: k²·C_in·C_out + C_out.
  · Inicialización de W: "he" (ReLU, escala √(2/(k²·C_in))), "xavier"
    (sigmoide/tanh, escala √(2/(k²·C_in + k²·C_out))) u otra (0.01).
Guarda su entrada (ya rellenada), Z y A del último forward!, y los gradientes
dW, db del último backward!.
"""
mutable struct Conv <: Capa
    W::AbstractArray{F, 4}         # (k, k, C_in, C_out)
    b::AbstractVector{F}           # (C_out)
    stride::Int                    # s
    padding::Int                   # p
    activation::Activation
    entrada::AbstractArray{F, 4}   # ã: entrada rellenada con ceros (alto+2p, ancho+2p, C_in, m)
    columnas::AbstractMatrix{F}    # las ventanas de ã en columnas (ver ventanas_en_columnas)
    Z::AbstractArray{F, 4}         # preactivación (alto_out, ancho_out, C_out, m)
    A::AbstractArray{F, 4}         # activación    (alto_out, ancho_out, C_out, m)
    dW::AbstractArray{F, 4}
    db::AbstractVector{F}
end

function Conv(C_in::Int, C_out::Int, k::Int; stride::Int = 1, padding::Int = 0,
              activation::Activation = relu, init::String = "he")
    n_entrada = k * k * C_in          # cada neurona "ve" k·k·C_in valores
    n_salida = k * k * C_out
    escala = init == "he"     ? sqrt(F(2) / n_entrada) :
             init == "xavier" ? sqrt(F(2) / (n_entrada + n_salida)) : F(0.01)
    W = randn(F, k, k, C_in, C_out) .* escala
    b = zeros(F, C_out)
    return Conv(W, b, stride, padding, activation, TENSOR_VACIO, Matrix{F}(undef, 0, 0),
                TENSOR_VACIO, TENSOR_VACIO, zero(W), zero(b))
end

# Rellena con `p` filas/columnas de ceros por cada lado (padding) cada mapa del tensor
"""
    rellenar(A, p) -> Array{Float32, 4}

Relleno (padding) de ceros: añade `p` filas y columnas de ceros por cada lado
a cada mapa del tensor `A` (alto, ancho, canales, ejemplos). Así los filtros
también se centran en los bordes y, con p = (k - 1)/2 y paso 1, la salida de
la convolución tiene el mismo tamaño que la entrada. Con p = 0, `A` sin cambios.
"""
function rellenar(A::AbstractArray{<:Real, 4}, p::Int)
    alto, ancho, canales, m = size(A)
    p == 0 && return convert(Array{F, 4}, A)      # sin relleno: la misma entrada
    Ã = zeros(F, alto + 2p, ancho + 2p, canales, m)
    Ã[p+1:p+alto, p+1:p+ancho, :, :] .= A
    return Ã
end

"""
    convolucion_bucles(Ã, W, b, s) -> Z

La preactivación de una capa convolucional escrita TAL COMO SE DEFINE, con
bucles: para cada ejemplo e, filtro c_out y posición (i, j), el sesgo más la suma
de los productos del filtro por la ventana de la entrada (filas (i-1)s+1:(i-1)s+k,
columnas (j-1)s+1:(j-1)s+k) en todos los canales. `Ã` es la entrada ya
rellenada. Es la versión para entender; `forward!` hace la misma cuenta con un
producto de matrices (ver `ventanas_en_columnas`), mucho más rápido.
"""
function convolucion_bucles(Ã::AbstractArray{<:Real, 4}, W::AbstractArray{<:Real, 4}, b::AbstractVector, s::Int)
    k, _, C_in, C_out = size(W)
    alto_out = div(size(Ã, 1) - k, s) + 1
    ancho_out = div(size(Ã, 2) - k, s) + 1
    m = size(Ã, 4)
    Z = zeros(F, alto_out, ancho_out, C_out, m)
    # (@inbounds solo acelera: Julia no comprueba que los índices sean válidos)
    @inbounds for e in 1:m, c_out in 1:C_out, j in 1:ancho_out, i in 1:alto_out
        z = b[c_out]
        for c_in in 1:C_in, q in 1:k, p in 1:k
            z += W[p, q, c_in, c_out] * Ã[(i-1)*s + p, (j-1)*s + q, c_in, e]
        end
        Z[i, j, c_out, e] = z
    end
    return Z
end

"""
    ventanas_en_columnas(Ã, k, s) -> X

Copia cada ventana k×k×C_in de la entrada rellenada `Ã` en una COLUMNA de la
matriz `X`, que tiene k²·C_in filas y una columna por cada posición (i, j) de la
salida y cada ejemplo e (i la que más deprisa cambia, después j y después e).
Así, la convolución de TODOS los filtros sobre TODAS las ventanas es un solo
producto de matrices: con los filtros como filas de una matriz Wm (C_out × k²·C_in),
Zm = Wm · X. En inglés se conoce como *im2col* (de imagen a columnas).
"""
function ventanas_en_columnas(Ã::AbstractArray{<:Real, 4}, k::Int, s::Int)
    _, _, C_in, m = size(Ã)
    alto_out = div(size(Ã, 1) - k, s) + 1
    ancho_out = div(size(Ã, 2) - k, s) + 1
    X = zeros(F, k * k * C_in, alto_out * ancho_out * m)
    columna = 0
    @inbounds for e in 1:m, j in 1:ancho_out, i in 1:alto_out
        columna += 1
        fila = 0
        for c_in in 1:C_in, q in 1:k, p in 1:k        # el mismo orden que los pesos de un filtro
            fila += 1
            X[fila, columna] = Ã[(i-1)*s + p, (j-1)*s + q, c_in, e]
        end
    end
    return X
end

"""
    columnas_en_ventanas!(dÃ, dX, k, s)

La operación inversa de `ventanas_en_columnas`, para la retropropagación: suma
cada columna de `dX` en su ventana de `dÃ`. Las ventanas que se solapan
reciben una contribución de cada columna (por eso se SUMA y no se copia).
"""
function columnas_en_ventanas!(dÃ::AbstractArray{<:Real, 4}, dX::AbstractMatrix, k::Int, s::Int)
    _, _, C_in, m = size(dÃ)
    alto_out = div(size(dÃ, 1) - k, s) + 1
    ancho_out = div(size(dÃ, 2) - k, s) + 1
    columna = 0
    @inbounds for e in 1:m, j in 1:ancho_out, i in 1:alto_out
        columna += 1
        fila = 0
        for c_in in 1:C_in, q in 1:k, p in 1:k
            fila += 1
            dÃ[(i-1)*s + p, (j-1)*s + q, c_in, e] += dX[fila, columna]
        end
    end
    return dÃ
end

"""
    filtros_en_filas(W) -> Wm

Los filtros como filas de una matriz: la fila c_out es el filtro W[:, :, :, c_out]
puesto en fila, en el orden (p, q, c_in) de las columnas de ventanas_en_columnas.
"""
filtros_en_filas(W::AbstractArray{<:Real, 4}) = permutedims(reshape(W, :, size(W, 4)))

function forward!(c::Conv, A_prev::AbstractArray{<:Real, 4})
    k, _, C_in, C_out = size(c.W)
    s, relleno = c.stride, c.padding
    alto, ancho, canales, m = size(A_prev)
    canales == C_in || error("Conv espera $C_in canales de entrada y recibe $canales")

    # 1. Relleno con ceros (padding)
    Ã = rellenar(A_prev, relleno)
    c.entrada = Ã

    # 2. Tamaño de la salida: ⌊(h + 2p - k)/s⌋ + 1
    alto_out = lado_salida(alto, k, s, relleno)
    ancho_out = lado_salida(ancho, k, s, relleno)

    # 3. Preactivación, la misma cuenta que convolucion_bucles, pero con un solo
    #    producto de matrices: cada ventana es una columna de X y cada filtro una
    #    fila de Wm, así que Zm[c_out, columna] = filtro · ventana (+ sesgo).
    X = ventanas_en_columnas(Ã, k, s)                 # (k²·C_in) × (alto_out·ancho_out·m)
    c.columnas = X
    Zm = filtros_en_filas(c.W) * X .+ c.b             # C_out × (alto_out·ancho_out·m)
    #    Zm tiene los filtros en las filas; Z los quiere en la tercera dimensión
    c.Z = permutedims(reshape(Zm, C_out, alto_out, ancho_out, m), (2, 3, 1, 4))

    # 4. Activación, elemento a elemento: a = σ(z)
    c.A = c.activation.f(c.Z)
    return c.A
end

"""
    gradientes_bucles(Ã, W, δ, s) -> (dW, db, dÃ)

La retropropagación de una capa convolucional escrita con bucles, tal como sale
de la regla de la cadena: cada δ[i, j, c_out, e] "se esparce" sobre su ventana,
    dW[p, q, c_in, c_out] += δ · ã[(i-1)s + p, (j-1)s + q, c_in, e]
    dÃ[(i-1)s + p, (j-1)s + q, c_in, e] += W[p, q, c_in, c_out] · δ
    db[c_out] += δ
(sumas sobre el lote, sin dividir por m). Es la versión para entender;
`backward!` hace la misma cuenta con productos de matrices.
"""
function gradientes_bucles(Ã::AbstractArray{<:Real, 4}, W::AbstractArray{<:Real, 4}, δ::AbstractArray{<:Real, 4}, s::Int)
    k, _, C_in, C_out = size(W)
    alto_out, ancho_out, _, m = size(δ)
    dW = zeros(F, size(W))
    db = zeros(F, C_out)
    dÃ = zeros(F, size(Ã))
    @inbounds for e in 1:m, c_out in 1:C_out, j in 1:ancho_out, i in 1:alto_out
        d = δ[i, j, c_out, e]
        d == 0 && continue                 # (atajo: con ReLU muchos δ valen 0)
        db[c_out] += d
        for c_in in 1:C_in, q in 1:k, p in 1:k
            fila, col = (i-1)*s + p, (j-1)*s + q
            dW[p, q, c_in, c_out] += d * Ã[fila, col, c_in, e]
            dÃ[fila, col, c_in, e] += W[p, q, c_in, c_out] * d
        end
    end
    return dW, db, dÃ
end

# Retropropagación. Recibe dA = ∂C/∂a (la salida de esta capa) y:
#   1. δ = ∂C/∂z = dA ⊙ σ'(z)                                  (como en Dense)
#   2. Como en forward! Zm = Wm · X + b, las reglas de una capa densa dan
#        ∂C/∂Wm = δm · Xᵀ      ∂C/∂b = suma de δm por filas      ∂C/∂X = Wmᵀ · δm
#      (δm: δ con los filtros en las filas, como Zm). Es lo mismo que esparcir
#      cada δ sobre su ventana (gradientes_bucles), hecho con productos de matrices.
#   3. Cada columna de ∂C/∂X se devuelve a su ventana, sumando donde se solapan.
#   4. Como en Dense, dW y db se dividen por m (gradiente medio del lote); el
#      gradiente de la entrada no, porque es de cada ejemplo.
#   5. Se quita el relleno: los ceros añadidos no son parte de la entrada.
function backward!(c::Conv, dA::AbstractArray{<:Real, 4})
    k, _, C_in, C_out = size(c.W)
    s, relleno = c.stride, c.padding
    Ã = c.entrada
    m = size(c.Z, 4)

    # 1. δ = ∂C/∂z
    δ = dA .* c.activation.d(c.Z)

    # 2. Las reglas de la capa densa, con δ en la forma de Zm
    δm = reshape(permutedims(δ, (3, 1, 2, 4)), C_out, :)       # C_out × (alto_out·ancho_out·m)
    dWm = δm * permutedims(c.columnas)                          # C_out × (k²·C_in)
    db = vec(sum(δm, dims = 2))
    dX = permutedims(filtros_en_filas(c.W)) * δm                # (k²·C_in) × (alto_out·ancho_out·m)

    # 3. Cada columna de dX vuelve a su ventana
    dÃ = columnas_en_ventanas!(zeros(F, size(Ã)), dX, k, s)

    # 4. Gradiente medio del lote (dWm tiene los filtros en filas: se deshace)
    c.dW = reshape(permutedims(dWm), size(c.W)) ./ m
    c.db = db ./ m

    # 5. Quitar el relleno
    alto, ancho = size(Ã, 1) - 2relleno, size(Ã, 2) - 2relleno
    return dÃ[relleno+1:relleno+alto, relleno+1:relleno+ancho, :, :]
end

parametros(c::Conv) = [(c.W, c.dW), (c.b, c.db)]

function describir(c::Conv)
    k, _, C_in, C_out = size(c.W)
    texto = "Conv($C_in → $C_out, $(k)×$(k)"
    c.stride != 1 && (texto *= ", s=$(c.stride)")
    c.padding != 0 && (texto *= ", p=$(c.padding)")
    texto *= ", $(c.activation.nombre))"
    # Si la capa ya ha visto datos, también los tamaños de entrada y salida
    if !isempty(c.Z)
        alto, ancho = size(c.entrada, 1) - 2c.padding, size(c.entrada, 2) - 2c.padding
        texto *= "  " * texto_tamaño(alto, ancho, C_in) * " → " * texto_tamaño(size(c.Z, 1), size(c.Z, 2), C_out)
    end
    return texto
end


# ─── 2.3 Max-pooling ──────────────────────────────────────────────────────

"""
    MaxPool(t = 2)

Max-pooling con ventana t×t y paso t (ventanas sin solapamiento), en cada
canal por separado:

    a[i, j, c] = max { a_prev[(i-1)t + p, (j-1)t + q, c] : p, q = 1..t }

La salida mide ⌊alto/t⌋ × ⌊ancho/t⌋ (si no es múltiplo de t, las últimas
filas o columnas se ignoran). No tiene parámetros. Guarda DÓNDE estaba el
máximo de cada ventana, porque en la retropropagación el gradiente fluye solo
hacia ese elemento.
"""
mutable struct MaxPool <: Capa
    t::Int
    tam_entrada::NTuple{4, Int}     # tamaño del tensor de entrada del último forward!
    pos_max::Array{Int, 4}          # para cada valor de la salida, la posición (índice
                                    # lineal) en la entrada del máximo de su ventana
end
MaxPool(t::Int = 2) = MaxPool(t, (0, 0, 0, 0), Array{Int, 4}(undef, 0, 0, 0, 0))

function forward!(c::MaxPool, A_prev::AbstractArray{<:Real, 4})
    t = c.t
    alto, ancho, canales, m = size(A_prev)
    alto_out, ancho_out = div(alto, t), div(ancho, t)
    A = zeros(F, alto_out, ancho_out, canales, m)
    pos_max = zeros(Int, alto_out, ancho_out, canales, m)
    indice = LinearIndices(A_prev)     # indice[fila, col, canal, e] = posición lineal en A_prev
    @inbounds for e in 1:m, canal in 1:canales, j in 1:ancho_out, i in 1:alto_out
        # Recorrer la ventana t×t y quedarse con el mayor valor (y su posición)
        mayor, donde = typemin(F), 0
        for q in 1:t, p in 1:t
            fila, col = (i-1)*t + p, (j-1)*t + q
            if A_prev[fila, col, canal, e] > mayor
                mayor = A_prev[fila, col, canal, e]
                donde = indice[fila, col, canal, e]
            end
        end
        A[i, j, canal, e] = mayor
        pos_max[i, j, canal, e] = donde
    end
    c.tam_entrada = size(A_prev)
    c.pos_max = pos_max
    return A
end

# El gradiente de cada valor de la salida va ENTERO al elemento que fue el
# máximo de su ventana; los demás elementos reciben 0.
function backward!(c::MaxPool, dA::AbstractArray{<:Real, 4})
    dA_prev = zeros(F, c.tam_entrada)
    alto_out, ancho_out, canales, m = size(dA)
    @inbounds for e in 1:m, canal in 1:canales, j in 1:ancho_out, i in 1:alto_out
        dA_prev[c.pos_max[i, j, canal, e]] += dA[i, j, canal, e]
    end
    return dA_prev
end

function describir(c::MaxPool)
    texto = "MaxPool($(c.t)×$(c.t))"
    if c.tam_entrada[1] > 0
        alto, ancho, canales, _ = c.tam_entrada
        texto *= "  " * texto_tamaño(alto, ancho, canales) * " → " *
                 texto_tamaño(div(alto, c.t), div(ancho, c.t), canales)
    end
    return texto
end


# ─── 2.4 Aplanar: de tensor a vector, para pasar a una capa densa ──────────

"""
    Aplanar()

Convierte el tensor (alto, ancho, canales, m) en una matriz
(alto·ancho·canales, m): cada ejemplo pasa a ser un vector columna, que es lo
que recibe una capa `Dense`. El orden es el de Julia: primero varía la fila,
luego la columna y luego el canal. No tiene parámetros; en la
retropropagación, simplemente devuelve al gradiente la forma del tensor.

La capa `Dense` que va detrás debe tener alto·ancho·canales entradas (p. ej.
7·7·32 = 1568).
"""
mutable struct Aplanar <: Capa
    tam_entrada::NTuple{4, Int}
end
Aplanar() = Aplanar((0, 0, 0, 0))

function forward!(c::Aplanar, A_prev::AbstractArray{<:Real, 4})
    c.tam_entrada = size(A_prev)
    alto, ancho, canales, m = size(A_prev)
    return reshape(convert(Array{F, 4}, A_prev), alto * ancho * canales, m)
end

backward!(c::Aplanar, dA::AbstractMatrix) = reshape(convert(Matrix{F}, dA), c.tam_entrada)

function describir(c::Aplanar)
    c.tam_entrada[1] == 0 && return "Aplanar()"
    alto, ancho, canales, _ = c.tam_entrada
    return "Aplanar(" * texto_tamaño(alto, ancho, canales) * " → $(alto * ancho * canales))"
end


#============================================================================
3. UTILIDADES PARA VER LO QUE HA APRENDIDO LA RED
============================================================================#

"""
    filtros(capa::Conv; canal = 1) -> vector de matrices k×k

Los filtros de una capa convolucional sobre el canal de entrada `canal`
(W[:, :, canal, c_out] para cada c_out), listos para `dibujar_imagenes`.
"""
filtros(c::Conv; canal::Int = 1) = [c.W[:, :, canal, c_out] for c_out in 1:size(c.W, 4)]

"""
    mapas_caracteristicas(net, x, l) -> vector de matrices

Mapas de características que produce la capa `l` de la red (una `Conv` o un
`MaxPool`) para la imagen `x` (un vector, o una fila de X): una matriz por
canal, listas para `dibujar_imagenes`.
"""
function mapas_caracteristicas(net::Network, x::AbstractVecOrMat, l::Int)
    Xc = a_columnas(reshape(x, 1, :))          # un solo ejemplo, en formato interno
    A = forward!(net, Xc, 1:l)                 # propagar solo hasta la capa l
    ndims(A) == 4 || error("La capa $l no produce mapas de características (no es Conv ni MaxPool)")
    return [A[:, :, canal, 1] for canal in 1:size(A, 3)]
end
