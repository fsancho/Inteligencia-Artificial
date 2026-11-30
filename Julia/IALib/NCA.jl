#============================================================================

NCA.jl — Autómatas celulares neuronales

Un autómata celular cuya regla local NO la escribimos nosotros: es una pequeña
red neuronal, la MISMA en todas las células, que se APRENDE por descenso por
gradiente para que, partiendo de una sola célula viva, la rejilla CREZCA hasta
formar una figura dada (Mordvintsev, Randazzo, Niklasson y Levin, "Growing Neural
Cellular Automata", Distill, 2020).

    include("../../IALib/NCA.jl")

    objetivo = figura_nca(:corazon)                 # la forma que debe crecer (16 × 16)
    nca = entrenar_nca(objetivo).nca                # unos minutos
    estados = crecer(nca, semilla_nca(nca), 60)     # 60 pasos desde una célula
    dibujar_nca(estados[end])

CONTENIDO
  1. El estado ........... cada célula tiene C canales: el 1 es VISIBLE (cuánto está
                           "viva", entre 0 y 1) y los demás son ocultos (su memoria)
  2. Un paso ............. percibir (canales y su gradiente, con filtros de Sobel),
                           red local (perceptron de una capa oculta), actualización
                           estocástica y máscara de vida
  3. Aprender la regla ... retropropagación A TRAVÉS DEL TIEMPO (escrita a mano),
                           Adam, comprobación del gradiente
  4. Guardar y cargar .... guardar_nca, cargar_nca (con Serialization)
  5. Dibujar ............. dibujar_nca, animar_nca

Sin paquetes externos (Random, LinearAlgebra, Serialization) salvo Plots (Vis.jl).
Es una versión reducida: rejillas pequeñas, una sola figura en escala de grises y,
aunque usa el "fondo" de estados del artículo original (para que la figura no solo
crezca, sino que se mantenga), sin dañar los estados durante el entrenamiento (con
lo que el artículo enseña a la red a regenerar la figura).

============================================================================#

using Random
using LinearAlgebra
using Serialization
include("Vis.jl")


#============================================================================
1-2. EL ESTADO Y UN PASO DEL AUTÓMATA
   Estado: un array n × m × C. Un paso, en cada célula a la vez:
     1. PERCIBIR: para cada canal, su valor y su gradiente horizontal y
        vertical (filtros de Sobel sobre las 8 vecinas): 3C números.
     2. Una red LOCAL (la misma en todas las células) da el CAMBIO del estado:
        Δ = W2 · relu(W1 · p + b1).
     3. Actualización ESTOCÁSTICA: cada célula aplica su cambio solo con
        probabilidad 1/2 (no hay un reloj global que las sincronice).
     4. VIDA: una célula sigue viva si, antes y después del cambio, ella o alguna
        vecina tiene el canal visible > 0,1; las muertas se ponen a 0. Así la
        figura solo crece desde dentro.
============================================================================#

"Un autómata celular neuronal: número de canales y los pesos de su red local."
mutable struct NCA
    canales::Int
    W1::Matrix{Float64}          # oculta × 3C
    b1::Vector{Float64}
    W2::Matrix{Float64}          # C × oculta
end

"""
    NCA(; canales = 8, oculta = 32, semilla = 1)

Una red local nueva: W1 al azar (pequeña) y W2 = 0, de forma que al principio el
autómata no cambia nada (como en el artículo original).
"""
NCA(; canales::Int = 8, oculta::Int = 32, semilla = 1) =
    (rng = MersenneTwister(semilla);
     NCA(canales, randn(rng, oculta, 3canales) .* sqrt(2 / (3canales)), zeros(oculta), zeros(canales, oculta)))

const SOBEL_X = [-1 0 1; -2 0 2; -1 0 1] ./ 8
const SOBEL_Y = permutedims(SOBEL_X)

"Convolución 3 × 3 de cada canal con el filtro `K` (con ceros fuera de la rejilla)."
function _conv3(X::Array{Float64, 3}, K)
    n, m, C = size(X)
    Y = zeros(n, m, C)
    for c in 1:C, j in 1:m, i in 1:n, b in -1:1, a in -1:1
        (1 <= i + a <= n && 1 <= j + b <= m) || continue
        Y[i, j, c] += K[a + 2, b + 2] * X[i + a, j + b, c]
    end
    return Y
end
# La traspuesta de _conv3 (para retropropagar): convolución con el filtro girado 180°
_conv3_t(G::Array{Float64, 3}, K) = _conv3(G, rot180(K))

"Percepción de todas las células: matriz (n·m) × 3C, una fila por célula: [valores, ∂x, ∂y]."
function percibir_nca(S::Array{Float64, 3})
    n, m, C = size(S)
    return hcat(reshape(S, n * m, C), reshape(_conv3(S, SOBEL_X), n * m, C), reshape(_conv3(S, SOBEL_Y), n * m, C))
end

"Máscara de vida: células con el canal visible > 0,1 en su vecindario 3 × 3."
function viva(S::Array{Float64, 3})
    n, m, _ = size(S)
    return [any(S[a, b, 1] > 0.1 for a in max(1, i - 1):min(n, i + 1), b in max(1, j - 1):min(m, j + 1)) for i in 1:n, j in 1:m]
end

"""
    paso_nca(nca, S; rng, prob = 0.5) -> nuevo estado

Un paso del autómata: percibir, red local, actualización estocástica (cada célula con
probabilidad `prob`) y máscara de vida.
"""
function paso_nca(nca::NCA, S::Array{Float64, 3}; rng = Random.GLOBAL_RNG, prob = 0.5)
    S2, _ = _paso_guardando(nca, S, rng, prob)
    return S2
end

# Un paso, guardando lo necesario para retropropagar
function _paso_guardando(nca::NCA, S, rng, prob)
    n, m, C = size(S)
    vivas_antes = viva(S)
    P = percibir_nca(S)                                   # N × 3C
    Z = P * nca.W1' .+ nca.b1'                            # N × oculta
    H = max.(Z, 0)
    D = H * nca.W2'                                       # N × C: el cambio propuesto
    dispara = rand(rng, n * m) .< prob                    # actualización estocástica
    S_med = S .+ reshape(D .* dispara, n, m, C)
    vivas = vivas_antes .& viva(S_med)
    S_nuevo = S_med .* vivas
    return S_nuevo, (P = P, Z = Z, H = H, dispara = dispara, vivas = vivas)
end

"El estado inicial: una sola célula viva (todos sus canales a 1) en el centro de una rejilla n × m."
function semilla_nca(nca::NCA; n = 16, m = 16)
    S = zeros(n, m, nca.canales)
    S[(n + 1) ÷ 2, (m + 1) ÷ 2, :] .= 1
    return S
end

"""
    crecer(nca, S, pasos; semilla = 1) -> estados

Aplica el autómata `pasos` veces desde el estado `S`. Devuelve todos los estados.
"""
function crecer(nca::NCA, S::Array{Float64, 3}, pasos::Int; semilla = 1)
    rng = MersenneTwister(semilla)
    estados = [S]
    for _ in 1:pasos
        push!(estados, paso_nca(nca, estados[end]; rng))
    end
    return estados
end


#============================================================================
3. APRENDER LA REGLA
   El error es la diferencia (cuadrática media) entre el canal visible tras T
   pasos y la figura objetivo. Como cada paso depende del anterior, el gradiente
   hay que propagarlo hacia atrás por los T pasos: RETROPROPAGACIÓN A TRAVÉS DEL
   TIEMPO, la misma idea que en las redes recurrentes. Las máscaras (vida y
   actualización estocástica) se tratan como constantes.
============================================================================#

"""
    perdida_y_gradiente(nca, S0, objetivo, T; rng) -> (perdida, gW1, gb1, gW2, estado_final)

Ejecuta T pasos desde `S0` guardando los intermedios, calcula el error del canal
visible con el `objetivo` (matriz n × m con valores entre 0 y 1) y propaga el
gradiente hacia atrás por los T pasos.
"""
function perdida_y_gradiente(nca::NCA, S0, objetivo, T::Int; rng = Random.GLOBAL_RNG)
    n, m, C = size(S0)
    N = n * m
    estados, guardado = [S0], []
    for _ in 1:T
        S, g = _paso_guardando(nca, estados[end], rng, 0.5)
        push!(estados, S); push!(guardado, g)
    end
    error = estados[end][:, :, 1] .- objetivo
    perdida = sum(error .^ 2) / N
    G = zeros(n, m, C)                                    # ∂pérdida/∂estado
    G[:, :, 1] = 2 .* error ./ N
    gW1, gb1, gW2 = zero(nca.W1), zero(nca.b1), zero(nca.W2)
    for t in T:-1:1
        g = guardado[t]
        G = G .* g.vivas                                  # máscara de vida (constante)
        Gd = reshape(G, N, C) .* g.dispara                # ∂/∂D (solo las que dispararon)
        gW2 .+= Gd' * g.H
        GZ = (Gd * nca.W2) .* (g.Z .> 0)                  # a través de la ReLU
        gW1 .+= GZ' * g.P
        gb1 .+= vec(sum(GZ, dims = 1))
        GP = GZ * nca.W1                                  # ∂/∂percepción: N × 3C
        Gs = reshape(GP[:, 1:C], n, m, C) .+ _conv3_t(reshape(GP[:, C+1:2C], n, m, C), SOBEL_X) .+
             _conv3_t(reshape(GP[:, 2C+1:3C], n, m, C), SOBEL_Y)
        G = G .+ Gs                                       # S_t = S_{t-1} + ... ⇒ suma de los dos caminos
    end
    return perdida, gW1, gb1, gW2, estados[end]
end

"""
    comprobar_gradiente(nca, objetivo; T = 5, h = 1e-6)

Compara el gradiente de `perdida_y_gradiente` con el de DIFERENCIAS FINITAS en unos
pesos al azar (con la misma semilla en las dos evaluaciones, para que las máscaras
estocásticas sean las mismas). Devuelve el mayor error relativo.
"""
function comprobar_gradiente(nca::NCA, objetivo; T::Int = 5, h = 1e-6)
    S0 = semilla_nca(nca; n = size(objetivo, 1), m = size(objetivo, 2))
    f(x) = perdida_y_gradiente(x, S0, objetivo, T; rng = MersenneTwister(7))
    _, gW1, _, gW2, _ = f(nca)
    peor = 0.0
    for (M, gM) in ((nca.W1, gW1), (nca.W2, gW2)), k in rand(MersenneTwister(3), eachindex(M), 5)
        orig = M[k]
        M[k] = orig + h; mas = f(nca)[1]
        M[k] = orig - h; menos = f(nca)[1]
        M[k] = orig
        numerico = (mas - menos) / 2h
        peor = max(peor, abs(numerico - gM[k]) / max(abs(numerico) + abs(gM[k]), 1e-12))
    end
    return peor
end

"""
    entrenar_nca(objetivo; canales = 8, oculta = 32, iteraciones = 4000, η = 1e-3,
                 pasos = 30:45, fondo = 16, semilla = 1, cada = 500)

Aprende la regla local para que la figura `objetivo` (matriz de valores entre 0 y 1)
crezca desde una célula: en cada iteración ejecuta un número de pasos al azar dentro
de `pasos`, calcula el gradiente y actualiza los pesos con Adam (normalizando el
gradiente, como en el artículo).
Para que la figura no solo CREZCA sino que se MANTENGA, se usa un FONDO de `fondo`
estados (como en el artículo): cada iteración parte de uno de ellos (al principio,
todos son la célula inicial) y su estado final vuelve al fondo; de vez en cuando, uno se
sustituye por la célula inicial, para no olvidar cómo se crece. Así la red aprende
también a continuar desde una figura ya crecida. Con `fondo = 0`, siempre se parte
de la célula inicial. Devuelve el autómata entrenado y la historia de errores.
"""
function entrenar_nca(objetivo; canales::Int = 8, oculta::Int = 32, iteraciones::Int = 4000, η = 1e-3,
                      pasos = 30:45, fondo::Int = 16, semilla = 1, cada::Int = 500)
    rng = MersenneTwister(semilla)
    nca = NCA(; canales, oculta, semilla)
    S0 = semilla_nca(nca; n = size(objetivo, 1), m = size(objetivo, 2))
    params = (nca.W1, nca.b1, nca.W2)
    mom = [zero(p) for p in params]
    vel = [zero(p) for p in params]
    β1, β2 = 0.9, 0.999
    historia = Float64[]
    estados_fondo = [copy(S0) for _ in 1:fondo]
    for it in 1:iteraciones
        k = fondo > 0 ? rand(rng, 1:fondo) : 0
        inicio = k == 0 || rand(rng) < 0.25 ? S0 : estados_fondo[k]   # a veces, volver a empezar
        perdida, gW1, gb1, gW2, final = perdida_y_gradiente(nca, inicio, objetivo, rand(rng, pasos); rng)
        k > 0 && (estados_fondo[k] = final)
        gs = (gW1, gb1, gW2)
        push!(historia, perdida)
        for (k, (p, g)) in enumerate(zip(params, gs))
            g = g ./ (norm(g) + 1e-8)                      # gradiente normalizado
            mom[k] .= β1 .* mom[k] .+ (1 - β1) .* g
            vel[k] .= β2 .* vel[k] .+ (1 - β2) .* g .^ 2
            p .-= η .* (mom[k] ./ (1 - β1^it)) ./ (sqrt.(vel[k] ./ (1 - β2^it)) .+ 1e-8)
        end
        cada > 0 && it % cada == 0 && println("iteración ", it, ": error = ", round(perdida, digits = 5))
    end
    return (nca = nca, historia = historia)
end

"""
    figura_nca(nombre; n = 16) -> matriz n × n

Figuras objetivo de ejemplo (valores 0 y 1): `:corazon`, `:anillo` o `:cruz`.
"""
function figura_nca(nombre::Symbol; n::Int = 16)
    c = (n + 1) / 2
    if nombre == :corazon
        f(x, y) = (x^2 + y^2 - 1)^3 - x^2 * y^3 <= 0
        return [Float64(f((j - c) / (0.38n), (c - i) / (0.38n) + 0.15)) for i in 1:n, j in 1:n]
    elseif nombre == :anillo
        return [Float64(0.2n <= hypot(i - c, j - c) <= 0.38n) for i in 1:n, j in 1:n]
    elseif nombre == :cruz
        return [Float64(abs(i - c) <= 0.12n && abs(j - c) <= 0.4n || abs(j - c) <= 0.12n && abs(i - c) <= 0.4n) for i in 1:n, j in 1:n]
    end
    error("figura desconocida: $nombre")
end


#============================================================================
4. GUARDAR Y CARGAR
============================================================================#

# Se guardan solo los números (un NamedTuple), no el tipo NCA: así el fichero se puede
# cargar aunque la librería se haya incluido en otro módulo (por ejemplo, en el servidor
# de los bloques ejecutables), donde el tipo no se llama igual que al guardarlo.

"Guarda los pesos del autómata en un fichero (con Serialization)."
guardar_nca(ruta, nca::NCA) = serialize(ruta, (canales = nca.canales, W1 = nca.W1, b1 = nca.b1, W2 = nca.W2))

"Carga un autómata guardado con `guardar_nca`."
function cargar_nca(ruta)
    d = deserialize(ruta)
    return NCA(d.canales, d.W1, d.b1, d.W2)
end


#============================================================================
5. DIBUJAR
============================================================================#

"Dibuja el canal visible de un estado (blanco = 0, negro = 1, como las demás rejillas del libro)."
dibujar_nca(S::Array{Float64, 3}; titulo = "") =
    heatmap(clamp.(S[:, :, 1], 0, 1), yflip = true, color = cgrad(:grays, rev = true), clims = (0, 1),
            colorbar = false, aspect_ratio = :equal, axis = false, ticks = false, title = titulo,
            titlefontsize = 11, size = (300, 320))

"Anima el crecimiento (`estados` de `crecer`), un fotograma cada `cada` pasos, con `animar` de Vis.jl."
animar_nca(estados; cada = 2, fps = 8, archivo = "nca.gif") =
    animar(estados[1:cada:end], S -> dibujar_nca(S); fps, archivo, pasos = true)
