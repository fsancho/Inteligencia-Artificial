#============================================================================

Opt.jl — Librería del tema de Optimización

Se carga con `include("../../IALib/Opt.jl")` desde la carpeta de un tema de Julia/Practicas. Contiene:

  0. Ascenso de colinas ......... ascenso_colinas, ascenso_colinas_estocastico
  1. Templado Simulado .......... SA
  2. Descenso por gradiente ..... gradient_descent, sgd (mini-batches)
  3. Variantes con momento ...... gd_momentum, nesterov
  4. Métodos adaptativos ........ adagrad, rmsprop, adam
  5. Enjambre de partículas ..... swarmFit (PSO; complemento, no está en la teoría)
  6. Algoritmos genéticos ....... algoritmo_genetico, seleccion_torneo y operadores de
                                  cruce y mutación (bits, permutaciones, números reales)

Todos reciben la función a optimizar (y su gradiente, si lo usan) como
ARGUMENTO, y ninguno dibuja nada. Para ver lo que hacen, los ficheros de
ejemplo usan `Vis.jl` y "espían" esas funciones con `registrar_llamadas`.

Los métodos de gradiente devuelven `(θ, history)`, con
`history = [(f(θ₀), ‖∇f(θ₀)‖), (f(θ₁), ‖∇f(θ₁)‖), ...]`.

============================================================================#

# ============================================
# Ascenso de colinas (Hill Climbing)
# ============================================
#
# Como en todo el tema, MINIMIZAMOS la energía: "ascender" la colina de la
# calidad es "descender" por la energía. Las dos versiones se detienen en
# cuanto no encuentran un vecino mejor: por eso se quedan atrapadas en el
# primer óptimo local que encuentran (que es lo que el Templado Simulado
# intenta evitar).

"""
    ascenso_colinas(Energia, s0, vecinos; max_iter = 10_000)

Ascenso de colinas de MÁXIMA PENDIENTE: en cada paso genera TODOS los vecinos
del estado actual (`vecinos(s)` devuelve un vector de estados) y se mueve al
mejor, si mejora al actual. Si ninguno mejora, para: es un óptimo local.
Devuelve `(s, E, pasos)`: el estado final, su energía y los pasos dados.
"""
function ascenso_colinas(Energia::Function, s0, vecinos::Function; max_iter = 10_000)
    s = s0
    E = Energia(s0)
    for paso in 1:max_iter
        # Evaluamos todos los vecinos y nos quedamos con el mejor
        candidatos = vecinos(s)
        energias = [Energia(v) for v in candidatos]
        i = argmin(energias)
        if energias[i] < E
            s = candidatos[i]          # el mejor vecino mejora: nos movemos
            E = energias[i]
        else
            return s, E, paso - 1      # ningún vecino mejora: óptimo local
        end
    end
    return s, E, max_iter
end

"""
    ascenso_colinas_estocastico(Energia, s0, vecino; max_fallos = 1000)

Ascenso de colinas ESTOCÁSTICO (o de primera mejora): en cada paso genera UN
vecino al azar (`vecino(s)`, la misma función que usa `SA`) y se mueve a él
solo si es MEJOR. Como no mira todos los vecinos, no puede estar seguro de
estar en un óptimo local: para tras `max_fallos` intentos seguidos sin mejora.
Es exactamente un Templado Simulado con temperatura 0 (nunca acepta empeorar).
Devuelve `(s, E, pasos)`: el estado final, su energía y las mejoras realizadas.
"""
function ascenso_colinas_estocastico(Energia::Function, s0, vecino::Function; max_fallos = 1000)
    s = s0
    E = Energia(s0)
    pasos = 0
    fallos = 0
    while fallos < max_fallos
        s1 = vecino(s)
        E1 = Energia(s1)
        if E1 < E
            s, E = s1, E1              # mejora: nos movemos
            pasos += 1
            fallos = 0
        else
            fallos += 1                # no mejora: lo descartamos
        end
    end
    return s, E, pasos
end


# ============================================
# Templado Simulado (Simulated Annealing)
# ============================================

"""
    SA(Energia, s0, Rep, vecino, T_min, tasa_T, ac_eq; T0 = 1.0)

Implementación básica del Templado Simulado. Depende de:
- `Energia::Function`: Función de energía/fitness a minimizar (toma estados).
- `s0`: Estado inicial.
- `Rep:Int`: Número de intentos por ciclo (para cada valor de T).
- `vecino::Function`: Función que devuelve un vecino del estado actual.
- `T_min::Float64`: Valor mínimo de T.
- `tasa_T::Float64`: Tasa de enfriamiento (% de disminución de T en cada ciclo).
- `ac_eq::Bool`: Indica si se acepta el cambio cuando ΔE=0.
- `T0`: Temperatura inicial (opcional, 1.0 por defecto). Debe estar en la misma
  escala que los incrementos de energía ΔE del problema: si los ΔE típicos son
  del orden de 100, con T0 = 1 casi nunca se aceptará un estado peor.

Un estado peor (ΔE > 0) se acepta con probabilidad exp(-ΔE/T) (criterio de
Metropolis): más probable cuanto mayor es T y cuanto menor es el empeoramiento.
Devuelve el mejor estado encontrado y su energía: `(sbest, Ebest)`.
"""
function SA(Energia::Function, s0, Rep::Int, vecino::Function, T_min::Float64,
            tasa_T::Float64, ac_eq::Bool; T0 = 1.0)
    # Datos de partida
    T = T0
    sbest = s0
    Ebest = E0 = Energia(s0)

    # El algoritmo itera hasta alcanzar la T_min
    while T > T_min

        # Hacemos Rep pruebas para un T fijo
        for _ in 1:Rep
            s1 = vecino(s0)           # Tomamos un vecino (generador)
            E1 = Energia(s1)          # Calculamos su energía
            ΔE = E1 - E0              # y el incremento de energía

            # Se acepta si la energía disminuye, si es igual (y se permite), o
            # si aumenta pero tenemos suerte: probabilidad exp(-ΔE/T)
            if ΔE < 0 || (ac_eq && ΔE == 0) || (ΔE > 0 && rand() < exp(-ΔE / T))
                    s0 = s1                 # saltamos a ese estado
                    E0 = E1
                    # Si el nuevo estado es el mejor
                    if E0 < Ebest
                        sbest = s0              # lo almacenamos
                        Ebest = E0
                    end
            end
        end

        # Actualizamos T
        T = T * (1 - tasa_T / 100)  
    end

    # Devolvemos el mejor estado encontrado, y su energía
    return sbest, Ebest
end


# ============================================
# DESCENSO DE GRADIENTE BÁSICO
# ============================================

using LinearAlgebra

"""
    gradient_descent(f, grad_f, θ₀; η=0.01, max_iter=1000, tol=1e-6)

Descenso de gradiente básico (batch).

# Argumentos
- `f`: función objetivo f(θ) → escalar
- `grad_f`: gradiente ∇f(θ) → vector
- `θ₀`: punto inicial
- `η`: tasa de aprendizaje
- `max_iter`: máximo de iteraciones
- `tol`: tolerancia para convergencia (norma del gradiente)

# Retorna
- `θ_opt`: parámetros optimizados
- `history`: historial de valores [f(θ), ‖∇f‖]
"""
function gradient_descent(f, grad_f, θ₀; η=0.01, max_iter=1000, tol=1e-6)
    θ = copy(θ₀)
    history = Vector{Tuple{Float64, Float64}}()
    
    for t in 1:max_iter
        g = grad_f(θ)
        f_val = f(θ)
        grad_norm = norm(g)
        
        push!(history, (f_val, grad_norm))
        
        # Criterio de parada
        if grad_norm < tol
            println("Convergencia alcanzada en iteración $t")
            return θ, history
        end
        
        # Actualización
        θ = θ .- η .* g
    end
    
    println("Máximo de iteraciones alcanzado")
    return θ, history
end




# ============================================
# DESCENSO ESTOCÁSTICO POR MINI-BATCHES
# ============================================

using Random

"""
    sgd(f_batch, grad_batch, θ₀, data; η=0.01, batch_size=32, epochs=100, tol=1e-6,
        verbose=true)

SGD con mini-batches: en cada paso el gradiente se calcula solo con un trozo
(mini-batch) de los datos, elegido tras barajarlos al empezar cada época.

# Argumentos
- `f_batch`: pérdida para un batch f(θ, batch_indices) → escalar
- `grad_batch`: gradiente para un batch ∇f(θ, batch_indices) → vector
- `θ₀`: punto inicial
- `data`: datos de entrenamiento (tupla cuyo primer elemento tiene una fila por muestra)
- `batch_size`: tamaño del mini-batch
- `epochs`: épocas de entrenamiento (una época = una pasada por todos los datos)
- `tol`: se para si, al final de una época, ‖∇f‖ sobre TODOS los datos es menor

# Retorna
- `θ_opt`: parámetros optimizados
- `history`: un elemento por época: (iteraciones hechas, f(θ) con todos los datos, ‖∇f‖)
"""
function sgd(f_batch, grad_batch, θ₀, data;
             η=0.01, batch_size=32, epochs=100, tol=1e-6, verbose=true)

    θ = copy(θ₀)
    n = size(data[1], 1)  # número de muestras (número de filas)
    n_batches = ceil(Int, n / batch_size)
    history = Vector{Tuple{Int, Float64, Float64}}()  # (iter, loss, grad_norm)
    iter = 0

    for epoch in 1:epochs
        # Barajar datos cada época
        indices = shuffle(1:n)

        for b in 1:n_batches
            batch_idx = indices[(b-1)*batch_size+1 : min(b*batch_size, n)]

            g = grad_batch(θ, batch_idx)     # gradiente "ruidoso" (solo un batch)
            θ = θ .- η .* g
            iter += 1
        end

        # Al final de cada época evaluamos con TODOS los datos (para monitorizar)
        full_loss = f_batch(θ, 1:n)
        full_grad_norm = norm(grad_batch(θ, 1:n))
        push!(history, (iter, full_loss, full_grad_norm))

        if verbose && epoch % 10 == 0
            println("Época $epoch: pérdida = $full_loss")
        end

        # Criterio de parada
        if full_grad_norm < tol
            verbose && println("Convergencia en la época $epoch")
            return θ, history
        end
    end

    return θ, history
end




# ============================================
# MOMENTUM (GD con Momentum)
# ============================================

"""
    gd_momentum(f, grad_f, θ₀; η=0.01, β=0.9, max_iter=1000, tol=1e-6)

GD con momentum. β=0 recupera GD estándar.
"""
function gd_momentum(f, grad_f, θ₀; η=0.01, β=0.9, max_iter=1000, tol=1e-6)
    θ = copy(θ₀)
    v = zero(θ)  # velocidad inicial
    history = Vector{Tuple{Float64, Float64}}()
    
    for t in 1:max_iter
        g = grad_f(θ)
        f_val = f(θ)
        grad_norm = norm(g)
        
        push!(history, (f_val, grad_norm))
        
        if grad_norm < tol
            println("Convergencia en iteración $t")
            return θ, history
        end
        
        # Actualizar velocidad y parámetros
        v = β .* v .+ g          # acumular momentum
        θ = θ .- η .* v          # moverse con velocidad
    end
    
    return θ, history
end


# ============================================
# NESTEROV ACCELERATED GRADIENT (NAG)
# ============================================

"""
    nesterov(f, grad_f, θ₀; η=0.01, β=0.9, max_iter=1000, tol=1e-6)

Momentum de Nesterov: evalúa el gradiente en la posición "adelantada", es decir,
donde nos llevaría la inercia si no hubiera gradiente: θ - η·β·v (el paso con
momento es θ - η·v, y v se multiplica por β antes de sumarle el gradiente).
"""
function nesterov(f, grad_f, θ₀; η=0.01, β=0.9, max_iter=1000, tol=1e-6)
    θ = copy(θ₀)
    v = zero(θ)
    history = Vector{Tuple{Float64, Float64}}()

    for t in 1:max_iter
        # Posición "adelantada" donde evaluamos el gradiente
        θ_lookahead = θ .- η .* β .* v
        
        g = grad_f(θ_lookahead)
        f_val = f(θ)
        grad_norm = norm(g)
        
        push!(history, (f_val, grad_norm))
        
        if grad_norm < tol
            println("Convergencia en iteración $t")
            return θ, history
        end
        
        v = β .* v .+ g
        θ = θ .- η .* v
    end
    
    return θ, history
end

# ============================================
# ADAGRAD
# ============================================

"""
    adagrad(f, grad_f, θ₀; η=0.01, ε=1e-8, max_iter=1000, tol=1e-6)

AdaGrad: adapta η por coordenada. Bueno para datos sparse, malo para
optimización profunda (acumulación infinita de gradientes).
"""
function adagrad(f, grad_f, θ₀; η=0.01, ε=1e-8, max_iter=1000, tol=1e-6)
    θ = copy(θ₀)
    r = zero(θ)  # acumulador de gradientes cuadrados
    history = Vector{Tuple{Float64, Float64}}()
    
    for t in 1:max_iter
        g = grad_f(θ)
        f_val = f(θ)
        grad_norm = norm(g)
        
        push!(history, (f_val, grad_norm))
        
        if grad_norm < tol
            println("Convergencia en iteración $t")
            return θ, history
        end
        
        r = r .+ g.^2                    # acumular cuadrados
        θ = θ .- (η ./ (sqrt.(r) .+ ε)) .* g   # adaptar por coordenada
    end
    
    return θ, history
end

# ============================================
# RMSPROP
# ============================================

"""
    rmsprop(f, grad_f, θ₀; η=0.001, β=0.9, ε=1e-8, max_iter=1000, tol=1e-6)

RMSprop: media móvil exponencial de gradientes cuadrados.
"""
function rmsprop(f, grad_f, θ₀; η=0.001, β=0.9, ε=1e-8, max_iter=1000, tol=1e-6)
    θ = copy(θ₀)
    r = zero(θ)  # media móvil de g²
    history = Vector{Tuple{Float64, Float64}}()
    
    for t in 1:max_iter
        g = grad_f(θ)
        f_val = f(θ)
        grad_norm = norm(g)
        
        push!(history, (f_val, grad_norm))
        
        if grad_norm < tol
            println("Convergencia en iteración $t")
            return θ, history
        end
        
        r = β .* r .+ (1 - β) .* g.^2    # EMA de cuadrados
        θ = θ .- (η ./ (sqrt.(r) .+ ε)) .* g
    end
    
    return θ, history
end

# ============================================
# ADAM
# ============================================

"""
    adam(f, grad_f, θ₀; η=0.001, β₁=0.9, β₂=0.999, ε=1e-8, 
         max_iter=1000, tol=1e-6)

Adam: Adaptive Moment Estimation. Combina momentum (primer momento)
y RMSprop (segundo momento) con corrección de sesgo.

# Hiperparámetros estándar (no tocar sin buena razón):
- β₁ = 0.9  (decaimiento del momentum)
- β₂ = 0.999 (decaimiento del segundo momento)
- η = 0.001 (tasa de aprendizaje base)
"""
function adam(f, grad_f, θ₀; η=0.001, β₁=0.9, β₂=0.999, ε=1e-8, 
              max_iter=1000, tol=1e-6)
    θ = copy(θ₀)
    m = zero(θ)  # primer momento (media móvil de gradientes)
    v = zero(θ)  # segundo momento (media móvil de cuadrados)
    history = Vector{Tuple{Float64, Float64}}()
    
    for t in 1:max_iter
        g = grad_f(θ)
        f_val = f(θ)
        grad_norm = norm(g)
        
        push!(history, (f_val, grad_norm))
        
        if grad_norm < tol
            println("Convergencia en iteración $t")
            return θ, history
        end
        
        # Actualizar momentos
        m = β₁ .* m .+ (1 - β₁) .* g
        v = β₂ .* v .+ (1 - β₂) .* g.^2
        
        # Corrección de sesgo (crucial en las primeras iteraciones)
        m_hat = m ./ (1 - β₁^t)
        v_hat = v ./ (1 - β₂^t)
        
        # Actualización
        θ = θ .- (η ./ (sqrt.(v_hat) .+ ε)) .* m_hat
    end
    
    return θ, history
end


# ============================================
# OPTIMIZACIÓN POR ENJAMBRE DE PARTÍCULAS (PSO)
# ============================================

#=
Complemento (no se desarrolla en la teoría del tema): un método basado en una
POBLACIÓN de soluciones. Cada partícula es un punto del espacio de búsqueda que
se mueve con una velocidad que combina tres tendencias:
  - inercia ............ seguir moviéndose como hasta ahora (como el momento),
  - memoria propia ..... volver hacia la mejor posición que ELLA ha visitado,
  - memoria social ..... ir hacia la mejor posición que han visitado sus VECINAS.
Igual que el Templado Simulado, solo necesita evaluar la función (no su gradiente).
=#

"""
    swarmFit(f, dim; nParticle=20, nIter=100, nNeighbor=5, w=0.72, c1=1.49, c2=1.49)

Minimiza `f` (que recibe un vector de `dim` números) con un enjambre de partículas.
Todas las coordenadas se buscan en [0, 1]: si el problema usa otros rangos,
`f` debe hacer la conversión (es lo que hacen los ejemplos).

- `nParticle`: número de partículas del enjambre.
- `nIter`: número de iteraciones (movimientos de todo el enjambre).
- `nNeighbor`: tamaño del vecindario de cada partícula (las partículas forman un
  anillo y cada una se fija en las `nNeighbor` más cercanas en él, incluida ella).
- `w`, `c1`, `c2`: pesos de la inercia, la memoria propia y la memoria social.

Devuelve la mejor posición encontrada y su valor: `(mejor_posicion, mejor_valor)`.
"""
function swarmFit(f, dim; nParticle=20, nIter=100, nNeighbor=5, w=0.72, c1=1.49, c2=1.49)
    # Posiciones y velocidades iniciales al azar
    X = [rand(dim) for _ in 1:nParticle]                 # posición de cada partícula
    V = [(rand(dim) .- 0.5) .* 0.2 for _ in 1:nParticle]  # velocidad de cada partícula

    # Memoria de cada partícula: la mejor posición que ha visitado y su valor
    P = [copy(x) for x in X]
    fP = [f(x) for x in X]

    # Vecindario en anillo: la partícula i se fija en i-k, ..., i, ..., i+k
    k = nNeighbor ÷ 2
    vecindario(i) = [mod1(i + d, nParticle) for d in -k:k]

    for _ in 1:nIter
        for i in 1:nParticle
            # Mejor posición conocida por el vecindario de i (memoria social)
            mejor_vecina = argmin(j -> fP[j], vecindario(i))
            G = P[mejor_vecina]

            # Nueva velocidad = inercia + atracción a su mejor + atracción a la mejor vecina
            V[i] = w .* V[i] .+ c1 .* rand(dim) .* (P[i] .- X[i]) .+ c2 .* rand(dim) .* (G .- X[i])
            # Nueva posición (sin salir de [0, 1])
            X[i] = clamp.(X[i] .+ V[i], 0.0, 1.0)

            # ¿Ha mejorado su propia marca?
            fx = f(X[i])
            if fx < fP[i]
                P[i] = copy(X[i])
                fP[i] = fx
            end
        end
    end

    # La mejor de todas las memorias
    mejor = argmin(fP)
    return P[mejor], fP[mejor]
end


# ============================================
# 6. ALGORITMOS GENÉTICOS
# ============================================
#=
Un ALGORITMO GENÉTICO no mejora UN estado, como el ascenso de colinas o el
templado, sino una POBLACIÓN de estados (individuos), imitando la evolución:

    población inicial al azar
    en cada generación:
        SELECCIÓN ..... se eligen padres, con más probabilidad cuanto mejores son
        CRUCE ......... dos padres se combinan en un hijo (mezclan sus "genes")
        MUTACIÓN ...... el hijo cambia un poco al azar (explora cosas nuevas)
        ÉLITE ......... los mejores pasan tal cual a la generación siguiente

Como en todo el tema, se MINIMIZA la energía (lo que en los algoritmos
genéticos suele llamarse aptitud, *fitness*, se maximiza: es lo mismo
cambiando el signo). El algoritmo no sabe nada del problema: todo lo que
depende de él son cuatro funciones que se le pasan como argumento (la
energía, crear un individuo al azar, cruzar dos y mutar uno), igual que al
templado se le pasan la energía y la función vecino.

Operadores ya hechos para tres representaciones habituales:
  · cadenas de bits ......... cruce_un_punto, mutacion_bits
  · permutaciones ........... cruce_orden, mutacion_inversion
  · vectores de números ..... cruce_aritmetico, mutacion_gaussiana
=#

"""
    seleccion_torneo(poblacion, energias, k) -> individuo

SELECCIÓN POR TORNEO: se eligen `k` individuos al azar y gana el de MENOR
energía. Con k grande, casi siempre gana uno de los mejores (mucha presión
selectiva, se converge deprisa); con k = 1, la selección es al azar.
"""
function seleccion_torneo(poblacion, energias, k::Int)
    participantes = rand(1:length(poblacion), k)
    return poblacion[participantes[argmin(energias[participantes])]]
end

"""
    algoritmo_genetico(Energia, nuevo, cruce, mutacion; tamaño = 100, generaciones = 200,
                       p_cruce = 0.9, p_mutacion = 0.2, torneo = 3, elite = 2,
                       semilla = nothing) -> (mejor, E_mejor, historial)

Minimiza `Energia` con un algoritmo genético. El problema se describe con:
  · `Energia(x)`: lo que se minimiza;
  · `nuevo()`: un individuo al azar (para la población inicial);
  · `cruce(a, b)`: un hijo de los padres a y b;
  · `mutacion(x)`: una copia de x con un cambio pequeño al azar.
En cada generación, los `elite` mejores pasan tal cual, y el resto de la nueva
población son hijos: dos padres elegidos por torneo (de tamaño `torneo`) se
cruzan con probabilidad `p_cruce` (si no, el hijo es una copia del primero) y
el hijo se muta con probabilidad `p_mutacion`.
Devuelve el mejor individuo encontrado, su energía y un historial con, para
cada generación, la energía del mejor (`mejor`), la media de la población
(`media`) y la proporción de individuos distintos (`diversidad`).
"""
function algoritmo_genetico(Energia::Function, nuevo::Function, cruce::Function, mutacion::Function;
                            tamaño::Int = 100, generaciones::Int = 200, p_cruce::Real = 0.9,
                            p_mutacion::Real = 0.2, torneo::Int = 3, elite::Int = 2, semilla = nothing)
    semilla === nothing || Random.seed!(semilla)
    poblacion = [nuevo() for _ in 1:tamaño]
    energias = [Energia(x) for x in poblacion]
    historial = (mejor = Float64[], media = Float64[], diversidad = Float64[])

    for _ in 1:generaciones
        # Lo que se apunta de esta generación
        push!(historial.mejor, minimum(energias))
        push!(historial.media, sum(energias) / tamaño)
        push!(historial.diversidad, length(unique(poblacion)) / tamaño)

        # ÉLITE: los mejores pasan tal cual
        orden = sortperm(energias)
        nueva = [poblacion[i] for i in orden[1:elite]]
        # El resto: hijos de padres elegidos por torneo
        while length(nueva) < tamaño
            padre = seleccion_torneo(poblacion, energias, torneo)
            madre = seleccion_torneo(poblacion, energias, torneo)
            hijo = rand() < p_cruce ? cruce(padre, madre) : copy(padre)
            if rand() < p_mutacion
                hijo = mutacion(hijo)
            end
            push!(nueva, hijo)
        end
        poblacion = nueva
        energias = [Energia(x) for x in poblacion]
    end

    i = argmin(energias)
    return poblacion[i], energias[i], historial
end

# --- Cadenas de bits (vectores de Bool) ---

"""
    cruce_un_punto(a, b) -> hijo

CRUCE DE UN PUNTO: se elige un punto de corte al azar y el hijo toma el
principio de `a` y el final de `b`. Sirve para cualquier vector en el que cada
posición sea independiente (bits, números...).
"""
function cruce_un_punto(a, b)
    c = rand(1:length(a) - 1)
    return vcat(a[1:c], b[c+1:end])
end

"""
    mutacion_bits(x; p = 1/length(x)) -> copia mutada

Cambia cada bit de `x` con probabilidad `p` (por defecto, en media uno por individuo).
"""
mutacion_bits(x; p = 1 / length(x)) = [rand() < p ? !b : b for b in x]

# --- Permutaciones (rutas del viajante, órdenes...) ---

"""
    cruce_orden(a, b) -> hijo

CRUCE DE ORDEN (OX) para permutaciones: el hijo copia de `a` un tramo al azar,
en su sitio, y completa las posiciones restantes con los elementos que faltan
en el ORDEN en que aparecen en `b`. Así el hijo es siempre una permutación
válida (un cruce de un punto repetiría y perdería elementos).
"""
function cruce_orden(a, b)
    n = length(a)
    i, j = minmax(rand(1:n), rand(1:n))
    hijo = similar(a)
    hijo[i:j] = a[i:j]
    usados = Set(a[i:j])
    resto = [x for x in b if !(x in usados)]          # los que faltan, en el orden de b
    huecos = [k for k in 1:n if !(i <= k <= j)]
    hijo[huecos] = resto
    return hijo
end

"""
    mutacion_inversion(perm) -> copia mutada

Invierte el orden de un tramo al azar de la permutación (en una ruta del
viajante, es cambiar dos aristas: el mismo vecino que usa el templado).
"""
function mutacion_inversion(perm)
    p = copy(perm)
    i, j = minmax(rand(1:length(p)), rand(1:length(p)))
    p[i:j] = reverse(p[i:j])
    return p
end

# --- Vectores de números reales ---

"""
    cruce_aritmetico(a, b) -> hijo

El hijo es un punto al azar del segmento entre los padres: λ·a + (1 - λ)·b,
con λ al azar en [0, 1] (un λ distinto para cada componente).
"""
cruce_aritmetico(a, b) = (λ = rand(length(a)); λ .* a .+ (1 .- λ) .* b)

"""
    mutacion_gaussiana(x; σ = 0.1) -> copia mutada

Suma a cada componente un número al azar de una normal de media 0 y desviación `σ`.
"""
mutacion_gaussiana(x; σ = 0.1) = x .+ σ .* randn(length(x))

