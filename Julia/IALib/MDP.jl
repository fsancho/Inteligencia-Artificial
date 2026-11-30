#============================================================================

MDP.jl — Procesos de Decisión de Markov y aprendizaje por refuerzo

Un MDP describe un problema de decisión secuencial con efectos inciertos:
  · estados S y acciones A(s) (las acciones pueden depender del estado);
  · transiciones T(s′ | s, a): al hacer a en s, a qué estados se puede llegar
    y con qué probabilidad;
  · recompensas R(s, a) y un factor de descuento γ.

Resolverlo es encontrar una POLÍTICA π (qué hacer en cada estado) que
maximice la utilidad esperada. La librería implementa los métodos de
programación dinámica del tema (evaluación de políticas, iteración del valor,
de Gauss-Seidel y de la política), que USAN el modelo (T y R), y Q-learning,
que aprende sin conocerlo, solo probando acciones y observando lo que pasa.

CÓMO CARGARLA (desde la carpeta de una práctica):

    include("../../IALib/MDP.jl")

REPRESENTACIÓN: los estados pueden ser de cualquier tipo (números, símbolos,
tuplas...). Las funciones de valor y las políticas son DICCIONARIOS:
`U[s]` es el valor del estado s y `π[s]` la acción que la política elige en s.
Un estado sin acciones es ABSORBENTE: el proceso termina en él (valor 0).

ÍNDICE
  1. El modelo ................. MDP, acciones, sucesores, probabilidad, recompensa
  2. Anticipación .............. anticipacion, valores_Q, ventaja, politica_voraz
  3. Evaluación de políticas ... evaluar_politica_iterativa, evaluar_politica
  4. Resolución ................ actualizacion_bellman, iteracion_valor,
                                  gauss_seidel, iteracion_politica
  5. Simulación ................ paso, simular
  6. Aprendizaje por refuerzo .. q_learning, sarsa, politica_de_Q, valores_de_Q,
                                  experiencias (para Q-learning con una red)
  7. Gradiente de la política .. reinforce, politica_softmax
  8. Mundos de casillas ........ mundo_rejilla, FLECHAS
  9. POMDP ..................... POMDP, actualizar_creencia, probabilidad_observacion,
                                  mostrar_creencia, pbvi, valor_creencia, accion_creencia,
                                  creencias_alcanzables, qmdp, politica_qmdp,
                                  simular_pomdp, problema_tigre

============================================================================#

using LinearAlgebra
using Random


#============================================================================
1. EL MODELO
============================================================================#

"""
    MDP(estados, acciones, T, R, γ)

- `estados`: vector con todos los estados.
- `acciones`: vector con las acciones (las mismas en todos los estados) o una
  función `s -> vector de acciones` (vacío en los estados absorbentes).
- `T`: función `(s, a) -> vector de pares s′ => probabilidad` (solo los
  sucesores posibles; las probabilidades suman 1).
- `R`: función `(s, a) -> recompensa`.
- `γ`: factor de descuento, entre 0 y 1.
"""
struct MDP
    estados::Vector
    acciones
    T
    R
    γ::Float64
end

"Las acciones disponibles en el estado `s` (ninguna si es absorbente)."
acciones(mdp::MDP, s) = mdp.acciones isa Function ? mdp.acciones(s) : mdp.acciones

"Los sucesores de `s` al hacer `a`: vector de pares `s′ => T(s′ | s, a)`."
sucesores(mdp::MDP, s, a) = mdp.T(s, a)

"T(s′ | s, a): la probabilidad de llegar a `s′` al hacer `a` en `s`."
probabilidad(mdp::MDP, s, a, s′) = sum((p for (t, p) in sucesores(mdp, s, a) if t == s′); init = 0.0)

"R(s, a): la recompensa inmediata de hacer `a` en `s`."
recompensa(mdp::MDP, s, a) = mdp.R(s, a)

"¿Es `s` un estado ABSORBENTE (sin acciones)? En él termina el proceso y su valor es 0."
es_absorbente(mdp::MDP, s) =isempty(acciones(mdp, s))


#============================================================================
2. ANTICIPACIÓN (LOOKAHEAD)
   El valor de hacer a en s y, después, seguir con una función de valor U:
        Q(s, a) = R(s, a) + γ · Σ_{s′} T(s′ | s, a) · U(s′)
============================================================================#

"Q(s, a) = R(s, a) + γ Σ T(s′|s,a) U(s′): el valor de hacer `a` en `s` y seguir según `U`."
function anticipacion(mdp::MDP, U, s, a)
    futuro = sum(p * U[s′] for (s′, p) in sucesores(mdp, s, a))
    return recompensa(mdp, s, a) + mdp.γ * futuro
end

"Los valores Q(s, a) de todos los pares estado-acción, a partir de `U` (diccionario `(s, a) => Q`)."
valores_Q(mdp::MDP, U) = Dict((s, a) => anticipacion(mdp, U, s, a)
                              for s in mdp.estados for a in acciones(mdp, s))

"La función de ventaja A(s, a) = Q(s, a) − max_b Q(s, b), con Q calculada a partir de `U` (cero para las acciones voraces; si `U` es la óptima, es Q(s, a) − U(s))."
function ventaja(mdp::MDP, U)
    Q = valores_Q(mdp, U)
    return Dict((s, a) => q - maximum(Q[(s, b)] for b in acciones(mdp, s)) for ((s, a), q) in Q)
end

"""
    politica_voraz(mdp, U)

La política que, en cada estado, elige la acción de mayor anticipación según
`U` (en caso de empate, la primera de la lista de acciones).
"""
function politica_voraz(mdp::MDP, U)
    π = Dict()
    for s in mdp.estados
        es_absorbente(mdp, s) && continue
        acc = acciones(mdp, s)
        valores = [anticipacion(mdp, U, s, a) for a in acc]
        π[s] = acc[argmax(valores)]
    end
    return π
end


#============================================================================
3. EVALUACIÓN DE POLÍTICAS
   ¿Cuánto vale seguir una política π? La ecuación de Bellman de π,
        U(s) = R(s, π(s)) + γ Σ T(s′ | s, π(s)) U(s′),
   se puede resolver iterando (evaluación iterativa) o como un sistema lineal
   (evaluación exacta): (I − γ T^π) U = R^π.
============================================================================#

# La acción de la política en s (π puede ser un diccionario o una función).
# Si la política no dice nada de un estado (o dice una acción que no está
# disponible en él) y el estado tiene una sola acción posible, se usa esa: así
# no hace falta escribir la acción :salir de cada casilla terminal.
function _accion(mdp::MDP, π, s)
    acc = acciones(mdp, s)
    a = π isa AbstractDict ? get(π, s, nothing) : π(s)
    a in acc && return a
    length(acc) == 1 && return acc[1]
    error(a === nothing ? "La política no dice qué acción hacer en el estado $s" :
                          "La acción $a no está disponible en el estado $s")
end

"Valor 0 en todos los estados."
_ceros(mdp) = Dict(s => 0.0 for s in mdp.estados)

"""
    evaluar_politica_iterativa(mdp, π; iteraciones = 100)

Aplica `iteraciones` veces la ecuación de anticipación con la política `π`,
empezando por U = 0. Devuelve la función de valor (diccionario).
"""
function evaluar_politica_iterativa(mdp::MDP, π; iteraciones = 100)
    U = _ceros(mdp)
    for k in 1:iteraciones
        U = Dict(s => es_absorbente(mdp, s) ? 0.0 : anticipacion(mdp, U, s, _accion(mdp, π, s))
                 for s in mdp.estados)
    end
    return U
end

"""
    evaluar_politica(mdp, π)

Evaluación EXACTA: resuelve el sistema lineal (I − γ T^π) U = R^π, con una
ecuación por estado. Devuelve la función de valor (diccionario).
"""
function evaluar_politica(mdp::MDP, π)
    S = mdp.estados
    indice = Dict(s => i for (i, s) in enumerate(S))
    n = length(S)
    Tπ = zeros(n, n)                       # Tπ[i, j] = T(s_j | s_i, π(s_i))
    Rπ = zeros(n)
    for (i, s) in enumerate(S)
        es_absorbente(mdp, s) && continue  # fila de ceros: U(s) = 0
        a = _accion(mdp, π, s)
        Rπ[i] = recompensa(mdp, s, a)
        for (s′, p) in sucesores(mdp, s, a)
            Tπ[i, indice[s′]] += p
        end
    end
    valores = (I - mdp.γ * Tπ) \ Rπ
    return Dict(s => valores[i] for (i, s) in enumerate(S))
end


#============================================================================
4. RESOLUCIÓN: PROGRAMACIÓN DINÁMICA
============================================================================#

"""
    actualizacion_bellman(mdp, U, s)

max_a [R(s, a) + γ Σ T(s′ | s, a) U(s′)]: el mejor valor de `s` según `U`
(0 si `s` es absorbente).
"""
actualizacion_bellman(mdp::MDP, U, s) =
    es_absorbente(mdp, s) ? 0.0 : maximum(anticipacion(mdp, U, s, a) for a in acciones(mdp, s))

"""
    iteracion_valor(mdp; tolerancia = 1e-6, max_iteraciones = 1000)

Aplica la actualización de Bellman a todos los estados a la vez hasta que el
RESIDUO DE BELLMAN (el mayor cambio de un valor) baja de `tolerancia`.
Devuelve una tupla con nombre: `U` (función de valor), `π` (política voraz),
`historial` (la función de valor tras cada iteración, empezando por U = 0) y
`residuos` (el residuo de Bellman de cada iteración).
"""
function iteracion_valor(mdp::MDP; tolerancia = 1e-6, max_iteraciones = 1000)
    U = _ceros(mdp)
    historial = [U]
    residuos = Float64[]
    for k in 1:max_iteraciones
        nuevo = Dict(s => actualizacion_bellman(mdp, U, s) for s in mdp.estados)
        residuo = maximum(abs(nuevo[s] - U[s]) for s in mdp.estados)
        U = nuevo
        push!(historial, U)
        push!(residuos, residuo)
        residuo < tolerancia && break
    end
    return (U = U, π = politica_voraz(mdp, U), historial = historial, residuos = residuos)
end

"""
    gauss_seidel(mdp; tolerancia = 1e-6, max_iteraciones = 1000)

Iteración ASÍNCRONA del valor: recorre los estados en orden y actualiza cada
valor en el mismo diccionario, de modo que los siguientes estados ya usan los
valores nuevos. Devuelve lo mismo que `iteracion_valor`.
"""
function gauss_seidel(mdp::MDP; tolerancia = 1e-6, max_iteraciones = 1000)
    U = _ceros(mdp)
    historial = [copy(U)]
    residuos = Float64[]
    for k in 1:max_iteraciones
        residuo = 0.0
        for s in mdp.estados
            nuevo = actualizacion_bellman(mdp, U, s)
            residuo = max(residuo, abs(nuevo - U[s]))
            U[s] = nuevo                     # se actualiza en el sitio
        end
        push!(historial, copy(U))
        push!(residuos, residuo)
        residuo < tolerancia && break
    end
    return (U = U, π = politica_voraz(mdp, U), historial = historial, residuos = residuos)
end

"""
    iteracion_politica(mdp; π = nothing, max_iteraciones = 100)

Alterna la EVALUACIÓN exacta de la política actual y su MEJORA (la política
voraz respecto a su función de valor) hasta que la política no cambia. Si no
se da una política inicial, se toma la primera acción de cada estado.
Devuelve `U`, `π` y `historial` (las políticas de cada iteración).
"""
function iteracion_politica(mdp::MDP; π = nothing, max_iteraciones = 100)
    # La política inicial: la dada (completando los estados que no menciona) o,
    # si no se da, la primera acción de cada estado
    π = Dict(s => π === nothing ? first(acciones(mdp, s)) : _accion(mdp, π, s)
             for s in mdp.estados if !es_absorbente(mdp, s))
    historial = [π]
    U = evaluar_politica(mdp, π)
    for k in 1:max_iteraciones
        nueva = politica_voraz(mdp, U)
        # Si la acción actual empata con la mejor, se conserva (evita oscilar entre empates)
        for s in keys(nueva)
            if anticipacion(mdp, U, s, π[s]) >= anticipacion(mdp, U, s, nueva[s]) - 1e-12
                nueva[s] = π[s]
            end
        end
        nueva == π && break
        π = nueva
        push!(historial, π)
        U = evaluar_politica(mdp, π)
    end
    return (U = U, π = π, historial = historial)
end


#============================================================================
5. SIMULACIÓN
   Un agente que sigue una política en el mundo real no conoce el futuro: en
   cada paso, el entorno elige el sucesor al azar según T.
============================================================================#

"""
    paso(mdp, s, a; rng = Random.default_rng())

Lo que hace el ENTORNO: elige el siguiente estado al azar según T(· | s, a) y
devuelve el par `(s′, r)` con el nuevo estado y la recompensa obtenida.
"""
function paso(mdp::MDP, s, a; rng = Random.default_rng())
    u = rand(rng)
    acumulada = 0.0
    sucs = sucesores(mdp, s, a)
    for (s′, p) in sucs
        acumulada += p
        u <= acumulada && return (s′, recompensa(mdp, s, a))
    end
    return (first(sucs[end]), recompensa(mdp, s, a))   # por redondeo
end

"""
    simular(mdp, π, s0; max_pasos = 100, semilla = nothing)

Ejecuta la política `π` desde `s0` hasta llegar a un estado absorbente (o
`max_pasos`). Devuelve `estados` (la trayectoria), `recompensas` y `utilidad`
(la suma descontada de las recompensas obtenidas).
"""
function simular(mdp::MDP, π, s0; max_pasos = 100, semilla = nothing)
    rng = semilla === nothing ? Random.default_rng() : MersenneTwister(semilla)
    estados = Any[s0]
    recompensas = Float64[]
    s = s0
    for t in 1:max_pasos
        es_absorbente(mdp, s) && break
        s, r = paso(mdp, s, _accion(mdp, π, s); rng)
        push!(estados, s)
        push!(recompensas, r)
    end
    utilidad = sum((mdp.γ^(t - 1) * r for (t, r) in enumerate(recompensas)); init = 0.0)
    return (estados = estados, recompensas = recompensas, utilidad = utilidad)
end


#============================================================================
6. APRENDIZAJE POR REFUERZO: Q-LEARNING
   El agente NO conoce T ni R: solo puede actuar (`paso`) y observar a qué
   estado llega y qué recompensa recibe. Tras cada paso (s, a, r, s′) corrige
   su estimación de Q(s, a) hacia el valor observado:
        Q(s, a) ← Q(s, a) + α [ r + γ max_{a′} Q(s′, a′) − Q(s, a) ]
   Para explorar, elige una acción al azar con probabilidad ε (ε-voraz).
============================================================================#

# max_a Q(s, a) (0 en los estados absorbentes)
_mejor_Q(Q, mdp, s) = es_absorbente(mdp, s) ? 0.0 : maximum(get(Q, (s, a), 0.0) for a in acciones(mdp, s))

"""
    q_learning(mdp, s0; episodios = 500, α = 0.1, ε = 0.1, max_pasos = 200, semilla = 1)

Aprende los valores Q(s, a) jugando `episodios` episodios desde `s0` con una
política ε-voraz. Solo usa `paso` (el entorno): nunca consulta T ni R.
Devuelve `Q` (diccionario `(s, a) => valor`) y `utilidades` (la utilidad
descontada obtenida en cada episodio, para ver cómo mejora el agente).
"""
function q_learning(mdp::MDP, s0; episodios = 500, α = 0.1, ε = 0.1, max_pasos = 200, semilla = 1)
    rng = MersenneTwister(semilla)
    Q = Dict{Any, Float64}()
    utilidades = Float64[]
    for e in 1:episodios
        s = s0
        utilidad = 0.0
        for t in 1:max_pasos
            es_absorbente(mdp, s) && break
            acc = acciones(mdp, s)
            # ε-voraz: explorar (al azar) o explotar (la mejor acción conocida)
            if rand(rng) < ε
                a = rand(rng, acc)
            else
                a = acc[argmax([get(Q, (s, b), 0.0) for b in acc])]
            end
            s′, r = paso(mdp, s, a; rng)
            # Corrección hacia el valor observado (diferencia temporal)
            objetivo = r + mdp.γ * _mejor_Q(Q, mdp, s′)
            Q[(s, a)] = get(Q, (s, a), 0.0) + α * (objetivo - get(Q, (s, a), 0.0))
            utilidad += mdp.γ^(t - 1) * r
            s = s′
        end
        push!(utilidades, utilidad)
    end
    return (Q = Q, utilidades = utilidades)
end

"La política voraz respecto a los valores Q aprendidos: π(s) = argmax_a Q(s, a)."
function politica_de_Q(mdp::MDP, Q)
    π = Dict()
    for s in mdp.estados
        es_absorbente(mdp, s) && continue
        acc = acciones(mdp, s)
        π[s] = acc[argmax([get(Q, (s, a), 0.0) for a in acc])]
    end
    return π
end

"La función de valor que corresponde a Q: U(s) = max_a Q(s, a)."
valores_de_Q(mdp::MDP, Q) = Dict(s => _mejor_Q(Q, mdp, s) for s in mdp.estados)

# Acción ε-voraz según Q
function _epsilon_voraz(Q, mdp, s, ε, rng)
    acc = acciones(mdp, s)
    rand(rng) < ε && return rand(rng, acc)
    return acc[argmax([get(Q, (s, b), 0.0) for b in acc])]
end

"""
    sarsa(mdp, s0; episodios = 500, α = 0.1, ε = 0.1, max_pasos = 200, semilla = 1)

SARSA (estado, acción, recompensa, estado, acción): como Q-learning, pero el
objetivo de la corrección usa la acción a′ que el agente VA A HACER en s′
(elegida también de forma ε-voraz), no la mejor:
        Q(s, a) ← Q(s, a) + α [ r + γ Q(s′, a′) − Q(s, a) ]
Aprende el valor de la política que sigue de verdad, con su exploración
incluida ("on-policy"); Q-learning aprende el de la política voraz
("off-policy"). Devuelve lo mismo que `q_learning`.
"""
function sarsa(mdp::MDP, s0; episodios = 500, α = 0.1, ε = 0.1, max_pasos = 200, semilla = 1)
    rng = MersenneTwister(semilla)
    Q = Dict{Any, Float64}()
    utilidades = Float64[]
    for e in 1:episodios
        s = s0
        a = es_absorbente(mdp, s) ? nothing : _epsilon_voraz(Q, mdp, s, ε, rng)
        utilidad = 0.0
        for t in 1:max_pasos
            es_absorbente(mdp, s) && break
            s′, r = paso(mdp, s, a; rng)
            # La acción siguiente se elige YA, y es la que se usa en el objetivo
            a′ = es_absorbente(mdp, s′) ? nothing : _epsilon_voraz(Q, mdp, s′, ε, rng)
            siguiente = a′ === nothing ? 0.0 : get(Q, (s′, a′), 0.0)
            Q[(s, a)] = get(Q, (s, a), 0.0) + α * (r + mdp.γ * siguiente - get(Q, (s, a), 0.0))
            utilidad += mdp.γ^(t - 1) * r
            s, a = s′, a′
        end
        push!(utilidades, utilidad)
    end
    return (Q = Q, utilidades = utilidades)
end

"""
    experiencias(mdp, inicios; n = 2000, max_pasos = 50, semilla = 1)

Reúne `n` transiciones `(s, a, r, s′)` actuando AL AZAR desde estados
iniciales elegidos entre `inicios`. Es la "memoria" con la que se entrena una
red que aproxima Q (Q-learning ajustado): el agente explora primero y aprende
después, una y otra vez, de lo que ha guardado.
"""
function experiencias(mdp::MDP, inicios; n = 2000, max_pasos = 50, semilla = 1)
    rng = MersenneTwister(semilla)
    memoria = Tuple{Any, Any, Float64, Any}[]
    while length(memoria) < n
        s = rand(rng, inicios)
        for t in 1:max_pasos
            (es_absorbente(mdp, s) || length(memoria) >= n) && break
            a = rand(rng, acciones(mdp, s))
            s′, r = paso(mdp, s, a; rng)
            push!(memoria, (s, a, r, s′))
            s = s′
        end
    end
    return memoria
end


#============================================================================
7. GRADIENTE DE LA POLÍTICA: REINFORCE
   En lugar de aprender valores y deducir de ellos la política, se aprende
   DIRECTAMENTE una política estocástica con parámetros θ: aquí, una softmax
   con una preferencia θ[s, a] por cada acción en cada estado,
        π(a | s) = exp(θ[s, a]) / Σ_b exp(θ[s, b]).
   Tras cada episodio, para cada paso t, con G_t la utilidad obtenida desde ese
   paso, se sube la probabilidad de las acciones que dieron buenos resultados:
        θ[s_t, ·] ← θ[s_t, ·] + α γ^(t−1) (G_t − b) ∇ log π(a_t | s_t)      (t = 1, 2, …)
   donde ∇ log π(a_t | s_t) = 1[a = a_t] − π(a | s_t) y b es una LÍNEA BASE
   (la media de las utilidades anteriores), que reduce la varianza.
============================================================================#

"""
    politica_softmax(mdp, θ, s)

Las probabilidades de cada acción en `s` (vector, en el orden de `acciones(mdp, s)`)
de la política softmax con preferencias `θ` (diccionario `(s, a) => preferencia`).
"""
function politica_softmax(mdp::MDP, θ, s)
    prefs = [get(θ, (s, a), 0.0) for a in acciones(mdp, s)]
    e = exp.(prefs .- maximum(prefs))
    return e ./ sum(e)
end

"""
    reinforce(mdp, s0; episodios = 2000, α = 0.1, linea_base = true, max_pasos = 200, semilla = 1)

Aprende una política softmax con el algoritmo REINFORCE (Williams, 1992).
Devuelve `θ` (las preferencias), `π` (la acción más probable en cada estado)
y `utilidades` (la utilidad de cada episodio).
"""
function reinforce(mdp::MDP, s0; episodios = 2000, α = 0.1, linea_base = true, max_pasos = 200, semilla = 1)
    rng = MersenneTwister(semilla)
    θ = Dict{Any, Float64}()
    utilidades = Float64[]
    for e in 1:episodios
        # 1. Jugar un episodio completo con la política actual
        estados, accs, recompensas = Any[], Any[], Float64[]
        s = s0
        for t in 1:max_pasos
            es_absorbente(mdp, s) && break
            acc = acciones(mdp, s)
            p = politica_softmax(mdp, θ, s)
            a = acc[findfirst(cumsum(p) .>= rand(rng))]   # muestreo según π(· | s)
            s′, r = paso(mdp, s, a; rng)
            push!(estados, s); push!(accs, a); push!(recompensas, r)
            s = s′
        end
        # 2. Utilidad desde cada paso: G_t = r_t + γ r_{t+1} + ...
        T = length(recompensas)
        G = zeros(T)
        acumulado = 0.0
        for t in T:-1:1
            acumulado = recompensas[t] + mdp.γ * acumulado
            G[t] = acumulado
        end
        b = (linea_base && !isempty(utilidades)) ? sum(utilidades) / length(utilidades) : 0.0
        # 3. Subir la probabilidad de lo que salió bien (y bajar la de lo que salió mal)
        for t in 1:T
            s, a = estados[t], accs[t]
            p = politica_softmax(mdp, θ, s)
            for (k, b_acc) in enumerate(acciones(mdp, s))
                gradiente = (b_acc == a ? 1.0 : 0.0) - p[k]          # ∇ log π(a_t | s_t)
                θ[(s, b_acc)] = get(θ, (s, b_acc), 0.0) + α * mdp.γ^(t - 1) * (G[t] - b) * gradiente
            end
        end
        push!(utilidades, T == 0 ? 0.0 : G[1])
    end
    π = Dict(s => acciones(mdp, s)[argmax(politica_softmax(mdp, θ, s))]
             for s in mdp.estados if !es_absorbente(mdp, s))
    return (θ = θ, π = π, utilidades = utilidades)
end


#============================================================================
8. MUNDOS DE CASILLAS
   El ejemplo clásico: un agente se mueve por una rejilla. Cada movimiento
   tiene éxito con probabilidad `exito`; si no, se desvía a uno de los dos
   lados (mitad y mitad). Chocar con un borde o un muro deja al agente donde
   estaba. En una casilla terminal, la única acción, :salir, da su recompensa
   y lleva al estado absorbente :fin.
   Casilla (i, j) = fila i (la 1, arriba) y columna j, como en Vis.jl.
============================================================================#

"Flechas para dibujar las acciones de un mundo de casillas."
const FLECHAS = Dict(:arriba => "↑", :abajo => "↓", :izquierda => "←", :derecha => "→", :salir => "")

const _MOVIMIENTO = Dict(:arriba => (-1, 0), :abajo => (1, 0), :izquierda => (0, -1), :derecha => (0, 1))
const _LATERALES = Dict(:arriba => (:izquierda, :derecha), :abajo => (:izquierda, :derecha),
                        :izquierda => (:arriba, :abajo), :derecha => (:arriba, :abajo))

"""
    mundo_rejilla(filas, columnas; terminales, muros = [], r_paso = 0.0,
                  γ = 0.95, exito = 0.8)

Un MDP de un mundo de casillas. `terminales` es un diccionario casilla =>
recompensa, por ejemplo `Dict((1, 4) => 1.0, (2, 4) => -1.0)`; `muros`, una
lista de casillas bloqueadas; `r_paso`, la recompensa (normalmente negativa,
un coste) de cada movimiento.
"""
function mundo_rejilla(filas, columnas; terminales, muros = [], r_paso = 0.0, γ = 0.95, exito = 0.8)
    muros = Set(Tuple.(muros))
    casillas = [(i, j) for i in 1:filas for j in 1:columnas if !((i, j) in muros)]
    estados = vcat(casillas, [:fin])

    function mover(s, d)
        destino = s .+ _MOVIMIENTO[d]
        dentro = 1 <= destino[1] <= filas && 1 <= destino[2] <= columnas
        return (dentro && !(destino in muros)) ? destino : s
    end

    function acciones_de(s)
        s == :fin && return Symbol[]
        haskey(terminales, s) && return [:salir]
        return [:arriba, :abajo, :izquierda, :derecha]
    end

    function T(s, a)
        a == :salir && return [:fin => 1.0]
        lado1, lado2 = _LATERALES[a]
        resultado = Dict{Any, Float64}()
        for (d, p) in [(a, exito), (lado1, (1 - exito) / 2), (lado2, (1 - exito) / 2)]
            p > 0 || continue
            destino = mover(s, d)
            resultado[destino] = get(resultado, destino, 0.0) + p
        end
        return [s′ => p for (s′, p) in resultado]
    end

    R(s, a) = a == :salir ? terminales[s] : r_paso

    return MDP(estados, acciones_de, T, R, γ)
end


#============================================================================
9. OBSERVABILIDAD PARCIAL: POMDP
   El agente NO ve el estado: solo recibe una OBSERVACIÓN, que depende del
   estado al que llega, y tiene que decidir con su CREENCIA b, la
   distribución de probabilidad sobre los estados (un vector, en el orden de
   `estados`). Tras hacer a y observar o, la creencia se actualiza con la
   regla de Bayes, como en el filtrado de un HMM:
        b′(s′) ∝ O(o | a, s′) · Σ_s T(s′ | s, a) · b(s)
   La función de valor sobre las creencias es lineal a trozos y convexa: el
   máximo de unos VECTORES ALFA, U(b) = max_α α·b, cada uno con su acción.
============================================================================#

"""
    POMDP(estados, acciones, observaciones, T, O, R, γ)

Un MDP parcialmente observable:
- `estados`, `acciones`, `observaciones`: vectores (las acciones son las
  mismas en todos los estados y no hay estados absorbentes: si el problema
  "termina", se modela volviendo a empezar).
- `T`: función `(s, a) -> vector de pares s′ => probabilidad`, como en `MDP`.
- `O`: función `(a, s′) -> vector de pares o => probabilidad`: lo que se
  observa al llegar a `s′` tras hacer `a`.
- `R`: función `(s, a) -> recompensa`.
- `γ`: factor de descuento (menor que 1).

Al construirlo se calculan las matrices `Tm[a][s, s′]`, `Om[a][s′, o]` y
`Rm[s, a]` (por índices), que son las que usan los algoritmos. Una creencia
es un vector de probabilidades en el orden de `estados`.
"""
struct POMDP
    estados::Vector
    acciones::Vector
    observaciones::Vector
    T
    O
    R
    γ::Float64
    Tm::Dict
    Om::Dict
    Rm::Matrix{Float64}
end
function POMDP(estados, acciones, observaciones, T, O, R, γ)
    nS, nO = length(estados), length(observaciones)
    i_s = Dict(s => k for (k, s) in enumerate(estados))
    i_o = Dict(o => k for (k, o) in enumerate(observaciones))
    Tm, Om = Dict(), Dict()
    for a in acciones
        Tm[a] = zeros(nS, nS)
        Om[a] = zeros(nS, nO)
        for s in estados, (s′, p) in T(s, a)
            Tm[a][i_s[s], i_s[s′]] += p
        end
        for s′ in estados, (o, p) in O(a, s′)
            Om[a][i_s[s′], i_o[o]] += p
        end
        all(abs.(sum(Tm[a], dims = 2) .- 1) .< 1e-9) || error("T(s, $a) no suma 1 en algún estado")
        all(abs.(sum(Om[a], dims = 2) .- 1) .< 1e-9) || error("O($a, s′) no suma 1 en algún estado")
    end
    Rm = [R(s, a) for s in estados, a in acciones]
    return POMDP(collect(estados), collect(acciones), collect(observaciones), T, O, R, γ, Tm, Om, Rm)
end

_ia(p::POMDP, a) = findfirst(==(a), p.acciones)
_io(p::POMDP, o) = (k = findfirst(==(o), p.observaciones); k === nothing ? error("observación desconocida: $o") : k)

"""
    probabilidad_observacion(p, b, a, o)

P(o | b, a): la probabilidad de observar `o` tras hacer `a` con la creencia `b`.
"""
probabilidad_observacion(p::POMDP, b, a, o) = sum(p.Om[a][:, _io(p, o)] .* (p.Tm[a]' * b))

"""
    actualizar_creencia(p, b, a, o)

La creencia tras hacer `a` con la creencia `b` y observar `o` (regla de Bayes):

    b′(s′) ∝ O(o | a, s′) · Σ_s T(s′ | s, a) · b(s)

Primero se PREDICE adónde lleva la acción (`T`) y después se CORRIGE con la
observación (`O`): es el paso del filtrado de un HMM, con una acción.
"""
function actualizar_creencia(p::POMDP, b, a, o)
    prediccion = p.Tm[a]' * b                          # Σ_s T(s′|s,a) b(s)
    sin_normalizar = p.Om[a][:, _io(p, o)] .* prediccion
    total = sum(sin_normalizar)
    total > 0 || error("la observación $o es imposible con esa creencia y la acción $a")
    return sin_normalizar ./ total
end

"""
    mostrar_creencia(p, b; digitos = 3)

Escribe la creencia `b` como pares estado => probabilidad.
"""
mostrar_creencia(p::POMDP, b; digitos = 3) =
    println(join(["$s => $(round(x, digits = digitos))" for (s, x) in zip(p.estados, b)], ",  "))

"""
    U = valor_creencia(alfas, b)

El valor de la creencia `b` según un conjunto de vectores alfa (pares
`accion => α`): `max_α α·b`.
"""
valor_creencia(alfas, b) = maximum(sum(α .* b) for (_, α) in alfas)

"""
    a = accion_creencia(alfas, b)

La acción del vector alfa que da el máximo en la creencia `b`: la política
que define una función de valor de vectores alfa.
"""
accion_creencia(alfas, b) = first(alfas[argmax([sum(α .* b) for (_, α) in alfas])])

"""
    alfas = pbvi(p, creencias; tolerancia = 1e-4, max_iteraciones = 1000)

ITERACIÓN DEL VALOR BASADA EN PUNTOS (PBVI): aproxima la función de valor del
POMDP con un vector alfa por cada creencia de la lista `creencias`. En cada
iteración, para cada creencia b se hace la actualización de Bellman en ese
punto (backup):

  para cada acción a:
      para cada observación o: el vector alfa anterior que mejor valora la
          creencia a la que se llega, proyectado hacia atrás:
          g(s) = Σ_s′ T(s′|s,a) O(o|a,s′) α(s′)
      α_a = R(·, a) + γ · Σ_o g
  el nuevo vector de b es el α_a que da más valor en b (con su acción a)

Devuelve los vectores alfa como pares `accion => α` (sin repetidos). Cada
iteración alarga el horizonte en un paso; se para cuando el valor de ninguna
creencia de la lista cambia más que `tolerancia` (como parte de un vector muy
pesimista, el error inicial se reduce en un factor γ en cada iteración).
"""
function pbvi(p::POMDP, creencias; tolerancia = 1e-4, max_iteraciones::Int = 1000)
    nS = length(p.estados)
    # Al principio, un único vector pesimista: la peor recompensa para siempre
    alfas = [p.acciones[1] => fill(minimum(p.Rm) / (1 - p.γ), nS)]
    valores = [valor_creencia(alfas, b) for b in creencias]
    for _ in 1:max_iteraciones
        nuevos = Pair{Any, Vector{Float64}}[]
        for b in creencias
            mejor, mejor_valor = nothing, -Inf
            for a in p.acciones
                α_a = p.Rm[:, _ia(p, a)]
                for k in eachindex(p.observaciones)
                    # proyecciones de los vectores anteriores con (a, o)
                    proyecciones = [p.Tm[a] * (p.Om[a][:, k] .* α) for (_, α) in alfas]
                    g = proyecciones[argmax([sum(g .* b) for g in proyecciones])]
                    α_a = α_a .+ p.γ .* g
                end
                v = sum(α_a .* b)
                v > mejor_valor && ((mejor, mejor_valor) = (a => α_a, v))
            end
            any(x -> first(x) == first(mejor) && isapprox(last(x), last(mejor); atol = 1e-9), nuevos) ||
                push!(nuevos, mejor)
        end
        alfas = nuevos
        nuevos_valores = [valor_creencia(alfas, b) for b in creencias]
        cambio = maximum(abs.(nuevos_valores .- valores))
        valores = nuevos_valores
        cambio < tolerancia && break
    end
    return alfas
end

"""
    Q = qmdp(p)

La aproximación QMDP: resuelve el MDP SUBYACENTE (como si el agente viera el
estado) con iteración del valor y devuelve la matriz `Q[s, a]` (por índices).
La política QMDP elige, en la creencia b, la acción que maximiza Σ_s b(s) Q(s, a)
(`politica_qmdp`). Supone que la incertidumbre desaparece tras un paso, así que
no valora las acciones que solo sirven para informarse.
"""
function qmdp(p::POMDP; tolerancia = 1e-8, max_iteraciones = 10_000)
    nS = length(p.estados)
    U = zeros(nS)
    Q = copy(p.Rm)
    for _ in 1:max_iteraciones
        Q = hcat([p.Rm[:, k] .+ p.γ .* (p.Tm[a] * U) for (k, a) in enumerate(p.acciones)]...)
        U_nuevo = vec(maximum(Q, dims = 2))
        maximum(abs.(U_nuevo .- U)) < tolerancia && (U = U_nuevo; break)
        U = U_nuevo
    end
    return Q
end

"""
    politica_qmdp(p, Q)

La política de la aproximación QMDP: una función `b -> acción` que elige la
acción que maximiza Σ_s b(s) Q(s, a).
"""
politica_qmdp(p::POMDP, Q) = b -> p.acciones[argmax(vec(b' * Q))]

"""
    creencias_alcanzables(p, b0; n = 100, profundidad = 10, semilla = 1)

Hasta `n` creencias distintas a las que se llega desde `b0` con acciones al
azar (y las observaciones que salgan, según el modelo): los puntos en los que
merece la pena aproximar la función de valor con `pbvi`.
"""
function creencias_alcanzables(p::POMDP, b0; n::Int = 100, profundidad::Int = 10, semilla = 1)
    rng = MersenneTwister(semilla)
    creencias = [collect(Float64, b0)]
    intentos = 0
    while length(creencias) < n && intentos < 50n
        intentos += 1
        b = collect(Float64, b0)
        s = _muestrear_indice(b, rng)
        for _ in 1:rand(rng, 1:profundidad)
            a = rand(rng, p.acciones)
            s = _muestrear_indice(p.Tm[a][s, :], rng)
            o = p.observaciones[_muestrear_indice(p.Om[a][s, :], rng)]
            b = actualizar_creencia(p, b, a, o)
        end
        any(c -> isapprox(c, b; atol = 1e-6), creencias) || push!(creencias, b)
    end
    return creencias
end

# Un índice al azar según el vector de probabilidades `w`
function _muestrear_indice(w, rng)
    u = rand(rng) * sum(w)
    acumulada = 0.0
    for (k, x) in enumerate(w)
        acumulada += x
        u <= acumulada && return k
    end
    return length(w)
end

"""
    simular_pomdp(p, politica, s0, b0; pasos = 100, semilla = nothing)

Simula al agente: en cada paso, la política elige una acción con la CREENCIA
(`politica(b)`; el agente nunca ve el estado), el entorno pasa a un nuevo
estado y emite una observación, y el agente actualiza su creencia. Devuelve
`estados`, `creencias`, `acciones`, `observaciones`, `recompensas` y
`utilidad` (la suma descontada de las recompensas).
"""
function simular_pomdp(p::POMDP, politica, s0, b0; pasos::Int = 100, semilla = nothing)
    rng = semilla === nothing ? Random.default_rng() : MersenneTwister(semilla)
    i_s = findfirst(==(s0), p.estados)
    b = collect(Float64, b0)
    estados, creencias = Any[s0], [b]
    acs, obs, recompensas = Any[], Any[], Float64[]
    for _ in 1:pasos
        a = politica(b)
        push!(recompensas, p.Rm[i_s, _ia(p, a)])
        i_s = _muestrear_indice(p.Tm[a][i_s, :], rng)
        o = p.observaciones[_muestrear_indice(p.Om[a][i_s, :], rng)]
        b = actualizar_creencia(p, b, a, o)
        push!(acs, a); push!(obs, o); push!(estados, p.estados[i_s]); push!(creencias, b)
    end
    utilidad = sum(p.γ^(t - 1) * r for (t, r) in enumerate(recompensas))
    return (estados = estados, creencias = creencias, acciones = acs, observaciones = obs,
            recompensas = recompensas, utilidad = utilidad)
end

"""
    problema_tigre(; acierto = 0.85, γ = 0.95)

El problema del TIGRE (Kaelbling, Littman y Cassandra, 1998): detrás de una de
dos puertas hay un tigre y detrás de la otra, un tesoro. Estados `:tigre_izq`
y `:tigre_der`. Acciones: `:escuchar` (−1; oye al tigre en el lado correcto con
probabilidad `acierto`, y el tigre no se mueve), `:abrir_izq` y `:abrir_der`
(+10 si hay tesoro, −100 si hay tigre; después, el problema vuelve a empezar
con el tigre en una puerta al azar y la observación no informa de nada).
Observaciones: `:oye_izq` y `:oye_der`.
"""
function problema_tigre(; acierto = 0.85, γ = 0.95)
    estados = [:tigre_izq, :tigre_der]
    acciones = [:escuchar, :abrir_izq, :abrir_der]
    observaciones = [:oye_izq, :oye_der]
    T(s, a) = a == :escuchar ? [s => 1.0] : [:tigre_izq => 0.5, :tigre_der => 0.5]
    function O(a, s′)
        a != :escuchar && return [:oye_izq => 0.5, :oye_der => 0.5]
        bien = s′ == :tigre_izq ? :oye_izq : :oye_der
        mal = bien == :oye_izq ? :oye_der : :oye_izq
        return [bien => acierto, mal => 1 - acierto]
    end
    function R(s, a)
        a == :escuchar && return -1.0
        tigre_detras = (a == :abrir_izq && s == :tigre_izq) || (a == :abrir_der && s == :tigre_der)
        return tigre_detras ? -100.0 : 10.0
    end
    return POMDP(estados, acciones, observaciones, T, O, R, γ)
end
