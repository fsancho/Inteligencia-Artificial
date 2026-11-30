#============================================================================

Ejemplo_Control_KNN.jl — Control con kNN: péndulo invertido (cart-pole)
                          y Mountain Car

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Dos problemas clásicos de control con dinámica continua, implementados aquí
a mano (sin librerías externas):

  - Cart-pole: mantener un péndulo en equilibrio sobre un carro.
      Estado: [x, ẋ, θ, θ̇]   Acciones: empujar a la izquierda / derecha
      Experto: un controlador lineal (tipo LQR). Éxito = aguantar 500 pasos.
  - Mountain Car: un coche sin potencia suficiente debe subir una colina
      ganando impulso.        Estado: [x, v]   Acciones: izq / nada / der
      Experto: empujar siempre en el sentido de la velocidad.

Para cada uno:
  1. El experto genera 3000 demostraciones (estado → acción), ejecutado con un
     20 % de acciones aleatorias para que haya variedad.
  2. kNN aprende la política por imitación (clonación de comportamiento).
  3. Se estudia el efecto de k y del nº de demostraciones.
  4. DAgger: el aprendiz conduce, el experto etiqueta los estados que visita,
     se añaden a las demostraciones y se reentrena (así se cubren estados que
     el experto nunca visitó).
  5. Se dibujan las regiones de decisión de kNN en el espacio de estados.
  6. Se graban GIFs de cualquier ejecución (`animar_control`).

Resultados orientativos (30 episodios de prueba):
  - Cart-pole: el experto acierta el 100 %; kNN funciona mejor con k pequeño
    (la frontera de decisión es delgada y promediar muchos vecinos la
    desdibuja), y con pocas demostraciones fracasa casi siempre. Con DAgger,
    una sola iteración con 300 demos basta para llegar al ~100 %: el experto
    mantiene el péndulo casi vertical y sus demos solo cubren esa zona; el
    aprendiz se desvía a estados que nunca vio, y DAgger los añade.
  - Mountain Car: kNN logra >90 % con cualquier k y desde 100 demos: la
    política es una frontera simple (signo de la velocidad) y kNN la
    reproduce sin problema.
Mountain Car sirve de contraste: kNN va bien cuando la política es simple y
los datos cubren el espacio de estados, y falla en el cart-pole cuando no.

ÍNDICE
  0. Preparación
  1. Entornos (cart-pole y Mountain Car)
  2. Demostraciones, política kNN y DAgger
  3. Experimentos con el cart-pole
  4. Experimentos con Mountain Car
  5. Animaciones
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ML_Basicos.jl") # knn (y, de ML_Utils.jl, ajustar_normalizador y normalizar)
include("../../IALib/Vis.jl")     # Visualización (carga también Plots)
using Random, Statistics


#============================================================================
1. ENTORNOS

Cada entorno se describe con una tupla con nombre (NamedTuple) que reúne sus
funciones: `paso(s, a)` (dinámica), `experto(s)`, `fin(s)`, `exito(s, t)`,
`inicio(rng)`... Así el resto del código sirve para los dos entornos.
============================================================================#

## ─── 1.1 Cart-pole ───────────────────────────────────────────────────────

const CP_DT = 0.02                 # paso de integración (s)
const CP_FUERZA = 10.0
const CP_TH_MAX = 12 * π / 180     # si el péndulo se inclina más de 12°, cae
const CP_X_MAX = 2.4               # límites del raíl

# Dinámica clásica del cart-pole, integrada con el método de Euler.
# Acción 1 = empujar a la izquierda, 2 = a la derecha.
function cp_paso(s, a)
    x, ẋ, θ, θ̇ = s
    F = a == 2 ? CP_FUERZA : -CP_FUERZA
    mc, mp, l = 1.0, 0.1, 0.5
    mt, pml = mc + mp, mp * l
    temp = (F + pml * θ̇^2 * sin(θ)) / mt
    θ̈ = (9.8 * sin(θ) - cos(θ) * temp) / (l * (4 / 3 - mp * cos(θ)^2 / mt))
    ẍ = temp - pml * θ̈ * cos(θ) / mt
    return [x + CP_DT * ẋ, ẋ + CP_DT * ẍ, θ + CP_DT * θ̇, θ̇ + CP_DT * θ̈]
end

# Experto: controlador lineal (tipo LQR) sobre el estado completo
cp_experto(s) = (1.0 * s[1] + 1.6 * s[2] + 18.0 * s[3] + 3.0 * s[4]) > 0 ? 2 : 1

cp_fin(s) = abs(s[1]) > CP_X_MAX || abs(s[3]) > CP_TH_MAX
cp_exito(s, t) = t >= 500                      # aguantar 500 pasos (10 s)
cp_inicio(rng) = (rand(rng, 4) .- 0.5) .* [0.4, 0.4, 0.1, 0.4]

cartpole = (nombre = "Cart-pole", paso = cp_paso, experto = cp_experto, fin = cp_fin,
            exito = cp_exito, inicio = cp_inicio, maxpasos = 500,
            acciones = [1, 2], nombres_acciones = ["izquierda", "derecha"],
            etiquetas = ["x", "dx/dt", "θ", "dθ/dt"],   # (nombres para los ejes)
            vis = (3, 4))      # variables del estado que se dibujan en los mapas de decisión

## ─── 1.2 Mountain Car ────────────────────────────────────────────────────

# Acción 1 = empujar a la izquierda, 2 = nada, 3 = a la derecha
function mc_paso(s, a)
    x, v = s
    v = clamp(v + (a - 2) * 0.001 - 0.0025 * cos(3x), -0.07, 0.07)
    x = clamp(x + v, -1.2, 0.6)
    x == -1.2 && (v = max(v, 0.0))     # choca con la pared izquierda
    return [x, v]
end

# Experto: empujar siempre en el sentido de la velocidad (aumenta la energía)
mc_experto(s) = s[2] >= 0 ? 3 : 1

mc_fin(s) = s[1] >= 0.5
mc_exito(s, t) = s[1] >= 0.5
mc_inicio(rng) = [-0.6 + 0.2 * rand(rng), 0.0]

mountain = (nombre = "Mountain Car", paso = mc_paso, experto = mc_experto, fin = mc_fin,
            exito = mc_exito, inicio = mc_inicio, maxpasos = 200,
            acciones = [1, 2, 3], nombres_acciones = ["izquierda", "nada", "derecha"],
            etiquetas = ["posición", "velocidad"], vis = (1, 2))


#============================================================================
2. DEMOSTRACIONES, POLÍTICA kNN Y DAGGER
============================================================================#

## ─── 2.1 Simular, aprender y evaluar ─────────────────────────────────────

# Ejecuta una política. `ruido` = prob. de acción aleatoria (variedad en las demos).
# Devuelve la trayectoria de estados, el nº de pasos y si hubo éxito.
function rollout(env, politica, s0; ruido = 0.0, rng = Random.default_rng())
    s = copy(s0)
    tray = [s]
    t = 0
    while t < env.maxpasos
        a = rand(rng) < ruido ? rand(rng, env.acciones) : politica(s)
        s = env.paso(s, a)
        push!(tray, s)
        t += 1
        env.fin(s) && break
    end
    return (tray = tray, pasos = t, exito = env.exito(s, t))
end

# Demostraciones del experto: (estado, acción experta) a lo largo de ejecuciones ruidosas
function demostraciones(env, n; ruido = 0.2, seed = 1)
    rng = MersenneTwister(seed)
    demos = Tuple{Vector{Float64}, Int}[]
    while length(demos) < n
        r = rollout(env, env.experto, env.inicio(rng); ruido, rng)
        append!(demos, [(s, env.experto(s)) for s in r.tray[1:end-1]])
    end
    return demos[1:n]
end

# Política kNN con normalización z-score (ML_Utils.jl) sobre los estados.
# Las demostraciones son parejas (estado, acción); para kNN las pasamos al
# convenio X, y: matriz con un estado por FILA y vector con las acciones.
function politica_knn(demos, k)
    X = como_matriz([s for (s, _) in demos])
    y = [a for (_, a) in demos]
    norm = ajustar_normalizador(X)
    X_norm = normalizar(X, norm)
    return s -> knn(k, X_norm, y, normalizar(s, norm))
end

# % de éxito y nº medio de pasos desde unos estados iniciales
function evaluar(env, politica, iniciales)
    rs = [rollout(env, politica, s0) for s0 in iniciales]
    return (exito = 100 * mean(r.exito for r in rs), pasos = mean(r.pasos for r in rs))
end

## ─── 2.2 DAgger ──────────────────────────────────────────────────────────

#=
DAgger (Dataset Aggregation): la política aprendida conduce, el experto dice
qué habría hecho en cada estado visitado, esas parejas se AÑADEN a las
demostraciones y se vuelve a entrenar. Así el aprendiz aprende a salir de los
estados a los que le llevan sus propios errores.
=#
function dagger(env, demos0, k; iteraciones = 4, episodios = 10, seed = 5, iniciales = nothing)
    rng = MersenneTwister(seed)
    demos = copy(demos0)
    hist = Float64[]
    iniciales !== nothing && push!(hist, evaluar(env, politica_knn(demos, k), iniciales).exito)
    for _ in 1:iteraciones
        pol = politica_knn(demos, k)
        for _ in 1:episodios
            r = rollout(env, pol, env.inicio(rng); ruido = 0.05, rng)
            append!(demos, [(s, env.experto(s)) for s in r.tray[1:end-1]])
        end
        iniciales !== nothing && push!(hist, evaluar(env, politica_knn(demos, k), iniciales).exito)
    end
    return demos, hist
end

## ─── 2.3 Experimentos y gráficas (comunes a los dos entornos) ────────────

function experimentos(env; n_demos = 3000, ks = [1, 3, 5, 11, 25, 75], tamaños = [100, 300, 1000, 3000],
                      k_ref = 5, iteraciones_dagger = 4)
    println("\n", "="^60, "\n", env.nombre, "\n", "="^60)
    rng = MersenneTwister(2024)
    iniciales = [env.inicio(rng) for _ in 1:30]

    r_exp = evaluar(env, env.experto, iniciales)
    println("Experto: éxito ", round(r_exp.exito, digits = 1), " %, pasos medios ", round(r_exp.pasos, digits = 1))

    demos = demostraciones(env, n_demos)
    println("Demostraciones: ", length(demos), "  acciones: ",
            Dict(a => count(d -> d[2] == a, demos) for a in env.acciones))

    println("\nEfecto de k (", n_demos, " demos):")
    res_k = map(ks) do k
        r = evaluar(env, politica_knn(demos, k), iniciales)
        println("  k = ", lpad(k, 2), " → éxito ", round(r.exito, digits = 1), " %, pasos medios ", round(r.pasos, digits = 1))
        r
    end

    println("\nEfecto del nº de demostraciones (k = ", k_ref, "):")
    res_n = map(tamaños) do n
        r = evaluar(env, politica_knn(demos[1:n], k_ref), iniciales)
        println("  n = ", lpad(n, 4), " → éxito ", round(r.exito, digits = 1), " %, pasos medios ", round(r.pasos, digits = 1))
        r
    end

    println("\nDAgger (k = ", k_ref, ", empezando con ", tamaños[2], " demos, 10 episodios por iteración):")
    demos_dag, hist = dagger(env, demos[1:tamaños[2]], k_ref; iniciales, iteraciones = iteraciones_dagger)
    for (i, h) in enumerate(hist)
        println("  iteración ", i - 1, " → éxito ", round(h, digits = 1), " %")
    end

    return (env = env, demos = demos, iniciales = iniciales, ks = ks, res_k = res_k, tamaños = tamaños,
            res_n = res_n, hist = hist, demos_dagger = demos_dag, exp = r_exp, k_ref = k_ref)
end

# Curvas de éxito: efecto de k, de los datos y de DAgger (con el experto como referencia)
function figura_curvas(r)
    linea_experto(n) = fill(r.exp.exito, n)
    p1 = dibujar_curvas(["kNN" => [x.exito for x in r.res_k], "experto" => linea_experto(length(r.ks))];
                        x = r.ks, xlabel = "k", ylabel = "% de éxito", titulo = "$(r.env.nombre): efecto de k")
    p2 = dibujar_curvas(["kNN" => [x.exito for x in r.res_n], "experto" => linea_experto(length(r.tamaños))];
                        x = r.tamaños, xlabel = "nº de demostraciones", ylabel = "% de éxito",
                        titulo = "Efecto de los datos (k = $(r.k_ref))")
    p3 = dibujar_curvas(["DAgger" => r.hist, "sin DAgger" => fill(r.res_n[2].exito, length(r.hist))];
                        x = 0:length(r.hist)-1, xlabel = "iteración", ylabel = "% de éxito",
                        titulo = "DAgger ($(r.tamaños[2]) demos iniciales)")
    return plot(p1, p2, p3, layout = (1, 3), size = (1500, 420), ylims = (0, 105),
                left_margin = 6Plots.mm, bottom_margin = 6Plots.mm)
end

#=
Mapa de decisión: qué acción elige kNN en cada punto de un plano formado por
dos variables del estado (`env.vis`), con el resto de variables a 0.
Usamos `dibujar_frontera(f, X, y)` de Vis.jl: `f` recibe una matriz con un
punto del plano por fila, construye el estado completo y pregunta a la
política. Encima se dibuja una muestra de las demostraciones (1 de cada
`cada`), coloreadas con la acción del experto.
=#
function mapa_decision(env, demos, k; titulo = "kNN (k = $k): decisión", cada = 10, resolucion = 50)
    i, j = env.vis
    pol = politica_knn(demos, k)
    function estado_completo(punto)
        s = zeros(length(env.etiquetas))
        s[i], s[j] = punto[1], punto[2]
        return s
    end
    f(Xm) = [env.nombres_acciones[pol(estado_completo(p))] for p in eachrow(Xm)]
    muestra = demos[1:cada:end]
    X = como_matriz([[s[i], s[j]] for (s, _) in muestra])
    y = [env.nombres_acciones[a] for (_, a) in muestra]
    p = dibujar_frontera(f, X, y; resolucion, titulo)
    return plot!(p, xlabel = env.etiquetas[i], ylabel = env.etiquetas[j])
end


#============================================================================
3. EXPERIMENTOS CON EL CART-POLE
============================================================================#

## ─── 3.1 Efecto de k, de los datos y DAgger ──────────────────────────────

# (OJO: es la celda más lenta del fichero, ~1 minuto. En cada paso de cada
#  episodio kNN busca los vecinos entre miles de demostraciones. DAgger se
#  limita a 2 iteraciones: con más, las demostraciones crecen a ~20000 y
#  cada evaluación se hace muy lenta.)
res_cp = experimentos(cartpole; iteraciones_dagger = 2)
figura_curvas(res_cp)

## ─── 3.2 Mapas de decisión ───────────────────────────────────────────────

# En el plano (θ, θ̇): el experto mantiene el péndulo casi vertical, así que
# sus demostraciones solo cubren una zona pequeña. DAgger la amplía.
plot(mapa_decision(cartpole, res_cp.demos, 5),
     mapa_decision(cartpole, res_cp.demos, 75),
     mapa_decision(cartpole, res_cp.demos_dagger, 5; titulo = "kNN (k = 5) tras DAgger"),
     layout = (1, 3), size = (1700, 480), left_margin = 8Plots.mm, bottom_margin = 8Plots.mm)


#============================================================================
4. EXPERIMENTOS CON MOUNTAIN CAR
============================================================================#

## ─── 4.1 Efecto de k, de los datos y DAgger ──────────────────────────────

# (~20 s: las ejecuciones son más cortas que en el cart-pole)
res_mc = experimentos(mountain; iteraciones_dagger = 2)
figura_curvas(res_mc)

## ─── 4.2 Mapas de decisión ───────────────────────────────────────────────

# En el plano (posición, velocidad) la política del experto es muy simple:
# empujar en el sentido de la velocidad. kNN la reproduce sin problema.
plot(mapa_decision(mountain, res_mc.demos, 5),
     mapa_decision(mountain, res_mc.demos, 75),
     mapa_decision(mountain, res_mc.demos_dagger, 5; titulo = "kNN (k = 5) tras DAgger"),
     layout = (1, 3), size = (1700, 480), left_margin = 8Plots.mm, bottom_margin = 8Plots.mm)


#============================================================================
5. ANIMACIONES

`animar(estados, dibujar)` de Vis.jl: los "estados" son los instantes t y
`dibujar(t)` pinta, lado a lado, cómo va cada política en ese instante.
============================================================================#

## ─── 5.1 Dibujar un estado y animar ──────────────────────────────────────

function dibujar_estado(env, s, t, etiqueta)
    if env.nombre == "Cart-pole"
        x, _, θ, _ = s
        p = plot(xlim = (-3, 3), ylim = (-0.6, 1.4), aspect_ratio = 1, legend = false, yticks = false,
                 title = "$etiqueta  (paso $t)", titlefontsize = 9)
        plot!(p, [-CP_X_MAX, -CP_X_MAX], [-0.3, 0.3], c = :red, lw = 2)          # topes del raíl
        plot!(p, [CP_X_MAX, CP_X_MAX], [-0.3, 0.3], c = :red, lw = 2)
        plot!(p, [x - 0.25, x + 0.25, x + 0.25, x - 0.25, x - 0.25], [-0.1, -0.1, 0.1, 0.1, -0.1],
              seriestype = :shape, c = :steelblue)                                # carro
        plot!(p, [x, x + sin(θ)], [0.1, 0.1 + cos(θ)], c = :orange, lw = 5)      # péndulo
    else
        xs = range(-1.2, 0.6, length = 200)
        p = plot(xs, sin.(3 .* xs) ./ 3, c = :black, lw = 2, legend = false, ylim = (-0.5, 0.6),
                 title = "$etiqueta  (paso $t)", titlefontsize = 9, xlabel = "posición")
        scatter!(p, [0.5], [sin(1.5) / 3], marker = :star5, ms = 12, c = :gold)  # meta
        scatter!(p, [s[1]], [sin(3 * s[1]) / 3 + 0.03], ms = 10, c = :red)       # coche
    end
    return p
end

"""
    animar_control(env, politicas, s0; archivo="control.gif", fps=30, salto=2)

Graba un GIF con una o varias políticas (`nombre => función`), desde el mismo
estado inicial `s0`; se muestran en paneles lado a lado.
"""
function animar_control(env, politicas, s0; archivo = "control.gif", fps = 30, salto = 2)
    rs = [rollout(env, pol, s0) for (_, pol) in politicas]
    n_instantes = maximum(r.pasos for r in rs) + 1
    function dibujar_instante(f)
        paneles = map(zip(politicas, rs)) do ((nombre, _), r)
            t = min(f, length(r.tray))         # si ya terminó, se queda en su último estado
            marca = t == length(r.tray) ? (r.exito ? " ✔" : " ✘") : ""
            dibujar_estado(env, r.tray[t], t - 1, nombre * marca)
        end
        return plot(paneles..., layout = (1, length(paneles)), size = (500 * length(paneles), 350))
    end
    return animar(1:salto:n_instantes, dibujar_instante; fps, archivo, pasos = false)
end

# Mountain Car (rápido). El experto y kNN desde el mismo inicio:
animar_control(mountain, ["Experto" => mc_experto, "kNN k=5" => politica_knn(res_mc.demos, 5)],
               mc_inicio(MersenneTwister(3)); archivo = "mountain.gif", salto = 3)

## ─── 5.2 GIF del cart-pole ───────────────────────────────────────────────

# (500 pasos: tarda bastante más; sube `salto` para que vaya más rápido)
animar_control(cartpole, ["Experto" => cp_experto, "kNN k=5" => politica_knn(res_cp.demos, 5)],
               cp_inicio(MersenneTwister(3)); archivo = "cartpole.gif", salto = 10)
