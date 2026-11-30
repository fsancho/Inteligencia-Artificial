#============================================================================

Ejemplo_Robot_KNN.jl — Clonación de comportamiento con kNN + reglas con ID3

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Un robot circular se mueve en una arena 10×10 con 4 obstáculos y debe llegar
a la meta (9, 9). Tiene 3 sensores de distancia (izquierda, frente, derecha)
y conoce el ángulo hacia la meta. En cada paso elige una acción: girar a la
izquierda, seguir recto o girar a la derecha.

  1. Un "experto" (reglas escritas a mano) genera 3000 demostraciones
     (observación → acción). Se ejecuta con un 15 % de acciones aleatorias
     para que haya más variedad, pero se guarda siempre la acción del experto.
  2. Se aprende una política con kNN (APRENDIZAJE POR IMITACIÓN): ante una
     observación nueva, el robot hace lo que hizo el experto en las
     situaciones más parecidas.
  3. Se compara el éxito del robot según k y según el nº de demostraciones.
  4. Se "destila" la política kNN en un árbol ID3 → reglas interpretables.

Resultados orientativos (40 inicios de prueba; con otra versión de Julia
pueden variar ligeramente):

   Política               Éxito     Choques
   --------               -----     -------
   Experto                87.5 %    12.5 %
   kNN, 3 ≤ k ≤ 11        87.5-90 % 10-12.5 %
   kNN, k = 1             85 %      15 %
   Árbol ID3              80 %      20 %

- Datos: el éxito sube con el número de demostraciones (55 % con 100, 67.5 %
  con 300, 77.5 % con 1000 y 90 % con 3000).
- Árbol: imita a kNN con un ~94 % de fidelidad, pero conduce peor que el
  kNN del que procede: una decisión distinta en un momento crítico basta para
  chocar (fidelidad ≠ desempeño). (Para que fuera legible se exige un mínimo
  de 60 muestras por hoja.)
- El robot kNN iguala o supera al experto porque no reproduce sus errores
  aleatorios. Con 40 episodios la diferencia es pequeña y poco significativa.

ÍNDICE
  0. Preparación
  1. El mundo y el experto
  2. Simulación y demostraciones
  3. Política kNN: efecto de k
  4. Efecto del nº de demostraciones
  5. De kNN a reglas: árbol ID3
  6. Trayectorias
  7. Animación
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ML_Basicos.jl") # knn (y ML_Utils.jl: normalizar, train_test_split, matriz_confusion...)
include("../../IALib/ID3.jl")     # id3_train, ID3_predict, dibujar_id3...
include("../../IALib/Vis.jl")     # Visualización (carga también Plots)
using Random, Statistics, DataFrames

#=
Nota: `train_test_split` es la de ML_Utils.jl (común a todas las prácticas
de ML). Tiene varias formas según lo que se le pase:
  - train_test_split(X, y, 0.8)          → Xtrain, ytrain, Xtest, ytest
  - train_test_split(df, :objetivo, 0.8) → igual, con tablas
  - train_test_split(df, 0.8)            → df_train, df_test   ← la que usamos
    aquí, porque ID3 trabaja con la tabla completa (atributos + objetivo).
=#


#============================================================================
1. EL MUNDO Y EL EXPERTO
============================================================================#

## ─── 1.1 La arena, los sensores y el movimiento ─────────────────────────

const ARENA = 10.0
const OBSTACULOS = [(3.0, 3.0, 1.0), (6.0, 6.5, 1.2), (3.5, 7.5, 0.8), (7.0, 2.5, 0.9)]  # (x, y, radio)
const META = (9.0, 9.0)
const RADIO_ROBOT = 0.2
const PASO = 0.15            # avance en cada paso
const GIRO = 0.2             # radianes que gira al elegir izquierda/derecha
const ALCANCE = 3.0          # alcance máximo de los sensores
const ANG_SENSOR = 0.6       # ángulo de los sensores laterales
const ACCIONES = ["izquierda", "recto", "derecha"]

# ¿El robot (centrado en x, y) choca con una pared o un obstáculo?
colision(x, y) = x < RADIO_ROBOT || y < RADIO_ROBOT || x > ARENA - RADIO_ROBOT ||
                 y > ARENA - RADIO_ROBOT ||
                 any(hypot(x - ox, y - oy) < r + RADIO_ROBOT for (ox, oy, r) in OBSTACULOS)

en_meta(x, y) = hypot(x - META[1], y - META[2]) < 0.5

# Distancia al primer obstáculo/pared en la dirección θ (avanzando a pasos de 0.1)
function sensor(x, y, θ)
    for d in 0.1:0.1:ALCANCE
        colision(x + d * cos(θ), y + d * sin(θ)) && return d
    end
    return ALCANCE
end

angulo_relativo(a) = mod(a + π, 2π) - π     # ángulo en [-π, π)

# Observación: [sensor izquierdo, frontal, derecho, ángulo hacia la meta]
function observar(x, y, θ)
    ang = angulo_relativo(atan(META[2] - y, META[1] - x) - θ)
    return [sensor(x, y, θ + ANG_SENSOR), sensor(x, y, θ), sensor(x, y, θ - ANG_SENSOR), ang]
end

function mover(x, y, θ, accion)
    θ += GIRO * (accion == "izquierda" ? 1 : accion == "derecha" ? -1 : 0)
    return x + PASO * cos(θ), y + PASO * sin(θ), θ
end

## ─── 1.2 El experto (reglas escritas a mano) ────────────────────────────

# Una POLÍTICA es una función observación → acción
function experto(o)
    izq, fre, der, ang = o
    if fre < 1.4                       # obstáculo delante: girar hacia el lado más libre
        return izq > der ? "izquierda" : "derecha"
    elseif izq < 0.9                   # pared muy cerca por un lado: alejarse
        return "derecha"
    elseif der < 0.9
        return "izquierda"
    elseif ang > 0.15                  # camino libre: orientarse hacia la meta
        return "izquierda"
    elseif ang < -0.15
        return "derecha"
    end
    return "recto"
end

observar(2.0, 2.0, 0.0)            # ¿qué ve el robot en (2, 2) mirando a la derecha?
experto(observar(2.0, 2.0, 0.0))   # ¿y qué haría el experto?


#============================================================================
2. SIMULACIÓN Y DEMOSTRACIONES
============================================================================#

## ─── 2.1 Simular una política ────────────────────────────────────────────

function inicio_aleatorio(rng)
    while true
        x, y = rand(rng) * ARENA, rand(rng) * ARENA
        if !colision(x, y) && hypot(x - META[1], y - META[2]) > 4
            return x, y, rand(rng) * 2π - π
        end
    end
end

# Ejecuta una política desde `inicio`. Devuelve la trayectoria, el resultado
# (:meta, :choque o :tiempo) y, si `registro` es true, las parejas
# (observación, acción del experto). `ruido` = probabilidad de ejecutar una
# acción aleatoria (da más variedad a las demostraciones).
function simular(politica, inicio; maxpasos=400, ruido=0.0, registro=false, rng=Random.default_rng())
    x, y, θ = inicio
    tray = [(x, y)]
    demos = Tuple{Vector{Float64}, String}[]
    for _ in 1:maxpasos
        o = observar(x, y, θ)
        registro && push!(demos, (o, experto(o)))
        a = rand(rng) < ruido ? rand(rng, ACCIONES) : politica(o)
        x, y, θ = mover(x, y, θ, a)
        push!(tray, (x, y))
        colision(x, y) && return (tray = tray, resultado = :choque, demos = demos)
        en_meta(x, y) && return (tray = tray, resultado = :meta, demos = demos)
    end
    return (tray = tray, resultado = :tiempo, demos = demos)
end

# Evalúa una política en los mismos inicios de prueba (fracción de cada resultado)
function evaluar(politica, inicios)
    res = [simular(politica, s).resultado for s in inicios]
    return (exito = count(==(:meta), res) / length(res),
            choque = count(==(:choque), res) / length(res),
            tiempo = count(==(:tiempo), res) / length(res))
end

## ─── 2.2 Dibujar el mundo y las trayectorias ────────────────────────────

# El mundo es continuo (obstáculos circulares), así que lo dibujamos con Plots
function dibujar_mundo(titulo)
    p = plot(xlim = (0, ARENA), ylim = (0, ARENA), aspect_ratio = 1, title = titulo,
             legend = false, titlefontsize = 9)
    t = range(0, 2π, length = 50)
    for (ox, oy, r) in OBSTACULOS
        plot!(p, ox .+ r .* cos.(t), oy .+ r .* sin.(t), seriestype = :shape, c = :gray, lα = 0)
    end
    scatter!(p, [META[1]], [META[2]], marker = :star5, markersize = 10, c = :gold)
    return p
end

# Trayectorias de una política desde varios inicios: verde = meta, rojo = choque,
# naranja = se acaba el tiempo
colores_res = Dict(:meta => :seagreen, :choque => :red, :tiempo => :orange)
function panel_trayectorias(politica, titulo, inicios)
    p = dibujar_mundo(titulo)
    for s in inicios
        r = simular(politica, s)
        plot!(p, first.(r.tray), last.(r.tray), c = colores_res[r.resultado], lw = 1.2)
        scatter!(p, [s[1]], [s[2]], c = :black, markersize = 3)
    end
    return p
end

rng_test = MersenneTwister(2024)
inicios_test = [inicio_aleatorio(rng_test) for _ in 1:40]
println("Experto: ", evaluar(experto, inicios_test))
panel_trayectorias(experto, "Experto (8 inicios)", inicios_test[1:8])

## ─── 2.3 Demostraciones del experto ─────────────────────────────────────

# Genera n demostraciones (observación, acción del experto) con ruido en la ejecución
function generar_demostraciones(n; ruido=0.15, seed=1)
    rng = MersenneTwister(seed)
    demos = Tuple{Vector{Float64}, String}[]
    while length(demos) < n
        append!(demos, simular(experto, inicio_aleatorio(rng); ruido, registro=true, rng).demos)
    end
    return demos[1:n]
end

demos = generar_demostraciones(3000)
println("Demostraciones: ", length(demos), "  acciones: ",
        Dict(a => count(d -> d[2] == a, demos) for a in ACCIONES))


#============================================================================
3. POLÍTICA kNN: EFECTO DE k

La política kNN es simplemente: observación → knn(k, X, y, observación), donde
X tiene una observación de las demostraciones por FILA e y las acciones del
experto. Las 4 componentes de la observación tienen escalas distintas
(distancias de 0 a 3, ángulo de -π a π), así que se normalizan con z-score
(funciones `ajustar_normalizador` y `normalizar` de ML_Utils.jl).
============================================================================#

## ─── 3.1 La política kNN ─────────────────────────────────────────────────

function entrenar_politica_knn(demos, k)
    X = como_matriz([o for (o, _) in demos])    # matriz n × 4 (una observación por fila)
    y = [a for (_, a) in demos]                 # acción del experto en cada una
    norm = ajustar_normalizador(X)
    X_norm = normalizar(X, norm)
    return o -> knn(k, X_norm, y, normalizar(o, norm))
end

politica_k5 = entrenar_politica_knn(demos, 5)
politica_k5(observar(2.0, 2.0, 0.0))

## ─── 3.2 Éxito según k ───────────────────────────────────────────────────

ks = [1, 3, 5, 11, 21, 51]
res_k = map(ks) do k
    r = evaluar(entrenar_politica_knn(demos, k), inicios_test)
    println("kNN k = ", lpad(k, 2), " → éxito ", round(100r.exito, digits=1), " %, choques ",
            round(100r.choque, digits=1), " %, atascado ", round(100r.tiempo, digits=1), " %")
    r
end

dibujar_curvas(["éxito" => [100r.exito for r in res_k], "choque" => [100r.choque for r in res_k]];
               x = ks, xlabel = "k", ylabel = "% de episodios", titulo = "Efecto de k")


#============================================================================
4. EFECTO DEL Nº DE DEMOSTRACIONES (k = 5)
============================================================================#

## ─── 4.1 Éxito según el nº de demostraciones ─────────────────────────────

tamaños = [100, 300, 1000, 3000]
res_n = map(tamaños) do n
    r = evaluar(entrenar_politica_knn(demos[1:n], 5), inicios_test)
    println("n = ", lpad(n, 4), " demos → éxito ", round(100r.exito, digits=1), " %")
    r
end

dibujar_curvas(["éxito" => [100r.exito for r in res_n], "choque" => [100r.choque for r in res_n]];
               x = tamaños, xlabel = "nº de demostraciones", ylabel = "% de episodios",
               titulo = "Efecto de los datos (k = 5)")


#============================================================================
5. DE kNN A REGLAS: ÁRBOL ID3

kNN funciona, pero no EXPLICA lo que hace. Para obtener reglas legibles
"destilamos" la política: etiquetamos muchas observaciones con lo que haría
kNN y entrenamos con ellas un árbol de decisión ID3.
============================================================================#

## ─── 5.1 Entrenar el árbol ───────────────────────────────────────────────

k_destilar = 5
pol_knn = entrenar_politica_knn(demos, k_destilar)

# Observaciones de las demos más otras vistas por el propio robot kNN
# (estados que el experto no visitó), todas etiquetadas por kNN
rng_dest = MersenneTwister(7)
obs_extra = reduce(vcat, [[o for (o, _) in simular(pol_knn, inicio_aleatorio(rng_dest);
                                                  ruido=0.15, registro=true, rng=rng_dest).demos]
                          for _ in 1:30])
estados = vcat([o for (o, _) in demos], obs_extra)
etiquetas = [pol_knn(o) for o in estados]

df = DataFrame(izquierda = [o[1] for o in estados], frente = [o[2] for o in estados],
               derecha = [o[3] for o in estados], angulo = [o[4] for o in estados],
               accion = etiquetas)
df_train, df_test = train_test_split(df, 0.8; semilla = 1)

atributos = [:izquierda, :frente, :derecha, :angulo]
arbol = id3_train(df_train, atributos, :accion, 60)   # mínimo de muestras alto → árbol pequeño y legible

# Fidelidad: ¿cuántas veces decide el árbol lo mismo que kNN?
pred_arbol = ID3_predict(arbol, df_test)
println("Fidelidad del árbol respecto a kNN (test): ", round(100 * accuracy(df_test.accion, pred_arbol), digits=1), " %")
cm_arbol = matriz_confusion(df_test.accion, pred_arbol)   # filas: kNN, columnas: árbol
println(cm_arbol)
println(metricas_por_clase(cm_arbol))
dibujar_matriz_confusion(cm_arbol; titulo = "Árbol ID3 frente a kNN (filas: kNN)")

## ─── 5.2 Las reglas ──────────────────────────────────────────────────────

println(show_arbol(arbol))

# Las primeras decisiones del árbol (el árbol completo es demasiado grande para verlo)
dibujar_id3(arbol; max_profundidad = 3, titulo = "Primeras reglas del árbol destilado")

## ─── 5.3 El árbol conduciendo ────────────────────────────────────────────

pol_arbol(o) = ID3_predict(arbol, DataFrame(izquierda = o[1], frente = o[2], derecha = o[3], angulo = o[4])[1, :])
res_arbol = evaluar(pol_arbol, inicios_test)
println("Árbol ID3 conduciendo → éxito ", round(100res_arbol.exito, digits=1), " %, choques ",
        round(100res_arbol.choque, digits=1), " %")


#============================================================================
6. TRAYECTORIAS
============================================================================#

## ─── 6.1 Experto, kNN y árbol desde los mismos inicios ───────────────────

inicios_vis = inicios_test[1:8]
plot(panel_trayectorias(experto, "Experto", inicios_vis),
     panel_trayectorias(entrenar_politica_knn(demos, 1), "kNN k = 1", inicios_vis),
     panel_trayectorias(entrenar_politica_knn(demos, 11), "kNN k = 11", inicios_vis),
     panel_trayectorias(pol_arbol, "Árbol ID3 (destilado)", inicios_vis),
     layout = (2, 2), size = (900, 900))


#============================================================================
7. ANIMACIÓN

Varias políticas conducen a la vez desde el mismo inicio; cada una deja su
estela y, al terminar, la leyenda marca ✔ si llegó a la meta o ✘ si no.
Se usa `animar(estados, dibujar)` de Vis.jl: aquí los "estados" son los
números de paso y `dibujar(t)` pinta cómo va cada robot en el paso t.
============================================================================#

## ─── 7.1 GIF de varias políticas ─────────────────────────────────────────

"""
    animar_robot(politicas, inicio; archivo = "robot.gif", fps = 20, salto = 2)

Graba un GIF con las `politicas` (vector de `nombre => función`) ejecutadas
desde el mismo `inicio = (x, y, θ)`. `salto` = cada cuántos pasos se dibuja.
"""
function animar_robot(politicas, inicio; archivo = "robot.gif", fps = 20, salto = 2)
    sims = [simular(pol, inicio) for (_, pol) in politicas]
    paleta = [:royalblue, :darkorange, :purple, :teal, :brown]
    n_pasos = maximum(length(s.tray) for s in sims)

    function dibujar_paso(t)
        p = dibujar_mundo("Paso $t")
        for (i, ((nombre, _), s)) in enumerate(zip(politicas, sims))
            ti = min(t, length(s.tray))            # si ya terminó, se queda en su último punto
            marca = ti == length(s.tray) ? (s.resultado == :meta ? " ✔" : " ✘") : ""
            plot!(p, first.(s.tray[1:ti]), last.(s.tray[1:ti]), c = paleta[mod1(i, 5)], lw = 1.5,
                  label = "")
            scatter!(p, [s.tray[ti][1]], [s.tray[ti][2]], c = paleta[mod1(i, 5)], markersize = 7,
                     label = nombre * marca, legend = :outertopright)
        end
        return p
    end

    return animar(1:salto:n_pasos, dibujar_paso; fps, archivo, pasos = false)
end

animar_robot(["Experto" => experto, "kNN k=1" => entrenar_politica_knn(demos, 1),
              "kNN k=11" => entrenar_politica_knn(demos, 11)], inicios_test[4])
