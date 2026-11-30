#============================================================================

Ejemplo_Localizacion_KNN.jl — Localización por huellas (fingerprinting)
                               con kNN de regresión

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Un robot que se mueve en una planta de 30×20 m con paredes mide la intensidad
de señal (RSSI, en dBm) de 6 balizas WiFi/BLE y quiere saber DÓNDE está.

  FASE OFFLINE: se recorre la planta y se guarda, para cada punto de una
      rejilla de 1 m (600 puntos), la huella de señal (vector de 6 RSSI) y
      su posición. Cada huella es la media de 10 mediciones.
  FASE ONLINE: el robot mide una huella nueva (ruidosa) y estima su posición
      con kNN de REGRESIÓN: x e y se predicen por separado con
      `knn_regresion`, que promedia la posición de los k vecinos más
      parecidos en el espacio de SEÑALES (no en el espacio físico),
      ponderando por la distancia.

La señal sigue un modelo de pérdida con la distancia, con 5 dB de atenuación
por pared atravesada y ruido gaussiano.

Se estudia el efecto de k, del ruido, de la densidad de la rejilla y del nº
de balizas, y cómo suavizar la trayectoria (media móvil) mejora la estimación.
Resultados orientativos (ruido de 4 dB, 300 posiciones de prueba): el error
medio ronda los 2 m; baja al aumentar k hasta un óptimo (k ≈ 8) y luego
sube; crece casi linealmente con el ruido; mejora con más huellas y más
balizas; y promediar las últimas 3-5 estimaciones lo reduce a ~1.5 m (una
ventana muy grande lo empeora, porque la estimación se retrasa).

ÍNDICE
  0. Preparación
  1. El mundo y el modelo de propagación
  2. Fase offline: la base de huellas
  3. Fase online: estimar la posición
  4. Experimentos (k, ruido, densidad de huellas, nº de balizas)
  5. Seguimiento de una trayectoria
  6. Mapa del error
  7. Animación
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ML_Basicos.jl") # knn_regresion, como_matriz
include("../../IALib/Vis.jl")     # Visualización (carga también Plots)
using Random, Statistics


#============================================================================
1. EL MUNDO Y EL MODELO DE PROPAGACIÓN
============================================================================#

## ─── 1.1 Planta, paredes y balizas ──────────────────────────────────────

const ANCHO, ALTO = 30.0, 20.0
const P0, EXPONENTE, ATENUACION = -30.0, 3.0, 5.0     # dBm a 1 m, pérdida con la distancia, dB por pared

# Paredes: segmentos ((x1,y1),(x2,y2)); los huecos son puertas
const PAREDES = [
    ((10.0, 0.0), (10.0, 8.0)), ((10.0, 12.0), (10.0, 20.0)),
    ((20.0, 0.0), (20.0, 5.0)), ((20.0, 9.0), (20.0, 20.0)),
    ((20.0, 10.0), (24.0, 10.0)), ((26.0, 10.0), (30.0, 10.0)),
]

const BALIZAS = [(2.0, 2.0), (2.0, 18.0), (15.0, 2.0), (15.0, 18.0), (28.0, 2.0), (28.0, 18.0)]

# ¿Cuántas paredes cruza el segmento p → q? (test geométrico de cruce de segmentos)
orientacion(a, b, c) = sign((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]))
cruza(p, q, w) = orientacion(p, q, w[1]) != orientacion(p, q, w[2]) &&
                 orientacion(w[1], w[2], p) != orientacion(w[1], w[2], q)
paredes_entre(p, q) = count(w -> cruza(p, q, w), PAREDES)

"RSSI esperado (sin ruido) de la baliza `b` en la posición `p`"
rssi_medio(p, b) = P0 - 10 * EXPONENTE * log10(max(hypot(p[1] - b[1], p[2] - b[2]), 1.0)) -
                   ATENUACION * paredes_entre(p, b)

"Huella medida en `p`: RSSI medio + ruido gaussiano de desviación σ (dB)"
medir(p, balizas, σ, rng) = [rssi_medio(p, b) + σ * randn(rng) for b in balizas]

# La planta es continua (paredes como segmentos), así que la dibujamos con Plots
function dibujar_planta(titulo)
    p = plot(xlim = (0, ANCHO), ylim = (0, ALTO), aspect_ratio = 1, title = titulo, titlefontsize = 9,
             legend = :outertopright)
    for (i, w) in enumerate(PAREDES)
        plot!(p, [w[1][1], w[2][1]], [w[1][2], w[2][2]], c = :black, lw = 3, label = i == 1 ? "paredes" : "")
    end
    scatter!(p, first.(BALIZAS), last.(BALIZAS), marker = :utriangle, ms = 8, c = :purple, label = "balizas")
    return p
end

# Huella (sin ruido) en un punto de la planta: 6 valores de RSSI
println(round.(medir((5.0, 5.0), BALIZAS, 0.0, Random.default_rng()), digits = 1))
dibujar_planta("Planta con paredes y balizas")


#============================================================================
2. FASE OFFLINE: LA BASE DE HUELLAS
============================================================================#

## ─── 2.1 Crear la base ───────────────────────────────────────────────────

"""
    crear_base(balizas, espaciado; σ=2.0, muestras=10, rng)

Huellas en una rejilla con el `espaciado` dado. Cada huella es la media de
`muestras` mediciones (el levantamiento offline se hace con calma, así que
tiene menos ruido). Se devuelve en el convenio de kNN:
  - `X`: matriz con una huella por FILA (una columna por baliza),
  - `x` e `y`: vectores con la coordenada x e y de cada huella.
Como `knn_regresion` predice UN número, cada coordenada se predice aparte
con los mismos X: (X, x) para la coordenada x y (X, y) para la y.
"""
function crear_base(balizas, espaciado; σ = 2.0, muestras = 10, rng = Random.default_rng())
    pos = vec([(x, y) for x in espaciado/2:espaciado:ANCHO, y in espaciado/2:espaciado:ALTO])
    huellas = [mean(medir(p, balizas, σ, rng) for _ in 1:muestras) for p in pos]
    return (X = como_matriz(huellas), x = [p[1] for p in pos], y = [p[2] for p in pos])
end

const σ_ONLINE = 4.0                  # ruido de cada medición en tiempo real (dB)
rng = MersenneTwister(7)
puntos_aleatorios(n, rng) = [(rand(rng) * ANCHO, rand(rng) * ALTO) for _ in 1:n]
test = puntos_aleatorios(300, rng)        # posiciones de prueba (sección 4)
base1 = crear_base(BALIZAS, 1.0; rng)
println("Base de huellas: ", length(base1.x), " puntos, ", length(BALIZAS), " balizas, ruido online ", σ_ONLINE, " dB")


#============================================================================
3. FASE ONLINE: ESTIMAR LA POSICIÓN
============================================================================#

## ─── 3.1 Estimación de una posición ──────────────────────────────────────

# Posición estimada = (kNN regresión para x, kNN regresión para y)
estimar(base, k, huella) = (knn_regresion(k, base.X, base.x, huella),
                            knn_regresion(k, base.X, base.y, huella))

error_eucl(p, q) = hypot(p[1] - q[1], p[2] - q[2])

posicion_real = (12.0, 15.0)
huella = medir(posicion_real, BALIZAS, σ_ONLINE, MersenneTwister(1))
posicion_estimada = estimar(base1, 5, huella)
println("Real: $posicion_real   Estimada: $(round.(posicion_estimada, digits = 1))   ",
        "Error: $(round(error_eucl(posicion_real, posicion_estimada), digits = 2)) m")

p_est = dibujar_planta("Una estimación (k = 5)")
scatter!(p_est, [posicion_real[1]], [posicion_real[2]], c = :black, ms = 7, label = "real")
scatter!(p_est, [posicion_estimada[1]], [posicion_estimada[2]], c = :red, ms = 7, label = "estimada")


#============================================================================
4. EXPERIMENTOS

Se mide el error medio sobre 300 posiciones aleatorias. Se usa siempre la
misma semilla para el ruido online, así las comparaciones son justas.
============================================================================#

## ─── 4.1 Efecto de k ─────────────────────────────────────────────────────

"Error medio (m) de la localización sobre `test`, con ruido online σ"
function error_medio(base, k, balizas, σ, test, rng)
    errores = [error_eucl(p, estimar(base, k, medir(p, balizas, σ, rng))) for p in test]
    return mean(errores)
end

ks = [1, 2, 3, 5, 8, 12, 20, 40]
err_k = map(ks) do k
    e = error_medio(base1, k, BALIZAS, σ_ONLINE, test, MersenneTwister(1))
    println("  k = ", lpad(k, 2), " → error medio ", round(e, digits = 2), " m")
    e
end
k_opt = ks[argmin(err_k)]
println("  k óptimo = ", k_opt)

dibujar_curvas(err_k; x = ks, xlabel = "k", ylabel = "error medio (m)", titulo = "Efecto de k")

## ─── 4.2 Efecto del ruido online ─────────────────────────────────────────

sigmas = [0.5, 1, 2, 4, 6, 8, 12]
err_σ = map(sigmas) do σ
    e = error_medio(base1, k_opt, BALIZAS, σ, test, MersenneTwister(1))
    println("  σ = ", lpad(σ, 4), " dB → error medio ", round(e, digits = 2), " m")
    e
end
dibujar_curvas(err_σ; x = sigmas, xlabel = "ruido σ (dB)", ylabel = "error medio (m)",
               titulo = "Efecto del ruido (k = $k_opt)")

## ─── 4.3 Efecto de la densidad de huellas ───────────────────────────────

espaciados = [5.0, 3.0, 2.0, 1.0, 0.5]
err_d = map(espaciados) do s
    base = crear_base(BALIZAS, s; rng = MersenneTwister(3))
    e = error_medio(base, k_opt, BALIZAS, σ_ONLINE, test, MersenneTwister(1))
    println("  espaciado = ", lpad(s, 3), " m (", lpad(length(base.x), 4), " huellas) → error medio ",
            round(e, digits = 2), " m")
    e
end
dibujar_curvas(err_d; x = espaciados, xlabel = "espaciado de la rejilla (m)", ylabel = "error medio (m)",
               titulo = "Efecto de la densidad de huellas")

## ─── 4.4 Efecto del nº de balizas ────────────────────────────────────────

nb = 2:length(BALIZAS)
err_b = map(nb) do n
    bs = BALIZAS[1:n]
    base = crear_base(bs, 1.0; rng = MersenneTwister(3))
    e = error_medio(base, k_opt, bs, σ_ONLINE, test, MersenneTwister(1))
    println("  balizas = ", n, " → error medio ", round(e, digits = 2), " m")
    e
end
dibujar_curvas(err_b; x = nb, xlabel = "nº de balizas", ylabel = "error medio (m)",
               titulo = "Efecto del nº de balizas")


#============================================================================
5. SEGUIMIENTO DE UNA TRAYECTORIA

Cada estimación aislada es ruidosa, pero el robot se mueve poco entre dos
medidas: promediar las últimas w estimaciones (media móvil) reduce el error.
============================================================================#

## ─── 5.1 kNN puro frente a suavizado ────────────────────────────────────

# Puntos cada `paso` metros a lo largo de una poligonal
function trayectoria(waypoints; paso = 0.4)
    ruta = Tuple{Float64, Float64}[]
    for (a, b) in zip(waypoints[1:end-1], waypoints[2:end])
        n = max(1, round(Int, error_eucl(a, b) / paso))
        append!(ruta, [(a[1] + (b[1] - a[1]) * t / n, a[2] + (b[2] - a[2]) * t / n) for t in 0:n-1])
    end
    push!(ruta, waypoints[end])
    return ruta
end

"Media móvil de las estimaciones de una trayectoria (ventana `w`)"
function suavizar(est, w)
    [(mean(first(e) for e in est[max(1, i - w + 1):i]), mean(last(e) for e in est[max(1, i - w + 1):i]))
     for i in eachindex(est)]
end

# La ruta atraviesa las puertas (10,10), (20,7) y (25,10)
RUTA = trayectoria([(2.0, 3.0), (6.0, 10.0), (15.0, 10.0), (24.0, 7.0), (25.0, 10.0), (26.0, 16.0), (22.0, 12.0)])

rng_t = MersenneTwister(21)
estim = [estimar(base1, k_opt, medir(p, BALIZAS, σ_ONLINE, rng_t)) for p in RUTA]
ventanas = [1, 3, 5, 10, 20]
for w in ventanas
    e = mean(error_eucl(p, q) for (p, q) in zip(RUTA, suavizar(estim, w)))
    println("  ventana = ", lpad(w, 2), " → error medio ", round(e, digits = 2), " m")
end
estim_suave = suavizar(estim, 5)

p_tray = dibujar_planta("Trayectoria: real, kNN y kNN suavizado")
plot!(p_tray, first.(RUTA), last.(RUTA), c = :black, lw = 2, label = "real")
plot!(p_tray, first.(estim), last.(estim), c = :red, α = 0.6, label = "kNN (k=$k_opt)")
plot!(p_tray, first.(estim_suave), last.(estim_suave), c = :seagreen, lw = 2, label = "suavizado (w=5)")


#============================================================================
6. MAPA DEL ERROR

¿Dónde se equivoca más? Error medio en cada metro cuadrado de la planta
(5 mediciones por punto).
============================================================================#

## ─── 6.1 Error por zona ──────────────────────────────────────────────────

function mapa_error(base, k, reps = 5)
    xs = 0.5:1.0:ANCHO
    ys = 0.5:1.0:ALTO
    rg = MersenneTwister(99)
    Z = [mean(error_eucl((x, y), estimar(base, k, medir((x, y), BALIZAS, σ_ONLINE, rg))) for _ in 1:reps)
         for y in ys, x in xs]
    return xs, ys, Z
end
xs, ys, Z = mapa_error(base1, k_opt)

p_err = heatmap(xs, ys, Z, c = :viridis, aspect_ratio = 1, xlim = (0, ANCHO), ylim = (0, ALTO),
                title = "Error de localización por zona (m)", titlefontsize = 9)
for w in PAREDES
    plot!(p_err, [w[1][1], w[2][1]], [w[1][2], w[2][2]], c = :white, lw = 3, label = "")
end
scatter!(p_err, first.(BALIZAS), last.(BALIZAS), marker = :utriangle, ms = 8, c = :magenta, label = "")


#============================================================================
7. ANIMACIÓN

Usamos `animar(estados, dibujar)` de Vis.jl: los "estados" son los instantes
t de la ruta y `dibujar(t)` pinta la posición real (negro), la estimada por
kNN (rojo) y la suavizada (verde) hasta ese instante.
============================================================================#

## ─── 7.1 GIF del robot recorriendo la ruta ───────────────────────────────

"""
    animar_localizacion(; k=k_opt, σ=σ_ONLINE, base=base1, ventana=5, archivo="localizacion.gif",
                        fps=15, salto=2, seed=21)

Graba un GIF del robot recorriendo `RUTA`. Ejemplo:
    animar_localizacion(k = 3, σ = 8, archivo = "loc_ruidosa.gif")
"""
function animar_localizacion(; k = k_opt, σ = σ_ONLINE, base = base1, ventana = 5,
                             archivo = "localizacion.gif", fps = 15, salto = 2, seed = 21)
    rg = MersenneTwister(seed)
    est = [estimar(base, k, medir(p, BALIZAS, σ, rg)) for p in RUTA]
    suave = suavizar(est, ventana)

    function dibujar_instante(t)
        p = dibujar_planta("k = $k, σ = $σ dB  (error actual: $(round(error_eucl(RUTA[t], est[t]), digits = 1)) m)")
        plot!(p, first.(RUTA[1:t]), last.(RUTA[1:t]), c = :black, lw = 2, label = "real")
        plot!(p, first.(est[1:t]), last.(est[1:t]), c = :red, α = 0.5, label = "kNN")
        plot!(p, first.(suave[1:t]), last.(suave[1:t]), c = :seagreen, lw = 2, label = "suavizado")
        scatter!(p, [RUTA[t][1]], [RUTA[t][2]], c = :black, ms = 7, label = "")
        scatter!(p, [est[t][1]], [est[t][2]], c = :red, ms = 7, label = "")
        return p
    end

    return animar(1:salto:length(RUTA), dibujar_instante; fps, archivo, pasos = false)
end

animar_localizacion()
