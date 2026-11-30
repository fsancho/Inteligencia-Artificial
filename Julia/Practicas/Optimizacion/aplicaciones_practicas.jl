#============================================================================

aplicaciones_practicas.jl — Aplicaciones prácticas de Templado Simulado (SA)
                            y Enjambre de Partículas (PSO)

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Ejemplos de problemas "reales" resueltos con dos metaheurísticas de `Opt.jl`:
  * Templado Simulado: `SA(Energia, s0, Rep, vecino, T_min, tasa_T, ac_eq; T0)`
  * Enjambre de partículas: `swarmFit(f, dim; nParticle, nIter, nNeighbor)`.
    PSO no se desarrolla en la teoría del tema: es un método de POBLACIÓN
    (muchas soluciones a la vez) que solo necesita evaluar f, como SA. Busca
    en [0, 1]^dim, así que cada problema traduce esos números a su escala.
Para ver los resultados usamos `Vis.jl` (y Plots directamente cuando no hay
una función equivalente).

ÍNDICE
  0. Preparación
  1. El viajante (TSP) ........................ SA
  2. Empaquetamiento de círculos .............. PSO
  3. Ajuste de una curva a datos ruidosos ..... SA
  4. Cartera de inversión ..................... PSO
  5. Coloreado de grafos ...................... SA
  6. La mochila ............................... PSO
  7. Diseño de una antena (modelo de juguete) . SA
  8. Asignación cuadrática (QAP) .............. SA
  9. Cuantización (compresión) ................ PSO
 10. Rutas de vehículos (VRP) ................. PSO
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

using Random, LinearAlgebra
include("../../IALib/Opt.jl")   # SA, swarmFit, ...
include("../../IALib/Vis.jl")   # Visualización (carga también Plots)

#=
ESPIAR SIN TOCAR LOS ALGORITMOS (como en Optimizacion.jl)
Con `registrar_llamadas` (de Vis.jl) obtenemos versiones "espía" de una función
que, además de hacer su trabajo, apuntan una de cada `cada` llamadas:
  - `registrar_llamadas(f; cada)`: el ARGUMENTO. Espiando `vecino`, que recibe
    el estado actual, vemos cómo avanza el Templado Simulado.
  - `registrar_llamadas(f; guardar = :resultado)`: el VALOR devuelto. Espiando
    la función objetivo de PSO, vemos todas las evaluaciones del enjambre.
=#


#============================================================================
1. EL PROBLEMA DEL VIAJANTE (TSP)                                     [SA]

CONTEXTO:
Un viajante debe visitar N ciudades exactamente una vez y regresar a la ciudad
de origen, minimizando la distancia total recorrida.

DETALLES DEL PROBLEMA:
• Entrada: 30 ciudades distribuidas aleatoriamente en el cuadrado [0,100]×[0,100]
• Objetivo: la secuencia de visitas (permutación de ciudades) más corta
• Restricción: cada ciudad se visita exactamente una vez (ciclo hamiltoniano)
• Métrica: distancia euclídea entre pares de ciudades
• Complejidad: NP-duro (30! ≈ 2.6×10³² ordenaciones posibles)

DESAFÍO:
El espacio de soluciones es enorme: la búsqueda exhaustiva es inviable ya
con 15-20 ciudades (los métodos exactos que resuelven instancias grandes son
muy sofisticados). Necesitamos heurísticas.

SOLUCIÓN PROPUESTA (Templado Simulado):
1. Comenzamos con una ruta aleatoria
2. Generamos vecinos invirtiendo un tramo de la ruta (movimiento 2-opt)
3. Aceptamos siempre las soluciones mejores
4. Aceptamos soluciones peores con probabilidad exp(-ΔE/T) (escapar de mínimos locales)
5. Bajamos la temperatura → cada vez se aceptan menos empeoramientos

APLICACIONES REALES: rutas de reparto, secuenciación de procesos, taladrado
de placas de circuito, itinerarios turísticos...
============================================================================#

## ─── 1.1 Ciudades, rutas y templado ──────────────────────────────────────

# Ciudades aleatorias: matriz 2×N (fila 1 = x, fila 2 = y)
num_ciudades = 30
ciudades = rand(2, num_ciudades) .* 100

# Matriz de distancias
function calcular_distancias(ciudades)
    n = size(ciudades, 2)
    D = zeros(n, n)
    for i in 1:n
        for j in i+1:n
            dist = sqrt((ciudades[1, i] - ciudades[1, j])^2 +
                        (ciudades[2, i] - ciudades[2, j])^2)
            D[i, j] = D[j, i] = dist
        end
    end
    return D
end

D = calcular_distancias(ciudades)

# Estructura para las rutas: el orden de visita y la matriz de distancias
struct Ruta
    orden::Vector{Int}
    D::Matrix{Float64}
end

RandomRuta(D::Matrix) = Ruta(randperm(size(D, 1)), D)

# Energía: longitud total de la ruta (incluyendo la vuelta al inicio)
function coste_ruta(ruta::Ruta)
    c = 0.0
    n = length(ruta.orden)
    for i in 1:n
        j = mod1(i + 1, n)
        c += ruta.D[ruta.orden[i], ruta.orden[j]]
    end
    return c
end

# Vecino: invertir el tramo entre dos posiciones al azar (2-opt)
function vecino_ruta(ruta::Ruta)
    n = length(ruta.orden)
    orden = copy(ruta.orden)
    i1, i2 = sort(rand(1:n, 2))
    if i1 != i2
        orden[i1:i2] = reverse(orden[i1:i2])
    end
    return Ruta(orden, ruta.D)
end

println("Resolviendo TSP con Simulated Annealing...")
s0_tsp = RandomRuta(D)
coste_inicial = coste_ruta(s0_tsp)

# Espiamos la energía (1 de cada 100 evaluaciones) para ver su evolución.
# Las distancias van de 0 a ~140: un 2-opt cambia la longitud en decenas → T0 = 10
vecino_ruta_espia, rutas_tsp = registrar_llamadas(vecino_ruta; cada = 1000)
ruta_sa, coste_sa = SA(coste_ruta, s0_tsp, 100, vecino_ruta_espia, 0.001, 0.1, true; T0 = 10.0)
energias_tsp = coste_ruta.(rutas_tsp)      # longitud de la ruta actual en cada muestra
println("   Coste inicial: $(round(coste_inicial, digits = 2))")
println("   Coste final SA: $(round(coste_sa, digits = 2))")
println("   Mejora: $(round((coste_inicial - coste_sa) / coste_inicial * 100, digits = 2))%")

## ─── 1.2 Visualizar la solución ──────────────────────────────────────────

# dibujar_ruta_tsp quiere una ciudad por FILA: trasponemos la matriz 2×N
plot(dibujar_ruta_tsp(permutedims(ciudades), s0_tsp.orden;
                      titulo = "Ruta inicial: $(round(coste_inicial, digits = 1))"),
     dibujar_ruta_tsp(permutedims(ciudades), ruta_sa.orden;
                      titulo = "Templado simulado: $(round(coste_sa, digits = 1))"),
     size = (1000, 480))

##
dibujar_curvas(["estado actual" => energias_tsp,
                "mejor hasta el momento" => accumulate(min, energias_tsp)];
               x = 1000 .* (0:length(energias_tsp)-1), xlabel = "Vecinos evaluados",
               ylabel = "Longitud de la ruta", titulo = "Evolución del templado (TSP)")


#============================================================================
2. EMPAQUETAMIENTO DE CÍRCULOS                                       [PSO]

CONTEXTO:
Colocar círculos idénticos dentro de un contenedor cuadrado, sin que se
solapen y ocupando el menor espacio posible. Problema común en la industria.

DETALLES DEL PROBLEMA:
• Entrada: 15 círculos de radio r = 0.1 en un contenedor 1×1
• Objetivo: minimizar el área del rectángulo que contiene a todos los círculos
• Restricciones (como PENALIZACIONES en la función objetivo):
  - los círculos no pueden salir del contenedor
  - los círculos no pueden solaparse entre sí
• Espacio de búsqueda: continuo, de dimensión 2N (las coordenadas de los centros)

DESAFÍO:
Restricciones en conflicto con el objetivo (compactar acerca los círculos y
favorece los solapamientos). Espacio no convexo, con muchos mínimos locales.

SOLUCIÓN PROPUESTA (PSO):
1. Representación: vector de 2N coordenadas (x₁, y₁, x₂, y₂, ..., x₁₅, y₁₅) en [0,1]
2. Función objetivo: área ocupada + penalizaciones
3. Cada partícula se mueve combinando:
   - su velocidad actual (inercia)
   - su mejor solución encontrada (memoria propia)
   - la mejor solución de sus vecinas en el enjambre (memoria social)

APLICACIONES REALES: empaquetado de piezas cilíndricas, carga de contenedores,
colocación de componentes en circuitos, corte de bobinas de papel...
============================================================================#

## ─── 2.1 Función objetivo y PSO ──────────────────────────────────────────

# (`::Int`, `::Float64` declaran el tipo de la variable global: así Julia puede
#  usarla mucho más rápido dentro de las funciones, que la evalúan miles de veces)
num_circulos::Int = 15
radio_circ::Float64 = 0.1

# Función a MINIMIZAR. Entrada: las 2N coordenadas, ya en [0,1] (no hay que
# convertirlas, porque el contenedor también es [0,1]²)
function evaluar_empaque(posiciones)
    coords = reshape(posiciones, 2, num_circulos)   # columna i = centro del círculo i
    penalizacion = 0.0

    # Restricción 1: los círculos no deben salir del contenedor
    for i in 1:num_circulos
        x, y = coords[1, i], coords[2, i]
        exceso = max(0, radio_circ - x) + max(0, x + radio_circ - 1) +
                 max(0, radio_circ - y) + max(0, y + radio_circ - 1)
        penalizacion += 10 * exceso^2
    end

    # Restricción 2: los círculos no se deben solapar
    for i in 1:num_circulos-1
        for j in i+1:num_circulos
            distancia = norm(coords[:, i] .- coords[:, j])
            if distancia < 2 * radio_circ
                penalizacion += 5 * (2 * radio_circ - distancia)^2
            end
        end
    end

    # Objetivo: área del rectángulo que contiene a todos los círculos
    alto = maximum(coords[2, :]) - minimum(coords[2, :]) + 2 * radio_circ
    ancho = maximum(coords[1, :]) - minimum(coords[1, :]) + 2 * radio_circ
    return alto * ancho + 1000 * penalizacion        # peso alto: los solapamientos "cuestan" mucho
end

println("Resolviendo empaquetamiento con PSO...")
# Espiamos la función para ver la convergencia del enjambre
evaluar_espia, valores_empaque = registrar_llamadas(evaluar_empaque; guardar = :resultado)
mejor_pos, mejor_fitness = swarmFit(evaluar_espia, 2 * num_circulos;
                                    nParticle = 50, nIter = 1500, nNeighbor = 7)
coords_optimas = reshape(mejor_pos, 2, num_circulos)

# Verificar solapamientos (con una pequeña tolerancia)
solapamientos = 0
for i in 1:num_circulos-1, j in i+1:num_circulos
    if norm(coords_optimas[:, i] .- coords_optimas[:, j]) < 2 * radio_circ - 1e-3
        global solapamientos += 1
    end
end
println("   Valor final: $(round(mejor_fitness, digits = 4)), solapamientos detectados: $solapamientos")

## ─── 2.2 Visualizar el empaquetamiento ───────────────────────────────────

# No hay una función de Vis.jl para círculos: los dibujamos con Plots
function dibujar_circulos(coords, r; titulo = "")
    p = plot(xlims = (-0.1, 1.1), ylims = (-0.1, 1.1), aspect_ratio = :equal,
             legend = :outerbottom, title = titulo, titlefontsize = 11, size = (550, 600))
    plot!(p, [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color = :black, linewidth = 3, label = "contenedor")
    ang = range(0, 2π, length = 60)
    for i in 1:size(coords, 2)
        plot!(p, Shape(coords[1, i] .+ r .* cos.(ang), coords[2, i] .+ r .* sin.(ang)),
              color = :royalblue, alpha = 0.6, label = "")
    end
    # Rectángulo ocupado
    x0, x1 = minimum(coords[1, :]) - r, maximum(coords[1, :]) + r
    y0, y1 = minimum(coords[2, :]) - r, maximum(coords[2, :]) + r
    plot!(p, [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color = :red, linewidth = 2,
          linestyle = :dash, label = "área utilizada: $(round((x1 - x0) * (y1 - y0), digits = 3))")
    return p
end

dibujar_circulos(coords_optimas, radio_circ; titulo = "$num_circulos círculos con PSO")

##
# La mejor evaluación hasta cada momento: la "curva de aprendizaje" del enjambre
dibujar_curvas(accumulate(min, valores_empaque); escala_log = true,
               xlabel = "Evaluaciones de la función", ylabel = "Mejor valor",
               titulo = "Convergencia de PSO (empaquetamiento)")

# EJERCICIO: el área mínima teórica de 15 círculos es 15πr² ≈ 0.47. ¿Cuánto
# mejora el resultado con más partículas o más iteraciones? ¿Y el tiempo?


#============================================================================
3. AJUSTE DE CURVA A DATOS RUIDOSOS (regresión no lineal)             [SA]

CONTEXTO:
Dados puntos observados con ruido, encontrar los parámetros de un modelo
teórico que mejor se ajusten. Problema fundamental en ciencias e ingeniería.

DETALLES DEL PROBLEMA:
• Modelo: f(x) = a·exp(-b·x) + c  (exponencial con desplazamiento)
• Datos: 101 puntos con parámetros reales a=5.0, b=0.5, c=1.0 + ruido
• Ruido: gaussiano, σ = 0.3 (realista para mediciones)
• Objetivo: parámetros (a, b, c) que minimicen la suma de residuos al cuadrado
   SSR = Σ(y_observado - y_predicho)²

DESAFÍO:
• La función de error no es convexa en (a, b, c)
• Parámetros con escalas diferentes (a ≈ 5, b ≈ 0.5, c ≈ 1)
• Mínimos cuadrados lineales no sirven directamente (el modelo no es lineal en b)

SOLUCIÓN PROPUESTA (Templado Simulado):
1. Escalado: SA trabaja con p ∈ ~[0,1]³ y a = 10·p₁, b = 10·p₂, c = 5·p₃
2. Vecino: p + ruido gaussiano (σ = 0.05)
3. Aceptación de empeoramientos con probabilidad exp(-ΔE/T)

(Este problema SÍ es diferenciable: también podría resolverse con descenso
por gradiente, como el ejemplo del café de Optimizacion.jl.)

APLICACIONES REALES: farmacocinética, ajuste de datos experimentales,
calibración de modelos...
============================================================================#

## ─── 3.1 Datos y templado ────────────────────────────────────────────────

x_data = 0:0.1:10
a_real, b_real, c_real = 5.0, 0.5, 1.0
y_data = a_real .* exp.(-b_real .* x_data) .+ c_real .+ randn(length(x_data)) .* 0.3

# Función de error (suma de cuadrados de los residuos). Se calcula con
# operaciones sobre vectores completos (con el punto: .*, .+, ...)
function error_ajuste(params)
    a, b, c = params[1] * 10, params[2] * 10, params[3] * 5  # Escalado
    y_pred = a .* exp.(-b .* x_data) .+ c                     # predicción en todos los x
    return sum((y_data .- y_pred).^2)
end

println("Ajustando curva con SA...")
params_ini = rand(3)
params_sa, error_sa = SA(error_ajuste, params_ini, 50,
                         p -> p + randn(3) * 0.05, 0.001, 0.1, true)

a_sa, b_sa, c_sa = params_sa[1] * 10, params_sa[2] * 10, params_sa[3] * 5
println("   Parámetros reales:      a=$a_real, b=$b_real, c=$c_real")
println("   Parámetros encontrados: a=$(round(a_sa, digits = 3)), " *
        "b=$(round(b_sa, digits = 3)), c=$(round(c_sa, digits = 3))")
println("   Error residual cuadrático: $(round(error_sa, digits = 4))")

## ─── 3.2 Visualizar el ajuste ────────────────────────────────────────────

p_ajuste = scatter(x_data, y_data, label = "datos observados", markersize = 4,
                   title = "Ajuste de curva con SA", legend = :topright)
plot!(p_ajuste, x_data, a_sa .* exp.(-b_sa .* x_data) .+ c_sa, label = "curva ajustada",
      linewidth = 3, color = :red)


#============================================================================
4. CARTERA DE INVERSIÓN                                              [PSO]

CONTEXTO:
Un inversor reparte su capital entre varios activos financieros. Quiere el
menor riesgo posible asegurando un rendimiento esperado mínimo.

DETALLES DEL PROBLEMA:
• Entrada: 5 activos con
  - rendimientos esperados: 8%, 10%, 6%, 12%, 9%
  - volatilidades: 15%, 20%, 10%, 25%, 18%
  - una matriz de correlación entre activos
• Variables: pesos de inversión de cada activo (w₁, ..., w₅)
• Restricciones:
  - suma de pesos = 100% (se consigue NORMALIZANDO: w / Σw)
  - cada peso ≥ 0, sin venta en corto (PSO ya busca en [0,1])
  - rendimiento mínimo 8.5% (PENALIZACIÓN si no se alcanza)
• Objetivo: minimizar la volatilidad de la cartera

TEORÍA:
• Rentabilidad: E[R_p] = Σ wᵢ × E[Rᵢ]
• Volatilidad: σ_p = √(wᵀ × Cov × w), donde Cov[i,j] = σᵢ × σⱼ × ρᵢⱼ
• Compromiso: mayor rendimiento suele implicar mayor riesgo

NOTA: con estas restricciones el problema es convexo (programación cuadrática)
y tiene métodos exactos; aquí sirve de ejemplo sencillo de PSO con
restricciones manejadas por normalización y penalización.

APLICACIONES REALES: fondos de inversión, planes de pensiones, tesorería...
============================================================================#

## ─── 4.1 Modelo y PSO ────────────────────────────────────────────────────

num_activos = 5
retornos_esperados = [0.08, 0.10, 0.06, 0.12, 0.09]
volatilidades = [0.15, 0.20, 0.10, 0.25, 0.18]

# Matriz de correlación (simulada)
correlacion = [1.0   0.5   0.3  -0.1   0.4
               0.5   1.0   0.2   0.1   0.5
               0.3   0.2   1.0   0.2   0.3
              -0.1   0.1   0.2   1.0  -0.2
               0.4   0.5   0.3  -0.2   1.0]

function calcular_volatilidad_cartera(pesos, vol, corr)
    pesos_norm = pesos ./ sum(pesos)            # que sumen 1
    # Matriz de covarianza
    cov_matrix = zeros(length(vol), length(vol))
    for i in 1:length(vol)
        for j in 1:length(vol)
            cov_matrix[i, j] = vol[i] * vol[j] * corr[i, j]
        end
    end
    # Varianza de la cartera = wᵀ Cov w
    varianza = pesos_norm' * cov_matrix * pesos_norm
    return sqrt(varianza)
end

function retorno_cartera(pesos, retornos)
    pesos_norm = pesos ./ sum(pesos)
    return pesos_norm' * retornos
end

# Objetivo: minimizar volatilidad con un retorno mínimo de 0.085
retorno_objetivo = 0.085

function energia_cartera(pesos)
    if sum(pesos) == 0                          # cartera vacía: no válida
        return 1e6
    end
    retorno = retorno_cartera(pesos, retornos_esperados)
    volatilidad = calcular_volatilidad_cartera(pesos, volatilidades, correlacion)
    # Penalizar si el retorno es menor que el objetivo
    penalizacion = max(0, retorno_objetivo - retorno) * 100
    return volatilidad + penalizacion
end

println("Optimizando cartera con PSO...")
pesos_opt, energia_opt = swarmFit(energia_cartera, num_activos;
                                  nParticle = 25, nIter = 200, nNeighbor = 5)

pesos_norm = pesos_opt ./ sum(pesos_opt)
retorno_final = retorno_cartera(pesos_opt, retornos_esperados)
volatilidad_final = calcular_volatilidad_cartera(pesos_opt, volatilidades, correlacion)

println("   Asignación óptima de pesos:")
for i in 1:num_activos
    println("      Activo $i: $(round(pesos_norm[i] * 100, digits = 1))%")
end
println("   Retorno esperado: $(round(retorno_final * 100, digits = 2))%")
println("   Volatilidad (riesgo): $(round(volatilidad_final * 100, digits = 2))%")

## ─── 4.2 Visualizar la cartera ───────────────────────────────────────────

bar(["Activo $i\n($(round(Int, 100 * retornos_esperados[i]))%, σ $(round(Int, 100 * volatilidades[i]))%)"
     for i in 1:num_activos], 100 .* pesos_norm; legend = false, color = :royalblue,
    ylabel = "% del capital", title = "Cartera: retorno $(round(retorno_final * 100, digits = 2))%, " *
                                      "riesgo $(round(volatilidad_final * 100, digits = 2))%",
    titlefontsize = 11, size = (650, 400))


#============================================================================
5. COLOREADO DE GRAFOS                                                [SA]

CONTEXTO:
Asignar colores a los nodos de un grafo de forma que nodos adyacentes tengan
colores diferentes. Problema clásico NP-completo, con aplicaciones como la
asignación de frecuencias o la planificación de horarios.

DETALLES DEL PROBLEMA:
• Entrada: grafo aleatorio con 20 nodos y 40 aristas
• Variables: color de cada nodo (1, 2, ..., K)
• Energía: número de conflictos (aristas con los dos extremos del mismo color)
• Objetivo: un coloreado sin conflictos con el MENOR número K de colores (el
  número cromático). Probamos K = 6, 5, 4, ... mientras SA encuentre un
  coloreado válido.

COMPLEJIDAD:
• Con 6 colores hay 6^20 ≈ 3.6 × 10^15 asignaciones posibles
• Un grafo plano siempre se puede colorear con 4 colores (teorema de los 4
  colores), pero un grafo cualquiera puede necesitar más

SOLUCIÓN PROPUESTA (Templado Simulado):
1. Estado: vector de 20 colores (1-K)
2. Vecino: cambiar el color de un nodo elegido aleatoriamente
3. Energía: número de conflictos
4. Aceptar mejoras siempre, y empeoramientos con probabilidad exp(-ΔE/T)

APLICACIONES REALES: asignación de frecuencias de radio, horarios de
exámenes, asignación de registros en compiladores, mapas...
============================================================================#

## ─── 5.1 Grafo aleatorio y templado para varios K ────────────────────────

N_col::Int = 20               # (tipo declarado: más rápido, ver ejemplo 2)
M_col::Int = 40
todas_aristas = [(i, j) for i in 1:N_col for j in i+1:N_col]
aristas_col = shuffle(todas_aristas)[1:M_col]

# Energía: número de aristas (i, j) con los dos extremos del mismo color.
# `count(condición, lista)` cuenta los elementos de la lista que la cumplen
function errores_coloreo(colores)
    return count(arista -> colores[arista[1]] == colores[arista[2]], aristas_col)
end

# Vecino con K colores: cambia el color de un nodo al azar
function vecino_coloreo(s, K)
    s1 = copy(s)
    s1[rand(1:N_col)] = rand(1:K)
    return s1
end

println("Coloreando grafo con SA ($N_col nodos, $M_col aristas)...")
mejor_coloreo = nothing
for K in 6:-1:2
    s0_col = rand(1:K, N_col)
    colores_sa, errores_sa = SA(errores_coloreo, s0_col, 50, s -> vecino_coloreo(s, K),
                                0.001, 0.1, true)
    println("   K = $K: $errores_sa conflictos")
    if errores_sa > 0
        break                     # con K colores ya no lo consigue: paramos
    end
    global mejor_coloreo = colores_sa
end

## ─── 5.2 Visualizar el mejor coloreado sin conflictos ────────────────────

G_col = Dict(v => Int[] for v in 1:N_col)
for (u, v) in aristas_col
    push!(G_col[u], v)
    push!(G_col[v], u)
end

if mejor_coloreo === nothing
    println("SA no ha encontrado ningún coloreado válido (¿grafo muy denso?)")
else
    dibujar_grafo(G_col; colores = Dict(v => mejor_coloreo[v] for v in 1:N_col),
                  titulo = "Coloreado sin conflictos con $(length(unique(mejor_coloreo))) colores")
end


#============================================================================
6. PROBLEMA DE LA MOCHILA (KNAPSACK)                                 [PSO]

CONTEXTO:
Seleccionar objetos de un conjunto para maximizar el valor total sin exceder
la capacidad de la mochila. Problema fundamental de optimización combinatoria.

DETALLES DEL PROBLEMA:
• Entrada: 20 objetos, con peso entre 5 y 50 kg y valor entre 10 y 200
• Mochila: capacidad = 60% del peso total de los objetos
• Variables: selección binaria (incluir/excluir) de cada objeto
• Objetivo: maximizar el valor sin superar la capacidad

DIFICULTAD COMPUTACIONAL:
• Espacio de búsqueda: 2^20 = 1.048.576 combinaciones
• NP-difícil, aunque la programación dinámica lo resuelve en O(n×W) si los
  pesos son enteros (W = capacidad)
• La heurística voraz (mayor valor/peso primero) no siempre es óptima

SOLUCIÓN PROPUESTA (PSO + penalización):
1. Cada partícula: vector de 20 números en [0,1]; el objeto i se incluye si
   su coordenada es ≥ 0.5 (así un problema binario se busca en un espacio continuo)
2. Energía: -valor total + penalización × exceso de peso
3. Resultado: selección de valor alto sin (o con mínimo) exceso

APLICACIONES REALES: selección de proyectos con presupuesto limitado, carga de
contenedores, asignación de recursos de computación...
============================================================================#

## ─── 6.1 Modelo y PSO ────────────────────────────────────────────────────

num_items = 20
pesos_items = rand(5:50, num_items)
valores_items = rand(10:200, num_items)
capacidad_mochila = sum(pesos_items) * 0.6

function evaluar_mochila(seleccion)
    peso_total = sum(seleccion .* pesos_items)
    valor_total = sum(seleccion .* valores_items)
    if peso_total > capacidad_mochila
        penalizacion = 100 * (peso_total - capacidad_mochila)
        return -valor_total + penalizacion
    end
    return -valor_total
end

# Traducción de [0,1]^20 a una selección binaria
evaluar_mochila_pso(params) = evaluar_mochila(params .>= 0.5)

println("Resolviendo mochila con PSO...")
seleccion_opt, valor_opt = swarmFit(evaluar_mochila_pso, num_items;
                                    nParticle = 20, nIter = 200, nNeighbor = 5)

seleccion_final = seleccion_opt .>= 0.5
peso_final = sum(seleccion_final .* pesos_items)
valor_final = sum(seleccion_final .* valores_items)

println("   Objetos seleccionados: $(sum(seleccion_final))/$num_items")
println("   Peso total: $peso_final (capacidad: $(round(capacidad_mochila, digits = 1)))")
println("   Valor total: $valor_final")
println("   Uso de capacidad: $(round(peso_final / capacidad_mochila * 100, digits = 1))%")

# EJERCICIO: compara con la heurística voraz (ordenar por valor/peso e ir metiendo
# mientras quepan). ¿Quién gana? Resuelve también el problema con SA.


#============================================================================
7. DISEÑO DE UNA ANTENA (modelo de juguete)                           [SA]

CONTEXTO:
Ajustar las dimensiones de una antena para maximizar su ganancia a una
frecuencia objetivo. En la realidad la ganancia se calcula con simuladores
electromagnéticos costosos; aquí usamos una fórmula INVENTADA, sencilla, que
solo pretende imitar el comportamiento cualitativo.

DETALLES DEL PROBLEMA:
• Frecuencia objetivo: 2.4 GHz (WiFi) → longitud de onda λ = c/f = 0.125 m
• Variables de diseño (cada una dentro de un rango permitido):
  - largo del dipolo: entre 0.3λ y 0.8λ (el ideal es λ/2)
  - diámetro del conductor: entre 0.001λ y 0.05λ
  - altura sobre el plano de tierra: entre 0.1λ y 0.5λ (el ideal es λ/4)
• Objetivo: maximizar la ganancia del modelo (minimizamos -ganancia)

MODELO DE JUGUETE:
  ganancia = 2.14 × (eficiencia por largo) × (factor por diámetro) × (eficiencia por altura)
  donde las eficiencias son máximas en λ/2 y λ/4, y el diámetro ayuda, pero
  cada vez menos (rendimientos decrecientes).

SOLUCIÓN PROPUESTA (Templado Simulado):
1. Estado: vector de 3 parámetros en [0,1] (posición dentro de cada rango)
2. Vecino: perturbación gaussiana, recortada para no salir de [0,1]
3. Energía: -ganancia
4. Resultado: los parámetros que maximizan la ganancia del modelo

(Con un modelo tan simple el óptimo se puede adivinar: largo = λ/2,
altura = λ/4 y el mayor diámetro permitido. Sirve para comprobar que SA lo
encuentra; con un simulador real no lo sabríamos de antemano.)
============================================================================#

## ─── 7.1 Modelo y templado ───────────────────────────────────────────────

frecuencia_objetivo = 2.4e9
vel_luz = 3e8
lambda = vel_luz / frecuencia_objetivo

# Rangos permitidos (en metros) de largo, diámetro y altura
rangos_antena = [(0.3lambda, 0.8lambda), (0.001lambda, 0.05lambda), (0.1lambda, 0.5lambda)]

# Convierte p ∈ [0,1]³ en las dimensiones reales
dimensiones(p) = [lo + p[i] * (hi - lo) for (i, (lo, hi)) in enumerate(rangos_antena)]

function energia_antena(p)
    largo, diametro, altura = dimensiones(p)
    eficiencia_largo = 1.0 - ((largo - lambda / 2) / lambda)^2
    factor_diametro = 1.0 + 0.2 * log(1 + diametro / (0.001 * lambda))
    eficiencia_altura = 1.0 - ((altura - lambda / 4) / lambda)^2
    ganancia = 2.14 * eficiencia_largo * factor_diametro * eficiencia_altura
    return -ganancia
end

# Vecino: pequeño cambio gaussiano, sin salir de [0,1]
vecino_antena(p) = clamp.(p .+ randn(3) .* 0.05, 0.0, 1.0)

println("Optimizando antena con SA...")
params_ini_antena = rand(3)
params_antena, energia_final_antena = SA(energia_antena, params_ini_antena, 50,
                                         vecino_antena, 0.001, 0.1, true; T0 = 0.1)

largo_opt, diametro_opt, altura_opt = dimensiones(params_antena)
println("   Parámetros óptimos:")
println("      Largo: $(round(largo_opt / lambda, digits = 3))λ = $(round(largo_opt * 1000, digits = 2)) mm")
println("      Diámetro: $(round(diametro_opt * 1000, digits = 2)) mm")
println("      Altura: $(round(altura_opt / lambda, digits = 3))λ = $(round(altura_opt * 1000, digits = 2)) mm")
println("      Ganancia del modelo: $(round(-energia_final_antena, digits = 3)) (unidades relativas)")


#============================================================================
8. PROBLEMA DE ASIGNACIÓN CUADRÁTICA (QAP)                            [SA]

CONTEXTO:
Asignar N instalaciones (departamentos, máquinas, oficinas) a N ubicaciones
minimizando el coste total de transporte entre ellas. Problema NP-duro
fundamental en el diseño de plantas industriales.

DETALLES DEL PROBLEMA:
• Entrada: 8 instalaciones para 8 ubicaciones
  - matriz de FLUJOS fᵢⱼ: cuánto material/comunicación pasa entre i y j
  - matriz de DISTANCIAS dₖₗ: distancia entre las ubicaciones k y l
  - ambas simétricas
• Variable: permutación π de {1,...,8} (instalación i → ubicación π(i))
• Coste: C(π) = Σᵢ Σⱼ fᵢⱼ × d(π(i), π(j))

COMPLEJIDAD:
• Espacio: 8! = 40.320 permutaciones (aún se podría recorrer entero; con
  N = 20 ya hay 2.4 × 10^18)
• Evaluar una permutación cuesta O(N²)

SOLUCIÓN PROPUESTA (Templado Simulado):
1. Estado: permutación π = [π₁, π₂, ..., π₈]
2. Vecino: intercambiar las ubicaciones de dos instalaciones (swap)
3. Energía: coste total C(π)
4. Aceptación: ΔC < 0 siempre; ΔC > 0 con probabilidad exp(-ΔC/T)
5. Enfriamiento: T ← 0.999·T en cada ciclo (tasa_T = 0.1 %), desde T0 = 1000,
   porque un intercambio cambia el coste en miles de unidades

APLICACIONES REALES: distribución en planta de fábricas y hospitales,
ubicación de servidores en un centro de datos, colocación de componentes...
============================================================================#

## ─── 8.1 Modelo y templado ───────────────────────────────────────────────

num_instalaciones = 8

flujos = rand(1:100, num_instalaciones, num_instalaciones)
flujos = (flujos + flujos') ./ 2

distancias = rand(1:100, num_instalaciones, num_instalaciones)
distancias = (distancias + distancias') ./ 2
for i in 1:num_instalaciones
    distancias[i, i] = 0
end

# C(π) = Σᵢ Σⱼ fᵢⱼ × d(π(i), π(j)). La matriz distancias[π, π] tiene en la
# posición (i, j) justo d(π(i), π(j)): basta multiplicar elemento a elemento
function costo_qap(asignacion)
    distancias_asignadas = distancias[asignacion, asignacion]
    return sum(flujos .* distancias_asignadas)
end

function vecino_qap(asignacion)
    a1 = copy(asignacion)
    i, j = rand(1:num_instalaciones, 2)
    a1[i], a1[j] = a1[j], a1[i]
    return a1
end

println("Resolviendo QAP con Simulated Annealing...")
asignacion_ini = randperm(num_instalaciones)
vecino_qap_espia, asignaciones_qap = registrar_llamadas(vecino_qap; cada = 50)
asignacion_qa, costo_qa = SA(costo_qap, asignacion_ini, 100, vecino_qap_espia, 1.0, 0.1, true; T0 = 1000.0)
energias_qap = costo_qap.(asignaciones_qap)  # coste de la asignación actual en cada muestra

println("   Asignación: $asignacion_qa")
println("   Coste inicial: $(round(costo_qap(asignacion_ini), digits = 2))")
println("   Coste final: $(round(costo_qa, digits = 2))")
println("   Mejora: $(round((costo_qap(asignacion_ini) - costo_qa) / costo_qap(asignacion_ini) * 100, digits = 2))%")

## ─── 8.2 Evolución del coste ─────────────────────────────────────────────

dibujar_curvas(["estado actual" => energias_qap,
                "mejor hasta el momento" => accumulate(min, energias_qap)];
               x = 50 .* (0:length(energias_qap)-1), xlabel = "Vecinos evaluados",
               ylabel = "Coste", titulo = "Templado simulado en el QAP")

# EJERCICIO: con 8 instalaciones se pueden probar las 40.320 permutaciones.
# Hazlo (pista: `using Combinatorics` o una función recursiva) y comprueba si
# SA ha encontrado el óptimo.


#============================================================================
9. COMPRESIÓN POR CUANTIZACIÓN                                        [PSO]

CONTEXTO:
Reducir el tamaño de una imagen representando cada píxel por el valor más
cercano de una pequeña paleta (codebook). Equilibrio clásico entre compresión
y calidad.

DETALLES DEL PROBLEMA:
• Entrada: 1000 píxeles con valores en [0, 255] (simplificación en 1D; en la
  práctica se cuantizan colores RGB o bloques de píxeles)
• Paleta: solo 8 valores representativos (centroides)
• Compresión: cada píxel pasa de 8 bits a 3 bits (índice de la paleta, 2³ = 8)
• Variables: posición de los 8 centroides en [0, 255]
• Asignación: cada píxel → centroide más cercano
• Objetivo: minimizar el error cuadrático medio (MSE) de la reconstrucción

MATEMÁTICA:
• Error total: E = (1/n) Σᵢ min_j (pixelᵢ - centroideⱼ)²
• Pérdida: no se puede recuperar el valor original exacto (compresión con pérdida)

SOLUCIÓN PROPUESTA (PSO):
1. Partículas: cada una contiene 8 centroides en [0,1] (dimensión 8)
2. Conversión: centroide en [0,1] × 255 → valor de gris
3. Energía: MSE entre la imagen y su reconstrucción
(El algoritmo clásico para este problema es k-medias, que veremos en el tema
de aprendizaje no supervisado.)

APLICACIONES REALES: paletas de color reducidas (GIF), compresión de audio y
vídeo, reducción de dimensión...
============================================================================#

## ─── 9.1 Modelo y PSO ────────────────────────────────────────────────────

num_pixeles = 1000
num_clusters = 8
imagen_datos = rand(0:255, num_pixeles)

function error_cuantizacion(centroides_norm)
    centroides = clamp.(round.(Int, centroides_norm .* 255), 0, 255)
    error = 0.0
    for pixel in imagen_datos
        error += minimum(abs.(centroides .- pixel))^2    # al centroide más cercano
    end
    return error / length(imagen_datos)
end

println("Comprimiendo imagen con PSO...")
centroides_opt, error_opt = swarmFit(error_cuantizacion, num_clusters;
                                     nParticle = 15, nIter = 100, nNeighbor = 5)
centroides_final = sort(clamp.(round.(Int, centroides_opt .* 255), 0, 255))

println("   Valores distintos en la imagen original: $(length(unique(imagen_datos)))")
println("   Paleta encontrada: $centroides_final")
println("   Error cuadrático medio: $(round(error_opt, digits = 2))")
println("   Bits por píxel: 8 → $(ceil(Int, log2(num_clusters)))")

## ─── 9.2 Visualizar la paleta ────────────────────────────────────────────

# Con píxeles uniformes, la paleta ideal reparte los centroides por igual
histogram(imagen_datos; bins = 0:8:256, label = "píxeles", color = :lightgray,
          xlabel = "Nivel de gris", ylabel = "Nº de píxeles", size = (650, 400),
          title = "Paleta de $num_clusters valores (PSO)", titlefontsize = 11)
vline!(centroides_final; color = :red, linewidth = 2, label = "centroides")


#============================================================================
10. RUTAS DE VEHÍCULOS CON CAPACIDAD (VRP)                           [PSO]

CONTEXTO:
Asignar clientes a vehículos y ordenar las visitas minimizando la distancia
total, sin superar la capacidad de cada vehículo. Problema central en
logística y gestión de flotas.

DETALLES DEL PROBLEMA:
• Entrada: 15 clientes distribuidos en un área de 100×100 km
  - demanda de cada cliente: 1-5 unidades
  - depósito central en (50, 50)
• Flota: 3 vehículos idénticos, cada uno con capacidad = 1.2 × (demanda total / 3)
• Coste: distancia total recorrida (todos los vehículos salen del depósito y
  vuelven a él) + penalización por exceso de carga

COMPLEJIDAD:
• NP-difícil (generaliza el TSP)
• Hay que decidir a la vez la asignación (qué vehículo visita a cada cliente)
  y el orden de visita de cada vehículo

SOLUCIÓN PROPUESTA (PSO + heurística de barrido):
1. Partícula: 15 números en [0,1]; el del cliente i decide su vehículo
   (0-1/3 → vehículo 1, 1/3-2/3 → vehículo 2, 2/3-1 → vehículo 3)
2. El ORDEN de visita de cada vehículo NO lo decide PSO: se visitan los
   clientes por el ángulo que forman con el depósito (heurística de barrido)
3. Energía: distancia total + penalización por exceso de capacidad

COMPARACIÓN CON ALTERNATIVAS:
• Vecino más cercano: rápido pero de baja calidad
• SA o algoritmos genéticos: también aplicables (EJERCICIO: hazlo con SA)
• Exactos (ramificación y acotación): óptimos pero muy costosos para muchos clientes

APLICACIONES REALES: reparto de paquetería, recogida de residuos, distribución
de gas o agua, reparto de comida a domicilio...
============================================================================#

## ─── 10.1 Modelo y PSO ───────────────────────────────────────────────────

num_clientes = 15
num_vehiculos = 3
demandas_cliente = rand(1:5, num_clientes)
capacidad_vehiculo = sum(demandas_cliente) / num_vehiculos * 1.2

clientes_locs = rand(2, num_clientes) .* 100      # columna i = posición del cliente i
deposito = [50.0, 50.0]

# Clientes del vehículo v, ordenados por el ángulo que forman con el depósito
function ruta_vehiculo(asignacion, v)
    clientes_v = findall(x -> x == v, asignacion)
    angulo(i) = atan(clientes_locs[2, i] - deposito[2], clientes_locs[1, i] - deposito[1])
    return sort(clientes_v, by = angulo)
end

function distancia_vrp(asignacion)
    distancia_total = 0.0
    carga_excedida = 0.0
    for v in 1:num_vehiculos
        clientes_v = ruta_vehiculo(asignacion, v)
        carga = sum(demandas_cliente[clientes_v]; init = 0)
        if carga > capacidad_vehiculo
            carga_excedida += 1000 * (carga - capacidad_vehiculo)
        end
        if !isempty(clientes_v)
            dist = norm(deposito .- clientes_locs[:, clientes_v[1]])
            for i in 1:length(clientes_v)-1
                dist += norm(clientes_locs[:, clientes_v[i]] .- clientes_locs[:, clientes_v[i+1]])
            end
            dist += norm(clientes_locs[:, clientes_v[end]] .- deposito)
            distancia_total += dist
        end
    end
    return distancia_total + carga_excedida
end

# Traducción de [0,1]^15 a una asignación cliente → vehículo
asignacion_desde(params) = clamp.(floor.(Int, params .* num_vehiculos) .+ 1, 1, num_vehiculos)
distancia_vrp_norm(params) = distancia_vrp(asignacion_desde(params))

println("Optimizando rutas de vehículos con PSO...")
params_vrp, dist_opt = swarmFit(distancia_vrp_norm, num_clientes;
                                nParticle = 30, nIter = 300, nNeighbor = 5)
asignacion_final = asignacion_desde(params_vrp)

println("   Distancia total: $(round(distancia_vrp(asignacion_final), digits = 2)) km")
for v in 1:num_vehiculos
    clientes_v = ruta_vehiculo(asignacion_final, v)
    carga = sum(demandas_cliente[clientes_v]; init = 0)
    println("      Vehículo $v: ruta $clientes_v, carga: $carga (capacidad: $(round(capacidad_vehiculo, digits = 1)))")
end

## ─── 10.2 Visualizar las rutas ───────────────────────────────────────────

# Un grafo dirigido: cada vehículo sale del depósito ("D"), visita sus
# clientes y vuelve. Los clientes se colorean según su vehículo.
G_vrp = Dict{Any,Vector{Any}}()
coords_vrp = Dict{Any,Tuple{Float64,Float64}}("D" => (deposito[1], deposito[2]))
for i in 1:num_clientes
    coords_vrp[i] = (clientes_locs[1, i], clientes_locs[2, i])
end
for v in 1:num_vehiculos
    recorrido = vcat("D", ruta_vehiculo(asignacion_final, v), "D")
    for k in 1:length(recorrido)-1
        push!(get!(G_vrp, recorrido[k], []), recorrido[k+1])
    end
end
color_vrp = Dict{Any,String}("D" => "depósito")
for i in 1:num_clientes
    color_vrp[i] = "vehículo $(asignacion_final[i])"
end

dibujar_grafo(G_vrp, coords_vrp; colores = color_vrp, dirigido = true, tam_nodo = 14,
              titulo = "Rutas: $(round(distancia_vrp(asignacion_final), digits = 1)) km")
