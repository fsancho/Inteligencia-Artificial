#============================================================================

Ejemplos_Experimentos.jl — Metodología Experimental

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `Experimentos.jl`:
  * `repetir`, `estadisticos`, `mostrar_estadisticos`, `medir_tiempo`
  * `intervalo_media`, `intervalo_bootstrap`, `intervalo_proporcion`,
    `repeticiones_necesarias`
  * `prueba_signos`, `prueba_permutacion`, `prueba_mcnemar`, `tamano_efecto`,
    `prob_superioridad`
  * `correccion_holm`, `rangos_medios`, `prueba_friedman`
  * `pliegues`, `validacion_repetida`, `validacion_anidada`
Y en `Vis.jl`: `dibujar_cajas`, `dibujar_emparejados`, `dibujar_bandas`.

ÍNDICE
  0. Preparación
  1. Templado simulado frente a algoritmo genético, con el mismo presupuesto
  2. Dos heurísticas de A*, instancia a instancia
  3. Buscar hasta encontrar: veinte pruebas sobre algoritmos idénticos
  4. Elegir la C de una SVM con validación anidada
  5. Contar o cronometrar
  6. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Experimentos.jl")     # (y Vis.jl)
include("../../IALib/Opt.jl")             # templado simulado, algoritmo genético
include("../../IALib/Search.jl")          # A*, BFS, bidireccional
include("../../IALib/ML_Utils.jl")        # leer_dataset
include("../../IALib/ML_Basicos.jl")      # knn, svm
using Random, Statistics, Printf


## ═══ 1. TEMPLADO SIMULADO FRENTE A ALGORITMO GENÉTICO ═════════════════════

#=
¿Qué da rutas más cortas en el viajante de 30 ciudades? Para que la
comparación sea justa:
  · los dos reciben el MISMO número de evaluaciones de la longitud (se cuentan
    con un contador que envuelve a la función);
  · se comparan en las MISMAS 20 instancias (ciudades al azar con la semilla
    i), así que los resultados van por parejas.
=#
function instancia(i)
    c = rand(MersenneTwister(i), 30, 2)
    D = [sqrt(sum((c[a, :] .- c[b, :]) .^ 2)) for a in 1:30, b in 1:30]
    return r -> sum(D[r[k], r[mod1(k + 1, 30)]] for k in 1:30)
end
function contando(f)                       # f, pero apuntando cuántas veces se llama
    n = Ref(0)
    return (x -> (n[] += 1; f(x))), n
end

# Templado simulado: vecino = invertir un tramo; los parámetros dan unas 4 800 evaluaciones
function con_templado(longitud, semilla)
    Random.seed!(semilla)
    f, n = contando(longitud)
    _, E = SA(f, randperm(30), 80, mutacion_inversion, 0.001, 10.0, true; T0 = 0.5)
    return E, n[]
end
# Algoritmo genético: 40 individuos × 120 generaciones
function con_genetico(longitud, semilla)
    f, n = contando(longitud)
    _, E, _ = algoritmo_genetico(f, () -> randperm(30), cruce_orden, mutacion_inversion;
                                 tamaño = 40, generaciones = 120, p_mutacion = 0.5, semilla)
    return E, n[]
end

templado = [con_templado(instancia(i), i) for i in 1:20]
genetico = [con_genetico(instancia(i), i) for i in 1:20]
println("Evaluaciones de media: templado ", mean(last.(templado)), ", genético ", mean(last.(genetico)))
a, b = first.(templado), first.(genetico)
mostrar_estadisticos(["templado" => a, "genético" => b])
println(prueba_signos(a, b), "\n", prueba_permutacion(a, b))
dibujar_emparejados(a, b; nombres = ("templado", "genético"), ylabel = "longitud de la ruta")
# EJERCICIO: ¿cambia la conclusión si el genético recibe el doble de evaluaciones? ¿Y si
# los dos reciben el mismo TIEMPO (mídelo con medir_tiempo)?


## ═══ 2. DOS HEURÍSTICAS DE A*, INSTANCIA A INSTANCIA ══════════════════════

#=
En el 8-puzzle, ¿cuánto ahorra Manhattan frente a contar las fichas
descolocadas? Las dos son admisibles: la pregunta es cuántos estados expande
A* con cada una. El número de estados varía en varios órdenes de magnitud de
un puzzle a otro, así que se comparan los LOGARITMOS, y por parejas.
=#
const META = (1, 2, 3, 4, 5, 6, 7, 8, 0)
function vecinos8(s)
    i = findfirst(==(0), s); f, c = divrem(i - 1, 3)
    res = typeof(s)[]
    for (df, dc) in ((-1, 0), (1, 0), (0, -1), (0, 1))
        (0 <= f + df < 3 && 0 <= c + dc < 3) || continue
        j = 3(f + df) + c + dc + 1
        t = collect(s); t[i], t[j] = t[j], t[i]
        push!(res, Tuple(t))
    end
    return res
end
descolocadas(s, g) = count(s[i] != 0 && s[i] != g[i] for i in 1:9)
manhattan(s, g) = sum(abs(div(i - 1, 3) - div(findfirst(==(v), g) - 1, 3)) + abs(rem(i - 1, 3) - rem(findfirst(==(v), g) - 1, 3))
                      for (i, v) in enumerate(s) if v != 0)
puzzles = [begin rng = MersenneTwister(i); s = META; for _ in 1:40; s = rand(rng, vecinos8(s)); end; s end for i in 1:50]
nodos_d = [astar(vecinos8, p, META; heuristic = descolocadas).closedsetsize for p in puzzles]
nodos_m = [astar(vecinos8, p, META; heuristic = manhattan).closedsetsize for p in puzzles]
ld, lm = log10.(nodos_d .+ 1), log10.(nodos_m .+ 1)
mostrar_estadisticos(["descolocadas" => nodos_d, "Manhattan" => nodos_m])
println(prueba_signos(ld, lm))
println("Ahorro típico (mediana del cociente): ", round(median(nodos_d ./ max.(nodos_m, 1)); digits = 1), " veces")
dibujar_emparejados(ld, lm; nombres = ("descolocadas", "Manhattan"), ylabel = "log₁₀(estados cerrados)")
# EJERCICIO: ¿en qué puzzles ahorra más Manhattan? Dibuja el ahorro frente a la longitud de la solución.


## ═══ 3. BUSCAR HASTA ENCONTRAR: VEINTE PRUEBAS SOBRE ALGORITMOS IDÉNTICOS ══

#=
Veinte «variantes» de un algoritmo que en realidad son idénticas: sus
resultados son ruido con la misma media. Comparamos cada una con la original
(30 repeticiones). ¿Cuántas salen «significativas» al 5 %? ¿Y con Holm?
=#
rng = MersenneTwister(2026)
original = randn(rng, 30)
pvalores = [prueba_permutacion(original, randn(rng, 30); emparejada = false, B = 2000, semilla = v).p for v in 1:20]
println("Significativas sin corregir: ", count(<(0.05), pvalores), " de 20")
println("Significativas con Holm:     ", count(<(0.05), correccion_holm(pvalores)), " de 20")
# EJERCICIO: repítelo con 100 semillas distintas de `rng`. ¿En qué proporción de las veces
# aparece al menos una variante «mejor»? Compáralo con 1 - 0,95^20.


## ═══ 4. ELEGIR LA C DE UNA SVM CON VALIDACIÓN ANIDADA ═════════════════════

#=
En el conjunto sonar (207 ecos de sonar: roca o mina), la C de una SVM lineal
se elige entre 0,01 y 10. Comparamos el acierto de la mejor C en la misma
validación con el de la validación anidada, que estima el procedimiento entero.
=#
df = leer_dataset("sonar.csv")
X_s, y_s = Matrix{Float64}(df[:, 1:end-1]), df[:, end]
function con_svm(tr, te, C)
    μ, σ = mean(X_s[tr, :]; dims = 1), std(X_s[tr, :]; dims = 1)
    A, B = (X_s[tr, :] .- μ) ./ σ, (X_s[te, :] .- μ) ./ σ
    m = svm_entrenar(A, y_s[tr]; C)
    return mean([svm_predecir(m, collect(x)) for x in eachrow(B)] .== y_s[te])
end
Cs = [0.01, 0.1, 1.0, 10.0]
medias = [mean(validacion_repetida((tr, te) -> con_svm(tr, te, C), length(y_s); k = 5, repeticiones = 1)) for C in Cs]
anidada = validacion_anidada(con_svm, length(y_s), Cs; k_interno = 3)
@printf("La mejor C (%.2f) en la misma validación: %.3f | anidada: %.3f (C elegidas: %s)\n",
        Cs[argmax(medias)], maximum(medias), mean(anidada.resultados), string(anidada.elegidos))
println("Intervalo (t) de la anidada: ", round.(intervalo_media(anidada.resultados); digits = 3))
# EJERCICIO: ¿por qué el intervalo de la validación anidada es tan ancho? ¿Cuántos pliegues tiene?


## ═══ 5. CONTAR O CRONOMETRAR ══════════════════════════════════════════════

#=
BFS frente a búsqueda bidireccional en los 50 puzzles: estados expandidos
(no dependen del ordenador) y tiempo (sí).
=#
cerrados_bfs = [BFS(vecinos8, p, META).closedsetsize for p in puzzles[1:10]]
cerrados_bi = [bidireccional(vecinos8, p, META).closedsetsize for p in puzzles[1:10]]
t_bfs = [medir_tiempo(() -> BFS(vecinos8, p, META); repeticiones = 3) for p in puzzles[1:10]]
t_bi = [medir_tiempo(() -> bidireccional(vecinos8, p, META); repeticiones = 3) for p in puzzles[1:10]]
@printf("Cociente de estados: %.1f; cociente de tiempos: %.1f (medianas)\n",
        median(cerrados_bfs ./ cerrados_bi), median(t_bfs ./ t_bi))
# EJERCICIO: ¿por qué no coinciden los dos cocientes? ¿Cuánto cuesta expandir un estado en cada algoritmo?


## ═══ 6. PROPUESTAS ════════════════════════════════════════════════════════

#=
1. Escoge una comparación de las prácticas de otro capítulo (por ejemplo, los
   optimizadores de Optimizacion.jl o la poda de Decision.jl) y rehazla con
   esta metodología: pregunta, presupuesto, repeticiones emparejadas,
   intervalos y pruebas.
2. Programa la prueba de rangos con signo de Wilcoxon (usa los rangos de las
   diferencias en valor absoluto) y compárala con la de los signos y la de
   permutación en la sección 1.
3. Implementa un intervalo bootstrap para la DIFERENCIA de medias de dos
   algoritmos emparejados. ¿Contiene el 0 en la sección 1?
=#
