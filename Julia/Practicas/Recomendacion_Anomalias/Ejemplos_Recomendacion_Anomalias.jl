#============================================================================

Ejemplos_Recomendacion_Anomalias.jl — Recomendación y Detección de Anomalías

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Librerías de este tema:
  * `Recomendacion.jl`: `valoraciones_sinteticas`, `dividir_valoraciones`, `sesgos`,
    `similitudes_items`, `predecir_vecinos`, `factorizar`, `predecir_valoracion`,
    `rmse`, `recomendar`, `precision_en_k`
  * `Anomalias.jl`: `puntuacion_knn`, `puntuacion_gaussiana`, `puntuacion_pca`,
    `bosque_aislamiento`, `puntuacion_aislamiento`, `precision_exhaustividad`,
    `precision_media`, `datos_con_anomalias`
  * En `Vis.jl`: `dibujar_valoraciones`, `dibujar_puntuacion`.
  * `Experimentos.jl` para comparar con rigor.

ÍNDICE
  0. Preparación
  1. ¿Cuántos factores? Elegirlo con una validación y compararlo por parejas
  2. Arranque en frío: el error según cuántas valoraciones tiene cada usuario
  3. Más ruido, menos datos: ¿cuándo gana la factorización?
  4. El bosque de aislamiento con datos girados
  5. Anomalías en los vinos: una variedad contra las otras
  6. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Recomendacion.jl")
include("../../IALib/Anomalias.jl")
include("../../IALib/Experimentos.jl")     # (y Vis.jl)
include("../../IALib/ML_Utils.jl")         # cargar_datos
using Random, Statistics, Printf

valoraciones, info = valoraciones_sinteticas()
n_usuarios, n_items = info.usuarios, info.items


## ═══ 1. ¿CUÁNTOS FACTORES? ════════════════════════════════════════════════

#=
El número de factores k es un hiperparámetro. Comparamos el error en la prueba
de k = 1, 3 y 10 en las mismas 5 particiones (comparación emparejada). Para
ELEGIRLO sin hacer trampa habría que usar una validación dentro del
entrenamiento (ver la validación anidada de Metodología Experimental).
=#
errores = Dict(k => Float64[] for k in (1, 3, 10))
for semilla in 1:5
    ent, pru = dividir_valoraciones(valoraciones, 0.8; semilla)
    for k in (1, 3, 10)
        push!(errores[k], rmse(factorizar(ent, n_usuarios, n_items; k, semilla), pru))
    end
end
mostrar_estadisticos(["k = 1" => errores[1], "k = 3" => errores[3], "k = 10" => errores[10]])
println("k = 3 frente a k = 10: ", prueba_signos(errores[3], errores[10]))
# EJERCICIO: con k = 10, ¿qué λ hace falta para no sobreajustar? Pruébalo con λ = 0,05, 0,1, 0,3.


## ═══ 2. ARRANQUE EN FRÍO ══════════════════════════════════════════════════

#=
¿Cuánto se equivoca la factorización con los usuarios que tienen pocas
valoraciones? Agrupamos los errores de prueba por el número de valoraciones
de cada usuario en el entrenamiento.
=#
ent, pru = dividir_valoraciones(valoraciones, 0.8)
modelo = factorizar(ent, n_usuarios, n_items)
cuantas = zeros(Int, n_usuarios)
for (u, _, _) in ent; cuantas[u] += 1; end
for (bajo, alto) in ((0, 4), (5, 8), (9, 12), (13, 100))
    sel = [(u, i, r) for (u, i, r) in pru if bajo <= cuantas[u] <= alto]
    isempty(sel) && continue
    @printf("usuarios con %2d-%3d valoraciones: %4d de prueba, RMSE %.3f\n", bajo, alto, length(sel), rmse(modelo, sel))
end
# EJERCICIO: ¿y con el modelo de sesgos? ¿A partir de cuántas valoraciones compensa personalizar?


## ═══ 3. MÁS RUIDO, MENOS DATOS ═══════════════════════════════════════════

#=
La ventaja de la factorización sobre los sesgos depende de cuánta información
hay. Repetimos la comparación con más o menos densidad de valoraciones.
=#
for densidad in (0.05, 0.1, 0.2, 0.4)
    v, inf = valoraciones_sinteticas(; densidad)
    e, p = dividir_valoraciones(v)
    s = sesgos(e, inf.usuarios, inf.items)
    m = factorizar(e, inf.usuarios, inf.items)
    @printf("densidad %.2f: sesgos %.3f, factorización %.3f\n", densidad,
            rmse((u, i) -> predecir_sesgos(s, u, i), p), rmse(m, p))
end
# EJERCICIO: ¿y si aumentas el ruido (`ruido = 1.0`)? ¿Hay un límite de lo que se puede predecir?


## ═══ 4. EL BOSQUE DE AISLAMIENTO CON DATOS GIRADOS ═══════════════════════

#=
Los cortes del bosque son paralelos a los ejes. Si giramos los datos para que
el grupo alargado quede alineado con un eje, ¿mejora? (kNN no cambia: las
distancias no dependen del giro.)
=#
X, y = datos_con_anomalias()
θ = -atan(1.5, 2)                          # el grupo alargado va en la dirección (2, 1,5)
giro = [cos(θ) -sin(θ); sin(θ) cos(θ)]
Xg = X * giro'
for (nombre, Z) in [("original", X), ("girado", Xg)]
    b = bosque_aislamiento(Z)
    @printf("%-9s aislamiento %.3f   kNN %.3f\n", nombre, precision_media(y, puntuacion_aislamiento(b, Z)),
            precision_media(y, puntuacion_knn(Z)))
end
juntar(dibujar_puntuacion(Z -> puntuacion_aislamiento(bosque_aislamiento(X), Z), X; y, titulo = "original"),
       dibujar_puntuacion(Z -> puntuacion_aislamiento(bosque_aislamiento(Xg), Z), Xg; y, titulo = "girado"))


## ═══ 5. ANOMALÍAS EN LOS VINOS ═══════════════════════════════════════════

#=
Un caso semirreal: en los vinos (13 medidas químicas), tomamos como «normales»
los de la variedad 1 y añadimos 5 vinos de las otras variedades como
anomalías. ¿Qué método las encuentra? (Las medidas se normalizan, porque
tienen escalas muy distintas.)
=#
Xv, yv, _ = cargar_datos("wine"; objetivo = :Class)
Xv = Matrix{Float64}(Xv)
Xv = (Xv .- mean(Xv; dims = 1)) ./ std(Xv; dims = 1)
rng = MersenneTwister(3)
normales = findall(==(1), yv)
otras = findall(!=(1), yv)[randperm(rng, count(!=(1), yv))[1:5]]
Xa, ya = Xv[vcat(normales, otras), :], vcat(falses(length(normales)), trues(5))
for (nombre, p) in [("kNN", puntuacion_knn(Xa)), ("una gaussiana", puntuacion_gaussiana(Xa)),
                    ("PCA (k = 3)", puntuacion_pca(Xa; k = 3)), ("aislamiento", puntuacion_aislamiento(bosque_aislamiento(Xa), Xa))]
    @printf("%-14s precisión media %.3f\n", nombre, precision_media(ya, p))
end
# EJERCICIO: repítelo con 20 elecciones distintas de las 5 anomalías y compara los métodos
# con rangos_medios y prueba_friedman de Experimentos.jl.


## ═══ 6. PROPUESTAS ════════════════════════════════════════════════════════

#=
1. Implementa el filtrado colaborativo por vecinos entre USUARIOS (en lugar de
   ítems) y compáralo con el de ítems. ¿Cuál es más rápido de calcular? ¿Por qué?
2. Programa la factorización por mínimos cuadrados alternos (ALS): con Q fija,
   cada fila de P es una regresión ridge; con P fija, cada fila de Q. Compárala
   con el descenso del gradiente.
3. Añade a la puntuación de anomalía de kNN la versión LOCAL: dividir la
   distancia al k-ésimo vecino por la de sus vecinos (la idea del LOF).
   ¿Mejora con grupos de densidades muy distintas?
=#
