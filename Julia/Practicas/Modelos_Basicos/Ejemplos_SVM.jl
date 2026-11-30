#============================================================================

Ejemplos_SVM.jl — Modelos Básicos: máquinas de vectores soporte (SVM)

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Las SVM están en la librería `ML_Basicos.jl` (sección 4):
  * `svm_entrenar(X, y; C, nucleo)` → entrena con SMO el problema dual; devuelve un `SVM`
  * `svm_decision(modelo, X)`       → f(x) = ∑ αᵢ yᵢ K(xᵢ, x) + b (su signo es la clase)
  * `svm_predecir(modelo, X)`       → la clase, con las etiquetas originales
  * `vectores_soporte(modelo)`      → las filas de los vectores soporte
  * `svm_pesos(modelo)`             → w (solo con el núcleo lineal)
  * `svm_primal(X, y; C)`           → SVM lineal por descenso del subgradiente
  * `svm_multiclase(X, y; ...)`     → uno contra el resto, para más de dos clases
  * núcleos: `nucleo_lineal()`, `nucleo_polinomico(grado)`, `nucleo_gaussiano(γ)`
Los datos sintéticos (`generar_clasificacion_2d`, `generar_xor`), la regresión
logística, el perceptrón y la validación cruzada son de `ML.jl`; los dibujos
(`dibujar_svm`, `dibujar_frontera`...), de `Vis.jl`, que carga `ML.jl`.

Convenio de datos (el de todas las prácticas de ML): una matriz X con un
ejemplo por FILA y un vector y con la clase de cada ejemplo.

ÍNDICE
  0. Preparación
  1. El margen máximo: SVM frente a perceptrón y regresión logística
  2. Margen blando: elegir C con datos de prueba
  3. El problema primal: descenso del subgradiente
  4. Núcleos: dos círculos concéntricos
       4.1 Lineal, polinómico y gaussiano
       4.2 Buscar C y γ con validación cruzada
  5. Datos reales: el sonar (rocas o minas)
  6. Más de dos clases: iris
  7. Ejercicios
============================================================================#

## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ML.jl")          # modelos lineales, datos sintéticos, validación (y Vis.jl)
include("../../IALib/ML_Basicos.jl")  # kNN, K-medias y SVM
using Random, Statistics, LinearAlgebra

# El margen de un clasificador lineal sobre unos datos: la distancia (con signo)
# del punto peor clasificado a la frontera w·x + b = 0. Si es positiva, todos
# están bien clasificados, y es la anchura de la franja libre hasta el más cercano.
margen_minimo(w, b, X, y) = minimum(y .* (X * w .+ b)) / norm(w)


#============================================================================
1. EL MARGEN MÁXIMO

Con datos linealmente separables, el perceptrón, la regresión logística y la
SVM separan sin error, pero cada uno elige una frontera distinta. La SVM es la
única que busca, A PROPÓSITO, la que deja más espacio a los dos lados.
============================================================================#

## ─── 1. SVM frente a perceptrón y regresión logística ───────────────────

X, y = generar_clasificacion_2d(60; separacion = 4.5, seed = 2)

# Perceptrón y regresión logística (de ML.jl): W = [sesgo, w₁, w₂]
Wp, _ = perceptron(X, y)
Wl, _ = regresion_logistica_gd(X, y; lr = 0.1, max_iter = 2000)
# SVM con C muy grande (margen duro)
svm = svm_entrenar(X, y; C = 1000.0)

println("Margen mínimo (distancia del punto más cercano a la frontera):")
println("  perceptrón:          ", round(margen_minimo(Wp[2:3], Wp[1], X, y), digits = 3))
println("  regresión logística: ", round(margen_minimo(Wl[2:3], Wl[1], X, y), digits = 3))
println("  SVM:                 ", round(margen_minimo(svm_pesos(svm), svm.b, X, y), digits = 3))

juntar(dibujar_frontera(Xm -> clasificar(Xm, Wp), X, y; titulo = "Perceptrón"),
       dibujar_frontera(Xm -> clasificar(Xm, Wl), X, y; titulo = "Regresión logística"),
       dibujar_svm(Xm -> svm_decision(svm, Xm), X, y; soporte = vectores_soporte(svm),
                   titulo = "SVM", leyenda = false))

#=
El margen de la SVM es la MITAD de la anchura de su franja, 1/‖w‖, y ningún
otro hiperplano lo supera. El perceptrón se para en cuanto separa los datos
(aquí, en la segunda época), sin preocuparse de lo cerca que pasa de ellos; la
regresión logística queda en medio: todos los puntos empujan un poco.
=#


#============================================================================
2. MARGEN BLANDO: ELEGIR C

C equilibra un margen ancho (C pequeño) y pocos errores en el entrenamiento
(C grande). Como cualquier hiperparámetro, se elige mirando datos que el
modelo no ha visto.
============================================================================#

## ─── 2. Acierto en entrenamiento y en prueba según C ────────────────────

X, y = generar_clasificacion_2d(200; separacion = 1.5, seed = 3)
Xtr, ytr, Xte, yte = train_test_split(X, y, 0.5; semilla = 1)

for C in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    svm_C = svm_entrenar(Xtr, ytr; C = C)
    println("C = ", rpad(C, 6), " vectores soporte: ", lpad(length(vectores_soporte(svm_C)), 3),
            "   entrenamiento: ", rpad(accuracy(ytr, svm_predecir(svm_C, Xtr)), 5),
            "   prueba: ", accuracy(yte, svm_predecir(svm_C, Xte)))
end

#=
Con C demasiado pequeño, casi todos los puntos son vectores soporte con α = C
y la frontera no sirve (acierta como al azar). A partir de C = 0,01, con una
frontera lineal y nubes solapadas, C cambia poco el acierto: lo que cambia es
cuántos puntos se usan para decidir. Con un núcleo flexible (sección 4), C
importa mucho más.
=#


#============================================================================
3. EL PROBLEMA PRIMAL

La SVM de margen blando minimiza ½‖w‖² + C·∑ max(0, 1 − yᵢ(w·xᵢ + b)):
regularización L2 + pérdida bisagra. `svm_primal` lo hace por descenso del
subgradiente, como los modelos lineales del capítulo.
============================================================================#

## ─── 3. Descenso del subgradiente frente a SMO ──────────────────────────

w, b, historial = svm_primal(Xtr, ytr; C = 1.0, lr = 0.01, epocas = 1000)
modelo = svm_entrenar(Xtr, ytr; C = 1.0)
J(w, b) = 0.5 * sum(abs2, w) + 1.0 * sum(max.(0, 1 .- ytr .* (Xtr * w .+ b)))
println("J con el subgradiente: ", round(J(w, b), digits = 4))
println("J con SMO:             ", round(J(svm_pesos(modelo), modelo.b), digits = 4))

dibujar_curvas(["J(w, b)" => historial]; titulo = "Descenso del subgradiente",
               xlabel = "época", ylabel = "J", escala_log = true)

#=
J no baja de forma monótona (el subgradiente no siempre apunta cuesta abajo),
pero se acerca al mínimo que encuentra SMO resolviendo el problema dual.
=#


#============================================================================
4. NÚCLEOS

Dos círculos concéntricos: los puntos de dentro son de una clase y los del
anillo, de otra. Ninguna recta los separa, pero en el espacio de (x₁², x₂²)
son separables: un núcleo polinómico de grado 2 basta. El gaussiano también.
============================================================================#

## ─── 4.1 Lineal, polinómico y gaussiano ─────────────────────────────────

# Genera n puntos: la mitad dentro de un círculo de radio 1 (clase "dentro")
# y la otra mitad en un anillo entre los radios 1,5 y 2,5 (clase "fuera")
function circulos(n; ruido = 0.1, semilla = 1)
    rng = MersenneTwister(semilla)
    X = zeros(n, 2)
    y = String[]
    for i in 1:n
        dentro = i <= n ÷ 2
        r = dentro ? rand(rng) : 1.5 + rand(rng)
        θ = 2π * rand(rng)
        X[i, :] = [r * cos(θ), r * sin(θ)] .+ ruido .* randn(rng, 2)
        push!(y, dentro ? "dentro" : "fuera")
    end
    return X, y
end

X, y = circulos(200)
Xte, yte = circulos(1000; semilla = 2)

figuras = []
for (nombre, nucleo) in [("lineal", nucleo_lineal()),
                         ("polinómico, grado 2", nucleo_polinomico(2)),
                         ("gaussiano, γ = 1", nucleo_gaussiano(1.0))]
    svm_k = svm_entrenar(X, y; C = 1.0, nucleo = nucleo)
    println(rpad(nombre, 20), " vectores soporte: ", lpad(length(vectores_soporte(svm_k)), 3),
            "   acierto en prueba: ", accuracy(yte, svm_predecir(svm_k, Xte)))
    push!(figuras, dibujar_svm(Xm -> svm_decision(svm_k, Xm), X, y; soporte = vectores_soporte(svm_k),
                               titulo = nombre, leyenda = false))
end
juntar(figuras...)

## ─── 4.2 Buscar C y γ con validación cruzada ────────────────────────────

#=
Con el núcleo gaussiano hay DOS hiperparámetros. Se prueban unas cuantas
combinaciones y se elige la de mejor acierto medio en validación cruzada
(`validacion_cruzada_kfold` de ML.jl, con 5 particiones): nunca mirando los
datos de prueba.
=#

Random.seed!(1)        # las particiones de la validación cruzada son al azar
println("acierto medio en validación cruzada (filas: C; columnas: γ = 0,1  1  10  100)")
mejor = (acierto = 0.0, C = 0.0, γ = 0.0)
for C in (0.1, 1.0, 10.0, 100.0)
    fila = Float64[]
    for γ in (0.1, 1.0, 10.0, 100.0)
        r = validacion_cruzada_kfold(X, y,
                (Xt, yt) -> svm_entrenar(Xt, yt; C = C, nucleo = nucleo_gaussiano(γ)),
                (m, Xv, yv) -> accuracy(yv, svm_predecir(m, Xv)); k = 5)
        push!(fila, round(r.media, digits = 3))
        r.media > mejor.acierto && (global mejor = (acierto = r.media, C = C, γ = γ))
    end
    println("  C = ", rpad(C, 6), fila)
end
println("Mejor combinación: C = ", mejor.C, ", γ = ", mejor.γ)
final = svm_entrenar(X, y; C = mejor.C, nucleo = nucleo_gaussiano(mejor.γ))
println("Su acierto en prueba: ", accuracy(yte, svm_predecir(final, Xte)))


#============================================================================
5. DATOS REALES: EL SONAR

El conjunto `sonar.csv` tiene 208 ecos de sonar, cada uno descrito por 60
números (la energía en 60 bandas de frecuencia), y su origen: una roca (R) o
un cilindro metálico, una mina (M). Muchas características y pocos ejemplos:
el terreno en que las SVM funcionaban mejor.
============================================================================#

## ─── 5. Rocas o minas ───────────────────────────────────────────────────

X, y, _ = cargar_datos("sonar"; header = false)
println(size(X, 1), " ecos con ", size(X, 2), " características; clases: ", unique(y))

Random.seed!(2)
# (cada modelo normaliza con los datos de SU entrenamiento)
function evaluar_con(entrenar_y_predecir)
    validacion_cruzada_kfold(X, y,
        (Xt, yt) -> (nrm = ajustar_normalizador(Xt); (nrm, entrenar_y_predecir(normalizar(Xt, nrm), yt))),
        ((nrm, predice), Xv, yv) -> accuracy(yv, predice(normalizar(Xv, nrm))); k = 5).media
end

resultados = [
    "kNN (k = 3)"              => evaluar_con((Xt, yt) -> (Xn -> knn(3, Xt, yt, Xn))),
    "SVM lineal (C = 0,1)"     => evaluar_con((Xt, yt) -> (m = svm_entrenar(Xt, yt; C = 0.1); Xn -> svm_predecir(m, Xn))),
    "SVM gaussiana (γ = 0,02)" => evaluar_con((Xt, yt) -> (m = svm_entrenar(Xt, yt; C = 10.0, nucleo = nucleo_gaussiano(0.02));
                                                         Xn -> svm_predecir(m, Xn))),
]
for (nombre, acierto) in resultados
    println(rpad(nombre, 26), "acierto medio (5 particiones): ", round(acierto, digits = 3))
end

#=
γ = 0,02 no es casualidad: con 60 características normalizadas, la distancia
al cuadrado entre dos ecos es del orden de 2·60 = 120, y γ·120 ≈ 2 da un
parecido que no es ni 0 ni 1. Una regla habitual para empezar a buscar es
γ ≈ 1/(número de características).
=#


#============================================================================
6. MÁS DE DOS CLASES: IRIS
============================================================================#

## ─── 6. Uno contra el resto ─────────────────────────────────────────────

X, y, _ = cargar_datos("iris")
Xtr, ytr, Xte, yte = train_test_split(X, y, 0.7; semilla = 3)
nrm = ajustar_normalizador(Xtr)
Xtr, Xte = normalizar(Xtr, nrm), normalizar(Xte, nrm)

modelo = svm_multiclase(Xtr, ytr; C = 1.0, nucleo = nucleo_gaussiano(0.5))
y_pred = svm_predecir(modelo, Xte)
println("Acierto en prueba: ", round(accuracy(yte, y_pred), digits = 3))
for (c, s) in zip(modelo.clases, modelo.modelos)
    println("  SVM «", c, " contra el resto»: ", length(vectores_soporte(s)), " vectores soporte")
end
dibujar_matriz_confusion(matriz_confusion(yte, y_pred))


#============================================================================
7. EJERCICIOS

1. En la sección 1, quita de los datos todos los puntos que NO son vectores
   soporte de la SVM y vuelve a entrenar los tres modelos. ¿Cuál cambia de
   frontera y cuál no? ¿Por qué?

2. Comprueba las condiciones KKT en la SVM de la sección 2 con C = 1: para
   cada ejemplo de entrenamiento, calcula yᵢ·f(xᵢ) con `svm_decision` y
   compáralo con su αᵢ (los que no son vectores soporte tienen α = 0). ¿Qué
   valores de yᵢ·f(xᵢ) tienen los vectores soporte con α = C? ¿Y los de
   0 < α < C?

3. Con los círculos de la sección 4, entrena una SVM LINEAL sobre los datos
   transformados a mano, Φ = [x₁² x₂²] (cada fila, los cuadrados de sus dos
   coordenadas). ¿Acierta como la del núcleo polinómico? Dibuja sus datos y
   su frontera en el espacio transformado.

4. En la sección 4.2, el acierto en validación con γ = 100 es bajo aunque en
   entrenamiento sea casi perfecto. Calcula los dos para cada C y explica la
   diferencia. ¿Cuántos vectores soporte tiene cada modelo?

5. Escribe una versión "uno contra uno" de `svm_multiclase`: una SVM por cada
   PAREJA de clases (tres con iris) y, al predecir, la clase con más votos.
   Compara su acierto y su número total de vectores soporte con los de "uno
   contra el resto".

6. Para el sonar, busca C y γ con validación cruzada (como en la sección 4.2,
   con los datos normalizados) en lugar de usar los valores dados. ¿Mejora el
   acierto?
============================================================================#
