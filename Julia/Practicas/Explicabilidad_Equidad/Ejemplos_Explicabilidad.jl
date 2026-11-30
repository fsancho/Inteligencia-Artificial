#============================================================================

Ejemplos_Explicabilidad.jl — Explicabilidad y Equidad

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `Explicabilidad.jl`, con
herramientas AGNÓSTICAS del modelo (reciben una función de predicción f(X)):
  * `importancia_permutacion(f, X, y)`   → cuánto empeora el modelo al barajar
                                           cada característica
  * `dependencia_parcial(f, X, j)`       → la predicción media según la
                                           característica j (y las curvas ICE)
  * `explicacion_local(f, X, x)`         → un modelo lineal que imita a f cerca de x
  * `shapley_prediccion(f, X, x)`        → las aportaciones de Shapley a f(x)
  * `metricas_equidad(y, ŷ, grupo)`      → las tasas de cada grupo
  * `umbrales_igualdad_oportunidad(...)` → un umbral por grupo con la misma TPR
  * `prestamos_sinteticos(n)`            → datos INVENTADOS de préstamos
Y en `Vis.jl`: `dibujar_importancias` y `dibujar_dependencia`.

ÍNDICE
  0. Preparación
  1. Un árbol de decisión y su importancia por permutación
  2. kNN en los vinos: ¿qué medidas usa?
  3. Dependencia parcial con interacciones
  4. Explicar una denegación
  5. Equidad: el tamaño del sesgo histórico
  6. El precio de la igualdad de oportunidades
  7. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ML.jl")             # modelos lineales, normalización (y Vis.jl)
include("../../IALib/ML_Basicos.jl")     # kNN
include("../../IALib/ID3.jl")            # árboles de decisión
include("../../IALib/Explicabilidad.jl")
using DataFrames, Random, Statistics


## ═══ 1. UN ÁRBOL DE DECISIÓN Y SU IMPORTANCIA POR PERMUTACIÓN ══════════════

#=
Un árbol pequeño se explica solo (es una lista de reglas), y la importancia
por permutación debe estar de acuerdo con lo que se ve en él. Usamos los
préstamos inventados, con las características discretizadas en tres niveles
(ID3 trabaja con atributos categóricos).
=#

X, y, grupo, nombres = prestamos_sinteticos(3000; semilla = 1)
Xt, yt, grupo_t, _ = prestamos_sinteticos(2000; semilla = 2)

# Discretizar cada columna en tres niveles con los terciles del entrenamiento
cortes = [quantile(X[:, j], [1/3, 2/3]) for j in 1:size(X, 2)]
nivel(v, c) = v <= c[1] ? "bajo" : v <= c[2] ? "medio" : "alto"
tabla(Z) = DataFrame([Symbol(nombres[j]) => [nivel(Z[i, j], cortes[j]) for i in 1:size(Z, 1)] for j in 1:size(Z, 2)])
df = tabla(X); df.devuelve = y
arbol = id3_train(df, Symbol.(nombres), :devuelve; max_profundidad = 3)
arbol_predice(Z) = ID3_predict(arbol, tabla(Z))
println("Acierto del árbol: ", round(mean(arbol_predice(Xt) .== yt), digits = 3))
imp = importancia_permutacion(arbol_predice, Xt, yt; repeticiones = 10)
dibujar_importancias(nombres, imp.media; desviaciones = imp.desviacion, titulo = "Árbol de profundidad 3")

##

dibujar_id3(arbol)

#=
Las características que no aparecen en el árbol tienen importancia 0: barajarlas
no cambia ninguna predicción.
=#


## ═══ 2. kNN EN LOS VINOS: ¿QUÉ MEDIDAS USA? ══════════════════════════════

Xv, yv, medidas = cargar_datos("wine"; objetivo = :Class)
Xv_tr, yv_tr, Xv_te, yv_te = train_test_split(Xv, yv, 0.7; semilla = 1)
nrm_v = ajustar_normalizador(Xv_tr)
vinos(Z) = knn(5, normalizar(Xv_tr, nrm_v), yv_tr, normalizar(Z, nrm_v))
imp_v = importancia_permutacion(vinos, Xv_te, yv_te; repeticiones = 10)

#=
¿Por qué los flavonoides parecen poco importantes? Porque otras medidas dan la
misma información. Lo comprobamos: un kNN que SOLO usa los flavonoides acierta
mucho más que el azar (1/3).
=#

j = findfirst(==("Flavanoids"), medidas)
solo_flav(Z) = knn(5, normalizar(Xv_tr, nrm_v)[:, [j]], yv_tr, normalizar(Z, nrm_v)[:, [j]])
println("Importancia de los flavonoides: ", round(imp_v.media[j], digits = 3))
println("Acierto de kNN solo con los flavonoides: ", round(mean(solo_flav(Xv_te) .== yv_te), digits = 3))
println("Correlación de los flavonoides con los fenoles totales: ",
        round(cor(Xv[:, j], Xv[:, findfirst(==("PhenolsTotal"), medidas)]), digits = 3))


## ═══ 3. DEPENDENCIA PARCIAL CON INTERACCIONES ═══════════════════════════════

#=
Una función con una INTERACCIÓN: el efecto de x₁ depende del signo de x₂. La
dependencia parcial (la media) sale casi plana y esconde que x₁ influye mucho;
las curvas ICE lo muestran.
=#

Random.seed!(3)
Xi = randn(500, 2)
g_inter(Z) = Z[:, 1] .* sign.(Z[:, 2])
dp = dependencia_parcial(g_inter, Xi, 1)
dibujar_dependencia(dp; curvas = 30, titulo = "f(x) = x₁ · signo(x₂)", xlabel = "x₁", ylabel = "f")


## ═══ 4. EXPLICAR UNA DENEGACIÓN ═══════════════════════════════════════════

nrm = ajustar_normalizador(X)
W, _ = regresion_logistica_gd(normalizar(X, nrm), y; lr = 0.5, max_iter = 2000)
f(Z) = probabilidad(normalizar(Z, nrm), W)

# La primera solicitud de prueba a la que el modelo deniega el préstamo
k = findfirst(i -> f(Xt[i:i, :])[1] < 0.5, 1:size(Xt, 1))
x = Xt[k, :]
println("Solicitud ", k, ": ", Dict(zip(nombres, round.(x, digits = 1))), "   f(x) = ", round(f(x')[1], digits = 3))
sh = shapley_prediccion(f, Xt, x; muestras = 500)
println("Base ", round(sh.base, digits = 3), " + aportaciones ", round.(sh.φ, digits = 3), " = ", round(sh.base + sum(sh.φ), digits = 3))
dibujar_importancias(nombres, sh.φ; titulo = "¿Por qué se deniega?", xlabel = "aportación a la probabilidad")

#=
Un CONTRAFACTUAL responde a "¿qué tendría que cambiar para que me lo
concedieran?". Probamos a bajar la deuda poco a poco:
=#

for menos in 0:2:12
    x2 = copy(x); x2[2] = max(0, x[2] - menos)
    println("Deuda ", rpad(round(x2[2], digits = 1), 5), " → f = ", round(f(x2')[1], digits = 3))
end


## ═══ 5. EQUIDAD: EL TAMAÑO DEL SESGO HISTÓRICO ════════════════════════════

#=
¿Cuánto cae la TPR del grupo B (con las etiquetas verdaderas) según el sesgo
de las etiquetas de entrenamiento? ¿Y el peso de la zona?
=#

for sesgo in (0.0, 0.1, 0.2, 0.3, 0.5)
    Xs, ys, _, _ = prestamos_sinteticos(3000; sesgo_historico = sesgo, semilla = 1)
    nrm_s = ajustar_normalizador(Xs)
    Ws, _ = regresion_logistica_gd(normalizar(Xs, nrm_s), ys; lr = 0.5, max_iter = 2000)
    m = metricas_equidad(yt, Int.(probabilidad(normalizar(Xt, nrm_s), Ws) .>= 0.5), grupo_t)
    println("sesgo ", rpad(sesgo, 4), "  peso de la zona ", lpad(round(Ws[5], digits = 3), 7),
            "   TPR A ", round(m["A"].tpr, digits = 3), "   TPR B ", round(m["B"].tpr, digits = 3))
end


## ═══ 6. EL PRECIO DE LA IGUALDAD DE OPORTUNIDADES ═════════════════════════

Xs, ys, grupo_s, _ = prestamos_sinteticos(3000; sesgo_historico = 0.3, semilla = 1)
nrm_s = ajustar_normalizador(Xs)
Ws, _ = regresion_logistica_gd(normalizar(Xs, nrm_s), ys; lr = 0.5, max_iter = 2000)
puntuacion_s, puntuacion_t = probabilidad(normalizar(Xs, nrm_s), Ws), probabilidad(normalizar(Xt, nrm_s), Ws)
println("TPR objetivo   acierto   precisión A   precisión B")
for tpr in (0.6, 0.7, 0.8, 0.9)
    u = umbrales_igualdad_oportunidad(puntuacion_s, ys, grupo_s; tpr = tpr)
    d = Int.([puntuacion_t[i] >= u[grupo_t[i]] for i in eachindex(puntuacion_t)])
    m = metricas_equidad(yt, d, grupo_t)
    println(rpad(tpr, 15), rpad(round(mean(d .== yt), digits = 3), 10), rpad(round(m["A"].precision, digits = 3), 14),
            round(m["B"].precision, digits = 3))
end


## ═══ 7. PROPUESTAS ════════════════════════════════════════════════════════

#=
1. Calcula la importancia por permutación del árbol de la sección 1 con la
   pérdida logística en lugar del acierto (pasa `metrica`). ¿Cambia el orden?
2. Comprueba con la regresión logística de la sección 4 que, en la escala
   LOGIT (la de W·x), los valores de Shapley son exactamente
   φⱼ = wⱼ · (xⱼ − media de la columna j) (con la columna normalizada). Usa
   `shapley_prediccion` con f(Z) = predecir(normalizar(Z, nrm), W).
3. Escribe una función `contrafactual(f, x, j; umbral = 0.5)` que busque el
   menor cambio de la característica j que lleva la predicción por encima
   del umbral (por bisección).
4. Repite la sección 5 quitando la zona. ¿Desaparece el sesgo? ¿Por qué no del
   todo?
5. Con los datos de la sección 6, busca umbrales que igualen la PROPORCIÓN de
   concesiones (paridad demográfica) en lugar de la TPR. ¿Qué les pasa a la
   TPR y a la precisión de cada grupo?
=#
