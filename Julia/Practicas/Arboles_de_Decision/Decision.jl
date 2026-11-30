#============================================================================

Decision.jl — Árboles de Decisión (ID3)

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado una librería propia, `ID3.jl`, con:
  * entropía y ganancia de información (`entropia`, `GI`) y otros criterios:
    índice de Gini (`gini`, `ganancia_gini`) y ratio de ganancia (`ratio_ganancia`),
  * construcción del árbol (`id3_train`), con preguntas "x ≤ c" para los
    atributos numéricos (como en C4.5),
  * predicción (`ID3_predict`) y explicación de una predicción (`camino_prediccion`),
  * criterios para parar antes (`min_muestras`, `max_profundidad`, `min_ganancia`)
    y poda por error reducido (`podar`, `tamano_arbol`),
  * bosques aleatorios (`bosque_train`, `bosque_predict`) y boosting
    (`adaboost_train`, `adaboost_predict`; árboles de regresión y
    `gradient_boosting_train`, `gradient_boosting_predict`),
  * evaluación con las herramientas comunes de ML (`ML_Utils.jl`, que ID3.jl
    carga): `train_test_split`, `matriz_confusion`, `metricas_por_clase`.

Para VER los árboles y las matrices de confusión usamos la librería de
visualización del libro, `Vis.jl` (no hace falta Graphviz).

ÍNDICE
  0. Preparación
  1. Entropía
  2. Golf: el ejemplo 1 del tema (atributos categóricos)
  3. Tratamiento médico: el ejemplo 2 del tema
  4. Iris (atributos numéricos)
  5. Vinos (13 atributos numéricos)
  6. Golf numérico (atributos mezclados)
  7. Obesidad (un árbol grande)
  8. Otros criterios: índice de Gini y ratio de ganancia
  9. Bosques aleatorios (Random Forest)
 10. Poda por error reducido
 11. Boosting: AdaBoost y gradient boosting
 12. Ejercicios propuestos
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ID3.jl")   # Árboles de decisión
include("../../IALib/Vis.jl")   # Visualización (carga también Plots)

# Los datasets están en la carpeta Julia/Practicas/datasets: `leer_dataset("Golf")`
# los busca allí por su nombre (con o sin extensión) y devuelve un DataFrame.


#============================================================================
1. ENTROPÍA

La entropía mide la incertidumbre (falta de homogeneidad) de una muestra
respecto de la clase:

    E(S) = ∑_c  -p_c · log2(p_c)

Con dos clases, si p es la proporción de positivos: E = -p·log2(p) - (1-p)·log2(1-p).
Vale 0 si la muestra es homogénea (p = 0 o p = 1) y 1 si está al 50 %.
============================================================================#

## ─── 1.1 La curva de la entropía binaria ─────────────────────────────────

entropia_binaria(p) = -p * log2a(p) - (1 - p) * log2a(1 - p)

ps = 0:0.01:1
dibujar_curvas([entropia_binaria(p) for p in ps]; x = ps,
               titulo = "Entropía de una muestra con dos clases",
               xlabel = "proporción de positivos (p)", ylabel = "E(S)")

## ─── 1.2 La entropía de una muestra concreta ─────────────────────────────

# La función `entropia` de la librería recibe directamente el vector de clases:
println(entropia(["Sí", "Sí", "Sí", "Sí"]))          # homogénea  → 0
println(entropia(["Sí", "No", "Sí", "No"]))          # 50 %       → 1
println(entropia(["Sí", "Sí", "Sí", "No"]))          # 75 %       → 0.811
println(entropia_binaria(0.75))                      # lo mismo, con la fórmula


#============================================================================
2. GOLF: EL EJEMPLO 1 DEL TEMA

El dataset Golf recoge si la experiencia de jugar al golf un día ha sido
agradable (`Play`) en función del tiempo que hacía. Todos los atributos son
categóricos.
============================================================================#

## ─── 2.1 Los datos y la ganancia de cada atributo ────────────────────────

data_golf = leer_dataset("Golf")

# El objetivo es la última columna (`Play`) y los demás son atributos de decisión
atributos = propertynames(data_golf)[1:4]
objetivo  = propertynames(data_golf)[end]

# Primer paso de ID3 (SELECCION_ATRIBUTO): entropía de todos los datos y
# ganancia de información de cada atributo. Compara con las cuentas del tema.
println("E(D) = ", round(entropia(data_golf[:, objetivo]), digits = 3))
for a in atributos
    println("GI($a) = ", round(GI(data_golf, a, objetivo), digits = 3))
end
# Gana `Outlook`: será la pregunta de la raíz.

## ─── 2.2 El árbol completo ───────────────────────────────────────────────

# Con TODOS los datos obtenemos el árbol del tema. Entre paréntesis, el número de
# ejemplos que llegan a cada nodo; las hojas tienen un color por clase.
id3_golf = id3_train(data_golf, atributos, objetivo)
println(show_arbol(id3_golf))
dibujar_id3(id3_golf; titulo = "Golf (14 ejemplos)")

## ─── 2.3 ¿Por qué se predice eso? (IA explicable) ────────────────────────

#=
Un árbol de decisión EXPLICA cada predicción: basta seguir las preguntas desde
la raíz. `camino_prediccion` devuelve los nodos por los que pasa una muestra,
y `dibujar_id3` los resalta (aristas naranjas).
=#
fila = 1                        # Sunny, Hot, High, Weak (prueba con otra fila)
dia = data_golf[fila, :]
println("Día: ", dia, "  →  predicción: ", ID3_predict(id3_golf, dia))
dibujar_id3(id3_golf; camino = camino_prediccion(id3_golf, dia),
            titulo = "Camino seguido por el día $fila")

## ─── 2.4 Entrenamiento y test ────────────────────────────────────────────

#=
Para estimar cómo se comportará con datos nuevos, entrenamos con una parte de
los datos (80 %) y evaluamos con el resto (20 %). Con solo 14 ejemplos, el
test tiene 3: la estimación es muy poco fiable (es solo un ejemplo de uso).
Con `semilla = 1` la división aleatoria es siempre la misma (reproducible).
Prueba otras semillas: con un test tan pequeño, el acierto salta de 0 % a 100 %.
=#
train_data_golf, test_data_golf = train_test_split(data_golf, 0.8; semilla = 1)
id3_golf_tr = id3_train(train_data_golf, atributos, objetivo)

reales       = test_data_golf[:, objetivo]
predicciones = ID3_predict(id3_golf_tr, test_data_golf)
cm_golf = matriz_confusion(reales, predicciones)
display(cm_golf)                       # tabla: filas = real, columnas = predicha
display(metricas_por_clase(cm_golf))   # Precision, Recall, F1... de cada clase
dibujar_id3(id3_golf_tr; titulo = "Golf (árbol entrenado con el 80 %)")

## ─── 2.5 Matriz de confusión ─────────────────────────────────────────────

# Filas: clase real; columnas: clase predicha. La diagonal son los aciertos.
dibujar_matriz_confusion(cm_golf)


#============================================================================
3. TRATAMIENTO MÉDICO: EL EJEMPLO 2 DEL TEMA

¿Administrar un tratamiento según presión arterial, urea en sangre, gota e
hipotiroidismo? El fichero separa los campos con espacios (`delim = ' '`).
Comprueba que las ganancias y el árbol coinciden con los calculados a mano en
el tema: Presión Arterial en la raíz, Gota en la rama "Alta" e Hipotiroidismo
en la rama "Baja".
============================================================================#

## ─── 3.1 Ganancias y árbol ───────────────────────────────────────────────

data_presion = leer_dataset("Presion"; delim = ' ')
atributos = propertynames(data_presion)[1:4]
objetivo  = propertynames(data_presion)[end]

for a in atributos
    println("GI($a) = ", round(GI(data_presion, a, objetivo), digits = 3))
end
id3_presion = id3_train(data_presion, atributos, objetivo)
dibujar_id3(id3_presion; titulo = "Administrar tratamiento (ejemplo 2 del tema)")


#============================================================================
4. IRIS (ATRIBUTOS NUMÉRICOS)

150 flores de 3 especies descritas por 4 medidas (longitud y anchura de sépalo
y pétalo). Con atributos numéricos, ID3 prueba preguntas "x ≤ c", con c en el
punto medio entre valores consecutivos, y se queda con la de mayor ganancia.
Un atributo numérico se puede volver a usar más abajo con otro corte.

Las columnas del fichero son sl, sw, pl, pw (largo y ancho del sépalo y del
pétalo) y class. Las renombramos con nombres más claros, que son los que
aparecerán en el árbol.
============================================================================#

## ─── 4.1 Árbol con los 4 atributos ───────────────────────────────────────

data_iris = leer_dataset("iris")
rename!(data_iris, [:largo_sepalo, :ancho_sepalo, :largo_petalo, :ancho_petalo, :especie])
atributos = propertynames(data_iris)[1:4]
objetivo  = propertynames(data_iris)[end]

train_data_iris, test_data_iris = train_test_split(data_iris, 0.66; semilla = 42)
id3_iris = id3_train(train_data_iris, atributos, objetivo)
dibujar_id3(id3_iris; titulo = "Iris (entrenado con el 66 %)")

## ─── 4.2 Evaluación ──────────────────────────────────────────────────────

cm_iris = matriz_confusion(test_data_iris[:, objetivo],
                           ID3_predict(id3_iris, test_data_iris))
display(cm_iris)
display(metricas_por_clase(cm_iris))
dibujar_matriz_confusion(cm_iris)

## ─── 4.3 La frontera de decisión de un árbol ─────────────────────────────

#=
Si usamos solo DOS atributos numéricos, podemos dibujar en el plano qué clase
predice el árbol en cada punto. Cada pregunta "x ≤ c" es una recta vertical u
horizontal, así que el árbol divide el plano en RECTÁNGULOS.

`dibujar_frontera(f, X, y)` necesita una función `f` que reciba una matriz de
puntos (una fila por punto) y devuelva sus predicciones. La construimos
convirtiendo la matriz en un DataFrame con los nombres de los atributos.
=#
atributos2 = propertynames(data_iris)[3:4]      # las dos medidas del pétalo
id3_iris2 = id3_train(train_data_iris, atributos2, objetivo)

predecir_puntos(Xm) = ID3_predict(id3_iris2, DataFrame(Xm, atributos2))

X2 = Matrix(data_iris[:, atributos2])
dibujar_frontera(predecir_puntos, X2, data_iris[:, objetivo];
                 titulo = "Iris: regiones del árbol (x₁ = largo_petalo, x₂ = ancho_petalo)")

##

dibujar_id3(id3_iris2; titulo = "El árbol de esas regiones")


#============================================================================
5. VINOS (13 ATRIBUTOS NUMÉRICOS)

178 vinos de 3 bodegas (columna `Class`, la PRIMERA) descritos por 13
medidas químicas.
============================================================================#

## ─── 5.1 Árbol y evaluación ──────────────────────────────────────────────

data_wine = leer_dataset("wine")
atributos = propertynames(data_wine)[2:14]
objetivo  = propertynames(data_wine)[1]

train_data_wine, test_data_wine = train_test_split(data_wine, 0.8; semilla = 42)
id3_wine = id3_train(train_data_wine, atributos, objetivo)

cm_wine = matriz_confusion(test_data_wine[:, objetivo],
                           ID3_predict(id3_wine, test_data_wine))
display(cm_wine)
display(metricas_por_clase(cm_wine))
dibujar_id3(id3_wine; titulo = "Vinos")

## ─── 5.2 ¿Cuándo dejar de dividir? ───────────────────────────────────────

#=
Con `min_muestras = 2` el árbol sigue dividiendo hasta que las hojas son
homogéneas: acierta TODO el entrenamiento, aunque para ello aprenda también
el ruido (sobreajuste). Si exigimos más ejemplos para seguir dividiendo (un
criterio de parada del tema), el árbol es más pequeño... y si exigimos
demasiados, se queda tan simple que falla también en entrenamiento (subajuste).
Comparamos el acierto en entrenamiento y en test.
=#
valores_min = 2:6:122
acierto_train = Float64[]
acierto_test  = Float64[]
for m in valores_min
    arbol = id3_train(train_data_wine, atributos, objetivo, m)
    push!(acierto_train, accuracy(train_data_wine[:, objetivo], ID3_predict(arbol, train_data_wine)))
    push!(acierto_test,  accuracy(test_data_wine[:, objetivo],  ID3_predict(arbol, test_data_wine)))
end
dibujar_curvas(["entrenamiento" => acierto_train, "test" => acierto_test]; x = valores_min,
               titulo = "Vinos: acierto según el mínimo de muestras para dividir",
               xlabel = "min_muestras", ylabel = "acierto")


#============================================================================
6. GOLF NUMÉRICO (ATRIBUTOS MEZCLADOS)

Como el Golf, pero la temperatura y la humedad son números. El árbol mezcla
preguntas por valor (categóricos) y por corte (numéricos). La primera columna
(`Day`) es solo un identificador: no se usa como atributo.
============================================================================#

## ─── 6.1 Árbol con todos los datos ───────────────────────────────────────

data_golfnum = leer_dataset("GolfNum")
atributos = propertynames(data_golfnum)[2:5]
objetivo  = propertynames(data_golfnum)[6]

id3_golfnum = id3_train(data_golfnum, atributos, objetivo)
dibujar_id3(id3_golfnum; titulo = "Golf numérico (14 ejemplos)")

## ─── 6.2 Entrenamiento y test ────────────────────────────────────────────

# Con min_muestras = 5 no se divide un nodo con menos de 5 ejemplos.
# Como en 2.4, el test tiene solo 3 ejemplos: el acierto no es nada fiable.
train_data_golfnum, test_data_golfnum = train_test_split(data_golfnum, 0.8; semilla = 1)
id3_golfnum_tr = id3_train(train_data_golfnum, atributos, objetivo, 5)

cm_golfnum = matriz_confusion(test_data_golfnum[:, objetivo],
                              ID3_predict(id3_golfnum_tr, test_data_golfnum))
display(cm_golfnum)
display(metricas_por_clase(cm_golfnum))
dibujar_id3(id3_golfnum_tr; titulo = "Golf numérico (80 %, min_muestras = 5)")


#============================================================================
7. OBESIDAD (UN ÁRBOL GRANDE)

2111 personas descritas por 16 atributos (sexo, edad, altura, peso, hábitos
alimentarios y de actividad física...) y clasificadas en 7 niveles de peso.
============================================================================#

## ─── 7.1 Árbol y evaluación ──────────────────────────────────────────────

data_obesity = leer_dataset("Obesity")
atributos = propertynames(data_obesity)[1:16]
objetivo  = propertynames(data_obesity)[17]

train_data_obesity, test_data_obesity = train_test_split(data_obesity, 0.8; semilla = 42)
id3_obesity = id3_train(train_data_obesity, atributos, objetivo)
println(split(show_arbol(id3_obesity), "Estructura")[1])     # solo el resumen

cm_obesity = matriz_confusion(test_data_obesity[:, objetivo],
                              ID3_predict(id3_obesity, test_data_obesity))
display(cm_obesity)
display(metricas_por_clase(cm_obesity))
dibujar_matriz_confusion(cm_obesity)

## ─── 7.2 Los primeros niveles del árbol ──────────────────────────────────

# El árbol completo tiene cientos de nodos: dibujamos solo los primeros niveles
# (los nodos blancos de abajo siguen dividiéndose). Las primeras preguntas son
# las de mayor ganancia: ¿son las que esperabas?
dibujar_id3(id3_obesity; max_profundidad = 3, tam_texto = 7,
            titulo = "Obesidad: los 3 primeros niveles")


#============================================================================
8. OTROS CRITERIOS: ÍNDICE DE GINI Y RATIO DE GANANCIA

La ganancia de información no es la única forma de elegir la pregunta:
  - ÍNDICE DE GINI (el de CART): Gini(S) = 1 - ∑ p_c². Mide la impureza
    como la entropía (0 si la muestra es homogénea, máxima si está
    equidistribuida), pero sin logaritmos.
  - RATIO DE GANANCIA (el de C4.5): GI(T, X) / info_division(X), donde
    info_division(X) es la entropía de los VALORES del atributo. Penaliza los
    atributos que dividen los datos en muchas partes pequeñas.
`id3_train` admite `impureza = gini` y `normalizar = true` para usarlos.
============================================================================#

## ─── 8.1 Los tres criterios en el Golf ───────────────────────────────────

println("E(D) = ", round(entropia(data_golf[:, :Play]), digits = 3),
        "   Gini(D) = ", round(gini(data_golf[:, :Play]), digits = 3))
for a in propertynames(data_golf)[1:4]
    println(rpad(a, 10),
            "GI = ",    round(GI(data_golf, a, :Play), digits = 3),
            "   Gini = ",  round(ganancia_gini(data_golf, a, :Play), digits = 3),
            "   ratio = ", round(ratio_ganancia(data_golf, a, :Play), digits = 3))
end
# Los tres eligen Outlook para la raíz: suelen coincidir en la mayoría de los casos.

## ─── 8.2 El problema de los atributos con muchos valores ─────────────────

#=
El tema avisa de que la ganancia de información favorece a los atributos con
muchos valores. El caso extremo es un IDENTIFICADOR: si cada ejemplo tiene un
valor distinto, cada rama tiene un solo ejemplo (entropía 0) y la ganancia es
máxima... pero el árbol no sirve para nada con datos nuevos.
Lo comprobamos añadiendo a Iris una columna `id` con un valor por ejemplo.
=#
data_iris_id = copy(data_iris)
data_iris_id.id = ["E$i" for i in 1:nrow(data_iris_id)]
atributos_id = [:id, :largo_sepalo, :ancho_sepalo, :largo_petalo, :ancho_petalo]

for a in atributos_id
    println(rpad(a, 14),
            "GI = ",    round(GI(data_iris_id, a, :especie), digits = 3),
            "   Gini = ",  round(ganancia_gini(data_iris_id, a, :especie), digits = 3),
            "   ratio = ", round(ratio_ganancia(data_iris_id, a, :especie), digits = 3))
end

##
# Entrenamos con cada criterio y evaluamos en test
train_id, test_id = train_test_split(data_iris_id, 0.8; semilla = 42)
for (nombre, opciones) in [("Ganancia de información", (;)),
                           ("Índice de Gini",          (; impureza = gini)),
                           ("Ratio de ganancia",       (; normalizar = true))]
    arbol = id3_train(train_id, atributos_id, :especie; opciones...)
    acierto = accuracy(test_id[:, :especie], ID3_predict(arbol, test_id))
    println(rpad(nombre, 25), "raíz: ", rpad(arbol.atributo, 13),
            "  acierto en test: ", round(acierto, digits = 3))
end
# Con GI y Gini la raíz es `id`: el árbol memoriza el entrenamiento y, con
# ejemplos nuevos (ids no vistos), responde siempre la clase mayoritaria.
# El ratio de ganancia lo penaliza (info_division(id) = log2(120) ≈ 6.9).
# En la práctica, además, los identificadores se quitan antes de entrenar.


#============================================================================
9. BOSQUES ALEATORIOS (Random Forest)

Un BOSQUE ALEATORIO entrena muchos árboles distintos y decide por votación.
Cada árbol se entrena con una muestra bootstrap de los datos (n ejemplos
tomados con reemplazamiento: BAGGING) y, en cada nodo, solo mira unos pocos
atributos elegidos al azar (por defecto, √(nº de atributos)). Los árboles
sueltos cambian mucho con los datos (mucha varianza); al votar, sus errores
se compensan.
============================================================================#

## ─── 9.1 Un árbol frente a un bosque (Vinos) ─────────────────────────────

atributos_wine = propertynames(data_wine)[2:14]
bosque_wine = bosque_train(train_data_wine, atributos_wine, :Class; n_arboles = 25, semilla = 1)

acierto_arbol  = accuracy(test_data_wine[:, :Class], ID3_predict(id3_wine, test_data_wine))
acierto_bosque = accuracy(test_data_wine[:, :Class], bosque_predict(bosque_wine, test_data_wine))
println("Un árbol:            ", round(acierto_arbol, digits = 3))
println("Bosque de 25 árboles: ", round(acierto_bosque, digits = 3))

# Cada árbol del bosque es distinto (otra muestra, otros atributos al azar):
plot(dibujar_id3(bosque_wine[1]; titulo = "Árbol 1 del bosque"),
     dibujar_id3(bosque_wine[2]; titulo = "Árbol 2 del bosque"),
     size = (1200, 500))

## ─── 9.2 ¿Cuántos árboles hacen falta? ───────────────────────────────────

# Con más árboles el acierto se estabiliza (unos segundos: entrena 1+3+...+40 árboles)
numeros_arboles = [1, 3, 5, 10, 20, 40]
aciertos = [accuracy(test_data_wine[:, :Class],
                     bosque_predict(bosque_train(train_data_wine, atributos_wine, :Class;
                                                 n_arboles = k, semilla = 1),
                                    test_data_wine))
            for k in numeros_arboles]
dibujar_curvas(["bosque" => aciertos, "un árbol" => fill(acierto_arbol, length(aciertos))];
               x = numeros_arboles, xlabel = "número de árboles", ylabel = "acierto en test",
               titulo = "Vinos: acierto del bosque según su tamaño")


#============================================================================
10. PODA POR ERROR REDUCIDO

Para que el árbol no aprenda el ruido, el tema propone dos caminos:
  - PARAR ANTES (prepoda): `id3_train` admite `min_muestras` (sección 5.2),
    `max_profundidad` y `min_ganancia`;
  - PODAR DESPUÉS: construir el árbol completo y sustituir por una hoja cada
    subárbol que no mejora el acierto en un conjunto de VALIDACIÓN, de abajo
    arriba. Es `podar(arbol, validacion, objetivo)`, que devuelve una copia
    podada (el original no cambia).
Los datos se reparten en TRES conjuntos: entrenamiento (construir el árbol),
validación (podarlo) y test (evaluarlo al final, sin haberlo mirado antes).
============================================================================#

## ─── 10.1 Obesidad: un árbol grande, podado ─────────────────────────────

# 60 % entrenamiento, 20 % validación, 20 % test
atributos = propertynames(data_obesity)[1:16]
objetivo  = propertynames(data_obesity)[17]
ent_obesity, resto_obesity = train_test_split(data_obesity, 0.6; semilla = 42)
val_obesity, tst_obesity   = train_test_split(resto_obesity, 0.5; semilla = 42)

arbol_obesity  = id3_train(ent_obesity, atributos, objetivo)
podado_obesity = podar(arbol_obesity, val_obesity, objetivo)

acierto_en(arbol, datos) = round(accuracy(datos[:, objetivo], ID3_predict(arbol, datos)), digits = 3)
println("Completo: ", tamano_arbol(arbol_obesity),  "  acierto en test ", acierto_en(arbol_obesity, tst_obesity))
println("Podado:   ", tamano_arbol(podado_obesity), "  acierto en test ", acierto_en(podado_obesity, tst_obesity))
# El árbol podado tiene la MITAD de nodos y acierta lo mismo en test: la poda
# no siempre mejora el acierto, pero quita las preguntas que no aportan nada
# (y un árbol más pequeño se entiende mejor).

## ─── 10.2 Vinos: qué se poda ─────────────────────────────────────────────

# Con `traza = true`, `podar` escribe cada pregunta que quita y por qué:
# los errores en validación como subárbol y como hoja.
atributos = propertynames(data_wine)[2:14]
objetivo  = :Class
ent_wine, resto_wine = train_test_split(data_wine, 0.6; semilla = 42)
val_wine, tst_wine   = train_test_split(resto_wine, 0.5; semilla = 42)

arbol_wine  = id3_train(ent_wine, atributos, objetivo)
podado_wine = podar(arbol_wine, val_wine, objetivo; traza = true)
println("Acierto en test: completo ", acierto_en(arbol_wine, tst_wine), ", podado ", acierto_en(podado_wine, tst_wine))
# (con 35 vinos en el test, cada vino acertado o fallado mueve el acierto casi 3 puntos)
plot(dibujar_id3(arbol_wine; titulo = "Vinos: árbol completo"),
     dibujar_id3(podado_wine; titulo = "Vinos: árbol podado"), size = (1200, 500))

## ─── 10.3 Parar antes frente a podar ─────────────────────────────────────

# La profundidad máxima es el criterio de parada más sencillo. Comparamos, en
# Obesidad, los árboles con profundidad máxima k con el árbol podado.
atributos = propertynames(data_obesity)[1:16]
objetivo  = propertynames(data_obesity)[17]
profundidades = 1:10
aciertos_k = [acierto_en(id3_train(ent_obesity, atributos, objetivo; max_profundidad = k), tst_obesity)
              for k in profundidades]
dibujar_curvas(["profundidad máxima k" => aciertos_k,
                "árbol podado" => fill(acierto_en(podado_obesity, tst_obesity), length(profundidades))];
               x = profundidades, xlabel = "profundidad máxima", ylabel = "acierto en test",
               titulo = "Obesidad: parar antes frente a podar")


#============================================================================
11. BOOSTING

El boosting entrena los árboles UNO TRAS OTRO, y cada uno se fija en lo que
los anteriores hacen mal:
  - AdaBoost (clasificar): los ejemplos mal clasificados ganan PESO y el árbol
    siguiente se entrena con una muestra en la que aparecen más; cada árbol
    vota con una fuerza α que depende de su error. `adaboost_train`,
    `adaboost_predict`.
  - Gradient boosting (regresión): cada árbol de regresión aprende los
    RESIDUOS de la suma de los anteriores, y se suma multiplicado por η.
    `arbol_regresion`, `gradient_boosting_train`, `gradient_boosting_predict`.
============================================================================#

## ─── 11.1 AdaBoost con los vinos ────────────────────────────────────────

atributos = propertynames(data_wine)[2:14]
ada_tocones = adaboost_train(train_data_wine, atributos, :Class; n_arboles = 60, profundidad = 1, semilla = 1)
ada_dos     = adaboost_train(train_data_wine, atributos, :Class; n_arboles = 60, profundidad = 2, semilla = 1)
numeros = [1, 2, 5, 10, 20, 40, 60]
acierto_k(modelo) = [accuracy(test_data_wine[:, :Class], adaboost_predict(modelo, test_data_wine; n = k)) for k in numeros]
dibujar_curvas(["tocones (1 pregunta)" => acierto_k(ada_tocones), "árboles de 2 preguntas" => acierto_k(ada_dos),
                "un árbol completo" => fill(acierto_arbol, length(numeros))];
               x = numeros, xlabel = "número de árboles", ylabel = "acierto en test", marcadores = true,
               titulo = "Vinos: AdaBoost según el número de árboles")

## ─── 11.2 El error y la fuerza de cada árbol ────────────────────────────

# Cada árbol tiene un error PONDERADO (con los pesos de su ronda) y vota con
# fuerza α = log((1 - ε)/ε) + log(K - 1). Los primeros son los más fuertes:
# los siguientes se enfrentan a ejemplos cada vez más difíciles.
dibujar_curvas(["error ponderado ε" => ada_tocones.errores, "fuerza α / 5" => ada_tocones.alfas ./ 5];
               xlabel = "ronda", titulo = "AdaBoost (tocones): error y fuerza de cada árbol")

## ─── 11.3 Gradient boosting: una superficie con ruido ───────────────────

Random.seed!(2)
superficie = DataFrame(x1 = 4 .* rand(400), x2 = 4 .* rand(400))
superficie.z = sin.(superficie.x1) .* cos.(superficie.x2) .+ 0.2 .* randn(400)
train_sup, test_sup = train_test_split(superficie, 0.7; semilla = 1)
ecm(pred, datos) = round(sum((datos.z .- pred) .^ 2) / nrow(datos), digits = 4)

for p in (2, 4, 6)
    a = arbol_regresion(train_sup, [:x1, :x2], :z; max_profundidad = p)
    println("Un árbol de regresión de profundidad $p: error en test ", ecm(Float64.(ID3_predict(a, test_sup)), test_sup))
end
gb_sup = gradient_boosting_train(train_sup, [:x1, :x2], :z; n_arboles = 200, eta = 0.1, profundidad = 2)
for k in (10, 50, 100, 200)
    println("Gradient boosting con $k árboles: error en test ", ecm(gradient_boosting_predict(gb_sup, test_sup; n = k), test_sup))
end
# (el ruido tiene varianza 0.04: es el menor error posible)

## ─── 11.4 Un árbol de regresión por dentro ──────────────────────────────

# Cada hoja da la MEDIA de sus ejemplos. Es el primer árbol del gradient
# boosting: aprende los residuos de la media, es decir, la forma general.
dibujar_id3(gb_sup.arboles[1]; titulo = "El primer árbol (residuos de la media)")


#============================================================================
12. EJERCICIOS PROPUESTOS

1. Extrae del árbol del Golf (sección 2.2) las reglas de decisión que lo
   forman y escribe una función de Julia que calcule lo mismo que el árbol.
   Compruébala con `ID3_predict` sobre todos los ejemplos.

2. Repite la sección 3 con los datasets categóricos `Lentes.csv` (separado por
   espacios, como `Presion.csv`) y `Examen.csv` (separado por comas). Calcula a
   mano la ganancia de información del primer paso y compárala con `GI`.

3. En la sección 4.3, usa las dos medidas del SÉPALO en lugar de las del
   pétalo. ¿Cómo cambian las regiones? ¿Y el acierto en test?

4. Repite el experimento de la sección 5.2 con los otros dos criterios de
   parada, `max_profundidad` y `min_ganancia`. ¿Cuál es más fácil de ajustar?
   Construye un ejemplo (por ejemplo, un XOR de dos atributos) en el que
   `min_ganancia` pare en la raíz y no aprenda nada.

5. Repite la sección 9 con Obesidad. ¿Mejora el bosque al árbol de la
   sección 7? ¿Qué pasa si `atributos_por_nodo` es igual al número de
   atributos (es decir, solo bagging, sin atributos al azar)?

6. Poda (sección 10): ¿cómo cambia el árbol podado si el conjunto de
   validación es muy pequeño (un 5 % de los datos)? ¿Y si se poda usando el
   conjunto de ENTRENAMIENTO como validación? Explica los dos resultados con
   el algoritmo del tema.

7. Boosting con muchas clases (sección 11): aplica AdaBoost con tocones al
   dataset de Obesidad (7 clases) y compáralo con un árbol completo (sección 7).
   ¿Por qué un árbol de una sola pregunta es un aprendiz «demasiado débil» con
   7 clases? Prueba con árboles de 2 y 3 preguntas. (Cada ronda tarda un
   segundo: empieza con 30 árboles.)

8. Gradient boosting a mano: con la superficie de la sección 11.3, programa
   tú el bucle de gradient boosting usando solo `arbol_regresion` y
   `ID3_predict`, y comprueba que da lo mismo que `gradient_boosting_train`.
============================================================================#
