#============================================================================

Ejemplos_Clust.jl — Clustering: K-medias, método del codo, DBSCAN y AGNES

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

La librería `Clust.jl` reúne los algoritmos del tema (a su vez reutiliza
K-medias de `../../IALib/ML_Basicos.jl`, y las distancias y la lectura de
datos de la caja común `../../IALib/ML_Utils.jl`):
  * `k_medias(D, K)`         → (centroides, clusters, potenciales)
  * `codo(D, K_max)`         → potencial medio para K = 1..K_max
  * `dbscan(D, ϵ, min_pts)`  → etiqueta de cada punto (-1 = ruido)
  * `agnes(D, K)`            → (clusters, historia de fusiones)
  * `em_gaussianas(D, K)`    → mezcla de gaussianas (pesos, medias, covarianzas),
                               con `responsabilidades`, `asignar_mezcla` y `bic_mezcla`
Todos trabajan con un dataset D que es un VECTOR DE PUNTOS. Para dibujar se
usa la librería de visualización del libro, `Vis.jl`.

ÍNDICE
  0. Preparación
  1. K-medias
  2. Método del codo
  3. DBSCAN
  4. K-medias frente a DBSCAN: clusters con formas no convexas
  5. AGNES (clustering jerárquico)
  6. Mezclas gaussianas (algoritmo EM)
  7. Ejercicios propuestos
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Clust.jl")   # Algoritmos de clustering
include("../../IALib/Vis.jl")     # Visualización (carga también Plots)
using DataFrames

# Dataset `blob.csv`: 4000 puntos del plano (columnas 2 y 3) generados
# alrededor de 4 centros (la columna 4 dice de qué centro sale cada uno; el
# algoritmo NO la usa, solo nos sirve para comparar).
df_blob = leer_dataset("blob"; header = false)     # (ML_Utils.jl) tabla sin cabecera
D_blob = [collect(df_blob[j, 2:3]) for j in 1:size(df_blob, 1)]
X_blob = como_matriz(D_blob)          # matriz 4000×2, para dibujar
origen_blob = Int.(df_blob[:, 4])

dibujar_puntos(X_blob, origen_blob; titulo = "blob.csv: los 4 grupos con los que se generó")


#============================================================================
1. K-MEDIAS

Repite dos pasos hasta que los centroides dejan de moverse: asignar cada
punto al centroide más cercano y mover cada centroide a la media de sus
puntos. Depende de los centroides iniciales (aleatorios): ejecuta la celda
varias veces y observa si cambia el resultado.
============================================================================#

## ─── 1.1 K-medias sobre blob.csv ─────────────────────────────────────────

C, Cls, pots = k_medias(D_blob, 4)
println("Iteraciones hasta converger: ", length(pots))
println("Potencial final: ", round(pots[end], digits = 2))

dibujar_puntos(X_blob, asignaciones(Cls, length(D_blob)); centros = C,
               titulo = "K-medias con K = 4")

## ─── 1.2 Varios reinicios ────────────────────────────────────────────────

# Como el resultado depende del inicio, lo habitual es ejecutarlo varias
# veces y quedarse con el de MENOR potencial.
resultados = [k_medias(D_blob, 4) for _ in 1:10]
potenciales_finales = [r[3][end] for r in resultados]
println("Potenciales finales de 10 ejecuciones: ", round.(potenciales_finales, digits = 1))
C, Cls, pots = resultados[argmin(potenciales_finales)]
dibujar_curvas(pots; ylabel = "Potencial", titulo = "Evolución del potencial (mejor ejecución)")


#============================================================================
2. MÉTODO DEL CODO

El potencial siempre baja al aumentar K (con K = |D| vale 0). Buscamos el
"codo": el K a partir del cual añadir clusters apenas mejora.
============================================================================#

## ─── 2.1 Potencial según K ───────────────────────────────────────────────

potenciales_K = codo(D_blob, 10; repeticiones = 5)
dibujar_curvas(potenciales_K; xlabel = "Número de clusters (K)", ylabel = "Potencial medio",
               titulo = "Método del codo en blob.csv")

# Pregunta: ¿dónde ves el codo? ¿Coincide con los 4 grupos de origen?


#============================================================================
3. DBSCAN

Agrupa por DENSIDAD: un punto es "denso" si en su entorno de radio ϵ hay al
menos `min_pts` puntos. Los clusters crecen uniendo entornos de puntos densos,
y lo que no está cerca de ningún punto denso es RUIDO. No hay que decir
cuántos clusters se buscan, pero hay que elegir bien ϵ y min_pts.
============================================================================#

## ─── 3.1 DBSCAN sobre blob.csv ───────────────────────────────────────────

etiquetas = dbscan(D_blob, 0.3, 10)
println("Clusters encontrados: ", maximum(etiquetas), ",  puntos de ruido: ", count(==(RUIDO), etiquetas))

# Con `ruido = RUIDO` los outliers se dibujan pequeños y en gris
dibujar_puntos(X_blob, etiquetas; ruido = RUIDO, titulo = "DBSCAN (ϵ = 0.3, min_pts = 10)")

## ─── 3.2 Efecto de los parámetros ────────────────────────────────────────

# ϵ pequeño: casi todo es ruido. ϵ grande: todo se une en un cluster.
# (Cada ejecución sobre 4000 puntos tarda unos segundos)
paneles = [dibujar_puntos(X_blob, dbscan(D_blob, ϵ, 10); ruido = RUIDO, titulo = "ϵ = $ϵ")
           for ϵ in (0.1, 0.3, 0.6)]
plot(paneles..., layout = (1, 3), size = (1500, 420))


#============================================================================
4. K-MEDIAS FRENTE A DBSCAN: CLUSTERS CON FORMAS NO CONVEXAS

K-medias asigna cada punto al centroide más cercano, así que sus clusters
siempre son "redondeados" (regiones convexas). DBSCAN sigue la densidad y
puede encontrar clusters con cualquier forma. Lo comprobamos con dos "lunas"
entrelazadas.
============================================================================#

## ─── 4.1 Dos lunas ───────────────────────────────────────────────────────

Random.seed!(1)
# Media circunferencia superior y otra inferior desplazada, con algo de ruido
function dos_lunas(n; ruido = 0.08)
    luna1 = [[cos(t), sin(t)] .+ ruido .* randn(2) for t in range(0, π, length = n)]
    luna2 = [[1 - cos(t), 0.5 - sin(t)] .+ ruido .* randn(2) for t in range(0, π, length = n)]
    return vcat(luna1, luna2)
end
D_lunas = dos_lunas(200)
X_lunas = como_matriz(D_lunas)

C_l, Cls_l, _ = k_medias(D_lunas, 2)
etiquetas_lunas = dbscan(D_lunas, 0.2, 5)

plot(dibujar_puntos(X_lunas, asignaciones(Cls_l, length(D_lunas)); centros = C_l, titulo = "K-medias (K = 2)"),
     dibujar_puntos(X_lunas, etiquetas_lunas; ruido = RUIDO, titulo = "DBSCAN (ϵ = 0.2, min_pts = 5)"),
     layout = (1, 2), size = (1300, 450))


#============================================================================
5. AGNES (clustering jerárquico aglomerativo)

Empieza con un cluster por punto y, en cada etapa, une los dos clusters más
cercanos. La distancia entre clusters ("método de conexión") se pasa como
argumento: `conexion_simple` (mínima), `conexion_completa` (máxima),
`conexion_media` o `conexion_centroide`.
============================================================================#

## ─── 5.1 Paso a paso con pocos puntos ────────────────────────────────────

Random.seed!(3)
D_peq = [round.(10 .* rand(2), digits = 1) for _ in 1:10]
println("D = $D_peq\n")

# Con traza = true se ve cada etapa: qué clusters se unen y a qué distancia
Cls_peq, fusiones = agnes(D_peq, 3; traza = true)

dibujar_puntos(como_matriz(D_peq), asignaciones(Cls_peq, length(D_peq));
               titulo = "AGNES con K = 3 (conexión simple)")

## ─── 5.2 El dendrograma ──────────────────────────────────────────────────

#=
Si dejamos que AGNES llegue hasta un único cluster (K = 1), la historia de
fusiones es un ÁRBOL: cada cluster tiene como hijos los dos clusters que se
unieron para formarlo. Lo dibujamos con `dibujar_arbol(raiz, hijos)`:
  - la raíz es el cluster con todos los puntos,
  - las hojas son los puntos (con su índice en D),
  - cada nodo interno muestra la distancia a la que se hizo la fusión,
  - los colores son los 3 clusters de la celda anterior (en blanco, las
    fusiones que ocurren después, al pasar de 3 clusters a 1).
(Es un dendrograma simplificado: la altura de cada nodo es su profundidad en
el árbol, no la distancia de la fusión.)
=#
Cls_todo, fusiones_todo = agnes(D_peq, 1)
raiz = Cls_todo[1]
hijos_de = Dict(c12 => [c1, c2] for (c1, c2, c12, d) in fusiones_todo)
distancia_de = Dict(c12 => d for (c1, c2, c12, d) in fusiones_todo)

hijos_cluster(c) = get(hijos_de, c, [])
etiqueta_cluster(c) = length(c) == 1 ? string(c[1]) : string(round(distancia_de[c], digits = 1))
grupo_peq = asignaciones(Cls_peq, length(D_peq))
function color_cluster(c)
    grupos = unique(grupo_peq[c])
    return length(grupos) == 1 ? PALETA[grupos[1]] : :white
end

dibujar_arbol(raiz, hijos_cluster; etiqueta = etiqueta_cluster, color = color_cluster,
              max_profundidad = length(D_peq), titulo = "Dendrograma de AGNES (conexión simple)")

# El dendrograma "de verdad": cada fusión se dibuja a la DISTANCIA a la que ocurrió.
# Con `corte`, los grupos que quedan a la izquierda de la línea son los clusters de ese nivel.
dibujar_dendrograma(fusiones_todo; corte = fusiones_todo[end-2][4],
                    titulo = "Dendrograma de AGNES (conexión simple)")

## ─── 5.3 Métodos de conexión sobre las dos lunas ─────────────────────────

# Con la conexión SIMPLE los clusters crecen "encadenando" puntos cercanos
# (parecido a DBSCAN); con la COMPLETA buscan ser compactos (parecido a
# K-medias). Usamos 150 puntos: AGNES recalcula todas las distancias en cada
# etapa y es lento con muchos puntos.
Random.seed!(2)
D_lunas_peq = dos_lunas(75)
X_lunas_peq = como_matriz(D_lunas_peq)

paneles = map([conexion_simple, conexion_completa, conexion_media]) do conexion
    Cls_c, _ = agnes(D_lunas_peq, 2; conexion = conexion)
    dibujar_puntos(X_lunas_peq, asignaciones(Cls_c, length(D_lunas_peq)); titulo = string(conexion))
end
plot(paneles..., layout = (1, 3), size = (1500, 420))


#============================================================================
6. MEZCLAS GAUSSIANAS (algoritmo EM)

Un clustering BLANDO y probabilístico: cada grupo es una gaussiana con su
peso, su media y su matriz de covarianza (su forma), y cada punto pertenece a
cada grupo con una probabilidad, su RESPONSABILIDAD. EM alterna el paso E
(calcular las responsabilidades) y el paso M (reestimar cada gaussiana con
todos los puntos, ponderados por su responsabilidad).
============================================================================#

## ─── 6.1 EM sobre blob.csv ───────────────────────────────────────────────

# (4000 puntos: unos segundos)
mezcla_blob = em_gaussianas(D_blob, 4; semilla = 1)
println("Iteraciones: ", length(mezcla_blob.log_verosimilitud))
println("Pesos: ", round.(mezcla_blob.pesos, digits = 3))
dibujar_gaussianas(X_blob, asignar_mezcla(mezcla_blob, D_blob), mezcla_blob.medias,
                   mezcla_blob.covarianzas; titulo = "EM con K = 4: las elipses de cada gaussiana")

## ─── 6.2 Asignaciones blandas ───────────────────────────────────────────

# La responsabilidad máxima de cada punto: cerca de 1, el punto es claramente
# de un grupo; más baja, está entre varios.
γ_blob = responsabilidades(mezcla_blob, D_blob)
seguridad = vec(maximum(γ_blob, dims = 2))
println("Puntos con responsabilidad máxima < 0.9: ", count(<(0.9), seguridad), " de ", length(D_blob))
dibujar_puntos(X_blob, round.(seguridad, digits = 2); titulo = "Responsabilidad máxima de cada punto")

## ─── 6.3 Elegir K con el BIC ─────────────────────────────────────────────

# (Ajusta 6 mezclas: unos segundos)
bics_blob = [bic_mezcla(em_gaussianas(D_blob, K; semilla = 1), D_blob) for K in 1:6]
dibujar_curvas(bics_blob; x = 1:6, xlabel = "K", ylabel = "BIC", marcadores = true,
               titulo = "BIC: el menor indica el K preferido")

## ─── 6.4 Las lunas: EM tampoco ──────────────────────────────────────────

# Cada grupo de una mezcla es una gaussiana, es decir, una ELIPSE: con formas
# no convexas, EM falla igual que K-medias (DBSCAN, sección 4, sí acierta).
mezcla_lunas = em_gaussianas(D_lunas, 2; semilla = 1, repeticiones = 5)
dibujar_gaussianas(X_lunas, asignar_mezcla(mezcla_lunas, D_lunas), mezcla_lunas.medias,
                   mezcla_lunas.covarianzas; titulo = "EM con K = 2 en las lunas")
# EJERCICIO: prueba con K = 4, 6, 8. ¿Puedes «dibujar» cada luna con varias
#            gaussianas? ¿Cómo agruparías después esas gaussianas en lunas?


#============================================================================
7. EJERCICIOS PROPUESTOS

1. Repite la sección 1 con la distancia de Manhattan (`k_medias(D, K; dist = manh)`).
   ¿Cambian mucho los clusters?
2. Busca valores de ϵ y min_pts con los que DBSCAN encuentre los 4 grupos de
   blob.csv con poco ruido. ¿Qué pasa si los grupos tuvieran densidades muy
   distintas?
3. En el ejemplo de las dos lunas, ¿con qué valores de ϵ deja DBSCAN de
   separarlas? ¿Y con cuáles las rompe en muchos trozos?
4. Modifica el dibujo del dendrograma para que la etiqueta de cada nodo
   interno sea el número de puntos del cluster.
5. Mezclas gaussianas: compara en blob.csv el acierto de K-medias y de EM
   respecto a `origen_blob` (con la mejor correspondencia entre grupos y
   orígenes). ¿Hay mucha diferencia? ¿Por qué en el ejemplo del tema, con un
   grupo alargado, la diferencia es mucho mayor?
6. Modifica `em_gaussianas` para que todas las covarianzas sean DIAGONALES
   (elipses alineadas con los ejes). ¿Cuántos parámetros ahorras? ¿Cómo
   cambian los grupos y el BIC?
============================================================================#
