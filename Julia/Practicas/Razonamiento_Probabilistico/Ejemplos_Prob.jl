#============================================================================

Ejemplos_Prob.jl — Razonamiento probabilístico

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `Prob.jl`, con:
  * distribuciones (diccionarios valor => probabilidad) y la distribución conjunta;
  * redes bayesianas: `nodo`, `red_bayesiana`, d-separación y manto de Markov;
  * inferencia exacta (enumeración y eliminación de variables) y por muestreo
    (directo, con rechazo, ponderación de la verosimilitud y Gibbs);
  * aprender las tablas de una red a partir de datos (con suavizado de Laplace);
  * el clasificador Naive Bayes, con atributos discretos y con textos;
  * cadenas de Markov y modelos ocultos de Markov (filtrado, suavizado y Viterbi);
  * razonamiento causal: `intervenir`, `prob_intervencion`, `puerta_trasera`,
    `frecuencia_condicionada` y `ajuste_puerta_trasera`.
Y en `Vis.jl`: `dibujar_red_bayesiana` y `dibujar_distribucion`.

ÍNDICE
  0. Preparación
  1. Regla de Bayes: acumular evidencia
  2. Una red con variables de varios valores: ¿por qué no arranca el coche?
  3. Explicación alternativa e independencias
  4. El orden de eliminación importa
  5. Muestreo: ¿cuántas muestras hacen falta?
  6. Aprender las tablas de una red
  7. Naive Bayes: lentes de contacto y correo basura
  8. Una cadena de Markov que escribe
  9. Un robot que se localiza en un pasillo (filtrado)
 10. Etiquetar palabras con Viterbi
 11. Razonamiento causal
       11.1 ¿Vende más la publicidad?
       11.2 El mismo cálculo con datos
       11.3 Un colisionador: el sesgo de los ingresados
 12. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Prob.jl")      # razonamiento probabilístico
include("../../IALib/Vis.jl")       # visualización (carga también Plots)
using Random


## ═══ 1. REGLA DE BAYES: ACUMULAR EVIDENCIA ═════════════════════════════════

#=
Tenemos dos monedas en una bolsa: una normal y otra trucada que sale cara el
80 % de las veces. Sacamos una al azar y la lanzamos varias veces. Tras cada
lanzamiento, la creencia sobre qué moneda tenemos se ACTUALIZA con la regla de
Bayes: la probabilidad a posteriori de un lanzamiento es la a priori del
siguiente,
    P(Moneda | lanzamientos) = α P(lanzamiento | Moneda) P(Moneda | anteriores)
=#

P_cara = Dict(:normal => 0.5, :trucada => 0.8)          # P(cara | Moneda)
creencia = Dict(:normal => 0.5, :trucada => 0.5)        # a priori
lanzamientos = [:cara, :cara, :cruz, :cara, :cara, :cara, :cara, :cruz, :cara, :cara]
historia = [creencia[:trucada]]
for l in lanzamientos
    global creencia = normalizada(Dict(m => (l == :cara ? P_cara[m] : 1 - P_cara[m]) * creencia[m]
                                       for m in keys(creencia)))
    push!(historia, creencia[:trucada])
end
mostrar_distribucion(creencia)
dibujar_curvas(historia; x = 0:length(lanzamientos), xlabel = "lanzamientos", ylabel = "P(trucada)",
               titulo = "La creencia cambia con cada lanzamiento")

# EJERCICIO: ¿cuántas caras seguidas hacen falta para que P(trucada) > 0.99?
# ¿Y si la moneda trucada solo saliera cara el 60 % de las veces?


## ═══ 2. UNA RED CON VARIABLES DE VARIOS VALORES ═══════════════════════════

#=
¿Por qué no arranca el coche? La batería puede estar bien, baja o muerta; sin
gasolina tampoco arranca. La batería determina si se encienden las luces, y la
batería y la gasolina, si arranca. Las variables de más de dos valores se dan
con su lista de valores y una distribución para cada caso de los padres.
=#

coche = red_bayesiana(
    nodo(:Bateria,  [], [:bien, :baja, :muerta], [0.85, 0.10, 0.05]),
    nodo(:Gasolina, [], 0.95),                                            # P(hay gasolina)
    nodo(:Luces,    [:Bateria], [true, false],
         Dict(:bien => [0.98, 0.02], :baja => [0.6, 0.4], :muerta => [0.0, 1.0])),
    nodo(:Arranca,  [:Bateria, :Gasolina], [true, false],
         Dict((:bien, true) => [0.97, 0.03], (:bien, false) => [0.0, 1.0],
              (:baja, true) => [0.3, 0.7],   (:baja, false) => [0.0, 1.0],
              (:muerta, true) => [0.0, 1.0], (:muerta, false) => [0.0, 1.0])))

println("P(Bateria | no arranca):")
mostrar_distribucion(eliminacion_variables(coche, :Bateria, Dict(:Arranca => false)))
println("\nP(Bateria | no arranca, luces encendidas):")
mostrar_distribucion(eliminacion_variables(coche, :Bateria, Dict(:Arranca => false, :Luces => true)))
println("\nP(Gasolina | no arranca, luces encendidas):")
mostrar_distribucion(eliminacion_variables(coche, :Gasolina, Dict(:Arranca => false, :Luces => true)))
dibujar_red_bayesiana(coche; evidencia = Dict(:Arranca => false, :Luces => true), consulta = :Gasolina)

# EJERCICIO: añade un nodo :Motor (el motor de arranque puede fallar) como padre
# de :Arranca. ¿Cuántas filas tiene ahora la tabla de :Arranca?


## ═══ 3. EXPLICACIÓN ALTERNATIVA E INDEPENDENCIAS ══════════════════════════

#=
La red del césped: la lluvia o el aspersor mojan el césped; si llueve, casi
nunca se enciende el aspersor. Ver el césped mojado hace más probable la lluvia
y el aspersor; ver además que el aspersor está encendido EXPLICA el césped
mojado, y la lluvia vuelve a ser menos probable.
=#

cesped = red_bayesiana(
    nodo(:Lluvia,   [], 0.2),
    nodo(:Aspersor, [:Lluvia], Dict(true => 0.01, false => 0.4)),
    nodo(:Mojado,   [:Lluvia, :Aspersor],
         Dict((true, true) => 0.99, (true, false) => 0.8, (false, true) => 0.9, (false, false) => 0.0)))

for (texto, evidencia) in [("sin evidencia", Dict{Symbol, Any}()),
                          ("césped mojado", Dict(:Mojado => true)),
                          ("césped mojado y aspersor encendido", Dict(:Mojado => true, :Aspersor => true))]
    println(rpad(texto, 38), "P(lluvia) = ", round(enumeracion(cesped, :Lluvia, evidencia)[true], digits = 3))
end
println("\n¿Lluvia ⟂ Mojado | Aspersor?   ", d_separadas(cesped, :Lluvia, :Mojado, [:Aspersor]))
println("Manto de Markov de Aspersor:   ", manto_markov(cesped, :Aspersor))


## ═══ 4. EL ORDEN DE ELIMINACIÓN IMPORTA ═══════════════════════════════════

#=
Una red en ESTRELLA: una causa común C con 8 hijos booleanos H1, ..., H8, y un
nodo final F que depende del primero. Si eliminamos primero C, el factor que se
crea depende de todos los hijos (2^8 filas como mínimo); si eliminamos primero
los hijos, todos los factores son pequeños.
=#

hijos_c = [Symbol("H", i) for i in 1:8]
estrella = red_bayesiana(nodo(:C, [], 0.3),
                         [nodo(h, [:C], Dict(true => 0.8, false => 0.1)) for h in hijos_c]...,
                         nodo(:F, [:H1], Dict(true => 0.9, false => 0.2)))
println("Eliminando primero C:")
eliminacion_variables(estrella, :F, Dict(); orden = vcat(:C, hijos_c), traza = true)
println("\nEliminando primero los hijos:")
eliminacion_variables(estrella, :F, Dict(); orden = vcat(reverse(hijos_c), :C), traza = true)


## ═══ 5. MUESTREO: ¿CUÁNTAS MUESTRAS HACEN FALTA? ══════════════════════════

#=
El error de una estimación por muestreo decrece como 1/√n. Lo medimos con la
red del césped: para cada n, repetimos la estimación con 20 semillas distintas
y calculamos el error medio respecto al valor exacto. En escala logarítmica,
el error baja como una recta de pendiente −1/2.
=#

e_cesped = Dict(:Mojado => true)
exacta = enumeracion(cesped, :Lluvia, e_cesped)[true]
ns = [100, 300, 1000, 3000, 10_000]
error_medio(f) = [sum(abs(f(n, s) - exacta) for s in 1:20) / 20 for n in ns]
err_pond = error_medio((n, s) -> ponderacion_verosimilitud(cesped, :Lluvia, e_cesped, n; semilla = s)[true])
err_gibbs = error_medio((n, s) -> gibbs(cesped, :Lluvia, e_cesped, n; semilla = s)[true])
err_rech = error_medio((n, s) -> muestreo_rechazo(cesped, :Lluvia, e_cesped, n; semilla = s).distribucion[true])
dibujar_curvas(["rechazo" => err_rech, "ponderación" => err_pond, "Gibbs" => err_gibbs,
                "1/√n" => 1 ./ sqrt.(ns)]; x = ns, escala_log = true, escala_log_x = true,
               xlabel = "n (muestras)", ylabel = "error medio", titulo = "El error baja como 1/√n")

# EJERCICIO: repite el experimento con una evidencia muy improbable. ¿Qué método
# empeora más? ¿Por qué?


## ═══ 6. APRENDER LAS TABLAS DE UNA RED ═════════════════════════════════════

#=
Generamos datos con la red del coche y aprendemos sus tablas contando. Medimos
el error de una consulta (P(Bateria = baja | no arranca)) según el número de
ejemplos, con y sin suavizado de Laplace.
=#

estructura_coche = [:Bateria => [], :Gasolina => [], :Luces => [:Bateria], :Arranca => [:Bateria, :Gasolina]]
valores_coche = Dict(:Bateria => [:bien, :baja, :muerta])
real = eliminacion_variables(coche, :Bateria, Dict(:Arranca => false))[:baja]
for n in [50, 200, 1000, 10_000]
    datos = muestras(coche, n; semilla = 1)
    est0 = eliminacion_variables(aprender_parametros(estructura_coche, datos; laplace = 0, valores = valores_coche),
                                 :Bateria, Dict(:Arranca => false))[:baja]
    est1 = eliminacion_variables(aprender_parametros(estructura_coche, datos; laplace = 1, valores = valores_coche),
                                 :Bateria, Dict(:Arranca => false))[:baja]
    println("n = ", rpad(n, 7), "sin suavizar: ", rpad(round(est0, digits = 3), 7),
            " con Laplace: ", rpad(round(est1, digits = 3), 7), " (real: ", round(real, digits = 3), ")")
end


## ═══ 7. NAIVE BAYES: LENTES DE CONTACTO Y CORREO BASURA ═══════════════════

#=
El conjunto de datos `Lentes` (24 pacientes, 4 atributos) decide qué lentes de
contacto recetar. Con tan pocos datos, comprobamos el clasificador con
"dejar uno fuera": se entrena con 23 pacientes y se prueba con el que falta,
para cada uno de los 24.
=#

include("../../IALib/ML_Utils.jl")      # cargar_datos
X_l, y_l, atributos_l = cargar_datos("Lentes")
aciertos = 0
for i in eachindex(y_l)
    resto = setdiff(eachindex(y_l), i)
    m = naive_bayes(X_l[resto, :], y_l[resto])
    global aciertos += naive_bayes_predecir(m, X_l[i, :]) == y_l[i]
end
println("Lentes: ", aciertos, " aciertos de ", length(y_l), " (dejando uno fuera)")

#=
Las palabras que más delatan el correo basura: las de mayor cociente
P(palabra | spam) / P(palabra | correo). Las guarda el modelo, en logaritmos.
=#

mensajes = [
    "gana dinero rápido desde casa", "oferta exclusiva solo hoy, haz clic", "has ganado un premio gratis",
    "consigue un préstamo sin papeles ya", "descuento del 90 % en relojes de lujo", "dinero gratis para ti, reclama tu premio",
    "última oportunidad: oferta gratis", "haz clic y gana un viaje gratis",
    "la reunión de mañana se pasa a las diez", "te adjunto el informe del proyecto", "¿comemos juntos el jueves?",
    "recuerda entregar la práctica antes del viernes", "el examen será en el aula dos", "gracias por el informe, mañana lo reviso",
    "¿puedes revisar el código de la práctica?", "nos vemos en la reunión del proyecto"]
clases = vcat(fill("spam", 8), fill("correo", 8))
filtro = naive_bayes_textos(mensajes, clases)
lv = filtro.log_verosimilitud[1]
indicio = sort(collect(keys(lv["spam"])); by = w -> lv["spam"][w] - lv["correo"][w], rev = true)
println("Palabras que más indican spam:   ", indicio[1:6])
println("Palabras que más indican correo: ", reverse(indicio)[1:6])


## ═══ 8. UNA CADENA DE MARKOV QUE ESCRIBE ═══════════════════════════════════

#=
Cada palabra de un texto depende (sobre todo) de la anterior. Contando qué
palabra sigue a cada una en un texto, obtenemos una cadena de Markov sobre las
palabras, y simulándola, frases nuevas "con el estilo" del texto. Es el modelo
de lenguaje más sencillo (los grandes modelos de lenguaje predicen la palabra
siguiente a partir de MUCHAS anteriores).
=#

texto = """el agente observa el mundo y el agente actúa sobre el mundo . el mundo cambia y
el agente observa los cambios . la red calcula la probabilidad de la causa . la causa explica
el efecto y el efecto cambia la creencia del agente . el agente calcula la creencia ."""
ws = split(texto)
vocab = unique(ws)
idx = Dict(w => i for (i, w) in enumerate(vocab))
cuentas = zeros(length(vocab), length(vocab))
for (a, b) in zip(ws[1:end-1], ws[2:end])
    cuentas[idx[a], idx[b]] += 1
end
T_texto = cuentas ./ sum(cuentas, dims = 2)
modelo_texto = CadenaMarkov(vocab, [w == "el" ? 1.0 : 0.0 for w in vocab], T_texto)
for s in 1:3
    println(join(simular_cadena(modelo_texto, 14; semilla = s), " "))
end


## ═══ 9. UN ROBOT QUE SE LOCALIZA EN UN PASILLO ═════════════════════════════

#=
Un robot recorre un pasillo CIRCULAR de 10 casillas (de la última se pasa a la
primera), en algunas de las cuales hay una puerta. En cada paso intenta avanzar
una casilla (lo consigue con probabilidad 0.8; si no, se queda) y su sensor dice
si ve una puerta (acierta el 90 % de las veces). El robot no sabe dónde empieza. El FILTRADO le da, tras cada paso, la
probabilidad de estar en cada casilla: al principio duda, pero la secuencia de
puertas y paredes acaba por delatar su posición. No siempre: si un tramo del
pasillo da la misma secuencia de puertas que otro, el robot no puede saber en
cuál está (prueba otras semillas y mira en qué casillas reparte la probabilidad).
=#

n_casillas = 10
puertas = [2, 5, 6, 9]
T_robot = zeros(n_casillas, n_casillas)
for i in 1:n_casillas
    j = i == n_casillas ? 1 : i + 1          # la siguiente casilla (el pasillo es circular)
    T_robot[i, j] += 0.8
    T_robot[i, i] += 0.2
end
O_robot = [i in puertas ? (j == 1 ? 0.9 : 0.1) : (j == 1 ? 0.1 : 0.9) for i in 1:n_casillas, j in 1:2]
robot = HMM(1:n_casillas, [:puerta, :pared], fill(1 / n_casillas, n_casillas), T_robot, O_robot)
viaje = simular_hmm(robot, 12; semilla = 6)
F_robot = filtrar(robot, viaje.observaciones)
println("Posiciones reales: ", viaje.estados)
println("Observaciones:     ", viaje.observaciones)
println("Más probable:      ", [argmax(F_robot[t, :]) for t in 1:12])
heatmap(1:n_casillas, 1:12, F_robot, yflip = true, color = :Blues, xlabel = "casilla", ylabel = "paso",
        title = "P(posición | observaciones) — puertas en $(puertas)", size = (600, 400))


## ═══ 10. ETIQUETAR PALABRAS CON VITERBI ═══════════════════════════════════

#=
En el etiquetado gramatical, los estados ocultos son las categorías de las
palabras (determinante, nombre, verbo) y las observaciones, las palabras. La
transición dice qué categoría suele seguir a cuál; la emisión, qué palabras
tiene cada categoría. Algunas palabras son ambiguas ("vela" es nombre o verbo;
"canta", verbo o... también nombre en "la canta"): Viterbi elige la secuencia
de categorías más probable para la frase entera.
=#

categorias = [:det, :nombre, :verbo]
palabras_tag = ["el", "la", "niño", "vela", "luz", "canta", "apaga"]
T_tag = [0.0 0.9 0.1;      # tras un determinante, casi siempre un nombre
         0.3 0.1 0.6;      # tras un nombre, un verbo o un determinante
         0.7 0.2 0.1]      # tras un verbo, sobre todo un determinante
O_tag = [0.5 0.5 0.0 0.0 0.0 0.0 0.0;        # det:    el, la
         0.0 0.0 0.4 0.3 0.3 0.0 0.0;        # nombre: niño, vela, luz
         0.0 0.0 0.0 0.3 0.0 0.4 0.3]        # verbo:  vela, canta, apaga
etiquetador = HMM(categorias, palabras_tag, [0.8, 0.15, 0.05], T_tag, O_tag)
for frase in [["el", "niño", "vela"], ["la", "vela", "apaga", "la", "luz"], ["el", "niño", "vela", "la", "luz"]]
    println(rpad(join(frase, " "), 26), "→ ", viterbi(etiquetador, frase).camino)
end


## ═══ 11. RAZONAMIENTO CAUSAL ══════════════════════════════════════════════

#=
Si las flechas de una red son causales, `intervenir(red, Dict(:X => x))` da la
red tras la intervención do(X = x) (X pierde sus padres), y
`prob_intervencion(red, :Y, Dict(:X => x))` calcula P(Y | do(X = x)). Con DATOS,
el efecto se estima con la fórmula de ajuste (`ajuste_puerta_trasera`) por un
conjunto Z que cumpla el criterio de la puerta trasera (`puerta_trasera`).
=#

## ─── 11.1 ¿Vende más la publicidad? ─────────────────────────────────────

#=
Una tienda (los números son inventados) hace más publicidad en temporada alta,
cuando de todos modos vende más. ¿Cuánto sube las ventas la publicidad?
=#

tienda = red_bayesiana(
    nodo(:Temporada,  [], 0.3),                                            # temporada alta
    nodo(:Publicidad, [:Temporada], Dict(true => 0.9, false => 0.2)),
    nodo(:Ventas,     [:Temporada, :Publicidad],                           # buenas ventas
         Dict((true, true) => 0.8, (true, false) => 0.7, (false, true) => 0.4, (false, false) => 0.3)))

for p in (true, false)
    println("Publicidad = ", rpad(p, 5),
            "   P(ventas | publicidad) = ", rpad(round(enumeracion(tienda, :Ventas, Dict(:Publicidad => p))[true], digits = 3), 5),
            "   P(ventas | do(publicidad)) = ", round(prob_intervencion(tienda, :Ventas, Dict(:Publicidad => p))[true], digits = 3))
end

#=
Observando, la publicidad parece subir las ventas mucho más de lo que lo hace:
en los días con publicidad abunda la temporada alta. El efecto causal es el de
cada tabla, +0,1, en temporada alta y en baja.
=#

## ─── 11.2 El mismo cálculo con datos ────────────────────────────────────

registros = muestras(tienda, 3000; semilla = 5)
sin_ajuste = frecuencia_condicionada(registros, :Ventas, :Publicidad)
ajuste = ajuste_puerta_trasera(registros, :Ventas, :Publicidad, [:Temporada])
println("¿{Temporada} cumple el criterio? ", puerta_trasera(tienda, :Publicidad, :Ventas, [:Temporada]))
println("Diferencia sin ajustar: ", round(sin_ajuste[true][true] - sin_ajuste[false][true], digits = 3))
println("Diferencia ajustada:    ", round(ajuste[true][true] - ajuste[false][true], digits = 3))

## ─── 11.3 Un colisionador: el sesgo de los ingresados ───────────────────

#=
Dos enfermedades INDEPENDIENTES, A y B, y el ingreso en el hospital, que se
produce si se tiene alguna de las dos (con alguna probabilidad). Entre los
INGRESADOS, A y B parecen relacionadas: si un ingresado no tiene A, lo más
probable es que tenga B (algo le ha llevado al hospital). Es la explicación
alternativa, y un error frecuente al sacar conclusiones de los datos de un
hospital (el sesgo de Berkson).
=#

hospital_ab = red_bayesiana(
    nodo(:A, [], 0.1),
    nodo(:B, [], 0.1),
    nodo(:Ingresa, [:A, :B], Dict((true, true) => 0.95, (true, false) => 0.7, (false, true) => 0.7, (false, false) => 0.02)))
poblacion = muestras(hospital_ab, 20_000; semilla = 6)
ingresados = [d for d in poblacion if d.Ingresa]
en_poblacion = frecuencia_condicionada(poblacion, :B, :A)
en_hospital = frecuencia_condicionada(ingresados, :B, :A)
println("En la población:   P(B | A) = ", round(en_poblacion[true][true], digits = 3), ",  P(B | no A) = ", round(en_poblacion[false][true], digits = 3))
println("Entre ingresados:  P(B | A) = ", round(en_hospital[true][true], digits = 3), ",  P(B | no A) = ", round(en_hospital[false][true], digits = 3))
println("¿A ⟂ B?            ", d_separadas(hospital_ab, :A, :B))
println("¿A ⟂ B | Ingresa?  ", d_separadas(hospital_ab, :A, :B, [:Ingresa]))


## ═══ 12. PROPUESTAS ════════════════════════════════════════════════════════

#=
1. Construye una red bayesiana de un dominio que conozcas (un diagnóstico
   médico sencillo, averías de un ordenador, el rendimiento de un estudiante...)
   con 6-8 variables, y haz consultas que muestren la explicación alternativa.
2. Implementa la heurística de orden de eliminación "primero la variable que
   crea el factor más pequeño" y compárala con el orden por defecto en la red
   en estrella de la sección 4.
3. Con el robot de la sección 9, compara el filtrado con el suavizado: ¿en qué
   pasos mejora más la estimación de la posición al usar todo el viaje?
4. Amplía el corpus del filtro de correo (al menos 50 mensajes por clase) y
   mide el porcentaje de aciertos separando una parte para probar. ¿Cómo
   influye el valor de `laplace`?
5. En la tienda de la sección 11, añade una variable `Precio` (más bajo en
   temporada baja) que influya en las ventas. ¿Por qué variables hay que
   ajustar para medir el efecto de la publicidad? Compruébalo con
   `puerta_trasera` y con datos.
6. Repite la sección 11.2 con 300, 3000 y 30 000 registros. ¿Cuánto se aleja
   el efecto ajustado del verdadero (+0,1)? ¿Y si en algún grupo casi no hay
   días sin publicidad?
=#
