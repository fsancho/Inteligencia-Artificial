#============================================================================

Ejemplos_Complejos.jl — Sistemas complejos y emergencia

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se han preparado dos librerías:
  * `Complejos.jl`, con los modelos clásicos de emergencia:
      - autómatas celulares elementales (Wolfram), el juego de la vida y la
        hormiga de Langton;
      - modelos basados en agentes: segregación de Schelling y modelo del votante;
      - bandadas: boids de Reynolds y modelo de Vicsek, con su parámetro de orden;
      - optimización por colonias de hormigas para el viajante;
      - fenómenos críticos: percolación y pila de arena;
      - redes complejas (aleatoria, mundo pequeño, libre de escala), sus medidas
        y epidemias SIR sobre ellas;
      - redes de Hopfield y datos para aprender una regla local con NN.jl.
  * `NCA.jl`, los autómatas celulares neuronales: un autómata cuya regla local es
    una red neuronal, entrenada (con retropropagación a través del tiempo) para
    que una forma CREZCA desde una sola célula.
Los dibujos usan `Vis.jl` (que las dos librerías ya cargan).

Este fichero COMPLEMENTA el tema (no repite sus ejemplos): más reglas y
patrones, autómatas con otras reglas, experimentos con los parámetros de cada
modelo, robustez de las redes, vacunas, estados espurios de Hopfield y para qué
sirve el "fondo" de estados al entrenar un autómata celular neuronal.

ÍNDICE
  0. Preparación
  1. Un paseo por las 256 reglas elementales
  2. El juego de la vida: osciladores y un cañón de planeadores
  3. Otras reglas de vida: HighLife y su replicador
  4. La hormiga de Langton: ¿cuándo empieza la autopista?
  5. Schelling: densidad de la ciudad y animación
  6. El modelo del votante con tres opiniones
  7. Bandadas: ¿qué aporta cada regla?
  8. Vicsek: la transición se afila al crecer el sistema
  9. Las hormigas por dentro: feromona y parámetros
 10. El enjambre de partículas: vecindarios locales y globales
 11. Percolación: el tamaño del grupo mayor
 12. Pila de arena: el tamaño del sistema corta la ley de potencias
 13. Redes: fallos al azar y ataques a los hubs
 14. Vacunar a los amigos: la paradoja de la amistad
 15. Hopfield: estados espurios
 16. ¿Puede un perceptrón aprender el juego de la vida?
 17. Autómatas celulares neuronales: ¿para qué sirve el fondo?
 18. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Complejos.jl")      # todos los modelos (carga Vis.jl y Plots)
include("../../IALib/Opt.jl")            # swarmFit (enjambre de partículas)
include("../../IALib/NN.jl"); using .NN  # redes neuronales (sección 16)
include("../../IALib/NCA.jl")            # autómatas celulares neuronales (sección 17)
using Random, Statistics


## ═══ 1. UN PASEO POR LAS 256 REGLAS ELEMENTALES ═══════════════════════════════

#=
En el capítulo, las cuatro reglas del primer ejemplo empezaban con una sola
célula negra. Pero las clases de Wolfram se definen por lo que pasa desde una
fila inicial AL AZAR (desde una célula, la 90 dibuja un fractal; desde una fila
al azar, es caótica, de clase 3):
la 1 lo borra todo, la 2 deja estructuras quietas o periódicas, la 3 es caótica y
la 4 tiene estructuras que se mueven sobre un fondo regular.
=#

reglas = [0, 4, 108, 18, 45, 54, 110, 150]
juntar([dibujar_automata(automata_elemental(r, 120, 80; inicial = :azar, semilla = 2); titulo = "regla $r")
        for r in reglas]...; columnas = 4)

#=
Hay simetrías: la regla que se obtiene al mirar el autómata en un ESPEJO
(intercambiar izquierda y derecha) o al cambiar blanco por negro se comporta
igual. Por eso, de las 256 reglas solo hay 88 esencialmente distintas.
Esta función calcula la regla reflejada: el nuevo valor para (a, b, c) es el de
la regla original para (c, b, a).
=#
function regla_espejo(r)
    tabla = regla_elemental(r)
    return sum(Int(tabla[(c, b, a)]) << (4a + 2b + c) for a in 0:1, b in 0:1, c in 0:1)
end
println("La regla 110 en el espejo es la ", regla_espejo(110), "; la 30, la ", regla_espejo(30))
juntar(dibujar_automata(automata_elemental(110, 101, 50); titulo = "regla 110"),
       dibujar_automata(automata_elemental(regla_espejo(110), 101, 50); titulo = "regla $(regla_espejo(110))"))

# EJERCICIO: clasifica a ojo las reglas 0 a 40 en las cuatro clases de Wolfram.
# ¿Qué proporción hay de cada clase? (Wolfram encontró que las clases 3 y 4 son
# minoría.)

# EJERCICIO: escribe `regla_complementaria(r)` (intercambiar 0 y 1 en la entrada
# y en la salida) y comprueba que la complementaria de la 30 es la 135.


## ═══ 2. EL JUEGO DE LA VIDA: OSCILADORES Y UN CAÑÓN DE PLANEADORES ═══════════════

#=
Algunos patrones del juego de la vida. Un patrón se puede escribir como texto
('O' viva, '.' muerta) y convertir en matriz.
=#

"Convierte un patrón escrito como texto (una cadena por fila) en una matriz de 0 y 1."
patron(filas) = [filas[i][j] == 'O' ? 1 : 0 for i in eachindex(filas), j in 1:length(filas[1])]

sapo = patron([".OOO", "OOO."])                            # oscilador de periodo 2
M = vida(8, sapo; fila = 3, columna = 3)
dibujar_secuencia([M, paso_vida(M), paso_vida(paso_vida(M))], dibujar_vida; columnas = 3)

#=
El PÚLSAR es un oscilador de periodo 3, y uno de los más vistosos. Comprobamos
el periodo sin mirar: el estado se repite a los 3 pasos (y no antes).
=#
pulsar = patron(["..OOO...OOO..",
                 ".............",
                 "O....O.O....O",
                 "O....O.O....O",
                 "O....O.O....O",
                 "..OOO...OOO..",
                 ".............",
                 "..OOO...OOO..",
                 "O....O.O....O",
                 "O....O.O....O",
                 "O....O.O....O",
                 ".............",
                 "..OOO...OOO.."])
P0 = vida(17, pulsar; fila = 3, columna = 3)
P1 = paso_vida(P0); P2 = paso_vida(P1); P3 = paso_vida(P2)
println("¿Se repite tras 1, 2 y 3 pasos? ", (P1 == P0, P2 == P0, P3 == P0))
dibujar_secuencia([P0, P1, P2], dibujar_vida; columnas = 3)

#=
El CAÑÓN DE PLANEADORES de Gosper (1970) dispara un planeador cada 30 pasos. En
el tema se ven tres fotos; aquí, una animación (el GIF se guarda en la carpeta
de trabajo). En la rejilla toroidal, los planeadores acaban dando la vuelta y
chocando con el cañón; por eso usamos una rejilla grande.
=#
gosper = patron(["........................O...........",
                 "......................O.O...........",
                 "............OO......OO............OO",
                 "...........O...O....OO............OO",
                 "OO........O.....O...OO..............",
                 "OO........O...O.OO....O.O...........",
                 "..........O.....O.......O...........",
                 "...........O...O....................",
                 "............OO......................"])
estados = [vida(60, gosper; fila = 2, columna = 2)]
for k in 1:120
    push!(estados, paso_vida(estados[end]))
end
animar(estados[1:3:end], dibujar_vida; fps = 10, archivo = "gosper.gif", pasos = false)

# EJERCICIO: deja correr el cañón 400 pasos en la rejilla de 60 × 60. ¿Qué pasa
# cuando el primer planeador da la vuelta al toro y vuelve al cañón?


## ═══ 3. OTRAS REGLAS DE VIDA: HIGHLIFE Y SU REPLICADOR ═══════════════════════════

#=
La regla de Conway se escribe B3/S23: nace (Birth) con 3 vecinas y sobrevive
(Survive) con 2 o 3. Cambiando esos números salen otros "universos". `paso_local`
de la librería aplica CUALQUIER regla local, escrita como una función que recibe
la matriz de vecindarios (una fila por casilla, 9 columnas; la 5 es la casilla
central) y devuelve el nuevo valor de cada casilla.
=#

"Una regla de tipo vida: nace con un número de vecinas de `nace` y sobrevive con uno de `sobrevive`."
function regla_vida(nace, sobrevive)
    return function (X)
        nuevos = falses(size(X, 1))
        for k in 1:size(X, 1)
            v = Int(sum(X[k, :]) - X[k, 5])          # vecinas vivas
            nuevos[k] = X[k, 5] == 1 ? (v in sobrevive) : (v in nace)
        end
        return nuevos
    end
end

conway = regla_vida([3], [2, 3])
highlife = regla_vida([3, 6], [2, 3])                 # B36/S23 (N. Bell, 1994)

# Comprobación: con la regla de Conway, paso_local hace lo mismo que paso_vida
R = vida(30; densidad = 0.3, semilla = 5)
println("¿paso_local con la regla de Conway = paso_vida? ", paso_local(R, conway) == paso_vida(R))

#=
HighLife tiene un REPLICADOR: un patrón pequeño que hace copias de sí mismo.
Partiendo de uno solo, al cabo de 12 pasos hay dos, a los 24 cuatro... Con la
regla de Conway, el mismo patrón se comporta de forma muy distinta.
=#
replicador = patron(["..OOO", ".O..O", "O...O", "O..O.", "OOO.."])
H = vida(64, replicador; fila = 30, columna = 30)
C = copy(H)
fotos = []
for t in 1:48
    global H = paso_local(H, highlife)
    global C = paso_vida(C)
    t in (12, 24, 48) && push!(fotos, dibujar_vida(H; titulo = "HighLife, paso $t"))
end
juntar(fotos..., dibujar_vida(C; titulo = "Conway, paso 48"); columnas = 4)

# EJERCICIO: prueba la regla "Seeds" (B2/S: nace con 2 vecinas y no sobrevive
# nunca), regla_vida([2], Int[]), desde una rejilla al azar poco densa. ¿Es de
# clase 3 o de clase 4?


## ═══ 4. LA HORMIGA DE LANGTON: ¿CUÁNDO EMPIEZA LA AUTOPISTA? ═══════════════════════

#=
`hormiga_langton` solo devuelve el estado final. Para ver la transición del caos
a la autopista, contamos las casillas negras tras cada número de pasos. Mientras
hay caos, el número sube y baja de forma irregular; cuando empieza la autopista,
la hormiga repite un ciclo de 104 pasos que añade 12 casillas negras: el número
crece en línea recta.
=#

pasos_hormiga = 0:200:14_000
negras = [count(hormiga_langton(200, p).rejilla) for p in pasos_hormiga]
dibujar_curvas(negras; x = pasos_hormiga, xlabel = "pasos", ylabel = "casillas negras",
               titulo = "Hormiga de Langton: del caos a la autopista")

#=
Con ciclos de 104 pasos, la pendiente de la recta final debe ser 12/104 ≈ 0,115
casillas por paso:
=#
println("Pendiente entre los pasos 11 000 y 14 000: ",
        round((negras[end] - negras[findfirst(==(11_000), pasos_hormiga)]) / 3000, digits = 3))

# EJERCICIO: empieza con algunas casillas negras al azar cerca del centro (tendrás
# que copiar hormiga_langton y cambiar la rejilla inicial). ¿Sigue apareciendo la
# autopista? ¿Tarda más o menos?


## ═══ 5. SCHELLING: DENSIDAD DE LA CIUDAD Y ANIMACIÓN ════════════════════════════

#=
En el tema variamos el umbral. ¿Y si cambia lo LLENA que está la ciudad? Con
pocas casas libres, mudarse es difícil; con muchas, es fácil encontrar sitio.
=#

"Ejecuta Schelling hasta que nadie se mude (o `max_rondas`) y devuelve la ciudad final."
function schelling_final(; max_rondas = 60, kwargs...)
    s = schelling(; kwargs...)
    for r in 1:max_rondas
        paso_schelling!(s) == 0 && break
    end
    return s
end

densidades = 0.5:0.05:0.95
seg = [segregacion(schelling_final(densidad = d, umbral = 0.4, semilla = 3)) for d in densidades]
dibujar_curvas(seg; x = densidades, marcadores = true, xlabel = "densidad (casas ocupadas)",
               ylabel = "segregación final", titulo = "Schelling con umbral 0.4")

#=
La evolución de una ciudad más grande, como animación (un fotograma por ronda).
El GIF se guarda en la carpeta de trabajo.
=#
s = schelling(n = 40, umbral = 0.5, semilla = 4)
fotogramas = [(ciudad = copy(s.ciudad), umbral = s.umbral)]
for r in 1:25
    mudanzas = paso_schelling!(s)
    push!(fotogramas, (ciudad = copy(s.ciudad), umbral = s.umbral))
    mudanzas == 0 && break
end
animar(fotogramas, dibujar_schelling; fps = 3, archivo = "schelling.gif")

# EJERCICIO: modifica la regla para que un descontento no se mude al azar, sino
# a la casa libre más cercana en la que estaría contento (si la hay). ¿Se
# segrega la ciudad más deprisa? ¿Más?


## ═══ 6. EL MODELO DEL VOTANTE CON TRES OPINIONES ════════════════════════════════

#=
Con tres opiniones el proceso es el mismo: zonas que crecen hasta que una
opinión desaparece, después otra... y al final, consenso. Contamos cuántas
opiniones quedan tras cada barrida (`paso_votante!` lo devuelve).
=#

v3 = votante(20; opiniones = 3, semilla = 7)
quedan = [3]
fotos = [dibujar_votante(v3; titulo = "barrida 0")]
while quedan[end] > 1
    push!(quedan, paso_votante!(v3))
    length(quedan) in (50, 300) && push!(fotos, dibujar_votante(v3; titulo = "barrida $(length(quedan) - 1)"))
end
println("Opiniones que quedan: 3 → 2 en la barrida ", findfirst(==(2), quedan) - 1,
        "; consenso en la barrida ", length(quedan) - 1)
juntar(fotos..., dibujar_curvas(quedan; x = 0:length(quedan)-1, xlabel = "barrida", ylabel = "opiniones",
                                 titulo = "Opiniones distintas"); columnas = 4)

#=
El teorema del capítulo dice que, si todos tienen el mismo número de vecinos
(como en esta rejilla, cerrada sobre sí misma), la opinión ganadora es la
opinión `k` con probabilidad igual a su proporción inicial. Lo comprobamos con muchas rejillas
pequeñas en las que la opinión 1 empieza siendo minoritaria (un 25 %).
=#
function ganadora(n, semilla; proporcion_1 = 0.25)
    rng = MersenneTwister(semilla)
    v = (rejilla = [rand(rng) < proporcion_1 ? 1 : 2 for _ in 1:n, _ in 1:n], rng = rng)
    while paso_votante!(v) > 1 end
    return v.rejilla[1]
end
println("La opinión 1 (25 % al principio) gana en ", count(s -> ganadora(6, s) == 1, 1:400), " de 400 rejillas")

# EJERCICIO: añade "fanáticos": unas pocas casillas que nunca cambian de opinión
# (por ejemplo, 3 con la opinión 1). ¿Se llega al consenso? ¿Cuál?


## ═══ 7. BANDADAS: ¿QUÉ APORTA CADA REGLA? ═════════════════════════════════════════

#=
Anulamos cada una de las tres reglas de los boids y medimos, tras 300 pasos, el
orden local (¿van alineados con sus vecinos?) y la distancia media al vecino más
cercano (¿se agrupan? ¿chocan?).
=#

"Distancia media de cada individuo a su vecino más cercano (en el toro)."
function vecino_mas_cercano(b)
    n = size(b.pos, 1)
    d(i, j) = (δ = b.pos[j, :] .- b.pos[i, :]; δ = δ .- b.L .* round.(δ ./ b.L); hypot(δ...))
    return mean(minimum(d(i, j) for j in 1:n if j != i) for i in 1:n)
end

variantes = ["las tres reglas" => (;), "sin separación" => (separacion = 0.0,),
             "sin alineación" => (alineacion = 0.0,), "sin cohesión" => (cohesion = 0.0,)]
figuras = []
for (nombre, parametros) in variantes
    b = bandada(100; semilla = 1)
    for t in 1:300
        paso_boids!(b; parametros...)
    end
    println(rpad(nombre, 18), "orden local = ", round(orden_local(b), digits = 2),
            "   distancia al vecino más cercano = ", round(vecino_mas_cercano(b), digits = 3))
    push!(figuras, dibujar_bandada(b; titulo = nombre))
end
juntar(figuras...; columnas = 4)

#=
Sin alineación no hay bandada: se forman grumos que no van a ninguna parte. Sin
separación, los individuos se amontonan (el vecino más cercano está mucho más
cerca). Sin cohesión siguen alineándose con sus vecinos, pero los grupos no se
mantienen compactos.
=#

# EJERCICIO: añade un DEPREDADOR: un punto que se mueve hacia el centro de la
# bandada, y una cuarta regla, "huir" (alejarse del depredador si está a menos
# de una distancia). ¿Se divide la bandada y se vuelve a juntar?


## ═══ 8. VICSEK: LA TRANSICIÓN SE AFILA AL CRECER EL SISTEMA ═══════════════════════

#=
Como en la percolación, una transición de fase solo es realmente brusca en un
sistema infinito. Repetimos la curva de orden frente a ruido del tema con 50,
100 y 200 partículas, todas con la misma densidad (2 por unidad de superficie).
Tarda unos 30 segundos.
=#

ruidos = 0.0:0.1:1.0
curvas = []
for n in (50, 100, 200)
    ordenes = Float64[]
    for η in ruidos
        b = bandada(n; L = sqrt(n / 2), semilla = 1)
        medidas = Float64[]
        for t in 1:250
            paso_vicsek!(b; ruido = η)
            t > 150 && push!(medidas, orden(b))
        end
        push!(ordenes, mean(medidas))
    end
    push!(curvas, "$n partículas" => ordenes)
    println(lpad(n, 3), " partículas: orden con ruido 0,8, 0,9 y 1: ", round.(ordenes[end-2:end], digits = 2),
            "   (1/√N = ", round(1 / sqrt(n), digits = 2), ")")
end
dibujar_curvas(curvas; x = ruidos, marcadores = true, xlabel = "ruido η", ylabel = "orden",
               titulo = "Vicsek con distintos tamaños")

#=
En la zona desordenada, el orden residual baja con el tamaño (como 1/√N: es el
módulo de la media de N direcciones al azar). Con un solo experimento por punto
las curvas son ruidosas; para estudiar la transición en serio hay que promediar
muchas semillas y sistemas mucho más grandes.
=#

# EJERCICIO: fija el ruido en 0,2 y cambia la DENSIDAD (el lado L con n = 100).
# Vicsek encontró otra transición: con pocas partículas por unidad de
# superficie, cada una tiene pocas vecinas y no hay orden.


## ═══ 9. LAS HORMIGAS POR DENTRO: FEROMONA Y PARÁMETROS ═══════════════════════════

#=
`colonia_hormigas` devuelve también la matriz de feromona final. Dibujamos cada
arista con un grosor proporcional a su feromona: la colonia "ha escrito" en el
entorno la ruta que ha encontrado.
=#

Random.seed!(3)                                   # las ciudades del tema
ciudades = [rand(50) rand(50)]
r = colonia_hormigas(ciudades; hormigas = 30, iteraciones = 300, ρ = 0.1)
τ = r.feromona
p = plot(aspect_ratio = :equal, legend = false, ticks = false, title = "Feromona final", size = (550, 550))
for i in 1:50, j in i+1:50
    τ[i, j] > 0.02 * maximum(τ) || continue
    plot!(p, ciudades[[i, j], 1], ciudades[[i, j], 2]; linewidth = 6 * τ[i, j] / maximum(τ), color = :darkorange)
end
scatter!(p, ciudades[:, 1], ciudades[:, 2]; color = :royalblue, markersize = 4)
juntar(p, dibujar_ruta_tsp(ciudades, r.ruta; etiquetas = false))

#=
¿Cómo influyen la evaporación ρ y el peso de la distancia β? Una pequeña
búsqueda en rejilla (la media de 3 semillas en cada caso; tarda unos segundos).
=#
for ρ in (0.02, 0.1, 0.5), β in (0.0, 1.0, 3.0, 5.0)
    longitudes = [colonia_hormigas(ciudades; hormigas = 20, iteraciones = 100, ρ, β, semilla = s).longitud for s in 1:3]
    println("ρ = ", rpad(ρ, 5), " β = ", rpad(β, 4), " longitud media = ", round(mean(longitudes), digits = 3))
end

#=
Sin la información de las distancias (β = 0) las hormigas apenas mejoran una
ruta al azar (una ruta al azar mide unos 27): la feromona sola no basta cuando
todas las rutas iniciales son malas. Con β alto, el algoritmo se parece a una
construcción voraz (ir siempre a la ciudad más cercana) con un poco de azar. La
evaporación, en cambio, apenas cambia el resultado con tan pocas iteraciones.
=#

# EJERCICIO: añade a cada ruta construida una búsqueda local 2-opt (invertir
# tramos mientras mejore, como `cambia_tour` del tema de Optimización) antes del
# depósito de feromona. ¿Llegas a la longitud del templado simulado (5,971)?


## ═══ 10. EL ENJAMBRE DE PARTÍCULAS: VECINDARIOS LOCALES Y GLOBALES ═══════════════════

#=
En `swarmFit`, cada partícula se fija en las `nNeighbor` más cercanas en un
anillo. Con un vecindario pequeño, la información de un buen punto se propaga
despacio por el enjambre (más exploración); con todas las partículas como
vecinas (vecindario GLOBAL), todas van enseguida hacia el mejor punto conocido
(más explotación, y más riesgo de quedarse en un mínimo local).
Lo comprobamos, con 20 semillas, en dos funciones muy distintas:
  * Rastrigin en 3 dimensiones: muchos mínimos locales (mínimo global 0).
  * Rosenbrock en 5 dimensiones: un solo valle, estrecho y curvado (mínimo 0),
    la función que comparaba los métodos de gradiente en el tema de Optimización.
=#

rastrigin_n(x) = 10 * length(x) + sum(xi^2 - 10cos(2π * xi) for xi in x)
rosenbrock_n(x) = sum(100 * (x[i+1] - x[i]^2)^2 + (1 - x[i])^2 for i in 1:length(x)-1)
problemas = ["Rastrigin 3D" => (u -> rastrigin_n(-5.12 .+ 10.24 .* u), 3),
             "Rosenbrock 5D" => (u -> rosenbrock_n(-2 .+ 4 .* u), 5)]
for (nombre, (f, dim)) in problemas, vecinos in (3, 30)
    valores = Float64[]
    for semilla in 1:20
        Random.seed!(semilla)
        push!(valores, swarmFit(f, dim; nParticle = 30, nIter = 300, nNeighbor = vecinos)[2])
    end
    println(rpad(nombre, 14), " vecindario de ", lpad(vecinos, 2), ": valor medio = ", round(mean(valores), digits = 3),
            "   llega a menos de 0,01 en ", count(<(0.01), valores), " de 20")
end

#=
En Rastrigin, el vecindario local llega al mínimo global en más semillas (el
global se queda alguna vez atrapado en un mínimo local); en Rosenbrock, sin
mínimos locales, gana el global, que avanza más deprisa por el valle. Es el
mismo dilema exploración-explotación de siempre, y no hay una opción mejor para
todos los problemas.
=#

# EJERCICIO: ¿cómo cambia el resultado con la inercia w (0,4; 0,72; 0,9)?


## ═══ 11. PERCOLACIÓN: EL TAMAÑO DEL GRUPO MAYOR ═════════════════════════════════

#=
El PARÁMETRO DE ORDEN de la percolación es la proporción de casillas que están
en el grupo mayor. Por debajo del umbral es casi 0 (grupos pequeños); por
encima, crece deprisa. Es la misma idea que el orden de Vicsek.
=#

"Proporción de casillas de la rejilla que pertenecen al grupo mayor."
function grupo_mayor(M)
    g = grupos(M)
    maximum(g) == 0 && return 0.0
    return maximum(count(==(k), g) for k in 1:maximum(g)) / length(M)
end

ps = 0.3:0.025:0.9
dibujar_curvas(["grupo mayor" => [mean(grupo_mayor(percolacion(60, p; semilla = s)) for s in 1:10) for p in ps],
                "casillas abiertas (p)" => collect(ps)]; x = ps, xlabel = "p", ylabel = "proporción de la rejilla",
               titulo = "Percolación: el grupo mayor")

#=
Por encima del umbral, casi todas las casillas abiertas están en el grupo mayor
(las dos curvas se juntan).
=#

# EJERCICIO: un INCENDIO FORESTAL. Cada casilla abierta es un árbol; se prende
# fuego a toda la fila de arriba y el fuego pasa de un árbol a sus vecinos en
# cada paso. Mide cuántos pasos tarda en apagarse el fuego en función de p.
# (Pista: es una búsqueda en anchura por niveles.) ¿Dónde tarda más?


## ═══ 12. PILA DE ARENA: EL TAMAÑO DEL SISTEMA CORTA LA LEY DE POTENCIAS ═════════════

#=
En una pila finita, las avalanchas no pueden ser mayores que la propia pila: la
ley de potencias se cumple hasta un tamaño máximo, que crece con la pila.
=#

function tamaños_avalancha(n; granos = 40_000, transitorio = 4n^2, semilla = 1)
    pila = pila_arena(n)
    rng = MersenneTwister(semilla)
    t = [grano!(pila; rng) for _ in 1:granos + transitorio]
    return filter(>(0), t[transitorio+1:end])
end

limites = [2^k for k in 0:14]
curvas_arena = []
for n in (10, 20, 40)
    aval = tamaños_avalancha(n)
    frec = [count(x -> limites[k] <= x < limites[k+1], aval) / (limites[k+1] - limites[k]) / length(aval)
            for k in 1:length(limites)-1]
    validos = findall(>(0), frec)
    push!(curvas_arena, "$n × $n" => (limites[validos], frec[validos]))
    println("$n × $n: la avalancha mayor tiene ", maximum(aval), " derrumbes")
end
p = plot(xscale = :log10, yscale = :log10, xlabel = "tamaño de la avalancha", ylabel = "frecuencia",
         title = "Pilas de distintos tamaños", titlefontsize = 11)
for (nombre, (x, y)) in curvas_arena
    plot!(p, x, y; label = nombre, marker = :circle, linewidth = 2)
end
p

# EJERCICIO: ¿cuántos granos de media hay por casilla en el estado crítico para
# cada tamaño? (El valor límite, para una pila infinita, es 2,125.)


## ═══ 13. REDES: FALLOS AL AZAR Y ATAQUES A LOS HUBS ═══════════════════════════════════

#=
¿Cuánto aguanta una red si se van eliminando nodos? Medimos el tamaño de la
COMPONENTE CONEXA mayor (la mayor parte de la red en la que todos pueden llegar
a todos) al quitar una proporción de nodos: al azar (FALLOS) o empezando por
los de más grado (ATAQUE). La componente se calcula con una búsqueda en anchura,
como `distancia_media` de la librería.
=#

"La red sin los nodos de `quitados`."
quitar(G, quitados) = (q = Set(quitados); Dict(v => [w for w in vs if !(w in q)] for (v, vs) in G if !(v in q)))

"Tamaño de la componente conexa mayor de `G`."
function componente_mayor(G)
    visto, mayor = Set{Int}(), 0
    for s in keys(G)
        s in visto && continue
        cola, tam = [s], 0
        push!(visto, s)
        while !isempty(cola)
            u = popfirst!(cola)
            tam += 1
            for w in G[u]
                w in visto || (push!(visto, w); push!(cola, w))
            end
        end
        mayor = max(mayor, tam)
    end
    return mayor
end

n_red = 1000
fracciones = 0.0:0.05:0.5
curvas_red = []
for (nombre, G) in ("aleatoria" => red_aleatoria(n_red, 4 / (n_red - 1)), "libre de escala" => red_libre_escala(n_red, 2))
    orden_ataque = sortperm(grados(G); rev = true)                       # de más a menos conectados
    orden_azar = randperm(MersenneTwister(1), n_red)
    push!(curvas_red, "$nombre, fallos" => [componente_mayor(quitar(G, orden_azar[1:round(Int, f * n_red)])) / n_red
                                            for f in fracciones])
    push!(curvas_red, "$nombre, ataque" => [componente_mayor(quitar(G, orden_ataque[1:round(Int, f * n_red)])) / n_red
                                            for f in fracciones])
end
for (nombre, valores) in curvas_red
    println(rpad(nombre, 26), "componente mayor tras quitar el 5 %, el 10 % y el 20 %: ",
            round.(valores[[2, 3, 5]], digits = 2))
end
dibujar_curvas(curvas_red; x = fracciones, marcadores = true, xlabel = "proporción de nodos eliminados",
               ylabel = "componente mayor / n", titulo = "Robustez de dos redes con grado medio 4")

#=
La red libre de escala aguanta algo MEJOR los fallos al azar (casi todos sus
nodos son poco importantes) y mucho PEOR los ataques: al quitar el 20 % de los
nodos más conectados, su componente mayor se queda en un 4 % de la red, mientras
que la aleatoria conserva unido el 65 %. Es el "talón de Aquiles" de Internet
del que hablaron Albert, Jeong y Barabási (Nature, 2000).
=#

# EJERCICIO: haz lo mismo con la red de mundo pequeño (red_mundo_pequeno(1000, 4, 0.1)).


## ═══ 14. VACUNAR A LOS AMIGOS: LA PARADOJA DE LA AMISTAD ════════════════════════════

#=
Tenemos vacunas para el 10 % de una red libre de escala. ¿A quién vacunamos?
  * AL AZAR: 100 nodos elegidos al azar.
  * A LOS HUBS: los 100 de más grado (pero eso exige conocer toda la red).
  * A UN AMIGO: se elige una persona al azar y se vacuna a uno de SUS contactos,
    también al azar. No hace falta conocer la red, y funciona porque, en
    promedio, nuestros amigos tienen más amigos que nosotros (S. Feld, 1991):
    un nodo con muchos vecinos es "el amigo" de muchos.
Un nodo vacunado es como un nodo eliminado de la red. Comparamos el tamaño medio
de la epidemia (β = 0,05, γ = 0,1, 20 semillas).
=#

G = red_libre_escala(1000, 3; semilla = 2)
rng = MersenneTwister(1)
amigos = Int[]
while length(amigos) < 100
    persona = rand(rng, 1:1000)
    amigo = rand(rng, G[persona])
    amigo in amigos || push!(amigos, amigo)
end
estrategias_vacuna = ["sin vacunas" => Int[], "al azar" => randperm(rng, 1000)[1:100],
                      "a un amigo" => amigos, "a los hubs" => sortperm(grados(G); rev = true)[1:100]]
for (nombre, vacunados) in estrategias_vacuna
    Gv = quitar(G, vacunados)
    enfermos = mean(sir(Gv; β = 0.05, γ = 0.1, iniciales = 5, pasos = 400, semilla = s)[end, 3] for s in 1:20)
    println(rpad(nombre, 12), "grado medio de los vacunados = ",
            rpad(isempty(vacunados) ? "-" : round(mean(grados(G)[vacunados]), digits = 1), 6),
            "  enfermos de media = ", round(enfermos, digits = 1))
end

# EJERCICIO: ¿cuántas vacunas al azar hacen falta para conseguir lo mismo que
# 100 vacunas "a un amigo"?


## ═══ 15. HOPFIELD: ESTADOS ESPURIOS ═══════════════════════════════════════════════

#=
Una red de Hopfield no solo tiene como atractores los patrones memorizados:
también sus INVERSOS (si p es un mínimo de la energía, −p también, porque
E(−x) = E(x)) y MEZCLAS de varios patrones. Partimos de 200 estados al azar y
vemos dónde acaban, con las cuatro letras del tema.
=#

letra(filas) = [filas[i][j] == '#' ? 1.0 : -1.0 for i in eachindex(filas), j in 1:length(filas[1])]
letras = Dict('A' => letra([".####.", "#....#", "#....#", "######", "#....#", "#....#", "#....#"]),
              'T' => letra(["######", "..##..", "..##..", "..##..", "..##..", "..##..", "..##.."]),
              'L' => letra(["#.....", "#.....", "#.....", "#.....", "#.....", "#.....", "######"]),
              'X' => letra(["#....#", ".#..#.", "..##..", "..##..", "..##..", ".#..#.", "#....#"]))
W = hopfield([vec(p) for p in values(letras)])

function nombre_atractor(x)
    for (c, p) in letras
        x == vec(p) && return string(c)
        x == -vec(p) && return "$c invertida"
    end
    return "espurio"
end
rng = MersenneTwister(3)
finales = [recordar(W, rand(rng, [-1.0, 1.0], 42); pasos = 10, semilla = k).estados[end] for k in 1:200]
nombres = nombre_atractor.(finales)
for nom in sort(unique(nombres))
    println(rpad(nom, 14), count(==(nom), nombres))
end
espurios = unique(finales[nombres .== "espurio"])
println("Estados espurios distintos: ", length(espurios))
isempty(espurios) || dibujar_imagenes([reshape(e, 7, 6) for e in espurios[1:min(8, end)]]; columnas = 8,
                                      color = cgrad([:white, :black]), titulo = "Algunos estados espurios")

# EJERCICIO: añade una quinta y una sexta letra (por ejemplo, O e I). ¿Siguen
# siendo estables todas? Las letras se parecen entre sí (comparten píxeles), y
# los patrones correlacionados se estorban más que los aleatorios.


## ═══ 16. ¿PUEDE UN PERCEPTRÓN APRENDER EL JUEGO DE LA VIDA? ═════════════════════════

#=
En el tema, una red 9 → 16 → 1 aprendía la regla de la vida a la perfección. ¿Y
una red SIN capa oculta (un perceptrón con salida sigmoide)? Su frontera de
decisión es un hiperplano: decide según una suma ponderada de las 9 casillas.
Pero la regla de la vida no es "lineal": una casilla muerta nace con 3 vecinas
y no con 2 ni con 4. Ningún hiperplano separa eso.
=#

regla_de_vida(v) = (s = sum(v) - v[5]; v[5] == 1 ? Float32(s == 2 || s == 3) : Float32(s == 3))
todas = Float32[(k >> b) & 1 for k in 0:511, b in 0:8]                 # los 512 vecindarios
y_todas = regla_de_vida.(eachrow(todas))
for capas in ([9, 1], [9, 4, 1], [9, 16, 1])
    Random.seed!(1)
    red = Network(capas, [fill(relu, length(capas) - 2); sigmoid])
    fit!(red, todas, y_todas; epochs = 300, batch_size = 32, optimizer = Adam(eta = 0.01), verbose = false)
    acierto = mean((predecir(red, todas) .> 0.5) .== (y_todas .> 0.5))
    println("red ", rpad(join(capas, " → "), 12), " acierto en los 512 vecindarios: ", round(acierto, digits = 3))
end

#=
El perceptrón no pasa de un acierto alto pero imperfecto (el que da acertar la
mayoría de los casos "fáciles"), y una sola casilla mal en cada paso basta para
que la evolución se separe enseguida de la verdadera. Con una capa oculta
pequeña ya basta.
=#

# EJERCICIO: aplica paso_local con el perceptrón y compara con paso_vida durante
# 20 pasos. ¿En qué paso aparece la primera diferencia?


## ═══ 17. AUTÓMATAS CELULARES NEURONALES: ¿PARA QUÉ SIRVE EL FONDO? ════════════════════

#=
En el tema se cargaba un autómata ya entrenado con un FONDO de 16 estados. Aquí
entrenamos dos autómatas más pequeños (2000 iteraciones, menos de un minuto cada
uno) para que crezca una cruz: uno con fondo y otro sin él (fondo = 0: cada
iteración parte siempre de la célula inicial). Después dejamos crecer los dos
mucho más tiempo que los 30-45 pasos con los que se han entrenado.
=#

cruz = figura_nca(:cruz)
error_cruz(S) = sum((S[:, :, 1] .- cruz) .^ 2) / length(cruz)
con_fondo = entrenar_nca(cruz; iteraciones = 2000, fondo = 16, cada = 500)
sin_fondo = entrenar_nca(cruz; iteraciones = 2000, fondo = 0, cada = 500)
for (nombre, r) in ("con fondo" => con_fondo, "sin fondo" => sin_fondo)
    estados_nca = crecer(r.nca, semilla_nca(r.nca), 300)
    println(rpad(nombre, 10), "error tras 40, 100 y 300 pasos: ",
            [round(error_cruz(estados_nca[t + 1]), sigdigits = 3) for t in (40, 100, 300)])
end
e_con = crecer(con_fondo.nca, semilla_nca(con_fondo.nca), 300)
e_sin = crecer(sin_fondo.nca, semilla_nca(sin_fondo.nca), 300)
juntar(dibujar_nca(e_con[41]; titulo = "con fondo, paso 40"), dibujar_nca(e_con[301]; titulo = "con fondo, paso 300"),
       dibujar_nca(e_sin[41]; titulo = "sin fondo, paso 40"), dibujar_nca(e_sin[301]; titulo = "sin fondo, paso 300"))

#=
Sin fondo, el autómata aprende muy bien a llegar a la cruz en unos 40 pasos (es
lo único que se le ha pedido), pero nadie le ha enseñado a PARAR: después sigue
cambiando y los valores crecen sin control. Con fondo, crece algo peor en
el mismo número de iteraciones, pero la figura se mantiene mucho mejor. (Con
más iteraciones, como en el autómata del tema, se consiguen las dos cosas.)
=#

# EJERCICIO: entrena con la figura :anillo. Fíjate en que la célula inicial está
# en el CENTRO del anillo, que debe quedar vacío: ¿lo consigue? (Con pocas
# iteraciones, lo más probable es que todo muera: la red tiene que aprender a
# crecer desde dentro y a vaciar después el centro.)

# EJERCICIO: dibuja tu propia figura de 16 × 16 (una matriz de 0 y 1) y entrena
# un autómata con ella. Guárdalo con guardar_nca y anímalo con animar_nca.


## ═══ 18. PROPUESTAS ═══════════════════════════════════════════════════════════

#=
1. TRÁFICO DE NAGEL-SCHRECKENBERG. Generaliza la regla 184: cada coche tiene una
   velocidad entre 0 y 5; en cada paso acelera en 1 (si puede), frena hasta no
   chocar con el de delante y, con probabilidad p, frena 1 más al azar. Dibuja
   la evolución con dibujar_automata (1 = hay coche) y el diagrama fundamental.
   ¿Aparecen atascos fantasma con densidades en que la regla 184 circulaba?

2. SINCRONIZACIÓN DE LUCIÉRNAGAS. Cada luciérnaga es un oscilador con una fase
   entre 0 y 1 que avanza a velocidad constante; al llegar a 1 destella y vuelve
   a 0, y sus vecinas adelantan un poco su fase (modelo de Mirollo y Strogatz,
   1990). En una rejilla o una red de mundo pequeño, ¿acaban destellando todas
   a la vez?

3. CONSTRUIR CON ESTIGMERGIA. Termitas en una rejilla con astillas: cada termita
   camina al azar; si encuentra una astilla y no lleva ninguna, la coge; si
   lleva una y encuentra otra, deja la suya al lado (Resnick, 1994). ¿Se forman
   montones? ¿Cuántos quedan al final?

4. EPIDEMIA CON MOVILIDAD. Combina Schelling y SIR: agentes que se mueven por
   una rejilla y se contagian al coincidir con un vecino infectado. Compara una
   población quieta y una que se mueve mucho. (Es el proyecto de epidemias de
   Julia/Proyectos.)

5. EL JUEGO DE LA VIDA ES TURING-COMPLETO. Busca en internet los patrones de
   una puerta lógica AND hecha con planeadores (por ejemplo, en LifeWiki),
   cópialos con `patron` y compruébalo con paso_vida.

6. RESERVORIO CON UN AUTÓMATA. Usa la regla 90 o la 110 como reservorio: la
   entrada (una secuencia de bits) se escribe en unas pocas células en cada
   paso y una regresión logística (de ML.jl) lee la fila entera para predecir,
   por ejemplo, el XOR de los dos últimos bits de entrada. ¿Qué regla funciona
   mejor como reservorio?
=#
