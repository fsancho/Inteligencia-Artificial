#============================================================================

Ejemplos_SMA.jl — Sistemas multiagente: teoría de juegos y coaliciones

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `SMA.jl`, con:
  * juegos en forma normal de dos jugadores (`juego_normal`, `mostrar_juego`) y los
    clásicos: dilema del prisionero, halcón y paloma, batalla de los sexos,
    coordinación, piedra-papel-tijera y cara o cruz;
  * soluciones: mejores respuestas, dominancia y eliminación iterada, equilibrios
    de Nash puros y mixtos (enumeración de soportes), óptimos de Pareto, el valor
    de un juego de suma cero y la dinámica de replicadores;
  * el dilema del prisionero iterado: estrategias, partidas, torneos de Axelrod
    (con ruido) y la evolución de una población de estrategias;
  * el valor de Shapley de un juego de coalición.
Las organizaciones (jerarquías, mercados, normas) se tratan en el tema; aquí, una
ley social (sección 8).
Los dibujos usan `Vis.jl` (que la librería ya carga). La otra mirada a los sistemas
de muchos agentes, la de la EMERGENCIA (Schelling, el juego de la vida, el modelo
del votante, bandadas...), está en el tema siguiente, con su librería `Complejos.jl`
y sus ejemplos en ../Sistemas_Complejos/Ejemplos_Complejos.jl.

Este fichero COMPLEMENTA el tema (no repite sus ejemplos): más juegos, cómo
pueden APRENDER a jugar unos agentes que no conocen la teoría, estrategias propias
para el torneo y poder de voto.

ÍNDICE
  0. Preparación
  1. Un duopolio: competir con cantidades
  2. La caza del ciervo: ¿seguridad o confianza?
  3. Halcón, paloma y burgués
  4. Aprender a jugar: el juego ficticio
  5. Piedra, papel, tijera, lagarto, Spock
  6. Tus estrategias en el torneo, y cuánto ruido aguanta cada una
  7. El poder de un partido: el índice de Shapley-Shubik
  8. Una ley social: circular por la derecha
  9. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/SMA.jl")       # sistemas multiagente (carga Vis.jl y Plots)
using Random


## ═══ 1. UN DUOPOLIO: COMPETIR CON CANTIDADES ════════════════════════════════

#=
Dos empresas fabrican el mismo producto y eligen a la vez cuánto producir,
q1 y q2 (de 0 a 6 unidades). El precio de mercado baja cuanto más se produce,
    precio = 12 - (q1 + q2)
y producir no cuesta nada (para simplificar). El beneficio de cada empresa es
su cantidad por el precio. Es el modelo de Cournot (1838), uno de los primeros
análisis de un equilibrio en economía, más de un siglo antes de Nash.

Un juego de 7 × 7 acciones: lo construimos con dos comprensiones de matrices.
=#

cantidades = 0:6
A = [q1 * max(12 - q1 - q2, 0) for q1 in cantidades, q2 in cantidades]    # beneficio de la empresa 1
B = [q2 * max(12 - q1 - q2, 0) for q1 in cantidades, q2 in cantidades]    # beneficio de la empresa 2
cournot = juego_normal(collect(cantidades), collect(cantidades), A, B; nombre = "Duopolio de Cournot")
mostrar_juego(cournot)

println("\nEquilibrios de Nash: ", equilibrios_puros(cournot))
println("¿Es (4, 4) óptimo de Pareto? ", (4, 4) in pareto_optimos(cournot))
println("¿Y (3, 3)?                    ", (3, 3) in pareto_optimos(cournot))
println("Beneficios en (4, 4): ", pagos(cournot, 4, 4), "   en (3, 3): ", pagos(cournot, 3, 3))

#=
Como las cantidades son enteras, hay tres equilibrios: el simétrico (4, 4) y
dos asimétricos, (5, 3) y (3, 5). En el simétrico, cada empresa gana 16. Si se repartieran el
mercado como un monopolio (3 cada una), ganarían 18 cada una... pero entonces a
cada una le convendría producir 4: es OTRO dilema del prisionero. Por eso los
acuerdos entre empresas para limitar la producción (los cárteles) son ilegales
y, además, inestables.

La eliminación iterada de acciones dominadas reduce mucho el juego:
=#
reducido = eliminar_dominadas(cournot; traza = true)
mostrar_juego(reducido)

# EJERCICIO: ¿qué ocurre con tres empresas? (necesitarías un juego de 3
# jugadores, que la librería no tiene: calcula las mejores respuestas a mano
# con un bucle, para q3 fijo).


## ═══ 2. LA CAZA DEL CIERVO: ¿SEGURIDAD O CONFIANZA? ═══════════════════════════

#=
Dos cazadores pueden cazar juntos un ciervo (que solo se caza entre los dos y da
4 a cada uno) o, cada uno por su cuenta, una liebre (que da 3 seguro). Es la
historia de Rousseau (1755) sobre el origen de la cooperación social.
Hay dos equilibrios puros: (ciervo, ciervo), el mejor para los dos, y
(liebre, liebre), el SEGURO. ¿Cuál se alcanzará?
=#

ciervo = juego_normal([:ciervo, :liebre], [:ciervo, :liebre], [(4, 4) (0, 3); (3, 0) (3, 3)]; nombre = "Caza del ciervo")
mostrar_juego(ciervo)
for (x, y, u) in nash_mixto(ciervo)
    println("x = ", round.(x, digits = 3), "   y = ", round.(y, digits = 3), "   pagos = ", round.(u, digits = 3))
end

#=
El equilibrio mixto (ciervo con probabilidad 3/4) es el UMBRAL entre los dos
puros. En una población que evoluciona según la dinámica de replicadores, si al
principio hay más de un 75 % de cazadores de ciervos, acaban todos cazando
ciervos; si hay menos, todos cazan liebres. La CONFIANZA inicial lo decide.
=#
curvas = ["empieza con $(round(Int, 100p)) % de ciervos" => replicadores(ciervo, [p, 1 - p]; generaciones = 60)[:, 1]
          for p in [0.6, 0.7, 0.74, 0.76, 0.8, 0.9]]
dibujar_curvas(curvas; x = 0:60, xlabel = "generación", ylabel = "proporción que caza ciervos",
               umbral = 0.75, titulo = "La caza del ciervo: el umbral de la confianza")

# EJERCICIO: si la liebre da 2 en vez de 3, ¿dónde queda el umbral? Compruébalo
# con nash_mixto y con replicadores.


## ═══ 3. HALCÓN, PALOMA Y BURGUÉS ═════════════════════════════════════════════

#=
Maynard Smith añadió a halcón y paloma una tercera conducta, el BURGUÉS: pelea
(halcón) si el recurso es suyo y cede (paloma) si es del otro. En cada encuentro
cada uno es el propietario con probabilidad 1/2, así que sus pagos esperados
son medias de los de halcón y paloma. Con V = 4 y C = 6:

                 halcón            paloma            burgués
    halcón     (V - C)/2 = -1       V = 4         (3V - C)/4 = 1.5
    paloma          0              V/2 = 2           V/4 = 1
    burgués    (V - C)/4 = -0.5    3V/4 = 3          V/2 = 2

Es un juego simétrico: la matriz del jugador 2 es la traspuesta.
=#

V, C = 4, 6
Ahpb = [(V - C) / 2   V         (3V - C) / 4;
        0             V / 2     V / 4;
        (V - C) / 4   3V / 4    V / 2]
hpb = juego_normal([:halcon, :paloma, :burgues], [:halcon, :paloma, :burgues], Ahpb, permutedims(Ahpb);
                   nombre = "Halcón, paloma y burgués")
mostrar_juego(hpb)
println("Equilibrios puros: ", equilibrios_puros(hpb))

h = replicadores(hpb, [0.6, 0.35, 0.05]; generaciones = 500)
println("Proporciones finales (halcón, paloma, burgués): ", round.(h[end, :], digits = 3))
dibujar_curvas(["halcón" => h[:, 1], "paloma" => h[:, 2], "burgués" => h[:, 3]]; x = 0:500,
               xlabel = "generación", ylabel = "proporción", titulo = "Una convención de propiedad se impone")

#=
Al principio los burgueses apenas crecen: mientras halcones y palomas están
cerca de su equilibrio (2/3 de halcones), al burgués le va igual que a la media.
Pero cuantos más burgueses hay, mejor les va (entre ellos nunca pelean), y
aunque al principio solo haya un 5 %, acaban imponiéndose: una
CONVENCIÓN arbitraria ("el que llegó primero se queda el recurso") evita las
peleas costosas y es estable. Es una explicación evolutiva del respeto a la
propiedad en muchas especies territoriales.
=#

# EJERCICIO: añade un "anti-burgués" (pelea si NO es suyo y cede si lo es).
# ¿También puede imponerse? (Spoiler: sí; las dos convenciones son estables.)


## ═══ 4. APRENDER A JUGAR: EL JUEGO FICTICIO ══════════════════════════════════

#=
Los equilibrios de Nash suponen jugadores que conocen el juego y razonan
perfectamente. ¿Pueden LLEGAR a un equilibrio unos agentes que simplemente
aprenden de la experiencia? El JUEGO FICTICIO (Brown, 1951) es el algoritmo de
aprendizaje multiagente más sencillo: cada jugador supone que el otro juega al
azar con las FRECUENCIAS que ha observado hasta ahora, y responde con su mejor
respuesta a esa estrategia mixta.

Se sabe que, en los juegos de suma cero (Robinson, 1951) y en los de 2 × 2,
las frecuencias de las jugadas convergen a un equilibrio de Nash.
=#

"Juego ficticio: devuelve la historia de las frecuencias de las acciones de cada jugador."
function juego_ficticio(j::JuegoNormal, rondas; inicio1 = 1, inicio2 = 1)
    m, n = size(j.A)
    cuenta1, cuenta2 = zeros(m), zeros(n)
    cuenta1[inicio1] += 1                                   # la primera jugada de cada uno
    cuenta2[inicio2] += 1
    frec1, frec2 = zeros(rondas, m), zeros(rondas, n)
    for t in 1:rondas
        x, y = cuenta1 ./ sum(cuenta1), cuenta2 ./ sum(cuenta2)
        a = argmax(j.A * y)                                 # mejor respuesta del 1 a las frecuencias del 2
        b = argmax(j.B' * x)                                # mejor respuesta del 2 a las frecuencias del 1
        cuenta1[a] += 1
        cuenta2[b] += 1
        frec1[t, :], frec2[t, :] = cuenta1 ./ sum(cuenta1), cuenta2 ./ sum(cuenta2)
    end
    return frec1, frec2
end

ppt = piedra_papel_tijera()
f1, _ = juego_ficticio(ppt, 3000)
println("Frecuencias del jugador 1 tras 3000 rondas: ", round.(f1[end, :], digits = 3))
dibujar_curvas(["piedra" => f1[:, 1], "papel" => f1[:, 2], "tijera" => f1[:, 3]]; escala_log_x = true,
               umbral = 1/3, xlabel = "ronda", ylabel = "frecuencia", titulo = "Juego ficticio en piedra-papel-tijera")

#=
Las JUGADAS van en ciclos cada vez más largos (piedra, piedra, ..., papel,
papel, ..., tijera...), pero las FRECUENCIAS se acercan a 1/3: el equilibrio
mixto aparece como promedio, aunque nadie sortee nada. En la batalla de los
sexos, en cambio, los jugadores acaban coordinándose en uno de los equilibrios
puros, según cómo empiecen:
=#
for (i1, i2) in [(1, 1), (2, 2), (1, 2)]
    g1, g2 = juego_ficticio(batalla_sexos(), 200; inicio1 = i1, inicio2 = i2)
    println("empiezan con ", (i1, i2), " → frecuencias finales: ", round.(g1[end, :], digits = 2), "  ", round.(g2[end, :], digits = 2))
end

# EJERCICIO: aplica el juego ficticio a cara o cruz y al dilema del prisionero.
# ¿Llega en los dos al equilibrio de Nash? ¿Hay algún juego en el que no converja?
# (Busca el juego de Shapley, 1964.)


## ═══ 5. PIEDRA, PAPEL, TIJERA, LAGARTO, SPOCK ════════════════════════════════

#=
Una versión con cinco acciones: cada una gana a dos y pierde contra otras dos
(tijera corta papel, papel tapa piedra, piedra aplasta lagarto, lagarto envenena
a Spock, Spock rompe tijera, tijera decapita lagarto, lagarto devora papel,
papel desautoriza a Spock, Spock vaporiza piedra y piedra aplasta tijera).
=#

acciones5 = [:piedra, :papel, :tijera, :lagarto, :spock]
gana = Dict(:piedra => [:tijera, :lagarto], :papel => [:piedra, :spock], :tijera => [:papel, :lagarto],
            :lagarto => [:papel, :spock], :spock => [:tijera, :piedra])
# A5[i, j] = +1 si la acción i (del jugador 1) gana a la j, -1 si pierde, 0 si empatan
A5 = [b in gana[a] ? 1 : (a in gana[b] ? -1 : 0) for a in acciones5, b in acciones5]
rpsls = juego_normal(acciones5, acciones5, A5; nombre = "Piedra, papel, tijera, lagarto, Spock")
mostrar_juego(rpsls)
println(valor_suma_cero(rpsls))

#=
Ahora un piedra-papel-tijera DESEQUILIBRADO: ganar con piedra vale 2 puntos.
¿Conviene jugar más piedra? El equilibrio dice algo contraintuitivo: se juega
MENOS piedra que en el juego normal (1/4) y MÁS papel (1/2), lo que gana a la
piedra. El valor sigue siendo 0, porque el juego sigue siendo simétrico.
=#
desequilibrado = juego_normal([:piedra, :papel, :tijera], [:piedra, :papel, :tijera],
                              [0 -1 2; 1 0 -1; -2 1 0]; nombre = "Piedra vale doble")
r = valor_suma_cero(desequilibrado)
println("valor = ", round(r.valor, digits = 3), "   jugador 1: ", round.(r.x, digits = 3))

# EJERCICIO: ¿por qué juega el equilibrio MENOS piedra de lo que intuirías?
# Pista: principio de indiferencia; la estrategia de cada uno la fijan los pagos
# del OTRO.


## ═══ 6. TUS ESTRATEGIAS EN EL TORNEO, Y CUÁNTO RUIDO AGUANTA CADA UNA ══════════

#=
Una estrategia es una función (mis_jugadas, sus_jugadas, rng) -> :C o :D.
Dos estrategias clásicas que no están en la librería:
  * TOMA Y DACA CON DOS (tit for two tats): solo se venga tras DOS traiciones
    seguidas. Era una de las enviadas al segundo torneo de Axelrod... y la que
    habría ganado el primero si la hubieran presentado.
  * DETECTIVE: empieza C, D, C, C para "tantear" al rival; si este se vengó
    alguna vez, juega toma y daca; si no, lo explota traicionando siempre.
=#

toma_y_daca_con_dos(mias, suyas, rng) = length(suyas) >= 2 && suyas[end] == :D && suyas[end-1] == :D ? :D : :C

function detective(mias, suyas, rng)
    k = length(mias)
    k < 4 && return [:C, :D, :C, :C][k+1]                  # las cuatro jugadas de tanteo
    return :D in suyas[1:4] ? toma_y_daca(mias, suyas, rng) : :D
end

estrategias = ["siempre coopera" => siempre_coopera, "siempre traiciona" => siempre_traiciona,
               "toma y daca" => toma_y_daca, "rencorosa" => rencorosa,
               "toma y daca generosa" => toma_y_daca_generosa, "pavlov" => pavlov, "al azar" => al_azar,
               "toma y daca con dos" => toma_y_daca_con_dos, "detective" => detective]
for (k, r) in enumerate(torneo_axelrod(estrategias).clasificacion)
    println(k, ". ", rpad(r.estrategia, 22), round(r.puntos, digits = 1))
end

#=
Con las dos recién llegadas, toma y daca recupera el primer puesto, por delante
de la rencorosa (que ganaba el torneo del tema): el detective intenta explotar
a sus rivales con su traición de tanteo, y la rencorosa, que no perdona, se pasa
el resto de la partida traicionándolo. Otra vez, el ganador depende de QUIÉN
MÁS juega.
=#

#=
¿Cómo afecta el ruido a cada una? Repetimos el torneo con niveles de ruido
crecientes y dibujamos los puntos medios de algunas estrategias.
=#
ruidos = 0:0.02:0.2
elegidas = ["toma y daca", "toma y daca generosa", "pavlov", "rencorosa", "siempre traiciona", "toma y daca con dos"]
puntos = Dict(e => Float64[] for e in elegidas)
for ruido in ruidos
    clasif = torneo_axelrod(estrategias; ruido).clasificacion
    for e in elegidas
        push!(puntos[e], only(r.puntos for r in clasif if r.estrategia == e))
    end
end
dibujar_curvas([e => puntos[e] for e in elegidas]; x = ruidos, marcadores = true,
               xlabel = "ruido (probabilidad de error)", ylabel = "puntos medios por partida",
               titulo = "¿Cuánto ruido aguanta cada estrategia?")

#=
Sin ruido mandan las amables; con un poco de ruido, toma y daca y la rencorosa
se hunden (ecos de represalias, rencores para siempre). Con mucho ruido, todas
se parecen a jugar al azar y las que más traicionan (siempre traiciona, la
rencorosa) quedan arriba: la cooperación necesita que los errores sean raros.
=#

# EJERCICIO: inventa una estrategia que quede por delante de toma y daca en el
# torneo SIN ruido, y comprueba si también lo hace con ruido 0.05. ¿Y en la
# evolución de la población (evolucion_poblacion)?


## ═══ 7. EL PODER DE UN PARTIDO: EL ÍNDICE DE SHAPLEY-SHUBIK ═════════════════════

#=
Un parlamento de 100 escaños necesita 51 votos para aprobar una ley. Una
coalición "vale" 1 si suma la mayoría y 0 si no. El valor de Shapley de cada
partido en este juego es el ÍNDICE DE SHAPLEY-SHUBIK (1954): la probabilidad de
que sea el partido DECISIVO (el que, al unirse, da la mayoría) si los partidos se
fueran uniendo en un orden al azar. Mide el PODER, que no es proporcional a los
escaños.
=#

function poder(escanos; mayoria = 51)
    v(S) = sum(escanos[p] for p in S; init = 0) >= mayoria ? 1.0 : 0.0
    φ = valor_shapley(collect(keys(escanos)), v)
    for p in sort(collect(keys(escanos)); by = p -> -escanos[p])
        println("   ", rpad(p, 4), lpad(escanos[p], 3), " escaños   poder = ", round(φ[p], digits = 3))
    end
end

println("Tres partidos, cualquier pareja suma mayoría:")
poder(Dict(:A => 45, :B => 40, :C => 15))
println("A casi tiene mayoría:")
poder(Dict(:A => 50, :B => 30, :C => 20))
println("Cuatro partidos:")
poder(Dict(:A => 40, :B => 30, :C => 20, :D => 10))

#=
Con 45, 40 y 15 escaños, los tres tienen el mismo poder: cualquier pareja forma
mayoría. El partido pequeño es tan decisivo como el grande.
=#

# EJERCICIO: busca el reparto de escaños de un parlamento real y calcula el
# poder de cada grupo. (Con más de 8 o 9 partidos, n! órdenes son demasiados:
# estima el valor de Shapley con órdenes al azar.)


## ═══ 8. UNA LEY SOCIAL: CIRCULAR POR LA DERECHA ═════════════════════════════════

#=
En el tema (Organizaciones) vimos que una NORMA puede coordinar a muchos agentes
sin ningún mensaje. Lo comprobamos con robots en un pasillo circular de dos
carriles, la mitad en un sentido y la otra mitad en el otro. En cada paso, cada
robot intenta avanzar una casilla por su carril:
  - si la casilla está libre, avanza;
  - si hay un robot que va en su MISMO sentido, espera;
  - si hay uno que viene DE FRENTE, es un encuentro: los dos tendrían que negociar
    quién se aparta. Aquí, el robot intenta cambiarse al otro carril (si está
    libre) y, si no, espera.
Sin norma, cada robot elige su carril al azar. Con la norma "circula por tu
derecha", el carril lo fija el sentido de la marcha. Un infractor circula siempre
por la izquierda, y no se aparta.
=#

function pasillo(n_robots; largo = 40, norma = true, infractores = 0, pasos = 200, semilla = 1)
    rng = MersenneTwister(semilla)
    sentido = [isodd(r) ? 1 : -1 for r in 1:n_robots]
    carril_de_la_norma(r) = sentido[r] == 1 ? 1 : 2          # la derecha, según el sentido
    obedece(r) = norma && r > infractores                    # los primeros robots pueden ser infractores
    terco(r) = norma && r <= infractores                     # el infractor va siempre por la izquierda
    # Posiciones iniciales: casillas (x, carril) distintas
    casillas = shuffle(rng, [(x, c) for x in 1:largo for c in 1:2])
    pos = Dict{Int, Tuple{Int, Int}}()
    for r in 1:n_robots
        x = casillas[r][1]
        c = obedece(r) ? carril_de_la_norma(r) : terco(r) ? 3 - carril_de_la_norma(r) : rand(rng, 1:2)
        # Si la casilla del carril elegido está ocupada, se busca otra x libre en ese carril
        while (x, c) in values(pos)
            x = mod1(x + 1, largo)
        end
        pos[r] = (x, c)
    end
    ocupante(x, c) = findfirst(r -> pos[r] == (x, c), 1:n_robots)
    encuentros = zeros(Int, n_robots)
    avance = zeros(Int, n_robots)
    for _ in 1:pasos, r in shuffle(rng, 1:n_robots)
        x, c = pos[r]
        delante = mod1(x + sentido[r], largo)
        otro = ocupante(delante, c)
        if otro === nothing                                  # libre: avanza
            pos[r] = (delante, c)
            avance[r] += 1
        elseif sentido[otro] != sentido[r]                   # de frente: encuentro
            encuentros[r] += 1
            encuentros[otro] += 1
            otro_carril = 3 - c
            if ocupante(x, otro_carril) === nothing && !obedece(r) && !terco(r)   # quien sigue una regla no la abandona
                pos[r] = (x, otro_carril)
            end
        end                                                  # mismo sentido: espera
    end
    return (encuentros = encuentros, avance = avance)
end

for (nombre, opciones) in ["sin norma" => (norma = false,), "con la norma" => (norma = true,),
                           "con la norma y 1 infractor" => (norma = true, infractores = 1)]
    rs = [pasillo(20; semilla = s, opciones...) for s in 1:20]
    encuentros = sum(sum(r.encuentros) for r in rs) / 20 / 2          # cada encuentro implica a dos robots
    avance = sum(sum(r.avance) for r in rs) / 20 / 20
    println(rpad(nombre, 28), "encuentros por simulación: ", rpad(round(encuentros, digits = 1), 8),
            "avance medio por robot: ", round(avance, digits = 1))
    if haskey(opciones, :infractores)
        println(" "^28, "el infractor avanza ", round(sum(r.avance[1] for r in rs) / 20, digits = 1),
                " casillas; los demás, ", round(sum(sum(r.avance[2:end]) for r in rs) / 20 / 19, digits = 1))
    end
end

#=
Con la norma no hay ningún encuentro de frente, y todos avanzan el doble, sin un
solo mensaje. Y el infractor es el primero en salir perdiendo: casi no avanza (y,
de paso, atasca el pasillo a todos). Si los demás cumplen la norma, a cada robot
le conviene cumplirla: es un equilibrio de Nash del juego de coordinación, como
la estrategia "burgués" de la sección 3, que también es una convención.
=#

# EJERCICIO: un infractor menos terco: circula por la izquierda, pero tras un
# encuentro se aparta (si el otro carril está libre) y vuelve a la izquierda en
# cuanto puede. ¿Cuánto avanza él? ¿Y los demás? ¿Le conviene la norma?
#
# EJERCICIO: la norma tiene un coste: un robot nunca puede usar el otro carril para
# adelantar a uno más lento del mismo sentido. Da a cada robot una velocidad
# (avanza en cada paso con probabilidad v) y compara el avance con una norma
# más flexible: "por la derecha, salvo para adelantar si el otro carril está libre".


## ═══ 9. PROPUESTAS ═══════════════════════════════════════════════════════════

#=
1. JUEGOS DE n JUGADORES. Generaliza JuegoNormal a n jugadores (los pagos, una
   función de la tupla de acciones) y equilibrios_puros. Aplícalo a una versión
   pequeña del "bar El Farol" (Arthur, 1994): 5 personas deciden si ir a un bar
   que solo es divertido si van como mucho 3. ¿Cuántos equilibrios hay?

2. MINORÍAS QUE COOPERAN. En el dilema iterado espacial (Nowak y May, 1992), cada
   agente de una rejilla juega con sus vecinos y adopta la estrategia del vecino
   que más ha ganado. Programa ese modelo con siempre_coopera y
   siempre_traiciona: ¿sobreviven grupos de cooperadores? Es un puente entre los
   dos temas: teoría de juegos en una simulación de muchos agentes como las del
   tema siguiente (dibuja la rejilla con dibujar_votante de Complejos.jl).

3. Q-LEARNING CON DOS AGENTES. Haz que dos agentes aprendan a jugar el dilema
   iterado con q_learning (del tema de Procesos de Decisión de Markov), con
   estado = las jugadas de la ronda anterior. Cada agente es parte del entorno
   del otro: ¿aprenden a cooperar? ¿Y si uno juega toma y daca fijo?

4. SUBASTAS COMO JUEGOS. Con dos pujadores y valores discretos, construye el
   juego en forma normal de una subasta de primer precio y de una de segundo
   precio, y comprueba que en la de segundo precio pujar el valor verdadero
   nunca da menos que otra puja (es DÉBILMENTE dominante; `dominada` solo
   detecta la dominancia estricta, así que tendrás que escribir la comprobación).
=#
