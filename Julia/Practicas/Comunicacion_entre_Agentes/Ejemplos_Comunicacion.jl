#============================================================================

Ejemplos_Comunicacion.jl — Comunicación entre agentes

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `Comunicacion.jl`, con:
  * mensajes con performativa (actos de habla): `Mensaje`, `PERFORMATIVAS`;
  * una red simulada por instantes, con latencia, pérdidas y agentes caídos:
    `Red`, `enviar!`, `entregar!`, `mostrar_conversacion`;
  * protocolos como autómatas: `Protocolo`, `FIPA_REQUEST`, `CONTRACT_NET`,
    `verificar`, `verificar_red` y `dibujar_protocolo`;
  * reparto de tareas: `tareas_al_azar`, `coste_ruta`, `coste_insercion`,
    `asignar_aleatorio`, `asignar_voraz`, `contract_net`, `dibujar_reparto`;
  * subastas: `subasta_sobre_cerrado`, `subasta_inglesa`, `subasta_holandesa`,
    `puja_veraz`, `puja_sombreada`, `ingreso_esperado`;
  * consenso: `consenso_promedio`.
La librería carga también `Vis.jl` (dibujar_curvas, juntar...).

Estos ejemplos COMPLEMENTAN los del tema (Temas/Comunicacion_entre_Agentes):
allí están los casos básicos; aquí, variaciones y experimentos.

ÍNDICE
  0. Preparación
  1. Un protocolo nuevo: FIPA-Query
  2. Agentes que esperan, reintentan... y duplican
  3. Los dos generales: el precio de la seguridad
  4. Contract Net: ¿cuántos mensajes cuesta coordinar?
  5. Contract Net es voraz: el orden de las tareas y la renegociación
  6. Un robot que miente en Contract Net
  7. Subastas: el precio de reserva del vendedor
  8. Consenso: la forma de la red y la velocidad
  9. Contract Net con prisa: subastas en paralelo y duplicados
 10. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Comunicacion.jl")     # comunicación (carga también Vis.jl y Plots)
using Random
using LinearAlgebra                         # eigvals, en la sección 8


## ═══ 1. UN PROTOCOLO NUEVO: FIPA-QUERY ════════════════════════════════════

#=
Un protocolo es un autómata: estados, transiciones etiquetadas con
performativas, el rol que dice cada una y los estados finales. Definir uno
nuevo es escribir esas cuatro cosas.

En FIPA-Query, el iniciador pregunta si algo es cierto (query_if) o qué objetos
cumplen una condición (query_ref). El participante puede no entender, negarse
o aceptar; si acepta, responde con la información (inform) o dice que no ha
podido obtenerla (failure). En FIPA, el `agree` es opcional: el participante
puede responder directamente con el `inform`. Eso son dos caminos distintos
hasta el estado `respondido`.
=#

FIPA_QUERY = Protocolo(:fipa_query, :inicio,
    Dict((:inicio, :query_if) => :preguntado, (:inicio, :query_ref) => :preguntado,
         (:preguntado, :not_understood) => :incomprendido, (:preguntado, :refuse) => :rechazado,
         (:preguntado, :agree) => :aceptado,
         (:preguntado, :inform) => :respondido,                 # respuesta directa, sin agree
         (:aceptado, :inform) => :respondido, (:aceptado, :failure) => :fallido),
    Dict(:query_if => :iniciador, :query_ref => :iniciador, :not_understood => :participante,
         :refuse => :participante, :agree => :participante, :inform => :participante,
         :failure => :participante),
    Set([:incomprendido, :rechazado, :respondido, :fallido]))

dibujar_protocolo(FIPA_QUERY; titulo = "FIPA-Query")

# Algunas conversaciones
for c in [[Mensaje(:query_if, :ana, :bot, "llueve"), Mensaje(:inform, :bot, :ana, "no")],
          [Mensaje(:query_ref, :ana, :bot, "hora"), Mensaje(:agree, :bot, :ana), Mensaje(:inform, :bot, :ana, "12:00")],
          [Mensaje(:query_ref, :ana, :bot, "hora"), Mensaje(:agree, :bot, :ana)],
          [Mensaje(:query_if, :ana, :bot, "llueve"), Mensaje(:failure, :bot, :ana)]]
    println(rpad(join([m.performativa for m in c], " → "), 35), verificar(FIPA_QUERY, c))
end
# La última es una violación: en este protocolo, `failure` solo puede llegar
# tras un `agree` (quien no aceptó la pregunta no puede haber fallado al responderla).

# EJERCICIO: el protocolo FIPA-Request de la librería no permite responder con
# `inform` sin un `agree` previo. Escribe una versión que lo permita, como
# FIPA-Query, y comprueba que la conversación desordenada del tema (request,
# inform, agree) sigue siendo una violación. ¿Por qué?
#
# EJERCICIO: dibuja `CONTRACT_NET` y escribe una variante con una fase de
# "aclaración": tras el cfp, el contratista puede preguntar (query_ref) y el
# gestor responder (inform) antes de que llegue la propuesta.


## ═══ 2. AGENTES QUE ESPERAN, REINTENTAN... Y DUPLICAN ═══════════════════════

#=
Para no esperar para siempre una respuesta perdida, el cliente pone un PLAZO:
si pasan `plazo` instantes sin respuesta, REPITE la petición. Pero repetir
tiene un peligro: si lo que se perdió fue la RESPUESTA (no la petición), la
impresora recibe la petición dos veces... e imprime dos veces el informe.

Cada agente es una función que recibe los mensajes del instante y su estado,
y envía otros mensajes: el ciclo percibir-decidir-actuar del tema anterior.
=#

function imprimir_con_reintentos(; perdida = 0.3, plazo = 4, max_intentos = 5, semilla = 1,
                                   idempotente = false, instantes = 40)
    red = Red(latencia = 1:2, perdida = perdida, semilla = semilla)
    copias = 0                         # cuántas veces imprime la impresora
    atendidas = Set{Int}()             # peticiones ya atendidas (para ser idempotente)
    respondido = false
    intentos, ultimo_envio = 0, -plazo
    for _ in 1:instantes
        # Cliente: (re)envía la petición si no ha recibido respuesta a tiempo
        if !respondido && intentos < max_intentos && red.tick - ultimo_envio >= plazo
            intentos += 1
            ultimo_envio = red.tick
            enviar!(red, Mensaje(:request, :cliente, :impresora, 17; conversacion = 1, protocolo = :fipa_request))
        end
        for m in entregar!(red)
            if m.para == :impresora && m.performativa == :request
                # Impresora: imprime (salvo que ya hubiera atendido esa petición) y lo dice
                if !(idempotente && m.contenido in atendidas)
                    copias += 1
                    push!(atendidas, m.contenido)
                end
                enviar!(red, Mensaje(:inform, :impresora, :cliente, "hecho"; conversacion = 1, protocolo = :fipa_request))
            elseif m.para == :cliente && m.performativa == :inform
                respondido = true
            end
        end
    end
    return (copias = copias, intentos = intentos, respondido = respondido, red = red)
end

r = imprimir_con_reintentos(semilla = 3)
mostrar_conversacion(r.red)
println("Intentos: ", r.intentos, ", copias impresas: ", r.copias, ", el cliente sabe que se hizo: ", r.respondido)

# Con muchas simulaciones: ¿cuántas veces se imprime de más?
for idempotente in [false, true]
    rs = [imprimir_con_reintentos(semilla = s, idempotente = idempotente) for s in 1:1000]
    println("idempotente = ", rpad(idempotente, 6), " copias medias: ", sum(r.copias for r in rs) / 1000,
            "   sin confirmar: ", count(r -> !r.respondido, rs))
end

#=
La solución es que la impresora sea IDEMPOTENTE: recuerda qué peticiones ha
atendido (por su identificador) y no repite el trabajo, aunque sí repite la
respuesta. Es lo que hacen los servicios web reales con los pagos: un mismo
identificador de operación no se cobra dos veces.
=#

# EJERCICIO: dibuja el número medio de copias (sin idempotencia) en función
# del plazo del cliente (1 a 8). ¿Por qué un plazo menor que la ida y vuelta
# de la red produce copias aunque no se pierda ningún mensaje? Compruébalo con
# perdida = 0.


## ═══ 3. LOS DOS GENERALES: EL PRECIO DE LA SEGURIDAD ══════════════════════

#=
En el tema simulamos el protocolo de k confirmaciones. Las probabilidades
exactas son fáciles de calcular: con probabilidad de pérdida p,
    P(atacan juntos)  = (1 - p)^k            (llegan los k mensajes)
    P(desacuerdo)     = (1 - p)^(k-1) · p    (solo se pierde el último)
Dibujamos las dos para varias pérdidas: más mensajes reducen el riesgo de
desacuerdo, pero también la probabilidad de llegar a atacar.
=#

ks = 1:15
figs = []
for p in [0.05, 0.2, 0.5]
    push!(figs, dibujar_curvas(["atacan juntos" => [(1 - p)^k for k in ks],
                                "desacuerdo" => [(1 - p)^(k - 1) * p for k in ks]];
                               x = ks, xlabel = "mensajes (k)", ylabel = "probabilidad", titulo = "pérdida p = $p"))
end
juntar(figs...; columnas = 3)

# Entre los que sí atacan, ¿qué proporción ataca sola? (riesgo de desacuerdo
# condicionado a que alguien ataque)
for k in [1, 2, 5, 10]
    p = 0.1
    juntos, solo = (1 - p)^k, (1 - p)^(k - 1) * p
    println("k = ", lpad(k, 2), ": P(desacuerdo | alguien ataca) = ", round(solo / (juntos + solo), digits = 3))
end

# EJERCICIO: ¿por qué P(desacuerdo | alguien ataca) no depende de k?
# Interprétalo: el último mensaje es siempre igual de arriesgado.


## ═══ 4. CONTRACT NET: ¿CUÁNTOS MENSAJES CUESTA COORDINAR? ═════════════════

#=
Con m robots, cada tarea cuesta 3m + 1 mensajes (cfp, propuesta, adjudicación
o rechazo a cada robot, e informe del ganador). Comprobamos cómo crecen los
mensajes al añadir robots (con bases al azar), y qué pasa con el coste total
y con el tiempo de finalización: el tiempo baja (hay más robots trabajando en
paralelo), pero el coste total no tiene por qué bajar, porque depende de
dónde caigan las bases y del orden voraz de las subastas.
=#

tareas = tareas_al_azar(20; semilla = 4)
num_robots = [1, 2, 3, 5, 8, 12]
mensajes, costes, tiempos = Int[], Float64[], Float64[]
for m in num_robots
    bases_m = tareas_al_azar(m; semilla = 100 + m)          # m bases al azar
    res = contract_net(bases_m, tareas)
    push!(mensajes, res.mensajes)
    push!(costes, res.coste_total)
    push!(tiempos, res.tiempo)
    println(lpad(m, 2), " robots: ", lpad(res.mensajes, 4), " mensajes (3m + 1 = ", 3m + 1, " por tarea)",
            "   coste total ", round(res.coste_total, digits = 2), "   tiempo ", round(res.tiempo, digits = 2))
end
juntar(dibujar_curvas(mensajes; x = num_robots, xlabel = "robots", ylabel = "mensajes", marcadores = true),
       dibujar_curvas(["coste total" => costes, "tiempo" => tiempos]; x = num_robots, xlabel = "robots",
                      ylabel = "longitud", marcadores = true); columnas = 2)

# EJERCICIO: reduce los mensajes anunciando cada tarea solo a los k robots con
# la base más cercana (tendrás que escribir tu propia versión de contract_net
# o simularlo con asignar_voraz sobre los k más cercanos). ¿Cuánto empeora el
# coste con k = 1, 2, 3?


## ═══ 5. CONTRACT NET ES VORAZ: EL ORDEN DE LAS TAREAS Y LA RENEGOCIACIÓN ════

#=
Contract Net subasta las tareas una a una, en el orden en que llegan, y no
vuelve atrás: el resultado depende del orden. Repetimos el reparto con 200
órdenes al azar de las mismas tareas.
=#

bases = [(0.1, 0.1), (0.9, 0.9), (0.1, 0.9)]
tareas = tareas_al_azar(12; semilla = 2)
rng = MersenneTwister(1)
costes_orden = [contract_net(bases, shuffle(rng, tareas)).coste_total for _ in 1:200]
println("Coste total según el orden: mínimo ", round(minimum(costes_orden), digits = 3),
        ", máximo ", round(maximum(costes_orden), digits = 3), ", con el orden original ",
        round(contract_net(bases, tareas).coste_total, digits = 3))
histogram(costes_orden, bins = 25, label = "", xlabel = "coste total", ylabel = "órdenes",
          title = "Contract Net con 200 órdenes de llegada")

#=
RENEGOCIACIÓN: una vez repartidas, los robots pueden ofrecerse tareas entre
ellos. Un robot "vende" una tarea a otro si al otro le cuesta menos hacerla
(su coste marginal) de lo que él se ahorra al quitarla de su ruta. Es una
búsqueda local (ascenso de colinas, como en el tema de Optimización) sobre
los repartos, con movimientos que solo involucran a dos agentes.
=#

function quitar(ruta, k)
    nueva = copy(ruta)
    deleteat!(nueva, k)
    return nueva
end

function renegociar(bases, rutas)
    rutas = deepcopy(rutas)
    cambios = 0
    mejora = true
    while mejora
        mejora = false
        for i in eachindex(bases), k in eachindex(rutas[i]), j in eachindex(bases)
            i == j && continue
            tarea = rutas[i][k]
            ahorro = coste_ruta(bases[i], rutas[i]) - coste_ruta(bases[i], quitar(rutas[i], k))
            coste_j, posicion = coste_insercion(bases[j], rutas[j], tarea)
            if coste_j < ahorro - 1e-9                    # al sistema le conviene el traspaso
                deleteat!(rutas[i], k)
                insert!(rutas[j], posicion, tarea)
                cambios += 1
                mejora = true
                break
            end
        end
    end
    return rutas, cambios
end

inicial = contract_net(bases, tareas)
rutas2, cambios = renegociar(bases, inicial.rutas)
println("Antes: ", round(inicial.coste_total, digits = 3), "   después de ", cambios, " traspasos: ",
        round(sum(coste_ruta(b, r) for (b, r) in zip(bases, rutas2)), digits = 3))
juntar(dibujar_reparto(bases, inicial.rutas; titulo = "Contract Net"),
       dibujar_reparto(bases, rutas2; titulo = "Tras renegociar"); columnas = 2)

# EJERCICIO: la renegociación solo traspasa tareas de una en una. Añade los
# INTERCAMBIOS (una tarea de i por una de j). ¿Mejora el resultado?
#
# EJERCICIO: aplica `renegociar` a los 200 repartos del histograma. ¿Se
# reduce la diferencia entre el mejor y el peor orden?


## ═══ 6. UN ROBOT QUE MIENTE EN CONTRACT NET ═══════════════════════════════

#=
Contract Net supone que cada robot propone su coste VERDADERO. ¿Qué pasa si
uno quiere trabajar más (porque cobra por tarea) y propone la mitad de su
coste? Escribimos una versión sin red (cada subasta, directamente) en la que
el robot `mentiroso` multiplica su propuesta por `factor`.
=#

function reparto_con_mentiroso(bases, tareas; mentiroso = 1, factor = 0.5)
    rutas = [eltype(tareas)[] for _ in bases]
    for t in tareas
        propuestas = [coste_insercion(b, r, t)[1] for (b, r) in zip(bases, rutas)]
        propuestas[mentiroso] *= factor                        # la mentira
        i = argmin(propuestas)
        _, k = coste_insercion(bases[i], rutas[i], t)
        insert!(rutas[i], k, t)
    end
    return rutas
end

# Cuatro robots y 100 conjuntos de 20 tareas al azar: medias del número de
# tareas del mentiroso, del coste total REAL y del tiempo (la ruta más larga)
bases4 = [(0.2, 0.2), (0.8, 0.8), (0.2, 0.8), (0.8, 0.2)]
for factor in [1.0, 0.7, 0.5, 0.3]
    suyas, total, tiempo = 0.0, 0.0, 0.0
    for s in 1:100
        rutas = reparto_con_mentiroso(bases4, tareas_al_azar(20; semilla = s); mentiroso = 1, factor = factor)
        costes_reales = [coste_ruta(b, r) for (b, r) in zip(bases4, rutas)]
        suyas += length(rutas[1]) / 100
        total += sum(costes_reales) / 100
        tiempo += maximum(costes_reales) / 100
    end
    println("factor ", rpad(factor, 4), ": tareas del mentiroso ", rpad(round(suyas, digits = 1), 5),
            "  coste total real ", rpad(round(total, digits = 3), 6), "  tiempo ", round(tiempo, digits = 3))
end

#=
El mentiroso consigue muchas más tareas, y el sistema lo paga: el coste total
REAL sube algo y, sobre todo, el tiempo de finalización se dispara, porque un
solo robot acaba haciendo casi todo. (En un caso concreto la mentira puede
incluso bajar el coste total: Contract Net es voraz y no da el óptimo, así que
cambiar las propuestas a veces acierta por casualidad. Pruébalo con las tareas
de la sección 5.) El protocolo no tiene forma de comprobar que las propuestas
son sinceras. Si los robots cobraran por tarea el precio que proponen, mentir
hacia abajo les saldría caro; si cobraran el SEGUNDO mejor precio (como en la
subasta de Vickrey, pero al revés), decir la verdad sería lo mejor. Diseñar las
reglas para que a cada agente le convenga decir la verdad es el DISEÑO DE
MECANISMOS, que veremos con la teoría de juegos en el tema siguiente.
=#

# EJERCICIO: ¿qué ocurre si TODOS los robots mienten con el mismo factor?
# ¿Cambia el reparto? ¿Por qué?


## ═══ 7. SUBASTAS: EL PRECIO DE RESERVA DEL VENDEDOR ═══════════════════════

#=
Un vendedor puede fijar un PRECIO DE RESERVA r: si nadie puja al menos r, no
vende; si alguien lo hace, el ganador paga el máximo entre r y la segunda puja.
En una subasta de segundo precio se simula muy fácilmente: el vendedor pone
una puja r a su nombre (si "gana" él, no hay venta).

Con valoraciones uniformes en [0, 1], Myerson (1981) demostró que la reserva
que maximiza el ingreso esperado es r = 0,5, sea cual sea el número de
pujadores. El precio: a veces el bien se queda sin vender aunque alguien lo
valore (la subasta deja de ser eficiente).
=#

function ingreso_con_reserva(n, r; simulaciones = 20_000, semilla = 1)
    rng = MersenneTwister(semilla)
    ingreso, sin_venta = 0.0, 0
    for _ in 1:simulaciones
        pujas = Dict{Any, Float64}(i => rand(rng) for i in 1:n)    # pujas veraces
        pujas[:vendedor] = r
        res = subasta_sobre_cerrado(pujas; precio = :segundo)
        if res.ganador == :vendedor
            sin_venta += 1
        else
            ingreso += res.pago
        end
    end
    return (ingreso = ingreso / simulaciones, sin_venta = sin_venta / simulaciones)
end

reservas = 0:0.05:0.9
curvas = []
for n in [2, 3, 5]
    ingresos = [ingreso_con_reserva(n, r).ingreso for r in reservas]
    println("n = ", n, ": mejor reserva ", reservas[argmax(ingresos)], " (ingreso ", round(maximum(ingresos), digits = 3),
            "; sin reserva ", round(ingresos[1], digits = 3), ")")
    push!(curvas, "n = $n" => ingresos)
end
dibujar_curvas(curvas; x = reservas, xlabel = "precio de reserva", ylabel = "ingreso medio",
               titulo = "Segundo precio con reserva", marcadores = true)

# EJERCICIO: con n = 2 y r = 0.5, ¿en qué proporción de subastas no se vende?
# Calcúlalo a mano (las dos valoraciones por debajo de 0,5) y compruébalo.
#
# EJERCICIO: en la subasta inglesa de la librería, cambia el `incremento`
# (10, 5, 1, 0.1) con las valoraciones del tema (70, 55, 40). ¿Cuántas rondas
# (mensajes) cuesta y cuánto se aleja el pago de la segunda valoración?


## ═══ 8. CONSENSO: LA FORMA DE LA RED Y LA VELOCIDAD ═══════════════════════

#=
La velocidad del consenso por promedios la decide el segundo mayor valor
propio (en valor absoluto) de la matriz W: el error se multiplica más o
menos por |λ₂| en cada ronda. Comparamos tres redes de 10 agentes: un anillo
(cada uno habla con dos), un anillo con "atajos" (cada uno habla también con
el que está enfrente) y una red completa (todos con todos).
=#

function matriz_consenso(agentes, vecinos)
    n = length(agentes)
    W = zeros(n, n)
    for (i, a) in enumerate(agentes), (j, b) in enumerate(agentes)
        if a == b || b in vecinos[a]
            W[i, j] = 1 / (1 + length(vecinos[a]))
        end
    end
    return W
end

n = 10
agentes = 1:n
anillo = Dict(i => [mod1(i - 1, n), mod1(i + 1, n)] for i in agentes)
atajos = Dict(i => [mod1(i - 1, n), mod1(i + 1, n), mod1(i + n ÷ 2, n)] for i in agentes)
completa = Dict(i => [j for j in agentes if j != i] for i in agentes)
valores = Dict(i => Float64(i^2) for i in agentes)           # valores iniciales muy distintos

figs = []
for (nombre, red) in ["anillo" => anillo, "anillo con atajos" => atajos, "completa" => completa]
    W = matriz_consenso(collect(agentes), red)
    λ = sort(abs.(eigvals(W)); rev = true)
    h = consenso_promedio(valores, red; rondas = 30)
    println(rpad(nombre, 18), "|λ₂| = ", round(λ[2], digits = 3), "   dispersión tras 10 rondas: ",
            round(maximum(h[11, :]) - minimum(h[11, :]), digits = 4))
    push!(figs, dibujar_curvas([string(a) => h[:, k] for (k, a) in enumerate(agentes)]; x = 0:30,
                               xlabel = "ronda", ylabel = "valor", titulo = nombre))
end
plot!(juntar(figs...; columnas = 3), legend = false)

#=
¿Y si la red NO es conexa? Cada componente llega a su propio acuerdo, sin
enterarse de lo que pasa en la otra: el consenso global es imposible.
=#
partida = Dict(1 => [2], 2 => [1], 3 => [4], 4 => [3])
h = consenso_promedio(Dict(1 => 0.0, 2 => 2.0, 3 => 10.0, 4 => 20.0), partida; rondas = 20)
println("Red partida en dos: ", h[end, :])

# EJERCICIO: los pesos de Metropolis, W[i, j] = 1 / (1 + max(grado(i), grado(j)))
# para los vecinos y W[i, i] = 1 - (la suma de los demás), hacen W simétrica.
# Escribe esa matriz para la cadena del tema (a-b-c-d) e itera x ← W x: ¿a qué
# valor converge?


## ═══ 9. CONTRACT NET CON PRISA: SUBASTAS EN PARALELO Y DUPLICADOS ═══════════

#=
En el tema vimos dos opciones de `contract_net`: `paralelas` (cuántas subastas
se abren a la vez: se tarda menos, pero se reparte peor) e `idempotente` (si un
robot que recibe dos veces la misma adjudicación hace la tarea dos veces). Aquí
las juntamos: con cuatro robots, veinte tareas y una red que pierde el 10 % de
los mensajes, ¿cuántos instantes, cuánto coste y cuántas tareas duplicadas
cuesta cada número de subastas en paralelo?
=#

bases9 = [(0.1, 0.1), (0.9, 0.9), (0.1, 0.9), (0.9, 0.1)]
red9(s) = Red(latencia = 1:2, perdida = 0.1, semilla = s)
media9(rs, f) = round(sum(f(r) for r in rs) / length(rs), digits = 2)
println("paralelas   instantes   coste total   duplicadas (idempotentes / no)")
for p in [1, 2, 4, 8, 20]
    idem = [contract_net(bases9, tareas_al_azar(20; semilla = s); paralelas = p, red = red9(s), plazo = 4)
            for s in 1:30]
    noidem = [contract_net(bases9, tareas_al_azar(20; semilla = s); paralelas = p, red = red9(s), plazo = 4,
                           idempotente = false) for s in 1:30]
    println(lpad(p, 6), "      ", rpad(media9(idem, r -> r.instantes), 12), rpad(media9(idem, r -> r.coste_total), 14),
            media9(idem, r -> length(r.duplicadas)), " / ", media9(noidem, r -> length(r.duplicadas)))
end

#=
Los robots no idempotentes hacen unas cuatro veces más tareas duplicadas, sea
cual sea el número de subastas en paralelo (los duplicados dependen de las
pérdidas, no del orden). Con pérdidas, el coste es ruidoso (depende de qué
propuestas se pierdan), pero con 8 o 20 subastas a la vez sube claramente,
mientras que los instantes se dividen por diez: el mismo compromiso del tema
entre decidir deprisa y decidir bien.
=#

# EJERCICIO: la idempotencia no evita que, al repetir una subasta, la gane OTRO
# robot (si la propuesta del primero se pierde). Haz una copia de contract_net en
# la que el gestor, al repetir una subasta cuyo informe no llegó, envíe primero
# un `query_if` al ganador anterior ("¿tienes la tarea k?") y solo vuelva a
# subastarla si responde que no. ¿Desaparecen las duplicadas? ¿Cuántos mensajes
# y cuántos instantes cuesta? (Pista: ese mensaje también se puede perder.)
#
# EJERCICIO: SUBASTAS POR LOTES. Agrupa las tareas en parejas cercanas y subasta
# cada pareja como una sola tarea (el coste de un robot es el de insertar las dos).
# Compara el coste total con las subastas de una en una, en secuencial y en paralelo.


## ═══ 10. PROPUESTAS ═══════════════════════════════════════════════════════

#=
1. Un mercado de tareas: varios gestores (no solo uno) publican tareas a la
   vez y los robots pueden recibir llamadas de varios. Simúlalo con una sola
   `Red` y conversaciones distintas. ¿Qué ocurre si un robot propone a dos
   gestores y gana las dos subastas?
2. Contract Net con plazos de entrega: cada tarea tiene una hora límite y cada
   robot propone el instante en que la terminaría. El gestor elige al que
   acaba antes, si llega a tiempo. Compara el coste total y las tareas fuera
   de plazo con la versión de la librería.
3. Escribe un monitor de conformidad "en línea": un agente que observa la red
   instante a instante (no la bitácora al final) y avisa en cuanto una
   conversación viola el protocolo o lleva demasiado tiempo incompleta.
4. Implementa la subasta inglesa con agentes que hablan por la red (el
   subastador anuncia el precio con `cfp`, los pujadores responden `propose`
   o se callan). ¿Cómo influyen la latencia y las pérdidas en el resultado?
5. Consenso con fallos: en cada ronda, cada mensaje entre vecinos se pierde
   con probabilidad p (y el agente usa solo los valores que le llegan).
   ¿Se sigue alcanzando el consenso? ¿Al mismo valor?
=#
