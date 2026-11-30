#============================================================================

Ejemplos_Agentes.jl — Arquitecturas de agentes

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `Agentes.jl`, con:
  * el bucle del agente, `ejecutar_agente`, que sirve para CUALQUIER entorno que
    defina `percibir`, `actuar!`, `avanzar!`, `terminado` y `resultado`;
  * el mundo recolector (`mundo_recolector`, `dibujar_mundo`, `animar_agente`) y
    las rutas con A* de Search.jl (`ruta`);
  * arquitecturas reactivas: `AgenteAleatorio`, `AgenteReactivo` (reglas
    condición-acción) y `AgenteSubsuncion` (capas con prioridad);
  * deliberativas: `AgenteObjetivos` (planifica y replanifica) y `AgenteUtilidad`;
  * BDI: `AgenteBDI` (creencias, deseos, intenciones, histéresis y memoria);
  * `torneo_agentes`, para comparar arquitecturas en los mismos mundos;
  * `ejecutar_con_replanificacion`, para vigilar la ejecución de un plan con
    cualquier planificador (aquí, el de Planificacion.jl).

Estos ejemplos COMPLEMENTAN el tema (Temas/Arquitecturas_de_Agentes): no lo repiten.

ÍNDICE
  0. Preparación
  1. El mismo bucle, otro entorno: el mundo de la aspiradora
  2. Ajustar un agente reactivo: el umbral de la batería
  3. Subsunción con una capa que planifica
  4. El precio de la batería (λ) en los agentes de utilidad y BDI
  5. Audaces y prudentes: la histéresis según lo que dura un recurso
  6. La vida de los recursos y el torneo
  7. Un gato travieso: replanificar muchas veces
  8. Tu propia arquitectura
  9. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Agentes.jl")    # arquitecturas (carga también Search.jl y Vis.jl)
using Random

media(xs) = sum(xs) / length(xs)


## ═══ 1. EL MISMO BUCLE, OTRO ENTORNO: EL MUNDO DE LA ASPIRADORA ════════════

#=
`ejecutar_agente` no sabe nada del mundo recolector: solo llama a percibir,
actuar!, avanzar!, terminado y resultado (y a instantanea si se registra la
ejecución). Para usarlo con otro entorno basta con definir esas funciones para
un tipo nuevo. Lo hacemos con el ejemplo clásico de Russell y Norvig: una
aspiradora en un pasillo de n casillas que se ensucian al azar.

  · Percepción: la casilla en la que está y si está sucia (NO ve las demás).
  · Acciones: :aspirar, :izquierda, :derecha.
  · Rendimiento: un punto por cada casilla limpia en cada instante.
=#

mutable struct Pasillo
    sucia::Vector{Bool}
    pos::Int
    t::Int
    puntos::Int
    p_ensuciar::Float64
    rng::MersenneTwister
end
Pasillo(n; p_ensuciar = 0.05, semilla = 1) = Pasillo(fill(true, n), 1, 0, 0, p_ensuciar, MersenneTwister(semilla))

percibir(m::Pasillo) = (pos = m.pos, sucia = m.sucia[m.pos])
function actuar!(m::Pasillo, accion)
    accion == :aspirar && (m.sucia[m.pos] = false)
    accion == :izquierda && (m.pos = max(1, m.pos - 1))
    accion == :derecha && (m.pos = min(length(m.sucia), m.pos + 1))
end
function avanzar!(m::Pasillo)
    m.t += 1
    m.puntos += count(!, m.sucia)                   # casillas limpias en este instante
    for i in eachindex(m.sucia)
        rand(m.rng) < m.p_ensuciar && (m.sucia[i] = true)
    end
end
terminado(m::Pasillo) = false
resultado(m::Pasillo) = (puntos = m.puntos, limpias_al_final = count(!, m.sucia))
instantanea(m::Pasillo) = (pos = m.pos, sucia = copy(m.sucia))

# Un agente reactivo: si está sucio, aspira; si no, sigue en su dirección y
# da la vuelta en los extremos. Para "dar la vuelta" necesita recordar hacia
# dónde iba: es un agente reactivo CON ESTADO (basado en modelos, muy sencillo).
mutable struct AspiradoraVaiven <: Agente
    sentido::Symbol
    n::Int
end
function decidir!(a::AspiradoraVaiven, per)
    per.sucia && return :aspirar
    per.pos == 1 && (a.sentido = :derecha)
    per.pos == a.n && (a.sentido = :izquierda)
    return a.sentido
end

# Sin estado (solo con la percepción actual) no sabe hacia dónde iba: se mueve al azar
struct AspiradoraSinEstado <: Agente
    rng::MersenneTwister
end
decidir!(a::AspiradoraSinEstado, per) = per.sucia ? :aspirar : rand(a.rng, [:izquierda, :derecha])

for n in [5, 10, 20]
    vaiven = ejecutar_agente(Pasillo(n), AspiradoraVaiven(:derecha, n); pasos = 500)
    azar = ejecutar_agente(Pasillo(n), AspiradoraSinEstado(MersenneTwister(1)); pasos = 500)
    println("Pasillo de ", rpad(n, 3), " vaivén: ", rpad(vaiven.puntos, 6), " al azar: ", azar.puntos,
            "   (máximo posible: ", 500n, ")")
end

r = ejecutar_agente(Pasillo(10), AspiradoraVaiven(:derecha, 10); pasos = 60, registrar = true)
M = [h.sucia[i] ? 1 : 0 for h in r.historia, i in 1:10]
heatmap(M, color = [:white, :sienna], colorbar = false, yflip = true, xlabel = "casilla", ylabel = "instante",
        title = "Suciedad en el pasillo (marrón) y posición de la aspiradora", titlefontsize = 10, size = (500, 500))
scatter!([h.pos for h in r.historia], 1:length(r.historia), color = :royalblue, markersize = 3, label = "aspiradora")

# EJERCICIO: con p_ensuciar = 0.2, ¿sigue compensando el vaivén? Diseña un
# agente que, al llegar a un extremo, espere unos instantes antes de volver.


## ═══ 2. AJUSTAR UN AGENTE REACTIVO: EL UMBRAL DE LA BATERÍA ═══════════════

#=
La regla "si la batería baja de 30, ir al cargador" usa un umbral FIJO. Si es
bajo, el agente se queda sin batería por el camino; si es alto, pierde el
tiempo volviendo al cargador con batería de sobra. Probamos varios umbrales en
los mismos 20 mundos.
=#

for umbral in [10, 20, 30, 45, 60, 80]
    rs = [ejecutar_agente(mundo_recolector(semilla = s), AgenteReactivo(reglas_recolector(; umbral)); pasos = 300)
          for s in 1:20]
    println("umbral ", rpad(umbral, 4), rpad(round(media([r.puntos for r in rs]), digits = 1), 7), " puntos, sin batería en ",
            count(r -> r.agotado, rs), " de 20")
end

# EJERCICIO: ninguno es bueno, porque el umbral no depende de lo lejos que esté
# el cargador. Escribe una regla que compare la batería con la distancia de
# Manhattan al cargador (sin planificar). ¿Mejora? ¿Y con el coste de la ruta
# calculada con `ruta`? (Ya no sería un agente puramente reactivo.)


## ═══ 3. SUBSUNCIÓN CON UNA CAPA QUE PLANIFICA ══════════════════════════════

#=
El gran defecto de las capas de `capas_recolector` es que "ir hacia" es miope
(`hacia`): se atascan contra los muros. Cambiamos las capas "sobrevivir" y
"recoger" por versiones que siguen una ruta de A*, sin tocar "explorar". El
agente sigue siendo una pila de capas con prioridad, pero dos de ellas ya
deliberan: es un primer paso hacia una arquitectura híbrida.
=#

"La acción que da el primer paso de un camino (o `nothing` si no hay camino)."
primer_paso(camino) = length(camino) < 2 ? nothing : direccion(camino[1], camino[2])

function capas_con_rutas(; margen = 5, semilla = 1)
    explorar = capas_recolector(; semilla)[3]           # la capa de exploración de siempre
    sobrevivir(per) = le_llega(per, per.pos, 0, margen) ? nothing : primer_paso(first(ruta(per, per.pos, per.cargador)))
    function recoger(per)
        isempty(per.recursos) && return nothing
        camino, coste = ruta(per, per.pos, keys(per.recursos))
        (isempty(camino) || !le_llega(per, camino[end], coste, margen)) && return nothing
        return primer_paso(camino)
    end
    return ["sobrevivir" => sobrevivir, "recoger" => recoger, explorar]
end

torneo_agentes(["subsunción" => () -> AgenteSubsuncion(capas_recolector()),
                "subsunción + A*" => () -> AgenteSubsuncion(capas_con_rutas())]; semillas = 1:20);

# EJERCICIO: la versión con A* todavía se queda sin batería en algunos mundos.
# Busca uno (`ejecutar_agente(...; registrar = true)` y `animar_agente`) y
# averigua por qué. Pista: ¿qué hace la capa "explorar" cuando la batería ya
# no da para mucho, pero todavía le llega para volver?


## ═══ 4. EL PRECIO DE LA BATERÍA (λ) ════════════════════════════════════════

#=
En los agentes de utilidad y BDI, la utilidad de un recurso es
    u = valor - λ · coste
λ dice cuántos puntos "vale" cada unidad de batería. Con λ = 0 todos los
recursos valen lo que valen, estén donde estén; con λ grande, solo interesan
los cercanos. ¿Qué valor es mejor?
=#

λs = [0.0, 0.2, 0.4, 0.8, 1.5, 3.0]
puntos_bdi = [media([ejecutar_agente(mundo_recolector(semilla = s), AgenteBDI(; λ); pasos = 300).puntos for s in 1:20])
              for λ in λs]
puntos_util = [media([ejecutar_agente(mundo_recolector(semilla = s), AgenteUtilidad(; λ); pasos = 300).puntos for s in 1:20])
               for λ in λs]
println("λ:        ", λs)
println("BDI:      ", round.(puntos_bdi, digits = 1))
println("utilidad: ", round.(puntos_util, digits = 1))
dibujar_curvas(["BDI" => puntos_bdi, "utilidad" => puntos_util]; x = λs, xlabel = "λ", ylabel = "puntos (media)",
               titulo = "El precio de la batería", marcadores = true)

# EJERCICIO: el agente basado en utilidad no mejora con ningún λ. ¿Por qué?
# (Recuerda el problema del compromiso del tema.)


## ═══ 5. AUDACES Y PRUDENTES ════════════════════════════════════════════════

#=
Kinny y Georgeff (1991) observaron que los agentes AUDACES (que casi nunca
reconsideran sus intenciones) funcionan mejor cuando el mundo cambia despacio,
y los PRUDENTES (que reconsideran a menudo), cuando cambia deprisa. En el
recolector, la velocidad del cambio la marca sobre todo la VIDA de los
recursos: si caducan pronto, el mundo cambia deprisa. Buscamos la mejor
histéresis para varias vidas.
=#

hs = [0.0, 1, 3, 8, 20]
for vida in [40, 150, 400]
    puntos = [media([ejecutar_agente(mundo_recolector(semilla = s, vida = vida), AgenteBDI(histeresis = h);
                                     pasos = 300).puntos for s in 1:20]) for h in hs]
    println("vida ", rpad(vida, 4), " → puntos para histéresis ", hs, ": ", round.(puntos, digits = 1),
            "   (la mejor: ", hs[argmax(puntos)], ")")
end

# EJERCICIO: ¿se cumple la conclusión de Kinny y Georgeff? Prueba también a
# cambiar la probabilidad de que aparezcan recursos (`p_nuevo`), que es otra
# forma de cambiar la velocidad del mundo.


## ═══ 6. LA VIDA DE LOS RECURSOS Y EL TORNEO ═══════════════════════════════

#=
En el tema, el coste del fuego cambiaba la clasificación. La vida de los
recursos también: cuando caducan muy deprisa, recordar los recursos que ya no
se ven (las creencias del BDI) sirve de poco, y lo que cuenta es ir rápido al
más cercano.
=#

agentes = ["reactivo" => () -> AgenteReactivo(reglas_recolector()), "objetivos" => () -> AgenteObjetivos(),
           "utilidad" => () -> AgenteUtilidad(), "BDI" => () -> AgenteBDI()]
vidas = [30, 60, 100, 150, 300]
curvas = [nombre => [media([ejecutar_agente(mundo_recolector(semilla = s, vida = v), crear(); pasos = 300).puntos
                           for s in 1:20]) for v in vidas] for (nombre, crear) in agentes]
for (nombre, puntos) in curvas
    println(rpad(nombre, 11), round.(puntos, digits = 1))
end
dibujar_curvas(curvas; x = vidas, xlabel = "vida de los recursos (instantes)", ylabel = "puntos (media)",
               titulo = "Recursos que duran poco o mucho", marcadores = true)


## ═══ 7. UN GATO TRAVIESO: REPLANIFICAR MUCHAS VECES ═══════════════════════

#=
En el tema, un gato tiraba UN bloque. Ahora el gato actúa al azar: en cada
instante, con probabilidad p, tira el bloque de arriba de la torre más alta.
El agente monitoriza su plan con `ejecutar_con_replanificacion`. ¿Cuántas
acciones y cuántos planes necesita según lo travieso que sea el gato?
=#

include("../../IALib/Planificacion.jl")
bloques = leer_dominio("../Planificacion/pddl/blocksworld.pddl")
torre = leer_problema("../Planificacion/pddl/bloques-6.pddl", bloques)

desde(prob, s) = Problema(prob.nombre, prob.dominio, prob.objetos, prob.tipo, s,
                          prob.objetivo, prob.objetivo_neg, prob.acciones)

function gato(s)
    pilas = pilas_bloques(s).pilas
    alta = argmax(length, pilas)
    length(alta) < 2 && return s
    x, y = alta[end], alta[end-1]
    return union(setdiff(s, Set([Atomo(:on, (x, y))])), Set([Atomo(:ontable, (x,)), Atomo(:clear, (y,))]))
end

function con_gato(p; semilla = 1)
    rng = MersenneTwister(semilla)
    return ejecutar_con_replanificacion(torre.inicial;
               planificar = s -> planificar(desde(torre, s), astar; heuristic = h_add).plan,
               aplicar = (s, a) -> aplicable(a, s) ? aplicar(a, s) : nothing,
               objetivo = s -> cumple_objetivo(torre, s),
               eventos = (s, t) -> rand(rng) < p ? gato(s) : s,
               max_pasos = 200)
end

for p in [0.0, 0.05, 0.1, 0.2, 0.3]
    rs = [con_gato(p; semilla = s) for s in 1:10]
    println("p = ", rpad(p, 5), "acciones: ", rpad(media([length(r.traza) for r in rs]), 6),
            " planes: ", rpad(media([r.planes for r in rs]), 6), " logrado en ", count(r -> r.logrado, rs), " de 10")
end

# EJERCICIO: con un gato muy travieso (p = 0.5), ¿llega a terminar la torre?
# ¿Ayudaría cambiar de plan, por ejemplo construir la torre de forma que el
# gato tenga menos bloques que tirar? (El gato solo tira de la torre MÁS ALTA.)


## ═══ 8. TU PROPIA ARQUITECTURA ═════════════════════════════════════════════

#=
Una arquitectura nueva solo necesita un subtipo de `Agente` y un método
`decidir!`. Como ejemplo, un agente "previsor" que es un agente basado en
objetivos con una regla más: si no ve ningún recurso, en lugar de explorar al
azar vuelve a la zona donde vio el último recurso valioso (memoria de un solo
dato). Compáralo con el original.
=#

mutable struct AgentePrevisor <: Agente
    interno::AgenteObjetivos
    zona::Union{Pos, Nothing}                     # dónde vio el último recurso de 10 o más
end
AgentePrevisor() = AgentePrevisor(AgenteObjetivos(), nothing)

function decidir!(a::AgentePrevisor, per)
    for (p, v) in per.recursos
        v >= 10 && (a.zona = p)
    end
    # Si no ve nada y no está ya yendo a algún sitio, que su "exploración" sea ir a la zona recordada
    if isempty(per.recursos) && a.zona !== nothing && a.interno.tipo != :cargar && per.pos != a.zona &&
       le_llega(per, a.zona, last(ruta(per, per.pos, a.zona)), a.interno.margen)
        a.interno.tipo == :explorar && a.interno.meta != a.zona && (a.interno.plan = Pos[])   # olvida su destino al azar
        if isempty(a.interno.plan)
            camino, _ = ruta(per, per.pos, a.zona)
            a.interno.meta, a.interno.tipo, a.interno.plan = a.zona, :explorar, camino[2:end]
        end
    end
    per.pos == a.zona && (a.zona = nothing)
    return decidir!(a.interno, per)
end

torneo_agentes(["objetivos" => () -> AgenteObjetivos(), "previsor" => () -> AgentePrevisor()]; semillas = 1:20);

# EJERCICIO: ¿mejora? Piensa en por qué. Después, prueba a dar al BDI un deseo
# nuevo, "ir a la zona recordada", con su propia utilidad (tendrás que escribir
# tu propia versión de `generar_deseos`).


## ═══ 9. PROPUESTAS ═════════════════════════════════════════════════════════

#=
1. Un mundo con PELIGROS IMPREVISTOS: añade al mundo recolector casillas que se
   incendian de repente durante unos instantes (cambian `fuego` en `avanzar!`).
   El agente deliberativo planifica con el plano que conoce; un agente híbrido
   con una capa reactiva "no pisar una casilla que arde" (que mira la
   percepción) debería sufrir menos. Compruébalo.
2. Implementa las tres estrategias de compromiso del tema (ciego, decidido y
   abierto) como variantes de `reconsiderar` y compáralas para varias vidas de
   los recursos.
3. Un agente BDI con creencias PROBABILÍSTICAS: en lugar de recordar un recurso
   durante `memoria` instantes y olvidarlo de golpe, que su creencia de que
   sigue ahí decrezca con el tiempo (por ejemplo, P = exp(-t / vida)), y que la
   utilidad de ir a por él sea la utilidad ESPERADA, P · valor - λ · coste.
4. Reparar en lugar de replanificar: cuando el gato tira un bloque, busca el
   plan más corto que lleve a ALGÚN estado del plan original (`simular` da los
   estados) y continúa desde allí. Compara la longitud total con replanificar.
5. Un agente de subsunción para la aspiradora de la sección 1 con dos
   aspiradoras en el mismo pasillo (habrá que cambiar el entorno). ¿Cómo se
   reparten el trabajo sin comunicarse? Lo retomaremos en los temas de
   comunicación y de sistemas multiagente.
=#
