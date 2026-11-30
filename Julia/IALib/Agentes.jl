#============================================================================

Agentes.jl — Arquitecturas de agentes

Un AGENTE percibe su entorno y actúa sobre él. Esta librería separa las tres
piezas del bucle (percibir → decidir → actuar) y ofrece un entorno en el que
comparar distintas formas de DECIDIR, es decir, distintas arquitecturas:

    include("../../IALib/Agentes.jl")          # carga también Search.jl y Vis.jl

    mundo = mundo_recolector(semilla = 7)       # un robot que recoge recursos
    r = ejecutar_agente(mundo, AgenteObjetivos(); pasos = 300)
    r.puntos                                    # lo que ha conseguido

CONTENIDO
  1. El bucle del agente ....... Agente, decidir!, ejecutar_agente (para cualquier entorno)
  2. El mundo recolector ....... mundo_recolector, MundoRecolector, Percepcion, percibir,
                                 actuar!, avanzar!, ruta, dibujar_mundo, animar_agente
  3. Arquitecturas reactivas ... AgenteAleatorio, AgenteReactivo (reglas condición-acción),
                                 AgenteSubsuncion (capas con prioridad)
  4. Deliberativas ............. AgenteObjetivos (planifica con A* y REPLANIFICA),
                                 AgenteUtilidad (elige la opción de mayor utilidad)
  5. BDI ....................... AgenteBDI (creencias, deseos e intenciones, compromiso)
  6. Comparar arquitecturas .... torneo_agentes
  7. Replanificar en general ... ejecutar_con_replanificacion (con cualquier planificador)

Las rutas las calcula A* de Search.jl (el tema de Espacios de Estados) y los
dibujos usan Vis.jl. Inspirado en la práctica de arquitecturas de SVRAI.

============================================================================#

include("Search.jl")       # A*: las rutas de los agentes deliberativos
include("Vis.jl")          # dibujar_tablero, animar
using Random


#============================================================================
1. EL BUCLE DEL AGENTE
   Un agente es cualquier cosa que, dada una PERCEPCIÓN, decide una ACCIÓN.
   El entorno se encarga de lo demás: qué percibe el agente (percibir), qué
   ocurre al actuar (actuar!) y cómo cambia el mundo por sí solo (avanzar!).
============================================================================#

"Un agente: cada arquitectura es un subtipo que define `decidir!(agente, percepcion)`."
abstract type Agente end

"""
    decidir!(agente, percepcion) -> accion

El corazón de cada arquitectura: a partir de lo que percibe (y de lo que recuerda,
si tiene memoria), el agente elige una acción. Lleva `!` porque puede cambiar el
estado interno del agente (sus creencias, su plan...).
"""
function decidir! end

"""
    ejecutar_agente(entorno, agente; pasos = 300, registrar = false)

El BUCLE DEL AGENTE: en cada instante, el entorno da al agente su percepción, el
agente decide una acción, el entorno la aplica y después cambia por sí solo. Termina
tras `pasos` instantes o si el entorno dice que el agente ya no puede seguir.
El entorno debe definir `percibir(entorno)`, `actuar!(entorno, accion)`,
`avanzar!(entorno)`, `terminado(entorno)` y `resultado(entorno)` (y también
`instantanea(entorno)` si se registra la ejecución).
Con `registrar = true` se guarda una copia del entorno en cada instante (para
dibujar o animar la ejecución) en el campo `historia` del resultado.
"""
function ejecutar_agente(entorno, agente::Agente; pasos::Int = 300, registrar::Bool = false)
    historia = registrar ? [instantanea(entorno)] : nothing
    for _ in 1:pasos
        terminado(entorno) && break
        percepcion = percibir(entorno)           # 1. percibir
        accion = decidir!(agente, percepcion)    # 2. decidir
        actuar!(entorno, accion)                 # 3. actuar
        avanzar!(entorno)                        # 4. el mundo sigue su curso
        registrar && push!(historia, instantanea(entorno))
    end
    return merge(resultado(entorno), (historia = historia,))
end


#============================================================================
2. EL MUNDO RECOLECTOR
   Un robot recorre una planta con muros y zonas de fuego (por las que se puede
   pasar, pero gastando más batería). Aparecen recursos al azar, de valor 3, 10 o
   30, que desaparecen si nadie los recoge a tiempo. Moverse gasta batería, y en
   el cargador se recarga. Si la batería se agota, el robot se detiene.
   El robot conoce el plano, pero solo VE los recursos cercanos (percepción
   parcial): esa es la incertidumbre a la que se enfrentan las arquitecturas.
============================================================================#

const Pos = Tuple{Int, Int}                                       # (fila, columna)
const MOVIMIENTOS = Dict(:arriba => (-1, 0), :abajo => (1, 0), :izquierda => (0, -1), :derecha => (0, 1))
"La casilla a la que se llega desde `p` con el desplazamiento `d` = (Δfila, Δcolumna) (ver `MOVIMIENTOS`)."
mover(p::Pos, d) = (p[1] + d[1], p[2] + d[2])

"El plano por defecto: `#` muro, `F` fuego, `C` cargador, `.` libre."
const PLANO_RECOLECTOR = [
    "########################",
    "#C.....#........#......#",
    "#......#........#......#",
    "#..FF..#.####...#......#",
    "#..FF.......#...#......#",
    "#......#....#..FFF.....#",
    "#......#....#...#......#",
    "#......#.####...#......#",
    "#......#........#......#",
    "#......#...............#",
    "#......#........#......#",
    "########################"]

"""
El mundo recolector: el plano (`muros`, `fuego`, `cargador`), los recursos presentes
(posición => (valor, instante en que caducan)), el robot (posición, batería, puntos) y
los parámetros. Se crea con `mundo_recolector`.
"""
mutable struct MundoRecolector
    muros::BitMatrix
    fuego::BitMatrix
    cargador::Pos
    libres::Vector{Pos}                          # donde pueden aparecer recursos
    recursos::Dict{Pos, Tuple{Int, Int}}         # posición => (valor, caduca)
    robot::Pos
    bateria::Int
    puntos::Int
    recogidos::Int
    t::Int
    # parámetros
    radio::Int                                   # hasta dónde ve el robot (distancia de Chebyshev)
    bateria_max::Int
    coste_fuego::Int                             # coste extra de pisar fuego
    p_nuevo::Float64                             # probabilidad de que aparezca un recurso en cada instante
    max_recursos::Int
    vida::Int                                    # instantes que dura un recurso
    rng::MersenneTwister
end

"""
    mundo_recolector(; semilla = 1, plano = PLANO_RECOLECTOR, radio = 3, bateria = 100,
                     coste_fuego = 8, p_nuevo = 0.12, max_recursos = 10, vida = 150)

Crea un mundo recolector con el robot en el cargador y cinco recursos iniciales. Con
la misma `semilla`, el sorteo de los recursos es el mismo (dónde y cuándo puede
aparecer cada uno; uno sorteado solo deja de aparecer si su casilla está ocupada o si
ya hay `max_recursos`): así se puede comparar a varios agentes en las mismas condiciones.
El robot ve los recursos a distancia de Chebyshev `radio` o menos (un cuadrado).
"""
function mundo_recolector(; semilla = 1, plano = PLANO_RECOLECTOR, radio = 3, bateria = 100,
                          coste_fuego = 8, p_nuevo = 0.12, max_recursos = 10, vida = 150)
    f, c = length(plano), length(plano[1])
    muros, fuego = falses(f, c), falses(f, c)
    cargador, libres = (0, 0), Pos[]
    for i in 1:f, j in 1:c
        ch = plano[i][j]
        ch == '#' && (muros[i, j] = true)
        ch == 'F' && (fuego[i, j] = true)
        ch == 'C' && (cargador = (i, j))
        ch == '.' && push!(libres, (i, j))
    end
    m = MundoRecolector(muros, fuego, cargador, libres, Dict{Pos, Tuple{Int, Int}}(), cargador,
                        bateria, 0, 0, 0, radio, bateria, coste_fuego, p_nuevo, max_recursos, vida,
                        MersenneTwister(semilla))
    for _ in 1:5
        nuevo_recurso!(m; forzar = true)
    end
    return m
end

"""
    nuevo_recurso!(m::MundoRecolector; forzar = false)

Quizá hace aparecer un recurso: con probabilidad `m.p_nuevo` (siempre, con
`forzar = true`), en una casilla libre al azar que no tenga ya un recurso ni
al robot, y si no se ha llegado a `max_recursos`. Vale 3 (50 %), 10 (35 %) o
30 (15 %) y caduca a los `vida` instantes. Hace siempre las mismas tiradas, así
que con la misma semilla la "lotería" de recursos es la misma para cualquier agente.
"""
function nuevo_recurso!(m::MundoRecolector; forzar = false)
    # Siempre las mismas tres tiradas: con la misma semilla, la misma "lotería" de recursos
    u, p, w = rand(m.rng), rand(m.rng, m.libres), rand(m.rng)
    (forzar || u < m.p_nuevo) || return
    (length(m.recursos) < m.max_recursos && !haskey(m.recursos, p) && p != m.robot) || return
    valor = w < 0.50 ? 3 : w < 0.85 ? 10 : 30
    m.recursos[p] = (valor, m.t + m.vida)
end

"""
Lo que percibe el robot en un instante: su posición y su batería (y su capacidad), el instante, la
posición del cargador (una baliza que siempre conoce), los recursos que VE (posición
=> valor, a distancia ≤ radio), el plano (que conoce de antemano) y el `radio` de su
visión (el alcance de sus propios sensores).
"""
struct Percepcion
    pos::Pos
    bateria::Int
    bateria_max::Int
    t::Int
    cargador::Pos
    recursos::Dict{Pos, Int}
    muros::BitMatrix
    fuego::BitMatrix
    coste_fuego::Int
    radio::Int
end

"Distancia de Chebyshev entre dos casillas: max(|Δfila|, |Δcolumna|). Define lo que ve el robot (un cuadrado de lado 2·radio + 1)."
chebyshev(a::Pos, b::Pos) = max(abs(a[1] - b[1]), abs(a[2] - b[2]))
"Distancia de Manhattan entre dos casillas: |Δfila| + |Δcolumna|, los pasos necesarios sin muros (1 = casillas vecinas)."
manhattan(a::Pos, b::Pos) = abs(a[1] - b[1]) + abs(a[2] - b[2])

"""
    percibir(m::MundoRecolector) -> Percepcion

Lo que percibe el robot en este instante (percepción PARCIAL): su posición y
su batería, el instante, el cargador, el plano y solo los recursos que están a
distancia de Chebyshev ≤ `radio` (posición => valor; no ve cuándo caducan).
Es el paso 1 del bucle de `ejecutar_agente`.
"""
function percibir(m::MundoRecolector)
    vistos = Dict(p => v for (p, (v, _)) in m.recursos if chebyshev(p, m.robot) <= m.radio)
    return Percepcion(m.robot, m.bateria, m.bateria_max, m.t, m.cargador, vistos, m.muros, m.fuego, m.coste_fuego, m.radio)
end

"Coste de entrar en una casilla: 1, más el extra si hay fuego."
coste_casilla(per, p::Pos) = 1 + (per.fuego[p...] ? per.coste_fuego : 0)

"""
    actuar!(mundo, accion)

Aplica la acción del robot (`:arriba`, `:abajo`, `:izquierda`, `:derecha` o
`:quieto`): si no hay muro, se mueve gastando batería (más en el fuego). Al llegar a
un recurso lo recoge (suma su valor) y en el cargador recupera toda la batería.
"""
function actuar!(m::MundoRecolector, accion::Symbol)
    m.bateria <= 0 && return
    if haskey(MOVIMIENTOS, accion)
        q = mover(m.robot, MOVIMIENTOS[accion])
        if !m.muros[q...]
            m.robot = q
            m.bateria = max(0, m.bateria - 1 - (m.fuego[q...] ? m.coste_fuego : 0))
        end
    end
    if haskey(m.recursos, m.robot)
        m.puntos += m.recursos[m.robot][1]
        m.recogidos += 1
        delete!(m.recursos, m.robot)
    end
    m.robot == m.cargador && (m.bateria = m.bateria_max)
end

"El mundo sigue su curso: avanza el reloj, caducan recursos y puede aparecer uno nuevo."
function avanzar!(m::MundoRecolector)
    m.t += 1
    filter!(kv -> kv.second[2] > m.t, m.recursos)
    nuevo_recurso!(m)
end

"¿Ha terminado la ejecución? En el mundo recolector, cuando el robot se queda sin batería."
terminado(m::MundoRecolector) = m.bateria <= 0
"""
    resultado(m::MundoRecolector) -> NamedTuple

El balance de la ejecución: `puntos` conseguidos, recursos `recogidos`,
`bateria` que queda, si se ha `agotado` y los `instantes` transcurridos.
`ejecutar_agente` lo devuelve (más la `historia`).
"""
resultado(m::MundoRecolector) = (puntos = m.puntos, recogidos = m.recogidos, bateria = m.bateria,
                                 agotado = m.bateria <= 0, instantes = m.t)
"""
    instantanea(m::MundoRecolector) -> NamedTuple

Una "foto" del mundo en este instante, para dibujarlo o animarlo después:
posición del robot, batería, puntos, instante, una COPIA de los recursos y el
propio mundo `m` (para el plano, que no cambia). `ejecutar_agente` guarda una
por instante con `registrar = true`.
"""
instantanea(m::MundoRecolector) = (robot = m.robot, bateria = m.bateria, puntos = m.puntos, t = m.t,
                                   recursos = copy(m.recursos), m = m)

"""
    ruta(percepcion, origen, destinos) -> (camino, coste)

El camino más barato desde `origen` hasta el más cercano (en coste) de los `destinos`
(una casilla o un conjunto), por A* de Search.jl con la distancia de Manhattan como
heurística (admisible: cada paso cuesta al menos 1). Si no hay camino, `(Pos[], Inf)`.
"""
function ruta(per, origen::Pos, destinos)
    objetivos = destinos isa Pos ? Set([destinos]) : Set{Pos}(destinos)
    isempty(objetivos) && return (Pos[], Inf)
    vecinos(p) = [q for q in (mover(p, d) for d in values(MOVIMIENTOS)) if !per.muros[q...]]
    h(p, _) = minimum(manhattan(p, o) for o in objetivos)
    sol = astar(vecinos, origen, first(objetivos); heuristic = h, cost = (a, b) -> coste_casilla(per, b),
                isgoal = (p, _) -> p in objetivos)
    sol.status == :success || return (Pos[], Inf)
    camino = sol.path
    return (camino, sum((coste_casilla(per, q) for q in camino[2:end]); init = 0))
end

"La acción que lleva de la casilla `p` a la contigua `q`."
direccion(p::Pos, q::Pos) = only(a for (a, d) in MOVIMIENTOS if mover(p, d) == q)

"""
    dibujar_mundo(m; titulo = "")
    dibujar_mundo(instante; titulo = "")

Dibuja el mundo recolector: muros (gris), fuego (naranja), cargador (⚡), recursos (con
su valor, más oscuros cuanto más valen) y el robot (R). También sirve para un instante
guardado con `ejecutar_agente(...; registrar = true)`.
"""
function dibujar_mundo(x; titulo = "")
    m = x isa MundoRecolector ? x : x.m
    robot, recursos, bateria, puntos, t = x isa MundoRecolector ?
        (m.robot, m.recursos, m.bateria, m.puntos, m.t) : (x.robot, x.recursos, x.bateria, x.puntos, x.t)
    nf, nc = size(m.muros)
    # Lo que ve el robot (las casillas libres a distancia ≤ radio) se sombrea en azul claro
    M = [m.muros[i, j] ? :muro : (i, j) == robot ? :robot : haskey(recursos, (i, j)) ? recursos[(i, j)][1] :
         (i, j) == m.cargador ? :cargador : m.fuego[i, j] ? :fuego :
         chebyshev((i, j), robot) <= m.radio ? :visto : :libre for i in 1:nf, j in 1:nc]
    color(v) = v == :muro ? :gray40 : v == :fuego ? :orange : v == :cargador ? :palegreen :
               v == :robot ? :royalblue : v == :visto ? :lightcyan : v == 3 ? :lightgoldenrod1 : v == 10 ? :gold :
               v == 30 ? :darkgoldenrod2 : :white
    texto(v) = v == :robot ? "R" : v == :cargador ? "⚡" : v isa Int ? string(v) : ""
    titulo = isempty(titulo) ? "t = $t   batería = $bateria   puntos = $puntos" : titulo
    p = dibujar_tablero(M; color, texto, color_texto = v -> v == :robot ? :white : :black, titulo)
    return p
end

"""
    animar_agente(resultado; cada = 2, fps = 6, archivo = "agente.gif")

Anima una ejecución guardada con `ejecutar_agente(...; registrar = true)` (un
fotograma cada `cada` instantes), con `animar` de Vis.jl.
"""
animar_agente(r; cada = 2, fps = 6, archivo = "agente.gif") =
    animar(r.historia[1:cada:end], dibujar_mundo; fps, archivo, pasos = false)


#============================================================================
3. ARQUITECTURAS REACTIVAS
   Deciden solo con la percepción ACTUAL, sin modelo del mundo ni memoria del
   pasado y sin mirar hacia el futuro: una correspondencia directa entre
   situaciones y acciones. Son rápidas y robustas, pero no planifican.
============================================================================#

"El agente más simple: se mueve al azar. Sirve de referencia."
struct AgenteAleatorio <: Agente
    rng::MersenneTwister
end
AgenteAleatorio(; semilla = 1) = AgenteAleatorio(MersenneTwister(semilla))
decidir!(a::AgenteAleatorio, per) = rand(a.rng, collect(keys(MOVIMIENTOS)))

"""
Un agente REACTIVO SIMPLE: una lista de reglas condición-acción, `condicion(per) =>
accion(per)`. Se aplica la PRIMERA regla cuya condición se cumple; si no se cumple
ninguna, se mueve al azar.
"""
struct AgenteReactivo <: Agente
    reglas::Vector{Pair{Function, Function}}
    rng::MersenneTwister
end
AgenteReactivo(reglas; semilla = 1) = AgenteReactivo(collect(Pair{Function, Function}, reglas), MersenneTwister(semilla))

function decidir!(a::AgenteReactivo, per)
    for (condicion, accion) in a.reglas
        condicion(per) && return accion(per)
    end
    return rand(a.rng, collect(keys(MOVIMIENTOS)))
end

"""
    hacia(per, objetivo)

Una acción "miope": la que más acerca al objetivo en línea recta (distancia de
Manhattan) sin chocar con un muro, SIN planificar. Ante un muro en medio, puede
quedarse atascada: es la limitación típica de un agente reactivo.
"""
function hacia(per, objetivo::Pos)
    opciones = [(manhattan(mover(per.pos, d), objetivo), a) for (a, d) in MOVIMIENTOS if !per.muros[mover(per.pos, d)...]]
    isempty(opciones) && return :quieto
    return minimum(opciones)[2]
end

"El recurso visible más cercano (en línea recta), o `nothing`."
recurso_cercano(per) = isempty(per.recursos) ? nothing : argmin(p -> manhattan(per.pos, p), collect(keys(per.recursos)))

"""
    reglas_recolector(; umbral = 30)

Las reglas de un recolector reactivo: (1) con poca batería, ir hacia el cargador;
(2) si ve un recurso, ir hacia el más cercano; (si no, al azar).
"""
reglas_recolector(; umbral = 30) = [
    (per -> per.bateria < umbral) => (per -> hacia(per, per.cargador)),
    (per -> !isempty(per.recursos)) => (per -> hacia(per, recurso_cercano(per)))]

"""
Un agente de SUBSUNCIÓN (Brooks): una pila de CAPAS de comportamiento, cada una una
función `percepcion -> accion` o `nothing` (si no tiene nada que decir). Las capas de
más prioridad van primero y, si proponen una acción, INHIBEN a las de debajo.
"""
struct AgenteSubsuncion <: Agente
    capas::Vector{Pair{String, Function}}        # nombre => comportamiento
    rng::MersenneTwister
    activas::Vector{String}                     # qué capa decidió en cada instante
end
AgenteSubsuncion(capas; semilla = 1) =
    AgenteSubsuncion(collect(Pair{String, Function}, capas), MersenneTwister(semilla), String[])

function decidir!(a::AgenteSubsuncion, per)
    for (nombre, capa) in a.capas
        accion = capa(per)
        if accion !== nothing
            push!(a.activas, nombre)
            return accion
        end
    end
    push!(a.activas, "ninguna")
    return :quieto
end

"""
    capas_recolector(; umbral = 30, semilla = 1)

Las capas de un recolector por subsunción, de más a menos prioridad: sobrevivir
(ir al cargador si la batería baja), recoger (ir al recurso visible más cercano) y
explorar (moverse al azar, sin volver atrás).
"""
function capas_recolector(; umbral = 30, semilla = 1)
    rng = MersenneTwister(semilla)
    anterior = Ref(:quieto)
    opuesta = Dict(:arriba => :abajo, :abajo => :arriba, :izquierda => :derecha, :derecha => :izquierda, :quieto => :quieto)
    function explorar(per)
        posibles = [a for (a, d) in MOVIMIENTOS if !per.muros[mover(per.pos, d)...] && a != opuesta[anterior[]]]
        anterior[] = isempty(posibles) ? opuesta[anterior[]] : rand(rng, posibles)
        return anterior[]
    end
    return ["sobrevivir" => (per -> per.bateria < umbral ? hacia(per, per.cargador) : nothing),
            "recoger" => (per -> isempty(per.recursos) ? nothing : hacia(per, recurso_cercano(per))),
            "explorar" => explorar]
end


#============================================================================
4. ARQUITECTURAS DELIBERATIVAS
   Tienen un MODELO del mundo (aquí, el plano) y lo usan para mirar hacia
   delante: planifican una ruta con A* antes de moverse. Un agente basado en
   OBJETIVOS busca alcanzar una meta; uno basado en UTILIDAD compara las
   opciones por lo que valen y lo que cuestan.
============================================================================#

"Una casilla al azar que no sea muro (para explorar)."
casilla_al_azar(per, rng) = rand(rng, [(i, j) for i in axes(per.muros, 1), j in axes(per.muros, 2) if !per.muros[i, j]])

"¿Le llega la batería para recorrer `coste` y, desde `p`, volver al cargador con `margen` de sobra?"
function le_llega(per, p::Pos, coste, margen)
    _, vuelta = ruta(per, p, per.cargador)
    return per.bateria >= coste + vuelta + margen
end

"""
Un agente basado en OBJETIVOS. Su objetivo es el recurso visible más barato de
alcanzar, si la batería le llega para ir y volver al cargador; si no, recargar; y si
no ve nada, una casilla al azar (explorar). Calcula la ruta con A* y la SIGUE mientras
sea válida; si su meta desaparece, si la batería deja de llegar o si algo lo ha desviado
de su ruta (por ejemplo, otra capa de un agente híbrido), REPLANIFICA.
Cuenta los planes que calcula (`planes`).
"""
mutable struct AgenteObjetivos <: Agente
    plan::Vector{Pos}
    meta::Union{Pos, Nothing}
    tipo::Symbol                       # :recurso, :cargar o :explorar
    margen::Int                        # batería de reserva
    planes::Int
    rng::MersenneTwister
end
AgenteObjetivos(; margen = 5, semilla = 1) = AgenteObjetivos(Pos[], nothing, :explorar, margen, 0, MersenneTwister(semilla))

"¿Sigue siendo válido el plan? (no ha llegado, sigue en su ruta, y su meta, si es un recurso que debería ver, sigue ahí)"
function plan_valido(a, per)
    (a.meta === nothing || isempty(a.plan) || per.pos == a.meta) && return false
    manhattan(per.pos, first(a.plan)) != 1 && return false          # algo lo ha desviado: el plan ya no parte de aquí
    a.tipo == :recurso && chebyshev(per.pos, a.meta) <= per.radio && !haskey(per.recursos, a.meta) && return false
    a.tipo == :explorar && !isempty(per.recursos) && return false        # ha aparecido algo mejor que explorar
    return true
end

"""
    nuevo_plan!(a, per, meta, tipo)

PLANIFICA: calcula con A* (`ruta`) el camino desde la posición actual hasta
`meta` y lo guarda como plan del agente `a` (sin la casilla de partida), junto
con la meta y su `tipo` (`:recurso`, `:cargar` o `:explorar`). Suma uno al
contador de planes.
"""
function nuevo_plan!(a, per, meta, tipo)
    camino, _ = ruta(per, per.pos, meta)
    a.planes += 1
    a.meta, a.tipo, a.plan = meta, tipo, isempty(camino) ? Pos[] : camino[2:end]
end

function decidir!(a::AgenteObjetivos, per)
    # Batería: si no le llega para volver al cargador, esa es la meta (sin discusión)
    if a.tipo != :cargar && !le_llega(per, per.pos, 0, a.margen)
        nuevo_plan!(a, per, per.cargador, :cargar)
    elseif !plan_valido(a, per)
        camino, coste = ruta(per, per.pos, keys(per.recursos))     # el recurso visible más barato
        if !isempty(camino) && le_llega(per, camino[end], coste, a.margen)
            a.planes += 1
            a.meta, a.tipo, a.plan = camino[end], :recurso, camino[2:end]
        elseif per.bateria < per.bateria_max ÷ 2
            nuevo_plan!(a, per, per.cargador, :cargar)
        else
            nuevo_plan!(a, per, casilla_al_azar(per, a.rng), :explorar)
        end
    end
    isempty(a.plan) && return :quieto
    siguiente = popfirst!(a.plan)
    return direccion(per.pos, siguiente)
end

"""
Un agente basado en UTILIDAD. En cada instante valora TODAS sus opciones y elige la
de mayor utilidad: recoger un recurso visible vale su valor menos `λ` por cada unidad
de batería que cuesta llegar (si después le llega para volver); recargar vale más
cuanto menos batería queda; explorar tiene una utilidad pequeña fija. No se compromete
con nada: si en el instante siguiente otra opción parece mejor, cambia de idea.
"""
mutable struct AgenteUtilidad <: Agente
    λ::Float64                         # cuánto "cuesta" (en puntos) cada unidad de batería
    u_explorar::Float64
    margen::Int
    meta::Union{Pos, Nothing}
    rng::MersenneTwister
    cambios::Int                       # veces que ha cambiado de meta
end
AgenteUtilidad(; λ = 0.4, u_explorar = 0.5, margen = 5, semilla = 1) =
    AgenteUtilidad(λ, u_explorar, margen, nothing, MersenneTwister(semilla), 0)

"""
    opciones_recolector(per, recursos, rng; λ, u_explorar, margen)

Las opciones de un recolector, como pares `(utilidad, meta, tipo, camino)`: un recurso
de `recursos` (posición => valor), recargar o explorar. `rng` sortea el destino de la
opción de explorar.
"""
function opciones_recolector(per, recursos, rng; λ, u_explorar, margen)
    opciones = Tuple{Float64, Pos, Symbol, Vector{Pos}}[]
    for (p, valor) in recursos
        camino, coste = ruta(per, per.pos, p)
        isempty(camino) && continue
        le_llega(per, p, coste, margen) && push!(opciones, (valor - λ * coste, p, :recurso, camino))
    end
    camino, coste = ruta(per, per.pos, per.cargador)
    falta = 1 - per.bateria / per.bateria_max                       # 0 (llena) … 1 (vacía)
    urgencia = per.bateria <= coste + margen ? 1000.0 : 20 * falta^3 # recargar: más útil cuanto más vacía
    per.pos != per.cargador && push!(opciones, (urgencia, per.cargador, :cargar, camino))
    destino = casilla_al_azar(per, rng)
    push!(opciones, (u_explorar, destino, :explorar, first(ruta(per, per.pos, destino))))
    return opciones
end

function decidir!(a::AgenteUtilidad, per)
    opciones = opciones_recolector(per, per.recursos, a.rng; a.λ, a.u_explorar, a.margen)
    u, meta, tipo, camino = maximum(opciones)
    meta != a.meta && (a.cambios += 1)
    a.meta = meta
    length(camino) < 2 && return :quieto
    return direccion(per.pos, camino[2])
end


#============================================================================
5. ARQUITECTURA BDI (creencias, deseos, intenciones)
   - CREENCIAS: lo que el agente cree del mundo (aquí, los recursos que ha visto,
     también los que ya no ve).
   - DESEOS: las opciones que tiene, con su utilidad.
   - INTENCIONES: el deseo con el que se COMPROMETE, y el plan para lograrlo.
   El compromiso es la clave: no reconsidera sus intenciones en cada instante
   (como el agente basado en utilidad), solo cuando la intención se cumple, se
   vuelve imposible o aparece una opción claramente mejor (histéresis).
============================================================================#

"""
Un agente BDI para el mundo recolector.
- `creencias`: recursos que cree que existen (posición => (valor, instante en que lo vio)).
- `intencion`: `(meta, tipo, utilidad)` con la que está comprometido, y su `plan`.
- `histeresis`: cuánto mejor debe ser otra opción, que la utilidad que tenía la intención
  cuando la eligió, para abandonarla.
- `memoria`: cuántos instantes recuerda un recurso que ya no ve.
Cuenta las veces que delibera (`deliberaciones`), aunque vuelva a elegir la misma intención.
"""
mutable struct AgenteBDI <: Agente
    creencias::Dict{Pos, Tuple{Int, Int}}
    intencion::Union{Tuple{Pos, Symbol, Float64}, Nothing}
    plan::Vector{Pos}
    λ::Float64
    u_explorar::Float64
    margen::Int
    histeresis::Float64
    memoria::Int
    radio::Int
    deliberaciones::Int
    rng::MersenneTwister
end
AgenteBDI(; λ = 0.4, u_explorar = 0.5, margen = 5, histeresis = 3.0, memoria = 100, radio = 3, semilla = 1) =
    AgenteBDI(Dict{Pos, Tuple{Int, Int}}(), nothing, Pos[], λ, u_explorar, margen, histeresis, memoria, radio, 0,
              MersenneTwister(semilla))

"1. Revisar las creencias con la percepción: añadir lo visto, borrar lo que debería verse y no se ve, olvidar lo viejo."
function revisar_creencias!(a::AgenteBDI, per)
    for (p, v) in per.recursos
        a.creencias[p] = (v, per.t)
    end
    filter!(a.creencias) do (p, (_, visto))
        !(chebyshev(p, per.pos) <= a.radio && !haskey(per.recursos, p)) && per.t - visto <= a.memoria
    end
end

"2. Generar los deseos (las opciones) a partir de las creencias."
generar_deseos(a::AgenteBDI, per) =
    opciones_recolector(per, Dict(p => v for (p, (v, _)) in a.creencias), a.rng; a.λ, a.u_explorar, a.margen)

"3. ¿Hay que reconsiderar la intención?"
function reconsiderar(a::AgenteBDI, per, deseos)
    a.intencion === nothing && return true
    meta, tipo, u = a.intencion
    per.pos == meta && return true                                          # cumplida
    tipo == :recurso && !haskey(a.creencias, meta) && return true           # imposible: el recurso ya no está
    tipo != :cargar && !le_llega(per, per.pos, 0, a.margen) && return true  # la batería no da
    isempty(a.plan) && return true
    manhattan(per.pos, first(a.plan)) != 1 && return true                 # algo lo ha desviado del plan
    return maximum(first, deseos) > u + a.histeresis                        # algo claramente mejor (histéresis)
end

function decidir!(a::AgenteBDI, per)
    revisar_creencias!(a, per)
    deseos = generar_deseos(a, per)
    if reconsiderar(a, per, deseos)                       # 4. deliberar: elegir la intención
        u, meta, tipo, camino = maximum(deseos)
        a.intencion = (meta, tipo, u)
        a.plan = length(camino) < 2 ? Pos[] : camino[2:end]
        a.deliberaciones += 1
    end
    isempty(a.plan) && return :quieto                     # 5. ejecutar un paso del plan
    return direccion(per.pos, popfirst!(a.plan))
end


#============================================================================
6. COMPARAR ARQUITECTURAS
============================================================================#

"""
    torneo_agentes(agentes; semillas = 1:20, pasos = 300, opciones_mundo...)

Ejecuta cada agente en los mismos mundos (uno por semilla) y devuelve, para cada uno,
la media de puntos, la media de recursos recogidos y en cuántos mundos agotó la
batería. `agentes` es una lista de pares `nombre => constructor` (una función sin
argumentos que crea un agente nuevo: cada mundo empieza con un agente "sin recuerdos").

    torneo_agentes(["reactivo" => () -> AgenteReactivo(reglas_recolector()),
                    "BDI" => () -> AgenteBDI()])
"""
function torneo_agentes(agentes; semillas = 1:20, pasos::Int = 300, opciones_mundo...)
    tabla = []
    for (nombre, crear) in agentes
        rs = [ejecutar_agente(mundo_recolector(; semilla = s, opciones_mundo...), crear(); pasos) for s in semillas]
        push!(tabla, (agente = nombre, puntos = sum(r.puntos for r in rs) / length(rs),
                      recogidos = sum(r.recogidos for r in rs) / length(rs), agotados = count(r.agotado for r in rs)))
    end
    sort!(tabla; by = r -> -r.puntos)
    println(rpad("agente", 16), rpad("puntos (media)", 16), rpad("recogidos", 12), "sin batería")
    for r in tabla
        println(rpad(r.agente, 16), rpad(round(r.puntos, digits = 1), 16), rpad(round(r.recogidos, digits = 1), 12),
                r.agotados, " de ", length(semillas))
    end
    return tabla
end


#============================================================================
7. REPLANIFICAR EN GENERAL
   Un agente que planifica y luego ejecuta "a ciegas" fracasa si el mundo cambia
   mientras actúa. El bucle de MONITORIZACIÓN DE LA EJECUCIÓN comprueba, antes de
   cada acción, que el resto del plan sigue llevando al objetivo, y si no,
   replanifica desde el estado actual. Funciona con cualquier planificador (por
   ejemplo, el de Planificacion.jl) porque todo se le pasa como funciones.
============================================================================#

"""
    ejecutar_con_replanificacion(s0; planificar, aplicar, objetivo, eventos = (s, t) -> s,
                                 max_pasos = 100)

Ejecuta un plan vigilando que siga siendo válido:
- `planificar(s)`: un plan (vector de acciones) desde el estado `s`, o `nothing`;
- `aplicar(s, a)`: el estado tras la acción `a`, o `nothing` si no es aplicable;
- `objetivo(s)`: ¿se ha alcanzado el objetivo?;
- `eventos(s, t)`: cómo cambia el mundo por sí solo en el instante `t` (lo que el
  agente no controla).
Antes de cada acción simula el resto del plan desde el estado REAL; si ya no lleva al
objetivo, replanifica. Devuelve la secuencia de `(estado, accion, replanificado)` y
el número de planes calculados.
"""
function ejecutar_con_replanificacion(s0; planificar, aplicar, objetivo, eventos = (s, t) -> s, max_pasos::Int = 100)
    s = s0
    plan = planificar(s)
    planes = 1
    traza = []
    for t in 1:max_pasos
        objetivo(s) && break
        replanificado = false
        if plan === nothing || !_lleva_al_objetivo(s, plan, aplicar, objetivo)
            plan = planificar(s)
            planes += 1
            replanificado = true
            plan === nothing && (push!(traza, (s, nothing, true)); break)
        end
        a = popfirst!(plan)
        s = aplicar(s, a)
        push!(traza, (s, a, replanificado))
        s = eventos(s, t)
    end
    return (traza = traza, planes = planes, logrado = objetivo(s), estado = s)
end

function _lleva_al_objetivo(s, plan, aplicar, objetivo)
    for a in plan
        s = aplicar(s, a)
        s === nothing && return false
    end
    return objetivo(s)
end
