#============================================================================

Comunicacion.jl — Comunicación y coordinación entre agentes

Varios agentes autónomos, sin memoria compartida ni un control central, solo se
pueden coordinar INTERCAMBIANDO MENSAJES. Esta librería construye, desde cero:
mensajes con intención (actos de habla), una red que puede retrasarlos o
perderlos, protocolos de interacción como máquinas de estados (y un monitor que
comprueba si una conversación los cumple), el reparto de tareas por Contract Net
y las subastas.

    include("../../IALib/Comunicacion.jl")

    tareas = tareas_al_azar(8; semilla = 1)
    r = contract_net([(0.2, 0.2), (0.8, 0.8)], tareas; red = Red(perdida = 0.1))
    r.asignacion, r.coste_total

CONTENIDO
  1. Mensajes y actos de habla .... Mensaje, PERFORMATIVAS
  2. La red ...................... Red, enviar!, entregar!, mostrar_conversacion
  3. Protocolos .................. Protocolo, FIPA_REQUEST, CONTRACT_NET, verificar, verificar_red,
                                   dibujar_protocolo
  4. Reparto de tareas ........... tareas_al_azar, coste_ruta, coste_insercion,
                                   asignar_aleatorio, asignar_voraz, contract_net, dibujar_reparto
  5. Subastas .................... subasta_sobre_cerrado, subasta_inglesa, subasta_holandesa,
                                   puja_veraz, puja_sombreada, ingreso_esperado
  6. Consenso .................... consenso_promedio

Inspirado en la práctica de comunicación de SVRAI. Sin paquetes externos.

============================================================================#

using Random
include("Vis.jl")          # dibujar_ruta_tsp (el reparto de tareas)


#============================================================================
1. MENSAJES Y ACTOS DE HABLA
   Un mensaje entre agentes no es solo un dato: tiene una INTENCIÓN (pedir,
   informar, proponer, aceptar...), su PERFORMATIVA. Los lenguajes de
   comunicación entre agentes (KQML, FIPA-ACL) fijan un repertorio de
   performativas con un significado común.
============================================================================#

"Las performativas de FIPA-ACL que usamos, con su significado."
const PERFORMATIVAS = Dict(
    :request         => "pide al receptor que realice una acción",
    :agree           => "acepta realizar la acción pedida",
    :refuse          => "se niega a realizar la acción pedida",
    :not_understood  => "no ha entendido el mensaje",
    :inform          => "comunica que algo es cierto (p. ej., que la acción se ha hecho)",
    :failure         => "comunica que intentó la acción pero falló",
    :cfp             => "llamada a propuestas (call for proposals): ¿quién puede hacer esto y a qué coste?",
    :propose         => "propone hacer algo a un coste",
    :accept_proposal => "acepta una propuesta",
    :reject_proposal => "rechaza una propuesta")

"""
Un mensaje: su `performativa`, el emisor (`de`) y el receptor (`para`), su
`contenido` (cualquier dato), la `conversacion` a la que pertenece (un número) y el
`protocolo` que siguen los dos agentes en ella.
"""
struct Mensaje
    performativa::Symbol
    de::Symbol
    para::Symbol
    contenido::Any
    conversacion::Int
    protocolo::Symbol
end
Mensaje(perf, de, para, contenido = nothing; conversacion = 0, protocolo = :ninguno) =
    Mensaje(perf, de, para, contenido, conversacion, protocolo)

Base.show(io::IO, m::Mensaje) =
    print(io, m.de, " → ", m.para, ": ", m.performativa, m.contenido === nothing ? "" : "($(m.contenido))")


#============================================================================
2. LA RED
   Una red simulada por instantes (ticks): cada mensaje tarda un número de
   instantes al azar en llegar (LATENCIA), puede PERDERSE con una probabilidad
   dada, y los agentes CAÍDOS ni envían ni reciben. Todo lo enviado queda en la
   BITÁCORA, para analizar después las conversaciones.
============================================================================#

"""
Una red de comunicación simulada.
- `latencia`: rango de instantes que tarda un mensaje (p. ej. `1:3`);
- `perdida`: probabilidad de que un mensaje se pierda;
- `caidos`: agentes que no funcionan (sus mensajes no salen ni les llegan).
Guarda la `bitacora` de todo lo enviado (con el instante y si se perdió).
"""
mutable struct Red
    latencia::UnitRange{Int}
    perdida::Float64
    caidos::Set{Symbol}
    tick::Int
    pendientes::Vector{Tuple{Int, Mensaje}}             # (instante de llegada, mensaje)
    bitacora::Vector{NamedTuple}
    rng::MersenneTwister
end
Red(; latencia = 1:1, perdida = 0.0, caidos = Symbol[], semilla = 1) =
    Red(latencia, perdida, Set{Symbol}(caidos), 0, Tuple{Int, Mensaje}[], NamedTuple[], MersenneTwister(semilla))

"""
    enviar!(red, mensaje)

Envía un mensaje: se apunta en la bitácora y llegará dentro de unos instantes (según
la latencia), salvo que se pierda o que el emisor o el receptor estén caídos.
"""
function enviar!(red::Red, m::Mensaje)
    perdido = m.de in red.caidos || m.para in red.caidos || rand(red.rng) < red.perdida
    push!(red.bitacora, (tick = red.tick, mensaje = m, perdido = perdido))
    perdido || push!(red.pendientes, (red.tick + rand(red.rng, red.latencia), m))
    return nothing
end

"""
    entregar!(red) -> mensajes

Avanza un instante y devuelve los mensajes que llegan en él (en el orden en que se
enviaron).
"""
function entregar!(red::Red)
    red.tick += 1
    llegan = [m for (t, m) in red.pendientes if t <= red.tick]
    filter!(((t, _),) -> t > red.tick, red.pendientes)
    return llegan
end

"""
    mostrar_conversacion(red; conversacion = nothing, agentes = nothing, max_mensajes = 60)

Escribe la bitácora como un DIAGRAMA DE SECUENCIA: una columna (una línea vertical │)
por agente y, en cada fila, un mensaje, con el instante en que se envió y una flecha
del emisor al receptor con la performativa y el contenido. Los mensajes perdidos se
dibujan con una línea de puntos que acaba en ✗ antes de llegar:

    instante    gestor          robot1          robot2
    t=  0         │─────cfp 3─────▶│               │
    t=  1         │◀─propose 0.21──│               │
    t=  1         │✗┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄propose 0.4┄┄┄┄│

`conversacion` puede ser un número o una colección de números (solo esas
conversaciones); `agentes`, el orden de las columnas (por defecto, el de aparición).
"""
function mostrar_conversacion(red::Red; conversacion = nothing, agentes = nothing, max_mensajes::Int = 60)
    elegidas = conversacion === nothing ? nothing : (conversacion isa Integer ? (conversacion,) : conversacion)
    registros = [r for r in red.bitacora if elegidas === nothing || r.mensaje.conversacion in elegidas]
    isempty(registros) && return println("(no hay mensajes)")
    # Las columnas: un agente cada una, en el orden en que aparecen
    if agentes === nothing
        agentes = Symbol[]
        for r in registros, a in (r.mensaje.de, r.mensaje.para)
            a in agentes || push!(agentes, a)
        end
    end
    columna = Dict(a => i for (i, a) in enumerate(agentes))
    # El rótulo de cada flecha: la performativa (con guiones, como en FIPA) y el contenido
    function rotulo(m)
        p = replace(string(m.performativa), "_" => "-")
        m.contenido === nothing && return p
        c = string(m.contenido)
        return p * " " * (length(c) > 14 ? first(c, 13) * "…" : c)
    end
    rotulos = [rotulo(r.mensaje) for r in registros]
    ancho = max(12, maximum(length.(string.(agentes))) + 2, maximum(length.(rotulos)) + 6)   # de cada columna
    centro(i) = (i - 1) * ancho + ancho ÷ 2 + 1
    total = length(agentes) * ancho
    # Cabecera: los nombres centrados sobre su columna
    cabecera = fill(' ', total)
    for (i, a) in enumerate(agentes)
        nombre = collect(string(a))
        inicio = clamp(centro(i) - length(nombre) ÷ 2, 1, total - length(nombre) + 1)
        cabecera[inicio:inicio + length(nombre) - 1] = nombre
    end
    println("instante ", String(cabecera))
    # Una fila por mensaje
    for (k, r) in enumerate(registros)
        if k > max_mensajes
            println("   … (", length(registros) - max_mensajes, " mensajes más)")
            break
        end
        fila = fill(' ', total)
        for i in eachindex(agentes)
            fila[centro(i)] = '│'
        end
        m, texto = r.mensaje, collect(rotulos[k])
        a, b = centro(columna[m.de]), centro(columna[m.para])
        if a == b                                                   # un mensaje a sí mismo
            s = collect(" ↺ " * rotulos[k])
            n = min(length(s), total - a)
            fila[a+1:a+n] = s[1:n]
        else
            izquierda, derecha = min(a, b) + 1, max(a, b) - 1       # el tramo de la flecha
            fila[izquierda:derecha] .= r.perdido ? '┄' : '─'
            if b > a                                                # hacia la derecha: la punta junto al receptor
                fila[derecha] = r.perdido ? '✗' : '▶'
            else
                fila[izquierda] = r.perdido ? '✗' : '◀'
            end
            hueco = derecha - izquierda + 1 - 4                     # espacio para el rótulo, sin tocar las puntas
            texto = length(texto) > hueco ? texto[1:max(hueco, 0)] : texto
            inicio = izquierda + 2 + (hueco - length(texto)) ÷ 2
            fila[inicio:inicio + length(texto) - 1] = texto
        end
        println("t=", lpad(r.tick, 3), "    ", String(fila))
    end
end


#============================================================================
3. PROTOCOLOS DE INTERACCIÓN
   Un protocolo dice qué mensajes son válidos en cada momento de una
   conversación: es una MÁQUINA DE ESTADOS (un autómata) cuyas transiciones son
   performativas, y cada performativa solo la puede decir uno de los ROLES
   (quien inicia la conversación o quien participa en ella).
============================================================================#

"""
Un protocolo: su `nombre`, el estado `inicio`, las `transiciones` (estado,
performativa) => estado siguiente, el rol que puede decir cada performativa
(`:iniciador` o `:participante`) y los estados `finales`.
"""
struct Protocolo
    nombre::Symbol
    inicio::Symbol
    transiciones::Dict{Tuple{Symbol, Symbol}, Symbol}
    roles::Dict{Symbol, Symbol}
    finales::Set{Symbol}
end

"FIPA-Request: el iniciador pide una acción; el participante acepta o se niega y, si aceptó, informa del resultado."
const FIPA_REQUEST = Protocolo(:fipa_request, :inicio,
    Dict((:inicio, :request) => :pedido,
         (:pedido, :agree) => :aceptado, (:pedido, :refuse) => :rechazado,
         (:pedido, :not_understood) => :incomprendido,
         (:aceptado, :inform) => :hecho, (:aceptado, :failure) => :fallido),
    Dict(:request => :iniciador, :agree => :participante, :refuse => :participante,
         :not_understood => :participante, :inform => :participante, :failure => :participante),
    Set([:rechazado, :incomprendido, :hecho, :fallido]))

"""
Contract Net (visto desde UN participante): el gestor llama a propuestas (cfp); el
participante propone un coste o se niega; el gestor acepta o rechaza la propuesta;
si la aceptó, el participante informa de que lo ha hecho (o de que ha fallado).
"""
const CONTRACT_NET = Protocolo(:contract_net, :inicio,
    Dict((:inicio, :cfp) => :llamado,
         (:llamado, :propose) => :propuesto, (:llamado, :refuse) => :rechazado,
         (:propuesto, :accept_proposal) => :adjudicado, (:propuesto, :reject_proposal) => :descartado,
         (:adjudicado, :inform) => :hecho, (:adjudicado, :failure) => :fallido),
    Dict(:cfp => :iniciador, :propose => :participante, :refuse => :participante,
         :accept_proposal => :iniciador, :reject_proposal => :iniciador,
         :inform => :participante, :failure => :participante),
    Set([:rechazado, :descartado, :hecho, :fallido]))

"""
    verificar(protocolo, mensajes) -> (resultado, estado, detalle)

Comprueba si una conversación (los mensajes entre DOS agentes, en orden) cumple el
protocolo, recorriendo su autómata: el resultado es `:conforme` (acaba en un estado
final), `:incompleta` (todo correcto, pero no ha terminado) o `:violacion` (un
mensaje no permitido en su estado, o dicho por quien no le corresponde).
"""
function verificar(p::Protocolo, mensajes::AbstractVector{Mensaje})
    isempty(mensajes) && return (resultado = :incompleta, estado = p.inicio, detalle = "sin mensajes")
    iniciador = first(mensajes).de
    estado = p.inicio
    for m in mensajes
        rol = m.de == iniciador ? :iniciador : :participante
        haskey(p.roles, m.performativa) ||
            return (resultado = :violacion, estado = estado, detalle = "'$(m.performativa)' no es de este protocolo")
        p.roles[m.performativa] == rol ||
            return (resultado = :violacion, estado = estado, detalle = "$(m.de) dice '$(m.performativa)', que no le corresponde")
        siguiente = get(p.transiciones, (estado, m.performativa), nothing)
        siguiente === nothing &&
            return (resultado = :violacion, estado = estado, detalle = "'$(m.performativa)' no está permitido en el estado '$estado'")
        estado = siguiente
    end
    return (resultado = estado in p.finales ? :conforme : :incompleta, estado = estado, detalle = "")
end

"""
    verificar_red(red, protocolo)

Verifica todas las conversaciones de la bitácora que siguen el protocolo (una por
conversación y pareja de agentes, solo con los mensajes que llegaron). Devuelve una
lista de `(conversacion, pareja, resultado, estado, detalle)`.
"""
function verificar_red(red::Red, p::Protocolo)
    grupos = Dict{Tuple{Int, Tuple{Symbol, Symbol}}, Vector{Mensaje}}()
    orden = Tuple{Int, Tuple{Symbol, Symbol}}[]
    for r in red.bitacora
        m = r.mensaje
        (m.protocolo == p.nombre && !r.perdido) || continue
        clave = (m.conversacion, minmax(m.de, m.para))
        haskey(grupos, clave) || (grupos[clave] = Mensaje[]; push!(orden, clave))
        push!(grupos[clave], m)
    end
    return [merge((conversacion = c, pareja = par), verificar(p, grupos[(c, par)])) for (c, par) in orden]
end


"""
    dibujar_protocolo(protocolo; titulo = nombre del protocolo)

Dibuja el autómata del protocolo: un punto por estado (el inicial, los intermedios
y los finales, de distinto color) y una flecha por transición, con su performativa y
quién la dice (I = iniciador, P = participante). Cada fila es un nivel: los estados a
la misma distancia (en mensajes) del inicio; a la izquierda, los estados en los que
la conversación sigue, y a la derecha, los finales.
"""
function dibujar_protocolo(p::Protocolo; titulo = string(p.nombre))
    # Grafo: estado => estados siguientes, con la performativa de cada flecha
    siguientes = Dict{Symbol, Vector{Tuple{Symbol, Symbol}}}()     # estado => [(performativa, estado)]
    for ((s, perf), s2) in p.transiciones
        push!(get!(siguientes, s, Tuple{Symbol, Symbol}[]), (perf, s2))
    end
    # Nivel de cada estado: su distancia al inicio (búsqueda en anchura)
    nivel = Dict(p.inicio => 0)
    frontera = [p.inicio]
    while !isempty(frontera)
        s = popfirst!(frontera)
        for (_, s2) in sort(get(siguientes, s, Tuple{Symbol, Symbol}[]))
            haskey(nivel, s2) || (nivel[s2] = nivel[s] + 1; push!(frontera, s2))
        end
    end
    # Posiciones: una fila por nivel; primero los estados no finales, después los finales
    pos = Dict{Symbol, Tuple{Float64, Float64}}()
    for k in 0:maximum(values(nivel))
        del_nivel = sort([s for (s, n) in nivel if n == k]; by = s -> (s in p.finales, string(s)))
        for (j, s) in enumerate(del_nivel)
            pos[s] = (3.5 * (j - 1), -1.0 * k)
        end
    end
    ancho = maximum(first(xy) for xy in values(pos))
    fig = plot(legend = :topright, axis = false, grid = false, ticks = false, title = titulo,
               titlefontsize = 11, size = (720, 120 + 110 * maximum(values(nivel))),
               xlims = (-3.0, ancho + 2.8), ylims = (-maximum(values(nivel)) - 0.3, 0.4))
    # Flechas, acortadas para no tapar los estados, con su rótulo
    for (s, salidas) in siguientes, (perf, s2) in salidas
        (x1, y1), (x2, y2) = pos[s], pos[s2]
        d = hypot(x2 - x1, y2 - y1)
        a, b = 0.12 / d, 1 - 0.12 / d
        plot!(fig, [x1 + a * (x2 - x1), x1 + b * (x2 - x1)], [y1 + a * (y2 - y1), y1 + b * (y2 - y1)],
              arrow = true, color = :gray45, linewidth = 1.5, label = "")
        rotulo = string(perf, p.roles[perf] == :iniciador ? " (I)" : " (P)")
        if x1 == x2                                         # flecha vertical: rótulo a la izquierda
            annotate!(fig, x1 - 0.12, (y1 + y2) / 2, text(rotulo, 8, :right, :gray20))
        else                                                # flecha oblicua: rótulo encima (más lejos
            f = x2 - x1 > 4 ? 0.6 : 0.35                    # del origen si es la segunda flecha oblicua)
            annotate!(fig, x1 + f * (x2 - x1) + 0.1, y1 + f * (y2 - y1) + 0.08, text(rotulo, 8, :left, :gray20))
        end
    end
    # Estados: el color dice su tipo; el nombre, a su lado
    for (tipo, color) in [("inicio", PALETA[3]), ("intermedio", PALETA[1]), ("final", PALETA[2])]
        estados = [s for s in keys(pos) if (s == p.inicio ? "inicio" : s in p.finales ? "final" : "intermedio") == tipo]
        isempty(estados) && continue
        scatter!(fig, [pos[s][1] for s in estados], [pos[s][2] for s in estados], markersize = 9,
                 color = color, markerstrokecolor = :gray30, label = tipo)
        for s in estados
            x, y = pos[s]
            if x == 0                                       # columna izquierda: nombre a la izquierda
                annotate!(fig, x - 0.2, y + 0.18, text(string(s), 9, :right, :black))
            else
                annotate!(fig, x + 0.2, y, text(string(s), 9, :left, :black))
            end
        end
    end
    return fig
end


#============================================================================
4. REPARTO DE TAREAS
   Unos robots, cada uno en su base, deben repartirse unas tareas repartidas
   por el plano (visitar unos puntos). Cada robot recorre sus tareas y vuelve
   a su base: su coste es la longitud de esa ruta (un pequeño problema del
   viajante, como en el tema de Búsqueda por Optimización).
   - Sin comunicación: reparto al azar, o un reparto VORAZ CENTRALIZADO (alguien
     que lo sabe todo decide).
   - CONTRACT NET: un gestor subasta cada tarea; cada robot propone su coste
     MARGINAL (cuánto le alarga la ruta) y la tarea va al que menos pide.
============================================================================#

const Punto = Tuple{Float64, Float64}
"""
    distancia(a, b) -> Float64

La distancia euclídea entre dos puntos del plano, dados como tuplas `(x, y)`: el coste
de ir de uno a otro en el reparto de tareas.
"""
distancia(a, b) = hypot(a[1] - b[1], a[2] - b[2])

"`n` tareas (puntos) al azar en el cuadrado [0, 1] × [0, 1]."
tareas_al_azar(n::Int; semilla = 1) = (rng = MersenneTwister(semilla); [(rand(rng), rand(rng)) for _ in 1:n])

"Longitud de la ruta base → tareas (en ese orden) → base."
function coste_ruta(base, ruta)
    isempty(ruta) && return 0.0
    puntos = vcat([base], ruta, [base])
    return sum(distancia(puntos[k], puntos[k + 1]) for k in 1:length(puntos) - 1)
end

"""
    coste_insercion(base, ruta, tarea) -> (incremento, posicion)

Lo que aumenta la ruta al insertar la tarea en el mejor sitio posible (y en cuál):
el coste MARGINAL que propone un robot en Contract Net.
"""
function coste_insercion(base, ruta, tarea)
    actual = coste_ruta(base, ruta)
    mejor = (Inf, 1)
    for k in 1:length(ruta) + 1
        nueva = vcat(ruta[1:k-1], [tarea], ruta[k:end])
        mejor = min(mejor, (coste_ruta(base, nueva) - actual, k))
    end
    return mejor
end

_resumen(bases, rutas) = (rutas = rutas, costes = [coste_ruta(b, r) for (b, r) in zip(bases, rutas)],
                          coste_total = sum(coste_ruta(b, r) for (b, r) in zip(bases, rutas)),
                          tiempo = maximum(coste_ruta(b, r) for (b, r) in zip(bases, rutas)))

"Reparto al azar (referencia): cada tarea a un robot cualquiera, que la inserta en su mejor sitio."
function asignar_aleatorio(bases, tareas; semilla = 1)
    rng = MersenneTwister(semilla)
    rutas = [eltype(tareas)[] for _ in bases]
    for t in tareas
        i = rand(rng, eachindex(bases))
        _, k = coste_insercion(bases[i], rutas[i], t)
        insert!(rutas[i], k, t)
    end
    return _resumen(bases, rutas)
end

"Reparto voraz centralizado: cada tarea, en orden, al robot al que menos le cuesta (sin mensajes: alguien lo sabe todo)."
function asignar_voraz(bases, tareas)
    rutas = [eltype(tareas)[] for _ in bases]
    for t in tareas
        costes = [coste_insercion(b, r, t) for (b, r) in zip(bases, rutas)]
        i = argmin(first.(costes))
        insert!(rutas[i], costes[i][2], t)
    end
    return _resumen(bases, rutas)
end

"""
    contract_net(bases, tareas; red = Red(), plazo = 3, reintentos = 2, capacidad = typemax(Int),
                 nombres = nothing, oferta = :marginal, paralelas = 1, idempotente = true)

Reparte las tareas por CONTRACT NET, una subasta por tarea, a través de la red:
  1. el gestor envía `:cfp` (con el número de la tarea) a todos los robots;
  2. cada robot responde `:propose` con su coste, o `:refuse` si ya tiene `capacidad`
     tareas (un robot caído no responde);
  3. al cumplirse el `plazo` (en instantes), el gestor acepta la propuesta más barata
     (`:accept_proposal`) y rechaza las demás (`:reject_proposal`);
  4. el robot que recibe el `:accept_proposal` mete la tarea en su ruta y responde
     `:inform`; si el gestor no recibe ese informe en otro `plazo`, no sabe si el robot
     se ha enterado, y repite la subasta.
Lo que propone cada robot lo fija `oferta`: `:marginal` (lo que le alarga la ruta, y
el reparto tiende a minimizar el coste TOTAL) o `:total` (la longitud que tendría su ruta
con la tarea, y el reparto tiende a minimizar el TIEMPO, la ruta más larga).
Si una subasta fracasa (no llega ninguna propuesta, o no llega el informe), se repite
(hasta `reintentos` veces); si aun así fracasa, la tarea queda sin asignar PARA EL GESTOR.

- `paralelas`: cuántas subastas se abren a la vez. Con `1` (secuenciales), cada robot
  propone conociendo ya las tareas que ha ganado antes; con más, propone para varias
  tareas a la vez con la misma ruta, sin saber cuáles acabará ganando: se tarda menos
  (en instantes), pero las propuestas son peores.
- `idempotente`: si es `true`, un robot que recibe la adjudicación de una tarea que YA
  tiene (porque se perdió su informe y el gestor repitió la subasta) no la añade otra
  vez; si es `false`, la añade, y la tarea se hace dos veces.

Devuelve las rutas, sus costes, la asignación (según el gestor), las tareas sin asignar
(según el gestor), las `duplicadas` (tareas que hará más de un robot, o un robot dos
veces), las `olvidadas` (tareas que no hará nadie), el número de mensajes, los
`instantes` que ha durado y la red (con su bitácora, para analizar las conversaciones).
"""
function contract_net(bases, tareas; red::Red = Red(), plazo::Int = 3, reintentos::Int = 2,
                      capacidad::Int = typemax(Int), nombres = nothing, oferta::Symbol = :marginal,
                      paralelas::Int = 1, idempotente::Bool = true)
    nombres = nombres === nothing ? [Symbol("robot", i) for i in eachindex(bases)] : nombres
    indice = Dict(n => i for (i, n) in enumerate(nombres))
    suyas = [Int[] for _ in bases]                    # las tareas de cada robot (sus números), en el orden de su ruta
    ruta_de(i) = tareas[suyas[i]]

    # Lo que hace un ROBOT con cada mensaje que le llega (sea cuando sea)
    function atender!(m::Mensaje)
        i, k = indice[m.para], m.contenido
        if m.performativa == :cfp
            if length(suyas[i]) >= capacidad                           # lleno: se niega
                enviar!(red, Mensaje(:refuse, m.para, :gestor, k; conversacion = m.conversacion, protocolo = :contract_net))
            else
                coste, _ = coste_insercion(bases[i], ruta_de(i), tareas[k])
                oferta == :total && (coste += coste_ruta(bases[i], ruta_de(i)))   # la ruta entera, no el incremento
                enviar!(red, Mensaje(:propose, m.para, :gestor, round(coste, digits = 3);
                                     conversacion = m.conversacion, protocolo = :contract_net))
            end
        elseif m.performativa == :accept_proposal
            if !(idempotente && k in suyas[i])                          # ¿ya la tenía?
                _, posicion = coste_insercion(bases[i], ruta_de(i), tareas[k])
                insert!(suyas[i], posicion, k)
            end
            enviar!(red, Mensaje(:inform, m.para, :gestor, k; conversacion = m.conversacion, protocolo = :contract_net))
        end                                                             # un reject_proposal no requiere nada
    end

    # Avanza `plazo` instantes: los robots atienden lo que les llega y el gestor recoge lo suyo
    function esperar()
        para_gestor = Mensaje[]
        for _ in 1:plazo, m in entregar!(red)
            m.para == :gestor ? push!(para_gestor, m) : atender!(m)
        end
        return para_gestor
    end

    asignacion = Dict{Int, Symbol}()
    sin_asignar = Int[]
    pendientes = [(k, reintentos) for k in eachindex(tareas)]          # (tarea, reintentos que le quedan)
    conv = 0
    while !isempty(pendientes)
        lote = splice!(pendientes, 1:min(paralelas, length(pendientes)))
        fracasos = Tuple{Int, Int}[]
        # 1-2. Anuncio de las tareas del lote y propuestas
        conversaciones = Dict{Int, Int}()                               # conversación => tarea
        for (k, _) in lote
            conv += 1
            conversaciones[conv] = k
            for n in nombres
                enviar!(red, Mensaje(:cfp, :gestor, n, k; conversacion = conv, protocolo = :contract_net))
            end
        end
        propuestas = Dict(c => Tuple{Float64, Symbol}[] for c in keys(conversaciones))
        for m in esperar()
            m.performativa == :propose && haskey(propuestas, m.conversacion) &&
                push!(propuestas[m.conversacion], (m.contenido, m.de))
        end
        # 3. Adjudicación de cada tarea del lote
        ganadores = Dict{Int, Symbol}()                                 # conversación => ganador
        for c in sort(collect(keys(conversaciones)))
            k = conversaciones[c]
            if isempty(propuestas[c])
                push!(fracasos, (k, c))                                 # nadie respondió a tiempo
                continue
            end
            _, ganador = minimum(propuestas[c])
            ganadores[c] = ganador
            for (_, n) in propuestas[c]
                enviar!(red, Mensaje(n == ganador ? :accept_proposal : :reject_proposal, :gestor, n, k;
                                     conversacion = c, protocolo = :contract_net))
            end
        end
        # 4. Confirmaciones: el gestor solo da la tarea por asignada si recibe el inform
        if !isempty(ganadores)
            confirmadas = Set(m.conversacion for m in esperar() if m.performativa == :inform)
            for (c, ganador) in ganadores
                k = conversaciones[c]
                c in confirmadas ? (asignacion[k] = ganador) : push!(fracasos, (k, c))
            end
        end
        # Las subastas fracasadas se repiten (las primeras de la cola) si quedan reintentos
        quedan = Dict(lote)
        for (k, _) in reverse(sort(fracasos))
            quedan[k] > 0 ? pushfirst!(pendientes, (k, quedan[k] - 1)) : push!(sin_asignar, k)
        end
    end
    # Los mensajes que aún viajan por la red también llegan (y los robots actúan)
    while !isempty(red.pendientes)
        for m in entregar!(red)
            m.para == :gestor || atender!(m)
        end
    end
    veces = [sum(count(==(k), s) for s in suyas) for k in eachindex(tareas)]   # cuántas veces se hará cada tarea
    rutas = [ruta_de(i) for i in eachindex(bases)]
    return merge(_resumen(bases, rutas), (asignacion = asignacion, sin_asignar = sort(sin_asignar),
                 duplicadas = findall(>(1), veces), olvidadas = findall(==(0), veces),
                 mensajes = length(red.bitacora), instantes = red.tick, red = red))
end

"""
    dibujar_reparto(bases, rutas; titulo = "")

Dibuja las rutas de los robots (cada una con su color), con `dibujar_ruta_tsp` de
Vis.jl: la base de cada robot, sus tareas y la vuelta a la base.
"""
function dibujar_reparto(bases, rutas; titulo = "")
    p = plot(aspect_ratio = :equal, legend = :outerright, title = titulo, titlefontsize = 11,
             xlims = (-0.05, 1.05), ylims = (-0.05, 1.05), size = (620, 500))
    for (i, (b, r)) in enumerate(zip(bases, rutas))
        puntos = vcat([b], r, [b])
        c = PALETA[mod1(i, length(PALETA))]
        plot!(p, first.(puntos), last.(puntos), color = c, linewidth = 2, label = "robot $i ($(length(r)) tareas)")
        scatter!(p, first.(r), last.(r), color = c, markersize = 5, label = "")
        scatter!(p, [b[1]], [b[2]], color = c, markershape = :square, markersize = 9, label = "")
    end
    return p
end


#============================================================================
5. SUBASTAS
   Una subasta asigna un bien al agente que más lo valora... si los agentes
   pujan de forma sincera, lo que depende de las REGLAS. Cada agente tiene una
   VALORACIÓN privada v; si gana pagando p, su utilidad es v − p.
   - Sobre cerrado, PRIMER precio: gana la puja más alta y paga lo que pujó.
     Pujar la valoración da utilidad 0: conviene pujar MENOS ("sombrear").
   - Sobre cerrado, SEGUNDO precio (Vickrey): gana la más alta y paga la
     SEGUNDA. Pujar la valoración es una estrategia (débilmente) DOMINANTE.
   - Inglesa (el precio sube hasta que solo queda uno) y holandesa (el precio
     baja hasta que alguien acepta): equivalen a la de segundo y a la de primer
     precio, respectivamente.
============================================================================#

"""
    subasta_sobre_cerrado(pujas; precio = :segundo) -> (ganador, pago)

`pujas` es un diccionario agente => puja. Gana la puja más alta; paga su puja (`precio
= :primero`) o la segunda más alta (`precio = :segundo`, Vickrey).
"""
function subasta_sobre_cerrado(pujas::AbstractDict; precio::Symbol = :segundo)
    orden = sort(collect(pujas); by = last, rev = true)
    ganador, mayor = orden[1]
    pago = precio == :primero ? mayor : (length(orden) > 1 ? orden[2][2] : 0.0)
    return (ganador = ganador, pago = pago)
end

"""
    subasta_inglesa(valoraciones; incremento = 1.0, salida = 0.0)

Subasta ascendente: el precio sube de `incremento` en `incremento` y cada agente sigue
pujando mientras el precio no supere su valoración. Cuando solo queda uno, gana y paga
el precio al que se retiró el último rival (≈ la segunda valoración más alta).
"""
function subasta_inglesa(valoraciones::AbstractDict; incremento = 1.0, salida = 0.0)
    precio = salida
    activos = collect(keys(valoraciones))
    rondas = 0
    while length(activos) > 1
        siguiente = precio + incremento
        siguen = [a for a in activos if valoraciones[a] >= siguiente]
        isempty(siguen) && break
        activos, precio = siguen, siguiente
        rondas += 1
    end
    ganador = length(activos) == 1 ? only(activos) : argmax(a -> valoraciones[a], activos)
    return (ganador = ganador, pago = precio, rondas = rondas)
end

"""
    subasta_holandesa(pujas; inicio = 100.0, decremento = 1.0)

Subasta descendente: el precio baja desde `inicio` y gana el primer agente que lo
acepta, al precio en ese momento. Cada agente acepta cuando el precio baja hasta su
`puja` (lo que está dispuesto a pagar), así que equivale al primer precio.
"""
function subasta_holandesa(pujas::AbstractDict; inicio = 100.0, decremento = 1.0)
    precio = inicio
    while precio > 0
        dispuestos = [a for (a, p) in pujas if p >= precio]
        isempty(dispuestos) || return (ganador = argmax(a -> pujas[a], dispuestos), pago = precio)
        precio -= decremento
    end
    return (ganador = nothing, pago = 0.0)
end

"""
    ingreso_esperado(n; precio = :segundo, puja = puja_veraz, simulaciones = 10_000, semilla = 1)

Simula muchas subastas de sobre cerrado con `n` pujadores cuyas valoraciones son
uniformes en [0, 1] y que pujan `puja(v, n)`. Devuelve el `ingreso` medio del
vendedor (lo que paga el ganador) y la `eficiencia`: la proporción de subastas que
gana quien más valora el bien.
"""
function ingreso_esperado(n::Int; precio::Symbol = :segundo, puja = puja_veraz,
                          simulaciones::Int = 10_000, semilla = 1)
    rng = MersenneTwister(semilla)
    ingreso, eficientes = 0.0, 0
    for _ in 1:simulaciones
        valoraciones = rand(rng, n)
        pujas = Dict(i => puja(valoraciones[i], n) for i in 1:n)
        r = subasta_sobre_cerrado(pujas; precio = precio)
        ingreso += r.pago
        eficientes += r.ganador == argmax(valoraciones)
    end
    return (ingreso = ingreso / simulaciones, eficiencia = eficientes / simulaciones)
end

"Pujar lo que vale el bien para uno (lo óptimo en la subasta de segundo precio)."
puja_veraz(v, n) = v

"""
Pujar por debajo de la valoración en la de primer precio: con `n` pujadores cuyas
valoraciones son uniformes en [0, 1], el equilibrio es pujar `v (n − 1) / n`.
"""
puja_sombreada(v, n) = v * (n - 1) / n


#============================================================================
6. CONSENSO
   Coordinarse sin negociar: cada agente solo habla con sus vecinos, y en cada
   ronda sustituye su valor por la media del suyo y los de sus vecinos. Si la
   vecindad es simétrica (si j es vecino de i, i lo es de j) y la red está
   conectada, todos acaban con el mismo valor sin que nadie lo dirija: la media
   ponderada por 1 + número de vecinos (la media, si el grafo es regular).
============================================================================#

"""
    consenso_promedio(valores, vecinos; rondas = 30)

`valores`: el valor inicial de cada agente (Dict agente => número); `vecinos`: con
quién habla cada uno (Dict agente => [agentes]). En cada ronda, cada agente toma la
media de su valor y los de sus vecinos. Devuelve la historia (una fila por ronda, una
columna por agente, en el orden de `sort(collect(keys(valores)))`).
"""
function consenso_promedio(valores::AbstractDict, vecinos::AbstractDict; rondas::Int = 30)
    agentes = sort(collect(keys(valores)))
    x = Dict(valores)
    historia = zeros(rondas + 1, length(agentes))
    historia[1, :] = [x[a] for a in agentes]
    for r in 1:rondas
        x = Dict(a => (x[a] + sum((x[v] for v in vecinos[a]); init = 0.0)) / (1 + length(vecinos[a])) for a in agentes)
        historia[r + 1, :] = [x[a] for a in agentes]
    end
    return historia
end
