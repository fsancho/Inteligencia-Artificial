#============================================================================

Planificacion.jl — Planificación simbólica (STRIPS) para el libro

Un problema de planificación es un problema de búsqueda en un espacio de
estados en el que los estados y las acciones tienen ESTRUCTURA:

  · un ESTADO es el conjunto de hechos (átomos sin variables) que son ciertos,
    por ejemplo {ontable(a), on(b, a), clear(b), handempty};
  · una ACCIÓN tiene precondiciones (hechos que deben ser ciertos, o falsos)
    y efectos (hechos que añade y hechos que borra).

La librería lee dominios y problemas escritos en PDDL (el subconjunto STRIPS,
con tipos, igualdad y precondiciones negativas), instancia las acciones sobre
los objetos del problema y construye la función `vecinos` que necesitan los
algoritmos de búsqueda de `Search.jl` (BFS, DFS, A*...): planificar es BUSCAR,
y los planificadores de este fichero son esos mismos algoritmos.

CÓMO CARGARLA (desde la carpeta de una práctica):

    include("../../IALib/Planificacion.jl")     # carga también Search.jl

ÍNDICE
  1. Átomos, estados y acciones ..... Atomo, Esquema, Accion, Dominio, Problema
  2. Lectura de PDDL ................ dominio_pddl, problema_pddl, leer_dominio,
                                       leer_problema, atomo, atomos
  3. Acciones fundamentadas ......... fundamentar, acciones_fundamentadas, accion
  4. Progresión (hacia adelante) .... aplicable, aplicar, aplicables, simular,
                                       cumple_objetivo, es_plan, vecinos_progresion
  5. Regresión (hacia atrás) ........ relevante, regresar, vecinos_regresion
  6. Planificadores ................. planificar, planificar_hacia_atras
  7. Heurísticas .................... h_objetivos, h_max, h_add, costes_relajados,
                                       h_pendientes (para la regresión)
  8. Utilidades ..................... ordenar, pilas_bloques (para dibujar_bloques de Vis.jl)

LIMITACIONES (a propósito): no hay efectos condicionales, cuantificadores,
disyunciones ni fluentes numéricos. Son extensiones de PDDL que no cambian la
idea central (planificar = buscar) y complicarían mucho el código.

============================================================================#

include("Search.jl")


#============================================================================
1. ÁTOMOS, ESTADOS Y ACCIONES
============================================================================#

"""
    Atomo(predicado, argumentos)

Un átomo de primer orden: `on(a, b)` es `Atomo(:on, (:a, :b))`. Los argumentos
que empiezan por `?` son VARIABLES (`on(?x, ?y)`); un átomo sin variables es un
HECHO. Un ESTADO es un `Set{Atomo}` con los hechos que son ciertos en él
(hipótesis del mundo cerrado: lo que no está, es falso).
"""
struct Atomo
    predicado::Symbol
    argumentos::Tuple{Vararg{Symbol}}
end

# Dos átomos son iguales si tienen el mismo predicado y los mismos argumentos
Base.:(==)(p::Atomo, q::Atomo) = p.predicado == q.predicado && p.argumentos == q.argumentos
Base.hash(p::Atomo, h::UInt) = hash(p.argumentos, hash(p.predicado, h))
Base.isless(p::Atomo, q::Atomo) = string(p) < string(q)

# Se muestran como en lógica: on(a, b), handempty
function Base.show(io::IO, p::Atomo)
    if p.predicado == :(=)                           # la igualdad, como en matemáticas: ?x = ?y
        return print(io, p.argumentos[1], " = ", p.argumentos[2])
    end
    print(io, p.predicado)
    if !isempty(p.argumentos)
        print(io, "(", join(p.argumentos, ", "), ")")
    end
end

"¿Es `x` una variable de un esquema? En PDDL las variables empiezan por `?` (p. ej. `Symbol(\"?x\")`)."
es_variable(x::Symbol) = startswith(string(x), "?")
"¿Es el átomo `p` una igualdad `(= ?x ?y)`? Se resuelven al fundamentar, porque no dependen del estado."
es_igualdad(p::Atomo) = p.predicado == :(=)

"""
    Esquema

Un ESQUEMA DE ACCIÓN (operador): nombre, parámetros (variables con su tipo),
precondiciones positivas `pre`, precondiciones negativas `pre_neg` (átomos que
deben ser FALSOS), y efectos: los átomos que `añade` y los que `borra`.
"""
struct Esquema
    nombre::Symbol
    parametros::Vector{Symbol}     # [:?x, :?y]
    tipos::Vector{Symbol}          # [:block, :block]
    pre::Vector{Atomo}
    pre_neg::Vector{Atomo}
    añade::Vector{Atomo}
    borra::Vector{Atomo}
end

"""
    Accion

Una ACCIÓN FUNDAMENTADA: un esquema con sus parámetros sustituidos por objetos
concretos, por ejemplo `stack(a, b)`. Sus precondiciones y efectos ya son hechos.
"""
struct Accion
    nombre::Symbol
    argumentos::Vector{Symbol}
    pre::Vector{Atomo}
    pre_neg::Vector{Atomo}
    añade::Vector{Atomo}
    borra::Vector{Atomo}
end

function Base.show(io::IO, a::Accion)
    print(io, a.nombre, "(", join(a.argumentos, ", "), ")")
end

"""
    Dominio

La "física" del problema: tipos (cada tipo con su supertipo), constantes,
predicados y esquemas de acción. Sirve para muchos problemas distintos.
"""
struct Dominio
    nombre::Symbol
    supertipo::Dict{Symbol, Symbol}       # :truck => :vehicle, :vehicle => :object
    constantes::Vector{Tuple{Symbol, Symbol}}
    predicados::Vector{Atomo}
    esquemas::Vector{Esquema}
end

"""
    Problema

Un problema concreto de un dominio: objetos (con su tipo), estado inicial y
objetivo (hechos que deben ser ciertos, `objetivo`, y falsos, `objetivo_neg`).
Guarda las acciones fundamentadas la primera vez que se calculan.
"""
mutable struct Problema
    nombre::Symbol
    dominio::Dominio
    objetos::Vector{Symbol}
    tipo::Dict{Symbol, Symbol}            # objeto => tipo
    inicial::Set{Atomo}
    objetivo::Vector{Atomo}
    objetivo_neg::Vector{Atomo}
    acciones::Union{Nothing, Vector{Accion}}
end

function Base.show(io::IO, ::MIME"text/plain", e::Esquema)
    params = join(["$p - $t" for (p, t) in zip(e.parametros, e.tipos)], ", ")
    println(io, "Esquema ", e.nombre, "(", params, ")")
    println(io, "  pre:   ", join(e.pre, ", "))
    isempty(e.pre_neg) || println(io, "  pre ¬: ", join(e.pre_neg, ", "))
    println(io, "  añade: ", join(e.añade, ", "))
    print(io,   "  borra: ", join(e.borra, ", "))
end

function Base.show(io::IO, ::MIME"text/plain", a::Accion)
    println(io, "Acción ", a)
    println(io, "  pre:   ", join(a.pre, ", "))
    isempty(a.pre_neg) || println(io, "  pre ¬: ", join(a.pre_neg, ", "))
    println(io, "  añade: ", join(a.añade, ", "))
    print(io,   "  borra: ", join(a.borra, ", "))
end

Base.show(io::IO, d::Dominio) = print(io, "Dominio ", d.nombre)
function Base.show(io::IO, ::MIME"text/plain", d::Dominio)
    println(io, "Dominio ", d.nombre)
    println(io, "  predicados: ", join(d.predicados, ", "))
    print(io,   "  acciones:   ", join([e.nombre for e in d.esquemas], ", "))
end

Base.show(io::IO, p::Problema) = print(io, "Problema ", p.nombre)
function Base.show(io::IO, ::MIME"text/plain", p::Problema)
    println(io, "Problema ", p.nombre, " (dominio ", p.dominio.nombre, ")")
    println(io, "  objetos:  ", join(p.objetos, ", "))
    println(io, "  inicial:  ", join(ordenar(p.inicial), ", "))
    print(io,   "  objetivo: ", join(p.objetivo, ", "))
    isempty(p.objetivo_neg) || print(io, ", ", join(["¬" * string(q) for q in p.objetivo_neg], ", "))
end


#============================================================================
2. LECTURA DE PDDL
   PDDL se escribe con expresiones de LISP: listas entre paréntesis. Primero
   se trocea el texto (tokens), después se construyen las listas anidadas y,
   por último, se interpretan las partes del dominio o del problema.
============================================================================#

# Trocea el texto: quita los comentarios (; hasta el final de la línea) y separa paréntesis
function _tokens(texto)
    texto = replace(lowercase(texto), r";[^\n]*" => "")
    texto = replace(texto, "(" => " ( ", ")" => " ) ")
    return split(texto)
end

# Lee una expresión desde la posición i: un símbolo o una lista (Vector) de expresiones
function _leer_expresion(tokens, i)
    if tokens[i] == "("
        lista = Any[]
        i += 1
        while tokens[i] != ")"
            elemento, i = _leer_expresion(tokens, i)
            push!(lista, elemento)
        end
        return lista, i + 1
    else
        return String(tokens[i]), i + 1
    end
end

_lista_pddl(texto) = first(_leer_expresion(_tokens(texto), 1))

# Lista con tipos: ["?x", "?y", "-", "block", "?z"] → [(?x, block), (?y, block), (?z, object)]
function _lista_tipada(elementos)
    resultado = Tuple{Symbol, Symbol}[]
    pendientes = Symbol[]
    i = 1
    while i <= length(elementos)
        if elementos[i] == "-"
            tipo = Symbol(elementos[i + 1])
            append!(resultado, [(x, tipo) for x in pendientes])
            empty!(pendientes)
            i += 2
        else
            push!(pendientes, Symbol(elementos[i]))
            i += 1
        end
    end
    append!(resultado, [(x, :object) for x in pendientes])
    return resultado
end

_atomo(lista::Vector) = Atomo(Symbol(lista[1]), Tuple(Symbol.(lista[2:end])))
_atomo(nombre::String) = Atomo(Symbol(nombre), ())

# Una conjunción de literales (and, not, átomos) → (positivos, negativos)
function _literales(formula)
    positivos, negativos = Atomo[], Atomo[]
    function leer!(f)
        if f isa Vector && isempty(f)
            return                                   # () = sin condiciones
        elseif f isa Vector && f[1] == "and"
            foreach(leer!, f[2:end])
        elseif f isa Vector && f[1] == "not"
            push!(negativos, _atomo(f[2]))
        elseif f isa Vector && f[1] in ("or", "imply", "forall", "exists", "when")
            error("Planificacion.jl solo admite conjunciones de literales (STRIPS): no admite '$(f[1])'")
        else
            push!(positivos, _atomo(f))
        end
    end
    leer!(formula)
    return positivos, negativos
end

# Busca la sección (:clave ...) de una definición
_seccion(def, clave) = findfirst(s -> s isa Vector && !isempty(s) && s[1] == clave, def)

"""
    dominio_pddl(texto)

Lee un dominio escrito en PDDL (como texto) y devuelve un `Dominio`.
"""
function dominio_pddl(texto::AbstractString)
    def = _lista_pddl(texto)
    def[1] == "define" || error("Un dominio PDDL empieza por (define (domain ...) ...)")
    nombre = Symbol(def[2][2])
    supertipo = Dict{Symbol, Symbol}()
    constantes = Tuple{Symbol, Symbol}[]
    predicados = Atomo[]
    esquemas = Esquema[]
    for s in def[3:end]
        clave = s[1]
        if clave == ":types"
            for (t, padre) in _lista_tipada(s[2:end])
                supertipo[t] = padre
            end
        elseif clave == ":constants"
            constantes = _lista_tipada(s[2:end])
        elseif clave == ":predicates"
            predicados = [Atomo(Symbol(p[1]), Tuple(first.(_lista_tipada(p[2:end])))) for p in s[2:end]]
        elseif clave == ":action"
            push!(esquemas, _esquema(s))
        end
    end
    return Dominio(nombre, supertipo, constantes, predicados, esquemas)
end

# (:action nombre :parameters (...) :precondition F :effect F)
function _esquema(s)
    nombre = Symbol(s[2])
    partes = Dict(s[i] => s[i + 1] for i in 3:2:length(s)-1)
    parametros = _lista_tipada(get(partes, ":parameters", Any[]))
    pre, pre_neg = _literales(get(partes, ":precondition", Any[]))
    añade, borra = _literales(get(partes, ":effect", Any[]))
    return Esquema(nombre, first.(parametros), last.(parametros), pre, pre_neg, añade, borra)
end

"""
    problema_pddl(texto, dominio)

Lee un problema escrito en PDDL (como texto) para el `dominio` dado.
"""
function problema_pddl(texto::AbstractString, dominio::Dominio)
    def = _lista_pddl(texto)
    def[1] == "define" || error("Un problema PDDL empieza por (define (problem ...) ...)")
    nombre = Symbol(def[2][2])
    objetos = vcat(dominio.constantes, _lista_tipada(def[_seccion(def, ":objects")][2:end]))
    inicial = Set(_atomo(a) for a in def[_seccion(def, ":init")][2:end])
    objetivo, objetivo_neg = _literales(def[_seccion(def, ":goal")][2])
    return Problema(nombre, dominio, first.(objetos), Dict(objetos), inicial, objetivo, objetivo_neg, nothing)
end

"Lee un dominio PDDL de un fichero."
leer_dominio(ruta) = dominio_pddl(read(ruta, String))

"Lee un problema PDDL de un fichero, para el `dominio` dado."
leer_problema(ruta, dominio::Dominio) = problema_pddl(read(ruta, String), dominio)

"""
    atomo("(on a b)")   ·   atomo("on a b")

Construye un átomo a partir de su escritura en PDDL (con o sin paréntesis).
"""
function atomo(texto::AbstractString)
    texto = strip(texto)
    startswith(texto, "(") || (texto = "(" * texto * ")")
    return _atomo(_lista_pddl(texto))
end

"`atomos(\"(on a b) (ontable b)\")`: un conjunto de hechos (un estado) escrito en PDDL."
atomos(texto::AbstractString) = Set(_atomo(a) for a in _lista_pddl("(" * texto * ")"))

"""
    Problema(dominio, objetos, inicial, objetivo; nombre = :problema)

Construye un problema sin escribir PDDL: `objetos` es un vector de pares
objeto => tipo (o de objetos, de tipo `object`); `inicial` y `objetivo`, textos
con los hechos, como en `atomos`.
"""
function Problema(dominio::Dominio, objetos, inicial::AbstractString, objetivo::AbstractString; nombre = :problema)
    pares = [o isa Pair ? (Symbol(o.first), Symbol(o.second)) : (Symbol(o), :object) for o in objetos]
    pares = vcat(dominio.constantes, pares)
    return Problema(nombre, dominio, first.(pares), Dict(pares), atomos(inicial),
                    collect(atomos(objetivo)) |> sort, Atomo[], nothing)
end


#============================================================================
3. ACCIONES FUNDAMENTADAS
   Un esquema con n parámetros da lugar a una acción por cada forma de asignar
   objetos (del tipo adecuado) a sus parámetros. Las igualdades (= ?x ?y) se
   resuelven aquí mismo: no dependen del estado.
============================================================================#

# ¿El tipo t1 es t2 o uno de sus subtipos?
"""
    es_de_tipo(dominio::Dominio, t1, t2) -> Bool

¿Es el tipo `t1` igual a `t2` o uno de sus subtipos? Sube por la jerarquía de
tipos del dominio (`dominio.supertipo`) hasta `object`, el tipo raíz.
"""
function es_de_tipo(dominio::Dominio, t1::Symbol, t2::Symbol)
    while true
        t1 == t2 && return true
        t1 == :object && return t2 == :object
        t1 = get(dominio.supertipo, t1, :object)
    end
end

"Los objetos del problema que son del tipo `t` (o de un subtipo suyo)."
objetos_de_tipo(prob::Problema, t::Symbol) = [o for o in prob.objetos if es_de_tipo(prob.dominio, prob.tipo[o], t)]

# Sustituye las variables de un átomo según la asignación σ (variable => objeto)
"""
    sustituir(p::Atomo, σ) -> Atomo

El átomo `p` con sus argumentos sustituidos según la asignación `σ`
(diccionario variable => objeto); los que no están en `σ` se quedan igual.
Es lo que se hace al fundamentar un esquema: `on(?x, ?y)` con
`σ = Dict(Symbol("?x") => :a, Symbol("?y") => :b)` da `on(a, b)`.
"""
sustituir(p::Atomo, σ) = Atomo(p.predicado, Tuple(get(σ, x, x) for x in p.argumentos))

# Una igualdad ya fundamentada: =(a, a) es cierta, =(a, b) es falsa
_igualdad_cierta(p::Atomo) = p.argumentos[1] == p.argumentos[2]

"""
    fundamentar(prob)

Todas las acciones fundamentadas del problema: cada esquema del dominio con
cada asignación posible de objetos a sus parámetros (respetando los tipos y las
igualdades de las precondiciones).
"""
function fundamentar(prob::Problema)
    acciones = Accion[]
    for e in prob.dominio.esquemas
        candidatos = [objetos_de_tipo(prob, t) for t in e.tipos]
        # Recorremos las combinaciones en orden "lexicográfico": stack(a, b), stack(a, c), ...
        for combinacion in Iterators.product(reverse(candidatos)...)
            valores = reverse(collect(Symbol, combinacion))
            σ = Dict(zip(e.parametros, valores))
            pre = [sustituir(p, σ) for p in e.pre]
            pre_neg = [sustituir(p, σ) for p in e.pre_neg]
            # Las igualdades se comprueban ahora y desaparecen de la acción
            if all(_igualdad_cierta, filter(es_igualdad, pre)) &&
               !any(_igualdad_cierta, filter(es_igualdad, pre_neg))
                push!(acciones, Accion(e.nombre, valores,
                                       filter(!es_igualdad, pre), filter(!es_igualdad, pre_neg),
                                       [sustituir(p, σ) for p in e.añade],
                                       [sustituir(p, σ) for p in e.borra]))
            end
        end
    end
    return acciones
end

"Las acciones fundamentadas del problema (se calculan una sola vez y se guardan)."
function acciones_fundamentadas(prob::Problema)
    if prob.acciones === nothing
        prob.acciones = fundamentar(prob)
    end
    return prob.acciones
end

"""
    accion(prob, "stack a b")

La acción fundamentada del problema con ese nombre y esos argumentos.
"""
function accion(prob::Problema, texto::AbstractString)
    p = atomo(texto)
    i = findfirst(a -> a.nombre == p.predicado && Tuple(a.argumentos) == p.argumentos, acciones_fundamentadas(prob))
    i === nothing && error("No hay ninguna acción $texto en el problema (¿tipos o igualdades?)")
    return acciones_fundamentadas(prob)[i]
end

"`plan_de(prob, [\"pick-up a\", \"stack a b\"])`: un plan (vector de acciones) escrito como texto."
plan_de(prob::Problema, textos) = [accion(prob, t) for t in textos]


#============================================================================
4. PROGRESIÓN: BÚSQUEDA HACIA ADELANTE
   Desde el estado inicial, se aplican acciones hasta llegar a un estado que
   cumple el objetivo. Aplicar una acción a un estado s (semántica de STRIPS):
        s' = (s \ borra(a)) ∪ añade(a)
============================================================================#

"¿Se puede aplicar la acción `a` en el estado `s`? (precondiciones positivas en s, negativas fuera)"
aplicable(a::Accion, s) = all(p -> p in s, a.pre) && !any(p -> p in s, a.pre_neg)

"El estado que resulta de aplicar `a` en `s`: se borran sus efectos negativos y se añaden los positivos."
aplicar(a::Accion, s) = union(setdiff(s, a.borra), a.añade)

"Las acciones del problema que se pueden aplicar en el estado `s`."
aplicables(prob::Problema, s) = [a for a in acciones_fundamentadas(prob) if aplicable(a, s)]

"¿El estado `s` cumple el objetivo del problema?"
cumple_objetivo(prob::Problema, s) = all(p -> p in s, prob.objetivo) && !any(p -> p in s, prob.objetivo_neg)

"""
    simular(prob, plan; desde = prob.inicial)

Ejecuta un plan (vector de acciones) y devuelve la lista de estados por los que
pasa, empezando por el inicial. Da un error si alguna acción no es aplicable.
"""
function simular(prob::Problema, plan; desde = prob.inicial)
    estados = [desde]
    for (k, a) in enumerate(plan)
        s = estados[end]
        if !aplicable(a, s)
            faltan = [p for p in a.pre if !(p in s)]
            sobran = [p for p in a.pre_neg if p in s]
            error("El paso $k, $a, no es aplicable" *
                  (isempty(faltan) ? "" : "; falta: " * join(faltan, ", ")) *
                  (isempty(sobran) ? "" : "; sobra: " * join(sobran, ", ")))
        end
        push!(estados, aplicar(a, s))
    end
    return estados
end

"¿El plan es aplicable desde el estado inicial y termina en un estado que cumple el objetivo?"
function es_plan(prob::Problema, plan)
    s = prob.inicial
    for a in plan
        aplicable(a, s) || return false
        s = aplicar(a, s)
    end
    return cumple_objetivo(prob, s)
end

"""
    vecinos_progresion(prob)

La función `vecinos` de la búsqueda hacia adelante: a cada estado le hace
corresponder los estados que resultan de aplicarle cada acción aplicable.
"""
vecinos_progresion(prob::Problema) = s -> [aplicar(a, s) for a in acciones_fundamentadas(prob) if aplicable(a, s)]


#============================================================================
5. REGRESIÓN: BÚSQUEDA HACIA ATRÁS
   Ahora los nodos de la búsqueda son SUBOBJETIVOS: conjuntos de hechos que
   deben ser ciertos (estados parciales). Se parte del objetivo y se busca hacia
   atrás hasta un subobjetivo que ya se cumpla en el estado inicial.
   Una acción a es RELEVANTE para el subobjetivo g si consigue alguno de sus
   hechos y no destruye ninguno; regresar g por a da el subobjetivo previo:
        g' = (g \ añade(a)) ∪ pre(a)
   (Solo se usan las precondiciones positivas: en STRIPS clásico no hay negativas.)
============================================================================#

"¿Es `a` relevante para el subobjetivo `g`? (añade algún hecho de g y no borra ninguno)"
relevante(a::Accion, g) = any(p -> p in g, a.añade) && !any(p -> p in g, a.borra)

"El subobjetivo que hay que conseguir ANTES de `a` para que, tras ella, se cumpla `g`."
regresar(a::Accion, g) = union(setdiff(g, a.añade), a.pre)

"""
    vecinos_regresion(prob)

La función `vecinos` de la búsqueda hacia atrás: a cada subobjetivo le hace
corresponder su regresión por cada acción relevante.
"""
vecinos_regresion(prob::Problema) = g -> [regresar(a, g) for a in acciones_fundamentadas(prob) if relevante(a, g)]


#============================================================================
6. PLANIFICADORES
   No hay algoritmos nuevos: se usan los de Search.jl con la función `vecinos`
   del apartado 4 (o del 5). El algoritmo se pasa como argumento (BFS, DFS,
   iterative_DFS, astar, coste_uniforme, voraz...), con sus opciones.
   Search.jl devuelve el camino de ESTADOS; el plan (las ACCIONES) se recupera
   buscando qué acción lleva de cada estado al siguiente.
============================================================================#

# La acción que lleva del estado s al estado t (progresión)
_accion_entre(prob, s, t) = findfirst(a -> aplicable(a, s) && aplicar(a, s) == t, acciones_fundamentadas(prob))

"""
    planificar(prob, algoritmo = BFS; opciones...)

Planificación hacia adelante: busca con `algoritmo` (de Search.jl) desde el
estado inicial un estado que cumpla el objetivo. Las opciones se pasan al
algoritmo; por ejemplo, `planificar(prob, astar; heuristic = h_add)`.

Devuelve una tupla con nombre:
- `plan`: el vector de acciones (o `nothing` si no se encuentra);
- `estados`: los estados por los que pasa el plan;
- `expandidos`: cuántos estados ha examinado la búsqueda;
- `resultado`: lo que devuelve el algoritmo de búsqueda.
"""
function planificar(prob::Problema, algoritmo = BFS; opciones...)
    acciones_fundamentadas(prob)                      # se fundamenta antes de buscar
    res = algoritmo(vecinos_progresion(prob), prob.inicial, prob;
                    isgoal = (s, p) -> cumple_objetivo(p, s), opciones...)
    if res.status != :success
        return (plan = nothing, estados = res.path, expandidos = res.closedsetsize, resultado = res)
    end
    acciones = acciones_fundamentadas(prob)
    plan = [acciones[_accion_entre(prob, res.path[k], res.path[k+1])] for k in 1:length(res.path)-1]
    return (plan = plan, estados = res.path, expandidos = res.closedsetsize, resultado = res)
end

"""
    planificar_hacia_atras(prob, algoritmo = BFS; opciones...)

Planificación por regresión: busca desde el objetivo, hacia atrás, un
subobjetivo que se cumpla en el estado inicial. Devuelve lo mismo que
`planificar`, pero `estados` son los subobjetivos (del objetivo hacia el inicio)
y `plan` ya está en el orden en que hay que ejecutarlo.
"""
function planificar_hacia_atras(prob::Problema, algoritmo = BFS; opciones...)
    isempty(prob.objetivo_neg) || error("La regresión de esta librería solo admite objetivos positivos")
    acciones = acciones_fundamentadas(prob)
    res = algoritmo(vecinos_regresion(prob), Set(prob.objetivo), prob.inicial;
                    isgoal = (g, s0) -> issubset(g, s0), opciones...)
    if res.status != :success
        return (plan = nothing, estados = res.path, expandidos = res.closedsetsize, resultado = res)
    end
    # La acción que lleva del subobjetivo g_k al g_{k+1} (al regresar)
    pasos = [acciones[findfirst(a -> relevante(a, res.path[k]) && regresar(a, res.path[k]) == res.path[k+1], acciones)]
             for k in 1:length(res.path)-1]
    return (plan = reverse(pasos), estados = res.path, expandidos = res.closedsetsize, resultado = res)
end


#============================================================================
7. HEURÍSTICAS INDEPENDIENTES DEL DOMINIO
   Se calculan solo a partir de la descripción STRIPS, sin saber nada del
   problema concreto. Todas tienen la forma h(estado, problema), que es la que
   espera `astar` de Search.jl (h(estado, objetivo)): `planificar` pasa el
   problema como "objetivo".

   · h_objetivos: cuántos hechos del objetivo faltan. Muy barata, pero NO es
     admisible (una acción puede conseguir varios hechos a la vez).
   · PROBLEMA RELAJADO: se olvidan los efectos que borran. Entonces los hechos
     solo se acumulan, y el coste de conseguir cada hecho se calcula fácilmente
     (punto fijo): coste(p) = 0 si p está en el estado y, si no, el mínimo, entre
     las acciones que lo añaden, de 1 + coste de sus precondiciones, donde el
     coste de un conjunto de precondiciones se combina con el MÁXIMO (h_max,
     admisible) o con la SUMA (h_add, más informada, pero no admisible).
============================================================================#

"Número de hechos del objetivo que no se cumplen en `s`."
h_objetivos(s, prob::Problema) = count(p -> !(p in s), prob.objetivo)

"""
    costes_relajados(s, prob, combinar)

Coste estimado de conseguir cada hecho desde `s` en el problema relajado (sin
efectos que borran), combinando los costes de las precondiciones con
`combinar` (`maximum` o `sum`). Los hechos inalcanzables no aparecen.
"""
function costes_relajados(s, prob::Problema, combinar)
    coste = Dict{Atomo, Float64}(p => 0.0 for p in s)
    cambiado = true
    while cambiado                                    # hasta que nada mejore (punto fijo)
        cambiado = false
        for a in acciones_fundamentadas(prob)
            all(p -> haskey(coste, p), a.pre) || continue          # aún no se alcanza
            c = 1.0 + (isempty(a.pre) ? 0.0 : combinar(coste[p] for p in a.pre))
            for q in a.añade
                if c < get(coste, q, Inf)
                    coste[q] = c
                    cambiado = true
                end
            end
        end
    end
    return coste
end

function _h_relajada(s, prob, combinar)
    isempty(prob.objetivo) && return 0.0
    coste = costes_relajados(s, prob, combinar)
    all(p -> haskey(coste, p), prob.objetivo) || return Inf    # objetivo inalcanzable
    return combinar(coste[p] for p in prob.objetivo)
end

"h_max: el hecho del objetivo más caro de conseguir en el problema relajado (admisible)."
h_max(s, prob::Problema) = _h_relajada(s, prob, maximum)

"h_add: la suma de los costes relajados de los hechos del objetivo (informada, no admisible)."
h_add(s, prob::Problema) = _h_relajada(s, prob, sum)

"""
    h_pendientes(g, s0)

Para la búsqueda hacia atrás (`planificar_hacia_atras(prob, astar; heuristic = h_pendientes)`):
cuántos hechos del subobjetivo `g` no se cumplen todavía en el estado inicial `s0`.
"""
h_pendientes(g, s0) = count(p -> !(p in s0), g)


#============================================================================
8. UTILIDADES
============================================================================#

"Los hechos de un estado, ordenados (para mostrarlos)."
ordenar(s) = sort(collect(s))

"""
    pilas_bloques(s)

Para el mundo de bloques: las pilas del estado `s` (cada una, de abajo arriba)
y el bloque que sujeta el brazo (o `nothing`). Es lo que dibuja
`dibujar_bloques` de Vis.jl: `dibujar_bloques(pilas_bloques(s))`.
"""
function pilas_bloques(s)
    encima = Dict{Symbol, Symbol}()                   # bloque de abajo => bloque de arriba
    for p in s
        p.predicado == :on && (encima[p.argumentos[2]] = p.argumentos[1])
    end
    bases = sort([p.argumentos[1] for p in s if p.predicado == :ontable])
    pilas = Vector{Symbol}[]
    for b in bases
        pila = [b]
        while haskey(encima, pila[end])
            push!(pila, encima[pila[end]])
        end
        push!(pilas, pila)
    end
    sujeto = [p.argumentos[1] for p in s if p.predicado == :holding]
    return (pilas = pilas, mano = isempty(sujeto) ? nothing : sujeto[1])
end
