#============================================================================

LPO.jl — Lógica de Primer Orden: unificación, un mini-Prolog y resolución

Una librería pequeña, para ENTENDER cómo se razona en primer orden, no para
competir con un Prolog de verdad (SWI-Prolog) o con un demostrador automático.

    include("../../IALib/LPO.jl")

    familia = programa(\"\"\"
        padre(juan, ana).   padre(ana, luis).
        abuelo(X, Z) :- padre(X, Y), padre(Y, Z).
    \"\"\")
    consultar(familia, "abuelo(juan, Q)")           # → Q = luis

REPRESENTACIÓN (la de Prolog): todo es un TÉRMINO.
  · `Var`: una variable. Se escriben con MAYÚSCULA inicial (X, Padre) o `_`.
  · `Comp`: un término compuesto, nombre(argumentos...). Una constante es un
    compuesto sin argumentos (juan, 3, []), y un ÁTOMO (una fórmula atómica,
    como padre(juan, ana)) también es un compuesto. Los nombres de constantes,
    funciones y predicados se escriben con minúscula inicial.
  · Listas: [a, b, c], [] y [Cabeza | Resto] (internamente, el compuesto '.'(Cabeza, Resto)).

ÍNDICE
  1. Términos ................ Var, Comp, variables_de, es_lista
  2. Lectura de texto ........ termino, programa, clausulas
  3. Unificación ............. unificar, aplicar
  4. Mini-Prolog (SLD) ....... consultar, demostrar (hacia atrás, con traza)
  5. Encadenamiento adelante . encadenar_adelante
  6. Resolución .............. resolucion (refutación con cláusulas generales)

Predicados predefinidos del mini-Prolog: `X = Y` (unificación),
`not(Objetivo)` o `\\+ Objetivo` (negación como fallo) y `X \\= Y` (equivale
a not(X = Y)). Nada de aritmética, corte (!) ni entrada/salida.

============================================================================#


#============================================================================
1. TÉRMINOS
============================================================================#

"""
    Termino

Tipo abstracto de los términos de la lógica de primer orden (y de Prolog):
una variable (`Var`) o un término compuesto (`Comp`), que sin argumentos es
una constante y, como objetivo o hecho, un átomo. Se leen desde texto con
`termino("padre(X, juan)")` (variables con MAYÚSCULA, como en Prolog).
"""
abstract type Termino end

"Una variable: `Var(:X)`."
struct Var <: Termino
    nombre::Symbol
end

"Un término compuesto `nombre(args...)`; sin argumentos, una constante."
struct Comp <: Termino
    nombre::Symbol
    args::Vector{Termino}
end
Comp(nombre::Symbol) = Comp(nombre, Termino[])

# Igualdad y hash por contenido (los argumentos son un vector)
Base.:(==)(a::Comp, b::Comp) = a.nombre == b.nombre && a.args == b.args
Base.hash(c::Comp, h::UInt) = hash(c.args, hash(c.nombre, h))

const LISTA_VACIA = Comp(Symbol("[]"))
"El término lista [cabeza | resto]."
cons(cabeza, resto) = Comp(Symbol("."), Termino[cabeza, resto])

"¿Es `t` una lista no vacía `[cabeza | resto]` (un término `.(cabeza, resto)`, ver `cons`)?"
es_cons(t) =t isa Comp && t.nombre == Symbol(".") && length(t.args) == 2

"Las variables de un término (o de un vector de términos), sin repetir y en orden de aparición."
function variables_de(t, vistas = Var[])
    if t isa Var
        t in vistas || push!(vistas, t)
    elseif t isa Comp
        foreach(a -> variables_de(a, vistas), t.args)
    elseif t isa AbstractVector
        foreach(a -> variables_de(a, vistas), t)
    end
    return vistas
end

# Escritura al estilo de Prolog
Base.show(io::IO, v::Var) = print(io, v.nombre)
function Base.show(io::IO, t::Comp)
    if t == LISTA_VACIA
        print(io, "[]")
    elseif es_cons(t)                                  # listas: [a, b | T]
        elementos, resto = Termino[], t
        while es_cons(resto)
            push!(elementos, resto.args[1])
            resto = resto.args[2]
        end
        print(io, "[", join(string.(elementos), ", "))
        resto == LISTA_VACIA || print(io, " | ", resto)
        print(io, "]")
    elseif t.nombre == :(=) && length(t.args) == 2
        print(io, t.args[1], " = ", t.args[2])
    elseif isempty(t.args)
        print(io, t.nombre)
    else
        print(io, t.nombre, "(", join(string.(t.args), ", "), ")")
    end
end


#============================================================================
2. LECTURA DE TEXTO (sintaxis de Prolog)
============================================================================#

# Trocea el texto en símbolos (tokens): nombres, variables, números y signos
function _tokens_lpo(texto::AbstractString)
    texto = replace(texto, r"%[^\n]*" => "")          # comentarios de Prolog
    patron = r":-|\\\+|\\=|¬|∨|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[()\[\],|.=~]"
    return [m.match for m in eachmatch(patron, texto)]
end

mutable struct _Lector
    tokens::Vector{SubString{String}}
    pos::Int
    anonimas::Int
end
_mirar(l::_Lector) = l.pos <= length(l.tokens) ? l.tokens[l.pos] : ""
function _tomar(l::_Lector, esperado = nothing)
    t = _mirar(l)
    esperado !== nothing && t != esperado && error("Se esperaba '$esperado' y aparece '$t'")
    l.pos += 1
    return t
end

# término := Variable | número | nombre[(términos)] | lista ; y, opcionalmente, "= término"
function _termino(l::_Lector)
    izquierdo = _termino_simple(l)
    if _mirar(l) == "="
        _tomar(l)
        return Comp(:(=), Termino[izquierdo, _termino_simple(l)])
    elseif _mirar(l) == "\\="
        _tomar(l)
        return Comp(:not, Termino[Comp(:(=), Termino[izquierdo, _termino_simple(l)])])
    end
    return izquierdo
end

function _termino_simple(l::_Lector)
    t = _tomar(l)
    if t == "\\+"                                     # \+ Objetivo  ≡  not(Objetivo)
        return Comp(:not, Termino[_termino_simple(l)])
    elseif t == "["
        return _lista(l)
    elseif t == "_"                                    # cada _ es una variable distinta
        l.anonimas += 1
        return Var(Symbol("_", l.anonimas))
    elseif isuppercase(t[1]) || t[1] == '_'
        return Var(Symbol(t))
    elseif isletter(t[1]) || isdigit(t[1])
        args = Termino[]
        if _mirar(l) == "("
            _tomar(l, "(")
            push!(args, _termino(l))
            while _mirar(l) == ","
                _tomar(l)
                push!(args, _termino(l))
            end
            _tomar(l, ")")
        end
        return Comp(Symbol(t), args)
    end
    error("Símbolo inesperado: '$t'")
end

# [a, b, c]  ·  []  ·  [Cabeza | Resto]   (el "[" ya se ha leído)
function _lista(l::_Lector)
    _mirar(l) == "]" && (_tomar(l); return LISTA_VACIA)
    elementos = Termino[_termino(l)]
    while _mirar(l) == ","
        _tomar(l)
        push!(elementos, _termino(l))
    end
    resto = LISTA_VACIA
    if _mirar(l) == "|"
        _tomar(l)
        resto = _termino(l)
    end
    _tomar(l, "]")
    return foldr(cons, elementos; init = resto)
end

"""
    termino("padre(X, ana)")

Lee un término (o una fórmula atómica) escrito con la sintaxis de Prolog.
"""
termino(texto::AbstractString) = _termino(_Lector(_tokens_lpo(texto), 1, 0))

"""
    Clausula(cabeza, cuerpo)

Una cláusula de Horn: `cabeza :- cuerpo₁, ..., cuerpoₙ` (si el cuerpo está
vacío, es un HECHO). Se lee: la cabeza es cierta si lo son todos los objetivos
del cuerpo.
"""
struct Clausula
    cabeza::Comp
    cuerpo::Vector{Termino}
end

function Base.show(io::IO, c::Clausula)
    print(io, c.cabeza)
    isempty(c.cuerpo) || print(io, " :- ", join(string.(c.cuerpo), ", "))
    print(io, ".")
end

"""
    programa(texto)

Lee un programa de Prolog: hechos (`padre(juan, ana).`) y reglas
(`abuelo(X, Z) :- padre(X, Y), padre(Y, Z).`), cada uno terminado en punto.
Devuelve un vector de `Clausula`.
"""
function programa(texto::AbstractString)
    l = _Lector(_tokens_lpo(texto), 1, 0)
    clausulas = Clausula[]
    while l.pos <= length(l.tokens)
        cabeza = _termino(l)
        cuerpo = Termino[]
        if _mirar(l) == ":-"
            _tomar(l)
            push!(cuerpo, _termino(l))
            while _mirar(l) == ","
                _tomar(l)
                push!(cuerpo, _termino(l))
            end
        end
        _tomar(l, ".")
        push!(clausulas, Clausula(cabeza, cuerpo))
    end
    return clausulas
end

# Una consulta: objetivos separados por comas (el punto final es opcional)
function _objetivos(texto::AbstractString)
    l = _Lector(_tokens_lpo(texto), 1, 0)
    objetivos = Termino[_termino(l)]
    while _mirar(l) == ","
        _tomar(l)
        push!(objetivos, _termino(l))
    end
    return objetivos
end


#============================================================================
3. UNIFICACIÓN
   Una SUSTITUCIÓN asigna términos a variables (un diccionario Var => Termino).
   Dos términos se UNIFICAN si existe una sustitución que los hace iguales; el
   algoritmo de Robinson encuentra la más general (la que menos compromete).
============================================================================#

const Sustitucion = Dict{Var, Termino}

# El valor actual de un término: si es una variable con valor, se sigue la cadena
function _resolver(t, σ)
    while t isa Var && haskey(σ, t)
        t = σ[t]
    end
    return t
end

"""
    aplicar(σ, t)

El término `t` con las variables sustituidas según `σ` (hasta el final).
"""
function aplicar(σ, t::Termino)
    t = _resolver(t, σ)
    return t isa Comp ? Comp(t.nombre, Termino[aplicar(σ, a) for a in t.args]) : t
end
aplicar(σ, ts::AbstractVector) = [aplicar(σ, t) for t in ts]

# ¿Aparece la variable v dentro del término t? (comprobación de ocurrencia)
function _aparece(v::Var, t, σ)
    t = _resolver(t, σ)
    t == v && return true
    return t isa Comp && any(a -> _aparece(v, a, σ), t.args)
end

"""
    unificar(a, b; σ = Sustitucion(), ocurrencia = true)

El unificador más general de los términos `a` y `b` (extendiendo `σ`), o
`nothing` si no se pueden unificar. Con `ocurrencia = false` no se comprueba
si una variable aparece en el término que se le asigna (como hace Prolog, por
eficiencia), y se pueden obtener términos "infinitos" como X = f(X).
"""
function unificar(a, b; σ = Sustitucion(), ocurrencia = true)
    a isa AbstractString && (a = termino(a))
    b isa AbstractString && (b = termino(b))
    σ = copy(σ)
    pendientes = Tuple{Termino, Termino}[(a, b)]    # pares que hay que igualar
    while !isempty(pendientes)
        s, t = pop!(pendientes)
        s, t = _resolver(s, σ), _resolver(t, σ)
        if s == t
            continue
        elseif s isa Var
            ocurrencia && _aparece(s, t, σ) && return nothing
            σ[s] = t
        elseif t isa Var
            ocurrencia && _aparece(t, s, σ) && return nothing
            σ[t] = s
        elseif s.nombre == t.nombre && length(s.args) == length(t.args)
            append!(pendientes, zip(s.args, t.args))   # mismos símbolos: unificar los argumentos
        else
            return nothing                          # símbolos distintos: imposible
        end
    end
    return σ
end

"La sustitución, simplificada y escrita como `X = valor` (solo para las variables dadas, si se dan; si no, todas, por orden alfabético)."
function mostrar_sustitucion(σ, variables = sort(collect(keys(σ)); by = v -> string(v.nombre)))
    isempty(variables) && return "{}"
    return "{" * join(["$v = $(aplicar(σ, v))" for v in variables], ", ") * "}"
end


#============================================================================
4. MINI-PROLOG: RESOLUCIÓN SLD (ENCADENAMIENTO HACIA ATRÁS)
   Para demostrar una lista de objetivos, se toma el PRIMERO y se busca, en
   orden, una cláusula cuya cabeza se unifique con él; los objetivos de su
   cuerpo pasan a la lista, delante de los que quedaban. Si no hay ninguna, se
   vuelve atrás (backtracking) y se prueba la siguiente cláusula. Cada vez que
   se usa una cláusula, sus variables se RENOMBRAN, para que no se confundan
   con las de otros usos de la misma cláusula.
============================================================================#

"Una respuesta a una consulta: el valor de cada variable de la consulta."
struct Respuesta
    valores::Vector{Pair{Var, Termino}}
end
Base.show(io::IO, r::Respuesta) =
    print(io, isempty(r.valores) ? "sí" : join(["$v = $t" for (v, t) in r.valores], ", "))
Base.getindex(r::Respuesta, v::Symbol) = last(r.valores[findfirst(p -> p.first.nombre == v, r.valores)])
# Varias respuestas, separadas por ";" como en Prolog ("no" si no hay ninguna)
Base.show(io::IO, rs::Vector{Respuesta}) = print(io, isempty(rs) ? "no" : join(string.(rs), " ; "))

# Copia de una cláusula con variables nuevas (X → X_7)
function _renombrar(c::Clausula, n::Int)
    σ = Sustitucion(v => Var(Symbol(v.nombre, "_", n)) for v in variables_de([c.cabeza; c.cuerpo]))
    return Clausula(aplicar(σ, c.cabeza), aplicar(σ, c.cuerpo))
end

mutable struct _Busqueda
    prog::Vector{Clausula}
    usos::Int                 # contador para renombrar
    traza::Bool
    max_profundidad::Int
    cortada::Bool             # ¿se ha alcanzado el límite de profundidad?
end

# Demuestra la lista de objetivos con la sustitución σ; llama a `exito(σ)` con cada
# solución, y para en cuanto `exito` devuelva true (ya no se quieren más)
function _sld(b::_Busqueda, objetivos, σ, nivel, exito)
    isempty(objetivos) && return exito(σ)
    if nivel > b.max_profundidad
        b.cortada = true
        return false
    end
    objetivo = _resolver(objetivos[1], σ)
    resto = objetivos[2:end]
    sangria = "  "^nivel
    b.traza && println(sangria, "¿", aplicar(σ, objetivo), "?")
    objetivo isa Var && error("Un objetivo no puede ser una variable sin valor")

    # Predicados predefinidos
    if objetivo.nombre == :(=) && length(objetivo.args) == 2
        σ2 = unificar(objetivo.args[1], objetivo.args[2]; σ)
        return σ2 !== nothing && _sld(b, resto, σ2, nivel, exito)
    elseif objetivo.nombre == :not && length(objetivo.args) == 1
        # Negación como fallo: not(G) es cierto si G NO se puede demostrar
        encontrado = Ref(false)
        _sld(b, Termino[objetivo.args[1]], σ, nivel + 1, s -> (encontrado[] = true))
        b.traza && println(sangria, encontrado[] ? "  ✗ not falla" : "  ✓ not se cumple")
        return !encontrado[] && _sld(b, resto, σ, nivel, exito)
    end

    # Cláusulas del programa, en orden
    for c in b.prog
        b.usos += 1
        c2 = _renombrar(c, b.usos)
        σ2 = unificar(objetivo, c2.cabeza; σ)
        σ2 === nothing && continue
        b.traza && println(sangria, "  usando ", c2)
        _sld(b, vcat(c2.cuerpo, resto), σ2, nivel + 1, exito) && return true
    end
    return false
end

"""
    consultar(prog, consulta; traza = false, max_respuestas = 100, max_profundidad = 200)

Las respuestas a una consulta (`"abuelo(juan, Q)"`, o varios objetivos
separados por comas), en el orden en que las encuentra Prolog. Cada respuesta
da el valor de las variables de la consulta; una consulta sin variables tiene
la respuesta `sí` (un vector con una respuesta) o ninguna (vector vacío).
Con `traza = true` se escriben los objetivos que se intentan demostrar y las
cláusulas que se usan. `max_profundidad` evita las ramas infinitas.
"""
function consultar(prog::Vector{Clausula}, consulta; traza = false, max_respuestas = 100, max_profundidad = 200)
    objetivos = consulta isa AbstractString ? _objetivos(consulta) : Termino[consulta]
    variables = filter(v -> !startswith(string(v.nombre), "_"), variables_de(objetivos))
    respuestas = Respuesta[]
    b = _Busqueda(prog, 0, traza, max_profundidad, false)
    _sld(b, objetivos, Sustitucion(), 0, σ -> begin
        push!(respuestas, Respuesta([v => aplicar(σ, v) for v in variables]))
        traza && println("  ⇒ ", respuestas[end])
        length(respuestas) >= max_respuestas
    end)
    # (sin _module, _file ni _line: el aviso no muestra dónde está la librería, que no interesa a quien la usa)
    b.cortada && @warn "Se ha alcanzado la profundidad máxima ($max_profundidad): puede haber más respuestas (o una rama infinita)" _module=nothing _file=nothing _line=nothing
    return respuestas
end

"¿Se puede demostrar la consulta? (true si tiene al menos una respuesta)"
demostrar(prog::Vector{Clausula}, consulta; opciones...) = !isempty(consultar(prog, consulta; max_respuestas = 1, opciones...))


#============================================================================
5. ENCADENAMIENTO HACIA DELANTE
   Desde los hechos: se buscan todas las formas de satisfacer el cuerpo de cada
   regla con los hechos conocidos y se añaden las conclusiones nuevas, hasta
   que no se deduce nada más. Pensado para programas sin funciones ni listas
   (Datalog), en los que siempre termina; por si acaso, hay un límite de rondas.
============================================================================#

# Todas las sustituciones que hacen ciertos los objetivos con los hechos dados
function _satisfacer(objetivos, hechos, σ)
    isempty(objetivos) && return [σ]
    resultado = Sustitucion[]
    for h in hechos
        σ2 = unificar(objetivos[1], h; σ)
        σ2 === nothing || append!(resultado, _satisfacer(objetivos[2:end], hechos, σ2))
    end
    return resultado
end

"""
    encadenar_adelante(prog; traza = false, max_rondas = 100)

Todos los hechos que se deducen del programa aplicando sus reglas hacia
delante. Con `traza = true` se escribe, en cada ronda, qué regla produce cada
hecho nuevo. (No admite los predicados predefinidos.)
"""
function encadenar_adelante(prog::Vector{Clausula}; traza = false, max_rondas = 100)
    hechos = [c.cabeza for c in prog if isempty(c.cuerpo)]
    reglas = [c for c in prog if !isempty(c.cuerpo)]
    for ronda in 1:max_rondas
        nuevos = Comp[]
        for r in reglas, σ in _satisfacer(r.cuerpo, hechos, Sustitucion())
            h = aplicar(σ, r.cabeza)
            if !(h in hechos) && !(h in nuevos)
                push!(nuevos, h)
                traza && println("ronda $ronda: ", h, "   (por ", r, ")")
            end
        end
        isempty(nuevos) && return hechos
        append!(hechos, nuevos)
    end
    @warn "Se ha alcanzado el máximo de rondas ($max_rondas)" _module=nothing _file=nothing _line=nothing
    return hechos
end


#============================================================================
6. RESOLUCIÓN (REFUTACIÓN) CON CLÁUSULAS GENERALES
   Una cláusula general es una disyunción de literales (átomos o átomos
   negados) con las variables cuantificadas universalmente, por ejemplo
   ¬romano(X) ∨ leal(X, cesar) ∨ odia(X, cesar). Para demostrar un objetivo,
   se añade su negación y se buscan resolventes hasta llegar a la cláusula
   vacía (□). Se usa la estrategia del CONJUNTO SOPORTE: cada resolución usa al
   menos una cláusula que procede de la negación del objetivo.
============================================================================#

"Un literal: un átomo afirmado (`positivo = true`) o negado."
struct Literal
    positivo::Bool
    atomo::Comp
end
Base.:(==)(a::Literal, b::Literal) = a.positivo == b.positivo && a.atomo == b.atomo
Base.hash(l::Literal, h::UInt) = hash(l.atomo, hash(l.positivo, h))
Base.show(io::IO, l::Literal) = print(io, l.positivo ? "" : "¬", l.atomo)

"Una cláusula general (disyunción de literales), con sus cláusulas padre si es una resolvente."
struct ClausulaG
    literales::Vector{Literal}
    padres::Union{Nothing, Tuple{ClausulaG, ClausulaG}}
end
ClausulaG(lits::Vector{Literal}) = ClausulaG(lits, nothing)
Base.show(io::IO, c::ClausulaG) = print(io, isempty(c.literales) ? "□" : join(string.(c.literales), " ∨ "))

"""
    clausulas(texto)

Lee cláusulas generales, una por línea o separadas por punto: literales unidos
por `∨` (o `|`), negados con `¬` (o `~`). Por ejemplo:
`"¬pompeyano(X) ∨ romano(X). pompeyano(marco)."`
"""
function clausulas(texto::AbstractString)
    l = _Lector(_tokens_lpo(texto), 1, 0)
    resultado = ClausulaG[]
    while l.pos <= length(l.tokens)
        lits = Literal[]
        while true
            positivo = true
            while _mirar(l) in ("¬", "~")
                _tomar(l)
                positivo = !positivo
            end
            push!(lits, Literal(positivo, _termino(l)))
            _mirar(l) in ("∨", "|") || break
            _tomar(l)
        end
        _mirar(l) == "." && _tomar(l)
        push!(resultado, ClausulaG(lits))
    end
    return resultado
end

# Renombra las variables de una cláusula (todas nuevas) para que no choquen con otra
function _renombrar(c::ClausulaG, n::Int)
    σ = Sustitucion(v => Var(Symbol(v.nombre, "_", n)) for v in variables_de([l.atomo for l in c.literales]))
    return ClausulaG([Literal(l.positivo, aplicar(σ, l.atomo)) for l in c.literales], c.padres)
end

# Forma canónica (variables V1, V2... en orden de aparición): para no repetir cláusulas
function _canonica(lits::Vector{Literal})
    vs = variables_de([l.atomo for l in lits])
    σ = Sustitucion(v => Var(Symbol("V", i)) for (i, v) in enumerate(vs))
    return join(sort([string(Literal(l.positivo, aplicar(σ, l.atomo))) for l in lits]), " ∨ ")
end

# Todas las resolventes de dos cláusulas (con las variables ya separadas)
function _resolventes(c1::ClausulaG, c2::ClausulaG)
    resultado = ClausulaG[]
    for (i, l1) in enumerate(c1.literales), (j, l2) in enumerate(c2.literales)
        l1.positivo == l2.positivo && continue          # hacen falta un literal y su contrario
        σ = unificar(l1.atomo, l2.atomo)
        σ === nothing && continue
        resto = [c1.literales[k] for k in eachindex(c1.literales) if k != i]
        append!(resto, [c2.literales[k] for k in eachindex(c2.literales) if k != j])
        lits = unique([Literal(l.positivo, aplicar(σ, l.atomo)) for l in resto])
        push!(resultado, ClausulaG(lits, (c1, c2)))
    end
    return resultado
end

# Una cláusula escrita con variables limpias (X1, X2...), en lugar de X_3_5
function _legible(c::ClausulaG)
    isempty(c.literales) && return "□"
    vs = variables_de([l.atomo for l in c.literales])
    σ = Sustitucion(v => Var(Symbol("X", i)) for (i, v) in enumerate(vs))
    return join([string(Literal(l.positivo, aplicar(σ, l.atomo))) for l in c.literales], " ∨ ")
end

# Escribe la demostración: cada resolvente con las dos cláusulas de las que procede
function _escribir_demostracion(c::ClausulaG, nombres, contador)
    haskey(nombres, c) && return nombres[c]
    if c.padres === nothing
        nombres[c] = _legible(c)
        return nombres[c]
    end
    a = _escribir_demostracion(c.padres[1], nombres, contador)
    b = _escribir_demostracion(c.padres[2], nombres, contador)
    contador[] += 1
    nombres[c] = "($(contador[]))"
    println(rpad("($(contador[])) $(_legible(c))", 40), "  de  ", a, "  y  ", b)
    return nombres[c]
end

"""
    resolucion(base, objetivo; max_clausulas = 2000, traza = true)

¿Es `objetivo` (un átomo, como "odia(marco, cesar)") consecuencia lógica de las
cláusulas `base` (un vector de `ClausulaG` o un texto para `clausulas`)? Añade
la negación del objetivo y aplica resolución hasta obtener la cláusula vacía o
superar `max_clausulas`. Si la encuentra y `traza = true`, escribe la
demostración. Devuelve `true` o `false` (que significa "no encontrada": sin la
regla de factorización y con el límite `max_clausulas`, no es completa).
"""
function resolucion(base, objetivo; max_clausulas = 2000, traza = true)
    base = base isa AbstractString ? clausulas(base) : base
    negacion = clausulas(objetivo isa AbstractString ? "¬" * objetivo : string(objetivo))
    vistas = Set(_canonica(c.literales) for c in vcat(base, negacion))
    soporte = copy(negacion)                    # cláusulas que proceden del objetivo
    todas = vcat(base, negacion)
    n = 0
    i = 1
    while i <= length(soporte) && length(todas) < max_clausulas
        c1 = soporte[i]
        for c2 in copy(todas)
            n += 1
            for r in _resolventes(_renombrar(c1, 2n), _renombrar(c2, 2n + 1))
                if isempty(r.literales)
                    traza && (println("Demostración (refutación):"); _escribir_demostracion(r, Dict{ClausulaG, String}(), Ref(0)))
                    return true
                end
                clave = _canonica(r.literales)
                if !(clave in vistas)
                    push!(vistas, clave)
                    push!(soporte, r)
                    push!(todas, r)
                end
            end
        end
        i += 1
    end
    traza && println("No se ha encontrado la cláusula vacía (resolventes nuevas: ",
                     length(todas) - length(base) - length(negacion), "; cláusulas en total: ", length(todas), ")")
    return false
end
