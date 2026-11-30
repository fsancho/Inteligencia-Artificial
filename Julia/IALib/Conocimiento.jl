#============================================================================

Conocimiento.jl — Representación del conocimiento

Tres formas de representar lo que se sabe de un dominio y de razonar con ello:

  1. REDES SEMÁNTICAS (y marcos): nodos unidos por enlaces "es un", con
     propiedades que se HEREDAN por defecto y se pueden contradecir más abajo
     (los pájaros vuelan, los pingüinos no).
  2. LÓGICAS DESCRIPTIVAS (ALC): CONCEPTOS (clases), ROLES (relaciones) e
     individuos; una TBox con las definiciones y una ABox con los hechos; y
     un razonador por TABLEAUX que decide satisfactibilidad, subsunción,
     consistencia e instancias.
  3. GRAFOS DE CONOCIMIENTO: tripletas (sujeto, predicado, objeto), consultas
     con patrones y reglas que se aplican hasta no añadir nada (como RDFS).

    include("../../IALib/Conocimiento.jl")

    T = tbox(["Padre ≡ Persona ⊓ ∃tieneHijo.Persona",
              "Abuelo ≡ Persona ⊓ ∃tieneHijo.Padre"])
    subsumido(concepto("Abuelo"), concepto("Padre"); tbox = T)   # true

CONTENIDO
  1. Redes semánticas ........ RedSemantica, red_semantica, es_un!, propiedad!,
                               ancestros, heredar, valores_heredados
  2. Conceptos de ALC ........ Concepto, CAtomico, CTop, CBottom, CNo, CY, CO,
                               CExiste, CParaTodo, concepto (lector), fnn
  3. TBox y ABox ............. TBox, tbox, desplegar, ABox, abox
  4. Tableaux ................ tableau, satisfactible, subsumido, equivalentes,
                               consistente, es_instancia, taxonomia,
                               mostrar_taxonomia
  5. Grafos de conocimiento .. GrafoConocimiento, grafo_conocimiento, tripleta!,
                               consultar_grafo, aplicar_reglas!, REGLAS_RDFS

Sin paquetes externos. Los dibujos están en Vis.jl: dibujar_red_semantica y
dibujar_tripletas.

============================================================================#


#============================================================================
1. REDES SEMÁNTICAS
   Un nodo (una clase o un individuo) está unido a sus padres por enlaces
   "es un" (o "es instancia de"). Una propiedad que no tiene el nodo se busca
   en sus antepasados, empezando por los MÁS CERCANOS: así una excepción
   (Pingüino: vuela = false) tapa lo que dice una clase más general
   (Pájaro: vuela = true). Es herencia POR DEFECTO: no monótona.
============================================================================#

"""
Una red semántica: `padres[n]` son los nodos de los que `n` es un caso ("es un")
y `propiedades[n]` las propiedades propias de `n` (propiedad => valor).
"""
struct RedSemantica
    padres::Dict{Symbol, Vector{Symbol}}
    propiedades::Dict{Symbol, Dict{Symbol, Any}}
end

"""
    red_semantica()

Una red semántica vacía. Se llena con `es_un!` y `propiedad!`.
"""
red_semantica() = RedSemantica(Dict{Symbol, Vector{Symbol}}(), Dict{Symbol, Dict{Symbol, Any}}())

_nodo!(red::RedSemantica, n::Symbol) = (get!(red.padres, n, Symbol[]); get!(red.propiedades, n, Dict{Symbol, Any}()); n)

"""
    es_un!(red, nodo, padre)

Añade el enlace "`nodo` es un `padre`" (sirve también para "es instancia de").
"""
function es_un!(red::RedSemantica, nodo::Symbol, padre::Symbol)
    _nodo!(red, nodo); _nodo!(red, padre)
    padre in red.padres[nodo] || push!(red.padres[nodo], padre)
    return red
end

"""
    propiedad!(red, nodo, propiedad, valor)

Da a `nodo` la `propiedad` con ese `valor` (tapa la que herede de sus antepasados).
"""
function propiedad!(red::RedSemantica, nodo::Symbol, propiedad::Symbol, valor)
    _nodo!(red, nodo)
    red.propiedades[nodo][propiedad] = valor
    return red
end

"""
    ancestros(red, nodo)

Los antepasados de `nodo` con su DISTANCIA (número de enlaces "es un"), de los más
cercanos a los más lejanos: un vector de pares `antepasado => distancia`.
"""
function ancestros(red::RedSemantica, nodo::Symbol)
    distancia = Dict{Symbol, Int}()
    frontera = [nodo]
    d = 0
    while !isempty(frontera)
        d += 1
        siguiente = Symbol[]
        for n in frontera, p in get(red.padres, n, Symbol[])
            haskey(distancia, p) && continue
            distancia[p] = d
            push!(siguiente, p)
        end
        frontera = siguiente
    end
    return sort([a => k for (a, k) in distancia]; by = x -> (last(x), string(first(x))))
end

"""
    valores_heredados(red, nodo, propiedad)

Todos los valores de `propiedad` que `nodo` podría heredar de sus antepasados MÁS
CERCANOS que la tienen (o el suyo propio), como pares `origen => valor`. Si hay más
de uno distinto, la herencia es ambigua (herencia múltiple con conflicto).
"""
function valores_heredados(red::RedSemantica, nodo::Symbol, propiedad::Symbol)
    haskey(get(red.propiedades, nodo, Dict()), propiedad) && return Pair{Symbol, Any}[nodo => red.propiedades[nodo][propiedad]]
    candidatos = Pair{Symbol, Any}[]
    mejor = typemax(Int)
    for (a, d) in ancestros(red, nodo)
        d > mejor && break
        if haskey(red.propiedades[a], propiedad)
            # Un antepasado cuya propiedad ya tapa otro antepasado más específico no cuenta
            tapado = any(c -> any(x -> first(x) == a, ancestros(red, first(c))), candidatos)
            tapado || (push!(candidatos, a => red.propiedades[a][propiedad]); mejor = d)
        end
    end
    return candidatos
end

"""
    heredar(red, nodo, propiedad)

El valor de `propiedad` para `nodo`: el suyo o el de su antepasado más cercano que
la tenga (herencia por defecto). Devuelve `(valor, origen)`, o `(nothing, nothing)`
si ningún antepasado la tiene. Si dos antepasados igual de cercanos dan valores
distintos, avisa del conflicto y devuelve el primero.
"""
function heredar(red::RedSemantica, nodo::Symbol, propiedad::Symbol)
    candidatos = valores_heredados(red, nodo, propiedad)
    isempty(candidatos) && return (nothing, nothing)
    length(unique(last.(candidatos))) > 1 &&
        @warn "herencia ambigua de $propiedad para $nodo: " * join(["$o dice $v" for (o, v) in candidatos], ", ")
    return (last(candidatos[1]), first(candidatos[1]))
end


#============================================================================
2. CONCEPTOS DE LA LÓGICA DESCRIPTIVA ALC
   Un CONCEPTO es una clase de individuos. Se construye con:
     A (atómico)   ⊤ (todo)   ⊥ (nada)   ¬C   C ⊓ D   C ⊔ D
     ∃r.C  (los que tienen ALGÚN r que es C)
     ∀r.C  (aquellos cuyos r son TODOS C)
   r es un ROL: una relación binaria entre individuos.
============================================================================#

"Un concepto de ALC (ver `concepto` para escribirlos como texto)."
abstract type Concepto end
"Concepto atómico: un nombre de clase."
struct CAtomico <: Concepto
    nombre::Symbol
end
"⊤: el concepto de todos los individuos."
struct CTop <: Concepto end
"⊥: el concepto vacío."
struct CBottom <: Concepto end
"¬C: los individuos que no son C."
struct CNo <: Concepto
    c::Concepto
end
"C₁ ⊓ C₂ ⊓ …: los que son todos a la vez."
struct CY <: Concepto
    cs::Tuple{Vararg{Concepto}}
end
"C₁ ⊔ C₂ ⊔ …: los que son alguno."
struct CO <: Concepto
    cs::Tuple{Vararg{Concepto}}
end
"∃r.C: los que tienen algún r-sucesor que es C."
struct CExiste <: Concepto
    rol::Symbol
    c::Concepto
end
"∀r.C: aquellos cuyos r-sucesores son todos C."
struct CParaTodo <: Concepto
    rol::Symbol
    c::Concepto
end
CY(cs::Concepto...) = CY(cs)
CO(cs::Concepto...) = CO(cs)

_paren(c::Concepto) = (c isa CY || c isa CO) ? "(" * _texto(c) * ")" : _texto(c)
_texto(c::CAtomico) = string(c.nombre)
_texto(::CTop) = "⊤"
_texto(::CBottom) = "⊥"
_texto(c::CNo) = "¬" * _paren(c.c)
_texto(c::CY) = join(_paren.(c.cs), " ⊓ ")
_texto(c::CO) = join(_paren.(c.cs), " ⊔ ")
_texto(c::CExiste) = "∃" * string(c.rol) * "." * _paren(c.c)
_texto(c::CParaTodo) = "∀" * string(c.rol) * "." * _paren(c.c)
Base.show(io::IO, c::Concepto) = print(io, _texto(c))

# --- El lector de conceptos -------------------------------------------------

function _fichas_dl(s::AbstractString)
    fichas = String[]
    i = firstindex(s)
    while i <= lastindex(s)
        ch = s[i]
        if isspace(ch)
            i = nextind(s, i)
        elseif ch in ('⊓', '⊔', '¬', '∃', '∀', '.', '(', ')', '⊤', '⊥', ',')
            push!(fichas, string(ch)); i = nextind(s, i)
        elseif isletter(ch) || ch == '_' || isdigit(ch)
            j = i
            while j <= lastindex(s) && (isletter(s[j]) || isdigit(s[j]) || s[j] == '_')
                j = nextind(s, j)
            end
            push!(fichas, s[i:prevind(s, j)]); i = j
        else
            error("carácter no esperado en «$s»: '$ch'")
        end
    end
    return fichas
end

"""
    concepto(texto)

Lee un concepto escrito con la notación habitual:

    concepto("Persona ⊓ ∃tieneHijo.(Medico ⊔ Abogado)")
    concepto("¬Animal ⊔ ∀come.Planta")

Precedencias: ¬, ∃r. y ∀r. se aplican a lo que les sigue inmediatamente (un nombre,
otro ¬/∃/∀ o un paréntesis); ⊓ liga más que ⊔. `⊤` y `⊥` (o `Top` y `Bottom`).
"""
function concepto(texto::AbstractString)
    f = _fichas_dl(texto)
    pos = Ref(1)
    mirar() = pos[] <= length(f) ? f[pos[]] : ""
    tomar() = (x = mirar(); pos[] += 1; x)
    esperar(x) = tomar() == x || error("se esperaba «$x» en «$texto»")
    function disyuncion()
        partes = Concepto[conjuncion()]
        while mirar() == "⊔"
            tomar(); push!(partes, conjuncion())
        end
        return length(partes) == 1 ? partes[1] : CO(Tuple(partes))
    end
    function conjuncion()
        partes = Concepto[unario()]
        while mirar() == "⊓"
            tomar(); push!(partes, unario())
        end
        return length(partes) == 1 ? partes[1] : CY(Tuple(partes))
    end
    function unario()
        x = tomar()
        x == "¬" && return CNo(unario())
        if x == "∃" || x == "∀"
            rol = Symbol(tomar()); esperar(".")
            c = unario()
            return x == "∃" ? CExiste(rol, c) : CParaTodo(rol, c)
        end
        x == "(" && (c = disyuncion(); esperar(")"); return c)
        (x == "⊤" || x == "Top") && return CTop()
        (x == "⊥" || x == "Bottom") && return CBottom()
        isempty(x) && error("concepto incompleto: «$texto»")
        return CAtomico(Symbol(x))
    end
    c = disyuncion()
    pos[] <= length(f) && error("sobra «$(join(f[pos[]:end], " "))» en «$texto»")
    return c
end

"""
    fnn(c)

La FORMA NORMAL NEGADA de `c`: las negaciones, empujadas hasta los conceptos atómicos
(¬(C ⊓ D) = ¬C ⊔ ¬D, ¬∃r.C = ∀r.¬C, ¬∀r.C = ∃r.¬C, ¬¬C = C). Es la forma con la que
trabaja el tableau.
"""
fnn(c::Union{CAtomico, CTop, CBottom}) = c
fnn(c::CY) = CY(Tuple(_aplanar(CY, fnn.(c.cs))))
fnn(c::CO) = CO(Tuple(_aplanar(CO, fnn.(c.cs))))
# (C ⊓ D) ⊓ E se escribe C ⊓ D ⊓ E: las conjunciones (y disyunciones) anidadas, en una sola
_aplanar(T, cs) = vcat([c isa T ? collect(c.cs) : [c] for c in cs]...)
fnn(c::CExiste) = CExiste(c.rol, fnn(c.c))
fnn(c::CParaTodo) = CParaTodo(c.rol, fnn(c.c))
function fnn(c::CNo)
    d = c.c
    d isa CAtomico && return c
    d isa CTop && return CBottom()
    d isa CBottom && return CTop()
    d isa CNo && return fnn(d.c)
    d isa CY && return CO(Tuple(_aplanar(CO, [fnn(CNo(x)) for x in d.cs])))
    d isa CO && return CY(Tuple(_aplanar(CY, [fnn(CNo(x)) for x in d.cs])))
    d isa CExiste && return CParaTodo(d.rol, fnn(CNo(d.c)))
    d isa CParaTodo && return CExiste(d.rol, fnn(CNo(d.c)))
end


#============================================================================
3. TBOX Y ABOX
   La TBox (terminología) define conceptos a partir de otros:
       A ≡ C   (definición: A es exactamente C)
       A ⊑ C   (inclusión: todo A es C, pero no al revés)
   Aquí la TBox debe ser ACÍCLICA (ningún concepto se define, directa o
   indirectamente, a partir de sí mismo): así se puede DESPLEGAR, sustituyendo
   cada nombre definido por su definición, y razonar sin TBox.
   La ABox (aserciones) dice cosas de individuos concretos:
       C(a)     a es un C            r(a, b)   a está relacionado con b por r
============================================================================#

"""
Una TBox acíclica: `axiomas[A] = (:≡ o :⊑, C)`.
"""
struct TBox
    axiomas::Dict{Symbol, Tuple{Symbol, Concepto}}
end

"""
    tbox(axiomas)

Una TBox a partir de textos como `"Padre ≡ Persona ⊓ ∃tieneHijo.Persona"` o
`"Medico ⊑ Persona"` (a la izquierda, siempre un nombre). Comprueba que es acíclica.
"""
function tbox(axiomas::AbstractVector{<:AbstractString} = String[])
    T = TBox(Dict{Symbol, Tuple{Symbol, Concepto}}())
    for a in axiomas
        m = match(r"^\s*([\p{L}\p{N}_]+)\s*(≡|⊑)\s*(.+)$", a)
        m === nothing && error("axioma no válido: «$a» (debe ser «A ≡ C» o «A ⊑ C»)")
        nombre = Symbol(m.captures[1])
        haskey(T.axiomas, nombre) && error("$nombre tiene dos axiomas: junta los dos en uno")
        T.axiomas[nombre] = (Symbol(m.captures[2]), concepto(m.captures[3]))
    end
    for A in keys(T.axiomas)                     # acíclica: desplegar no debe volver a A
        desplegar(CAtomico(A), T)
    end
    return T
end

"""
    desplegar(c, T)

Sustituye en `c` cada concepto definido en la TBox `T` por su definición (y cada
uno con una inclusión `A ⊑ C` por `A ⊓ C`), hasta que no quede ninguno por
desplegar. Así, razonar con la TBox es razonar con el concepto desplegado.
"""
function desplegar(c::Concepto, T::TBox, visitando = Symbol[])
    if c isa CAtomico
        haskey(T.axiomas, c.nombre) || return c
        c.nombre in visitando && error("la TBox es cíclica: $(c.nombre) se define a partir de sí mismo")
        tipo, def = T.axiomas[c.nombre]
        d = desplegar(def, T, [visitando; c.nombre])
        return tipo == :≡ ? d : CY(c, d)
    end
    c isa CNo && return CNo(desplegar(c.c, T, visitando))
    c isa CY && return CY(Tuple(desplegar(x, T, visitando) for x in c.cs))
    c isa CO && return CO(Tuple(desplegar(x, T, visitando) for x in c.cs))
    c isa CExiste && return CExiste(c.rol, desplegar(c.c, T, visitando))
    c isa CParaTodo && return CParaTodo(c.rol, desplegar(c.c, T, visitando))
    return c
end

"""
Una ABox: `conceptos` (pares individuo => concepto) y `roles` (tripletas
(individuo, rol, individuo)).
"""
struct ABox
    conceptos::Vector{Pair{Symbol, Concepto}}
    roles::Vector{Tuple{Symbol, Symbol, Symbol}}
end

"""
    abox(asertos)

Una ABox a partir de textos como `"Persona(ana)"`, `"(∃tieneHijo.Medico)(ana)"` o
`"tieneHijo(ana, juan)"`.
"""
function abox(asertos::AbstractVector{<:AbstractString} = String[])
    A = ABox(Pair{Symbol, Concepto}[], Tuple{Symbol, Symbol, Symbol}[])
    for a in asertos
        m = match(r"^\s*([\p{L}\p{N}_]+)\s*\(\s*([\p{L}\p{N}_]+)\s*,\s*([\p{L}\p{N}_]+)\s*\)\s*$", a)
        if m !== nothing
            push!(A.roles, (Symbol(m.captures[2]), Symbol(m.captures[1]), Symbol(m.captures[3])))
            continue
        end
        m = match(r"^\s*(.+)\(\s*([\p{L}\p{N}_]+)\s*\)\s*$", a)
        m === nothing && error("aserto no válido: «$a»")
        push!(A.conceptos, Symbol(m.captures[2]) => concepto(m.captures[1]))
    end
    return A
end


#============================================================================
4. EL ALGORITMO DE TABLEAUX
   Para saber si un concepto C es satisfactible, se intenta CONSTRUIR un
   individuo que sea C. Se parte de un nodo x con la etiqueta {C} (en forma
   normal negada) y se aplican reglas hasta que no quede ninguna:
     ⊓:  si C₁ ⊓ C₂ está en L(x), añadir C₁ y C₂ a L(x)
     ⊔:  si C₁ ⊔ C₂ está en L(x) y ninguno está, PROBAR añadir C₁ y, si falla, C₂
     ∃:  si ∃r.C está en L(x) y x no tiene un r-sucesor con C, crear uno nuevo y
         con la etiqueta {C}
     ∀:  si ∀r.C está en L(x) e y es un r-sucesor de x, añadir C a L(y)
   Si en alguna etiqueta aparecen A y ¬A (o ⊥), hay CHOQUE: esa rama falla. Si
   una rama termina sin choques, describe un modelo: C es satisfactible.
============================================================================#

# El estado de una rama: etiquetas de los nodos y aristas (nodo, rol) => sucesores
mutable struct _Rama
    etiquetas::Vector{Set{Concepto}}
    aristas::Dict{Tuple{Int, Symbol}, Vector{Int}}
    nombres::Vector{Symbol}          # el nombre de cada nodo (individuo o x₁, x₂...)
end
_copiar(r::_Rama) = _Rama([copy(e) for e in r.etiquetas], Dict(k => copy(v) for (k, v) in r.aristas), copy(r.nombres))

function _choque(e::Set{Concepto})
    CBottom() in e && return true
    for c in e
        c isa CAtomico && CNo(c) in e && return true
    end
    return false
end

function _nodo_nuevo!(r::_Rama, etiqueta, nombre)
    push!(r.etiquetas, Set{Concepto}(etiqueta))
    push!(r.nombres, nombre)
    return length(r.etiquetas)
end

# Aplica las reglas deterministas (⊓, ∀, ∃) hasta que no cambie nada; devuelve false si hay choque
function _deterministas!(r::_Rama, traza, n_anonimos)
    cambio = true
    while cambio
        cambio = false
        for x in eachindex(r.etiquetas)
            _choque(r.etiquetas[x]) && (traza && println("  choque en ", r.nombres[x], ": ", _choques_de(r.etiquetas[x])); return false)
            for c in collect(r.etiquetas[x])
                if c isa CY
                    for d in c.cs
                        if !(d in r.etiquetas[x])
                            push!(r.etiquetas[x], d); cambio = true
                            traza && println("  ⊓: ", d, " en ", r.nombres[x])
                        end
                    end
                elseif c isa CParaTodo
                    for y in get(r.aristas, (x, c.rol), Int[])
                        if !(c.c in r.etiquetas[y])
                            push!(r.etiquetas[y], c.c); cambio = true
                            traza && println("  ∀: ", c.c, " en ", r.nombres[y], " (", c.rol, "-sucesor de ", r.nombres[x], ")")
                        end
                    end
                elseif c isa CExiste
                    sucesores = get(r.aristas, (x, c.rol), Int[])
                    if !any(y -> c.c in r.etiquetas[y], sucesores)
                        n_anonimos[] += 1
                        y = _nodo_nuevo!(r, [c.c], Symbol("x", n_anonimos[]))
                        push!(get!(r.aristas, (x, c.rol), Int[]), y); cambio = true
                        traza && println("  ∃: nuevo ", r.nombres[y], " con ", c.c, " (", c.rol, "-sucesor de ", r.nombres[x], ")")
                    end
                end
            end
        end
    end
    return true
end
_choques_de(e) = CBottom() in e ? "⊥" : join(["$c y ¬$c" for c in e if c isa CAtomico && CNo(c) in e], ", ")

function _expandir(r::_Rama, traza, n_anonimos, ramas)
    _deterministas!(r, traza, n_anonimos) || return nothing
    # Regla ⊔: la primera disyunción sin ningún disyunto en la etiqueta
    for x in eachindex(r.etiquetas), c in r.etiquetas[x]
        c isa CO || continue
        any(d -> d in r.etiquetas[x], c.cs) && continue
        for (k, d) in enumerate(c.cs)
            ramas[] += 1
            traza && println("  ⊔: pruebo ", d, " en ", r.nombres[x], k > 1 ? " (tras fallar la opción anterior)" : "")
            r2 = _copiar(r)
            push!(r2.etiquetas[x], d)
            resultado = _expandir(r2, traza, n_anonimos, ramas)
            resultado === nothing || return resultado
        end
        return nothing
    end
    return r                                    # sin reglas que aplicar y sin choques: un modelo
end

"""
    tableau(c; tbox = nothing, abox = nothing, traza = false)

Ejecuta el algoritmo de tableaux para el concepto `c` (un `Concepto` o un texto),
desplegado con la TBox: intenta construir un individuo que sea `c` (junto con los
individuos de la `abox`, si se da). Devuelve `(satisfactible, modelo, ramas)`: el
modelo es un diccionario nodo => conceptos atómicos (y negados) de su etiqueta, más
las aristas; `ramas`, el número de veces que se probó una opción de una disyunción.
Con `traza = true` escribe cada regla que aplica.
"""
function tableau(c = nothing; tbox = nothing, abox = nothing, traza::Bool = false)
    preparar(x) = fnn(tbox === nothing ? x : desplegar(x, tbox))
    r = _Rama(Set{Concepto}[], Dict{Tuple{Int, Symbol}, Vector{Int}}(), Symbol[])
    indice = Dict{Symbol, Int}()
    nodo_de(a) = get!(() -> _nodo_nuevo!(r, Concepto[], a), indice, a)
    if abox !== nothing
        for (a, d) in abox.conceptos
            push!(r.etiquetas[nodo_de(a)], preparar(d))
        end
        for (a, rol, b) in abox.roles
            push!(get!(r.aristas, (nodo_de(a), rol), Int[]), nodo_de(b))
        end
    end
    if c !== nothing
        c = c isa AbstractString ? concepto(c) : c
        push!(r.etiquetas[_nodo_nuevo!(r, Concepto[], :x0)], preparar(c))
    end
    isempty(r.etiquetas) && return (true, Dict(), 0)
    ramas = Ref(0)
    resultado = _expandir(r, traza, Ref(0), ramas)
    resultado === nothing && return (false, nothing, ramas[])
    modelo = Dict(resultado.nombres[x] => sort([string(d) for d in e if d isa CAtomico || (d isa CNo && d.c isa CAtomico)])
                  for (x, e) in enumerate(resultado.etiquetas))
    aristas = [(resultado.nombres[x], rol, resultado.nombres[y]) for ((x, rol), ys) in resultado.aristas for y in ys]
    return (true, (individuos = modelo, relaciones = sort(aristas; by = string)), ramas[])
end

_concepto(c) = c isa AbstractString ? concepto(c) : c

"""
    satisfactible(c; tbox = nothing)

¿Puede haber algún individuo que sea `c` (con la TBox)? Con el tableau.
"""
satisfactible(c; tbox = nothing) = tableau(_concepto(c); tbox)[1]

"""
    subsumido(c, d; tbox = nothing)

¿Es `c` subsumido por `d` (todo `c` es `d`, c ⊑ d) según la TBox? Se reduce a
satisfactibilidad: c ⊑ d si y solo si c ⊓ ¬d es INSATISFACTIBLE.
"""
subsumido(c, d; tbox = nothing) = !tableau(CY(_concepto(c), CNo(_concepto(d))); tbox)[1]

"""
    equivalentes(c, d; tbox = nothing)

¿Son `c` y `d` el mismo concepto (cada uno subsumido por el otro)?
"""
equivalentes(c, d; tbox = nothing) = subsumido(c, d; tbox) && subsumido(d, c; tbox)

"""
    consistente(abox; tbox = nothing)

¿Es consistente la ABox con la TBox (hay un modelo en el que se cumplen todos sus
asertos)? Con el tableau, partiendo de los individuos de la ABox.
"""
consistente(A::ABox; tbox = nothing) = tableau(nothing; tbox, abox = A)[1]

"""
    es_instancia(abox, individuo, c; tbox = nothing)

¿Se DEDUCE de la ABox (y la TBox) que `individuo` es un `c`? Lo es si y solo si
añadir el aserto ¬c(individuo) hace la ABox inconsistente.
"""
function es_instancia(A::ABox, individuo::Symbol, c; tbox = nothing)
    ampliada = ABox(vcat(A.conceptos, [individuo => CNo(_concepto(c))]), A.roles)
    return !consistente(ampliada; tbox)
end

"""
    taxonomia(T)

La JERARQUÍA de los conceptos con nombre de la TBox `T` (los que aparecen a la
izquierda de un axioma y los atómicos que se usan en ellos): para cada uno, sus
superconceptos DIRECTOS (los que lo subsumen sin que haya otro en medio). Es la
"clasificación" que hacen los razonadores de ontologías.
"""
function taxonomia(T::TBox)
    nombres = Set{Symbol}(keys(T.axiomas))
    function atomicos!(c)
        c isa CAtomico && push!(nombres, c.nombre)
        c isa CNo && atomicos!(c.c)
        (c isa CY || c isa CO) && foreach(atomicos!, c.cs)
        (c isa CExiste || c isa CParaTodo) && atomicos!(c.c)
    end
    foreach(x -> atomicos!(x[2]), values(T.axiomas))
    nombres = sort(collect(nombres))
    sub = Dict((a, b) => a != b && subsumido(CAtomico(a), CAtomico(b); tbox = T) for a in nombres, b in nombres)
    directos = Dict{Symbol, Vector{Symbol}}()
    for a in nombres
        supers = [b for b in nombres if sub[(a, b)] && !sub[(b, a)]]
        directos[a] = [b for b in supers if !any(c -> c != b && sub[(c, b)] && !sub[(b, c)], supers)]
    end
    return directos
end

"""
    mostrar_taxonomia(taxonomia)

Escribe la jerarquía como un árbol sangrado, desde los conceptos más generales.
"""
function mostrar_taxonomia(tax::AbstractDict)
    hijos = Dict(a => sort([b for (b, ps) in tax if a in ps]) for a in keys(tax))
    function escribir(a, nivel)
        println("  "^nivel, nivel == 0 ? "" : "└ ", a)
        foreach(h -> escribir(h, nivel + 1), hijos[a])
    end
    foreach(a -> escribir(a, 0), sort([a for (a, ps) in tax if isempty(ps)]))
end


#============================================================================
5. GRAFOS DE CONOCIMIENTO
   El conocimiento, como un conjunto de TRIPLETAS (sujeto, predicado, objeto):
   (:Sevilla, :capital_de, :Andalucia). Las consultas son PATRONES de tripletas
   con variables (textos que empiezan por "?"), como en SPARQL; las respuestas
   son las sustituciones de las variables que hacen que todos los patrones
   estén en el grafo. Las REGLAS son pares (premisas, conclusiones): cada
   respuesta a las premisas añade las conclusiones (encadenamiento hacia
   delante, como en el capítulo de Lógica de Primer Orden).
============================================================================#

"""
Un grafo de conocimiento: un conjunto de tripletas (sujeto, predicado, objeto).
"""
struct GrafoConocimiento
    tripletas::Set{Tuple{Any, Any, Any}}
end

"""
    grafo_conocimiento(tripletas = [])

Un grafo de conocimiento con esas tripletas `(sujeto, predicado, objeto)`.
"""
grafo_conocimiento(tripletas = Tuple{Any, Any, Any}[]) = GrafoConocimiento(Set{Tuple{Any, Any, Any}}(Tuple.(tripletas)))

"""
    tripleta!(g, sujeto, predicado, objeto)

Añade la tripleta al grafo. Devuelve `true` si era nueva.
"""
function tripleta!(g::GrafoConocimiento, s, p, o)
    t = (s, p, o)
    t in g.tripletas && return false
    push!(g.tripletas, t)
    return true
end

Base.length(g::GrafoConocimiento) = length(g.tripletas)

_es_variable(x) = x isa AbstractString && startswith(x, "?")

# Las sustituciones que hacen coincidir el patrón con alguna tripleta, partiendo de σ
function _encajar(g::GrafoConocimiento, patron, σ)
    resultados = Dict{String, Any}[]
    for t in g.tripletas
        σ2 = copy(σ)
        bien = true
        for (x, v) in zip(patron, t)
            if _es_variable(x)
                if haskey(σ2, x)
                    σ2[x] == v || (bien = false; break)
                else
                    σ2[x] = v
                end
            else
                x == v || (bien = false; break)
            end
        end
        bien && push!(resultados, σ2)
    end
    return resultados
end

"""
    consultar_grafo(g, patrones)

Las respuestas a una consulta: `patrones` es un vector de tripletas en las que las
VARIABLES son textos que empiezan por "?", por ejemplo

    consultar_grafo(g, [("?ciudad", :capital_de, "?region"), ("?region", :parte_de, :España)])

Devuelve un vector de diccionarios variable => valor, uno por respuesta (sin repetidos).
Los patrones se van resolviendo en orden, como las condiciones de un `join`.
"""
function consultar_grafo(g::GrafoConocimiento, patrones)
    parciales = [Dict{String, Any}()]
    for patron in patrones
        nuevos = Dict{String, Any}[]
        for σ in parciales
            append!(nuevos, _encajar(g, patron, σ))
        end
        parciales = nuevos
        isempty(parciales) && break
    end
    return unique(parciales)
end

_sustituir(patron, σ) = Tuple(_es_variable(x) ? σ[x] : x for x in patron)

"""
    aplicar_reglas!(g, reglas; max_rondas = 100)

Aplica las `reglas` (pares `premisas => conclusiones`, cada uno un vector de
patrones) hasta que ninguna añade nada (punto fijo): ENCADENAMIENTO HACIA DELANTE.
Devuelve el número de tripletas nuevas.
"""
function aplicar_reglas!(g::GrafoConocimiento, reglas; max_rondas::Int = 100)
    nuevas = 0
    for _ in 1:max_rondas
        en_esta = 0
        for (premisas, conclusiones) in reglas, σ in consultar_grafo(g, premisas), c in conclusiones
            tripleta!(g, _sustituir(c, σ)...) && (en_esta += 1)
        end
        nuevas += en_esta
        en_esta == 0 && return nuevas
    end
    @warn "aplicar_reglas!: se alcanzó max_rondas sin llegar al punto fijo"
    return nuevas
end

"""
Las reglas de RDFS (el vocabulario básico de la web semántica), con estos predicados:
`:tipo` (instancia de una clase), `:subclase_de`, `:subpropiedad_de`, `:dominio` y
`:rango`:
  - subclase_de es transitiva; y si x es de tipo A y A es subclase de B, x es de tipo B;
  - subpropiedad_de es transitiva; y si (x p y) y p es subpropiedad de q, (x q y);
  - si p tiene dominio C y (x p y), x es de tipo C; si tiene rango C, y es de tipo C.
"""
const REGLAS_RDFS = [
    [("?a", :subclase_de, "?b"), ("?b", :subclase_de, "?c")] => [("?a", :subclase_de, "?c")],
    [("?x", :tipo, "?a"), ("?a", :subclase_de, "?b")] => [("?x", :tipo, "?b")],
    [("?p", :subpropiedad_de, "?q"), ("?q", :subpropiedad_de, "?r")] => [("?p", :subpropiedad_de, "?r")],
    [("?p", :subpropiedad_de, "?q"), ("?x", "?p", "?y")] => [("?x", "?q", "?y")],
    [("?p", :dominio, "?c"), ("?x", "?p", "?y")] => [("?x", :tipo, "?c")],
    [("?p", :rango, "?c"), ("?x", "?p", "?y")] => [("?y", :tipo, "?c")],
]
