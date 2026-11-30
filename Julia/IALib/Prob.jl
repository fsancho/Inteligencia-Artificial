#============================================================================

Prob.jl — Razonamiento probabilístico

Representar el conocimiento incierto con probabilidades y RAZONAR con él:
calcular la probabilidad de lo que no vemos a partir de lo que observamos.

    include("../../IALib/Prob.jl")

    red = red_bayesiana(
        nodo(:Lluvia,   [], 0.2),                                   # P(Lluvia = true)
        nodo(:Aspersor, [:Lluvia], Dict(true => 0.01, false => 0.4)),
        nodo(:Mojado,   [:Lluvia, :Aspersor],
             Dict((true, true) => 0.99, (true, false) => 0.8, (false, true) => 0.9, (false, false) => 0.0)))
    eliminacion_variables(red, :Lluvia, Dict(:Mojado => true))      # P(Lluvia | Mojado = true)

CONTENIDO
  1. Distribuciones ............ normalizada, mostrar_distribucion, muestrear
  2. Distribución conjunta ..... Conjunta, conjunta, marginal, consulta
  3. Redes bayesianas .......... nodo, red_bayesiana, prob_condicional, probabilidad_conjunta,
                                 padres, hijos, manto_markov, d_separadas
  4. Inferencia exacta ......... enumeracion, Factor, factor_de, producto, sumar_fuera,
                                 eliminacion_variables
  5. Inferencia por muestreo ... muestra_directa, muestras, muestreo_directo, muestreo_rechazo,
                                 ponderacion_verosimilitud, gibbs
  6. Aprender los parámetros ... aprender_parametros (frecuencias y suavizado de Laplace)
  7. Naive Bayes ............... naive_bayes, naive_bayes_textos, palabras,
                                 naive_bayes_probabilidades, naive_bayes_predecir
  8. Modelos temporales ........ CadenaMarkov, distribucion_tras, distribucion_estacionaria,
                                 simular_cadena, HMM, simular_hmm, filtrar, suavizar,
                                 viterbi, verosimilitud
  9. Razonamiento causal ...... intervenir, prob_intervencion, descendientes, puerta_trasera,
                                 frecuencia_condicionada, ajuste_puerta_trasera

CONVENIOS
  - Una DISTRIBUCIÓN de una variable es un diccionario valor => probabilidad:
    Dict(true => 0.2, false => 0.8).
  - Una ASIGNACIÓN (o una EVIDENCIA) es un diccionario variable => valor:
    Dict(:Lluvia => true, :Mojado => false). Las variables son símbolos.
  - Las variables BOOLEANAS se describen dando solo P(variable = true).

Sin paquetes externos: solo Random (de la biblioteca estándar).

============================================================================#

using Random


#============================================================================
1. DISTRIBUCIONES
   Una distribución de probabilidad sobre los valores de una variable: números
   no negativos que suman 1. Muchas veces se calculan "sin normalizar" (valores
   proporcionales a las probabilidades) y al final se dividen por su suma: es
   la constante de normalización α de la regla de Bayes.
============================================================================#

"""
    normalizada(d)

La distribución `d` (diccionario valor => número, o vector) dividida por la suma de
sus valores, para que sumen 1. Es la constante de normalización α:
`P(X | e) = α P(X, e)`.
"""
function normalizada(d::AbstractDict)
    total = sum(values(d))
    total > 0 || error("no se puede normalizar: todas las probabilidades son 0 (¿evidencia imposible?)")
    return Dict(k => v / total for (k, v) in d)
end
normalizada(v::AbstractVector) = v ./ sum(v)

"""
    mostrar_distribucion(d; digitos = 4)

Escribe la distribución `d` (valor => probabilidad), con los valores ordenados, una
barra proporcional a cada probabilidad y la probabilidad redondeada.
"""
function mostrar_distribucion(d::AbstractDict; digitos = 4)
    for k in _ordenar_valores(collect(keys(d)))
        p = d[k]
        println(rpad(string(k), 12), rpad(round(p, digits = digitos), digitos + 3), "  ", repeat("█", round(Int, 40p)))
    end
end

_ordenar_valores(v) = try sort(v; rev = eltype(v) == Bool) catch; sort(v; by = string) end   # true antes que false

"""
    muestrear(d; rng = Random.GLOBAL_RNG)

Un valor elegido al azar según la distribución `d` (valor => probabilidad): se
genera un número uniforme en [0, 1) y se recorre la distribución acumulando
probabilidades hasta superarlo.
"""
function muestrear(d::AbstractDict; rng = Random.GLOBAL_RNG)
    u = rand(rng)
    acumulada = 0.0
    ultimo = nothing
    for (valor, p) in d
        acumulada += p
        u < acumulada && return valor
        ultimo = valor
    end
    return ultimo          # (por si los redondeos dejan la suma un poco por debajo de 1)
end


#============================================================================
2. LA DISTRIBUCIÓN CONJUNTA
   Con la tabla de la distribución conjunta de todas las variables se puede
   responder cualquier pregunta: sumando las filas compatibles con lo que se
   pregunta (marginalización) y dividiendo (probabilidad condicionada). El
   problema es su tamaño: con n variables booleanas tiene 2^n filas.
============================================================================#

"""
La distribución conjunta de unas variables: `tabla[(v1, v2, ..., vn)]` es la
probabilidad de que `variables[1] = v1`, ..., `variables[n] = vn`.
"""
struct Conjunta
    variables::Vector{Symbol}
    tabla::Dict{Tuple, Float64}
end

"""
    conjunta(variables, filas)

Construye una distribución conjunta a partir de sus filas: pares
`(v1, v2, ..., vn) => probabilidad`.

    J = conjunta([:Caries, :Dolor], [(true, true) => 0.12, (true, false) => 0.08,
                                     (false, true) => 0.08, (false, false) => 0.72])
"""
function conjunta(variables::AbstractVector{Symbol}, filas)
    J = Conjunta(collect(variables), Dict{Tuple, Float64}(Tuple(k) => v for (k, v) in filas))
    abs(sum(values(J.tabla)) - 1) < 1e-6 || @warn "las probabilidades de la conjunta suman $(sum(values(J.tabla))), no 1"
    return J
end

"""
    compatible(fila::Tuple, variables, evidencia) -> Bool

¿Es la `fila` de una distribución conjunta (los valores de `variables`, en ese
orden) compatible con la `evidencia` (diccionario variable => valor)? Lo es si
coincide con ella en todas las variables observadas.
"""
compatible(fila::Tuple, variables, evidencia) =
    all(fila[findfirst(==(v), variables)] == val for (v, val) in evidencia)

"""
    marginal(J, evidencia::Dict)

Probabilidad de la evidencia (por ejemplo, `Dict(:Dolor => true)`): la suma de las filas
de la conjunta compatibles con ella (MARGINALIZACIÓN: se suman todas las demás variables).
"""
marginal(J::Conjunta, evidencia::AbstractDict) =
    sum((p for (fila, p) in J.tabla if compatible(fila, J.variables, evidencia)); init = 0.0)

"""
    consulta(J, X, evidencia = Dict())

La distribución de la variable `X` dada la evidencia, `P(X | e)`, calculada sobre la
conjunta: para cada valor x, se suma P(X = x, e) y al final se normaliza.
"""
function consulta(J::Conjunta, X::Symbol, evidencia::AbstractDict = Dict{Symbol, Any}())
    i = findfirst(==(X), J.variables)
    d = Dict{Any, Float64}()
    for (fila, p) in J.tabla
        if compatible(fila, J.variables, evidencia)
            d[fila[i]] = get(d, fila[i], 0.0) + p
        end
    end
    return normalizada(d)
end


#============================================================================
3. REDES BAYESIANAS
   Un grafo dirigido acíclico: un nodo por variable y una flecha de cada padre a
   su hijo. Cada nodo guarda su TABLA DE PROBABILIDAD CONDICIONAL (TPC): la
   distribución de su variable para cada combinación de valores de sus padres.
   La red representa la distribución conjunta como un producto:
       P(x1, ..., xn) = ∏ P(xi | padres(Xi))
============================================================================#

"""
Un nodo de una red bayesiana: su `variable`, sus `padres`, los `valores` que puede tomar
y su tabla de probabilidad condicional: `tabla[(valores de los padres...)]` es la
distribución (valor => probabilidad) de la variable para esa combinación.
"""
struct NodoBayes
    variable::Symbol
    padres::Vector{Symbol}
    valores::Vector{Any}
    tabla::Dict{Tuple, Dict{Any, Float64}}
end

"""
    nodo(variable, padres, probabilidades)
    nodo(variable, padres, valores, probabilidades)

Construye el nodo de una variable.

VARIABLES BOOLEANAS (solo se da P(variable = true)):

    nodo(:Robo, [], 0.001)                                     # sin padres: un número
    nodo(:Llama, [:Alarma], Dict(true => 0.9, false => 0.05))  # un padre: valor del padre => P(true)
    nodo(:Alarma, [:Robo, :Terremoto], Dict((true, true) => 0.95, (true, false) => 0.94,
                                            (false, true) => 0.29, (false, false) => 0.001))

VARIABLES CON MÁS VALORES (se da la distribución completa, en el orden de `valores`):

    nodo(:Tiempo, [], [:sol, :nubes, :lluvia], [0.6, 0.3, 0.1])
    nodo(:Paraguas, [:Tiempo], [true, false], Dict(:sol => [0.1, 0.9], :nubes => [0.4, 0.6],
                                                   :lluvia => [0.9, 0.1]))
"""
function nodo(variable::Symbol, padres::AbstractVector, p::Real)
    isempty(padres) || error("$variable tiene padres: da una tabla (Dict) con P(true) para cada caso")
    return nodo(variable, padres, Dict(() => p))
end
function nodo(variable::Symbol, padres::AbstractVector, tabla::AbstractDict)
    tpc = Dict{Tuple, Dict{Any, Float64}}()
    for (caso, p) in tabla
        tpc[_tupla(caso)] = Dict{Any, Float64}(true => p, false => 1 - p)
    end
    return NodoBayes(variable, Symbol.(padres), Any[true, false], tpc)
end
function nodo(variable::Symbol, padres::AbstractVector, valores::AbstractVector, probs::AbstractVector{<:Real})
    isempty(padres) || error("$variable tiene padres: da una tabla (Dict) con su distribución para cada caso")
    return nodo(variable, padres, valores, Dict(() => probs))
end
function nodo(variable::Symbol, padres::AbstractVector, valores::AbstractVector, tabla::AbstractDict)
    tpc = Dict{Tuple, Dict{Any, Float64}}()
    for (caso, probs) in tabla
        length(probs) == length(valores) || error("$variable: hacen falta $(length(valores)) probabilidades en el caso $caso")
        abs(sum(probs) - 1) < 1e-6 || error("$variable: las probabilidades del caso $caso no suman 1")
        tpc[_tupla(caso)] = Dict{Any, Float64}(v => p for (v, p) in zip(valores, probs))
    end
    return NodoBayes(variable, Symbol.(padres), collect(Any, valores), tpc)
end
_tupla(caso) = caso isa Tuple ? caso : (caso,)

"""
Una red bayesiana: sus nodos, en ORDEN TOPOLÓGICO (cada padre antes que sus hijos).
"""
struct RedBayesiana
    nodos::Vector{NodoBayes}
    indice::Dict{Symbol, Int}
end

"""
    red_bayesiana(nodos...)

Construye una red bayesiana con los nodos dados (en cualquier orden): los ordena
topológicamente y comprueba que no hay ciclos, que existen todos los padres y que
cada tabla tiene una fila para cada combinación de valores de los padres.
"""
function red_bayesiana(nodos::NodoBayes...)
    por_nombre = Dict(n.variable => n for n in nodos)
    orden = NodoBayes[]
    estado = Dict{Symbol, Int}()        # 1 = visitando, 2 = terminado
    function visitar(v)
        haskey(por_nombre, v) || error("el padre $v no es un nodo de la red")
        get(estado, v, 0) == 2 && return
        get(estado, v, 0) == 1 && error("la red tiene un ciclo (pasa por $v)")
        estado[v] = 1
        foreach(visitar, por_nombre[v].padres)
        estado[v] = 2
        push!(orden, por_nombre[v])
    end
    foreach(n -> visitar(n.variable), nodos)
    red = RedBayesiana(orden, Dict(n.variable => i for (i, n) in enumerate(orden)))
    for n in orden                      # cada combinación de los padres, en la tabla
        for caso in Iterators.product((red[p].valores for p in n.padres)...)
            haskey(n.tabla, Tuple(caso)) || error("$(n.variable): falta la fila de la tabla para los padres = $(Tuple(caso))")
        end
    end
    return red
end

Base.getindex(red::RedBayesiana, v::Symbol) = red.nodos[red.indice[v]]
"Las variables de la red bayesiana, en orden topológico (cada una después de sus padres)."
variables(red::RedBayesiana) = [n.variable for n in red.nodos]
"Los padres de la variable `v` en la red: las variables de las que depende directamente su tabla P(v | padres)."
padres(red::RedBayesiana, v::Symbol) = red[v].padres
"Los hijos de la variable `v` en la red: las variables que la tienen como padre."
hijos(red::RedBayesiana, v::Symbol) =[n.variable for n in red.nodos if v in n.padres]

function Base.show(io::IO, red::RedBayesiana)
    println(io, "Red bayesiana con ", length(red.nodos), " variables:")
    for n in red.nodos
        filas = length(n.tabla)
        println(io, "  ", rpad(n.variable, 14), isempty(n.padres) ? "sin padres" : "padres: " * join(n.padres, ", "),
                "   (", filas, filas == 1 ? " fila" : " filas", " en su tabla)")
    end
end

"""
    prob_condicional(red, X, x, asignacion)

`P(X = x | padres(X))`, tomando los valores de los padres de `asignacion`.
"""
function prob_condicional(red::RedBayesiana, X::Symbol, x, asignacion::AbstractDict)
    n = red[X]
    caso = Tuple(asignacion[p] for p in n.padres)
    return get(n.tabla[caso], x, 0.0)
end

"""
    probabilidad_conjunta(red, asignacion)

Probabilidad de una asignación COMPLETA (un valor para cada variable), con la
factorización de la red: `P(x1, ..., xn) = ∏ P(xi | padres(Xi))`.
"""
probabilidad_conjunta(red::RedBayesiana, asignacion::AbstractDict) =
    prod(prob_condicional(red, n.variable, asignacion[n.variable], asignacion) for n in red.nodos)

"""
    manto_markov(red, X)

El manto de Markov de `X`: sus padres, sus hijos y los otros padres de sus hijos.
Dado su manto de Markov, `X` es independiente de todas las demás variables.
"""
function manto_markov(red::RedBayesiana, X::Symbol)
    manto = Set{Symbol}(padres(red, X))
    for h in hijos(red, X)
        push!(manto, h)
        union!(manto, padres(red, h))
    end
    delete!(manto, X)
    return sort(collect(manto))
end

"""
    d_separadas(red, X, Y, Z = [])

¿Son `X` e `Y` (variables o vectores de variables) condicionalmente independientes dado
`Z`, solo por la forma de la red? Se comprueba con el criterio del GRAFO MORAL ANCESTRAL,
equivalente a la d-separación:
  1. se toman solo X, Y, Z y sus antepasados;
  2. se "casan" los padres de cada nodo (se unen con una arista) y se olvida la dirección;
  3. se quitan los nodos de Z;
  4. X e Y están d-separadas si ya no hay ningún camino entre ellas.
"""
function d_separadas(red::RedBayesiana, X, Y, Z = Symbol[])
    X, Y, Z = _vector(X), _vector(Y), _vector(Z)
    # 1. Antepasados
    relevantes = Set{Symbol}()
    pendientes = vcat(X, Y, Z)
    while !isempty(pendientes)
        v = pop!(pendientes)
        v in relevantes && continue
        push!(relevantes, v)
        append!(pendientes, padres(red, v))
    end
    # 2. Grafo moral (no dirigido)
    vecinos = Dict(v => Set{Symbol}() for v in relevantes)
    unir(a, b) = (push!(vecinos[a], b); push!(vecinos[b], a))
    for v in relevantes
        ps = padres(red, v)
        foreach(p -> unir(p, v), ps)
        for i in eachindex(ps), j in i+1:length(ps)
            unir(ps[i], ps[j])                 # los padres de un mismo hijo, "casados"
        end
    end
    # 3 y 4. Sin los nodos de Z, ¿se llega de X a Y?
    vistos = Set{Symbol}(X)
    frontera = copy(X)
    while !isempty(frontera)
        v = pop!(frontera)
        v in Y && return false
        for w in vecinos[v]
            if !(w in Z) && !(w in vistos)
                push!(vistos, w)
                push!(frontera, w)
            end
        end
    end
    return true
end
_vector(v::Symbol) = [v]
_vector(v) = collect(Symbol, v)


#============================================================================
4. INFERENCIA EXACTA
   Una CONSULTA pide P(X | e): la distribución de la variable X dada la
   evidencia e. Las demás variables (ocultas, Y) hay que sumarlas:
       P(X | e) = α P(X, e) = α Σ_y P(X, e, y)
   - ENUMERACIÓN: calcula esa suma término a término, con la factorización de
     la red. Repite muchos cálculos.
   - ELIMINACIÓN DE VARIABLES: trabaja con FACTORES (tablas) y suma cada
     variable oculta en cuanto puede, guardando los resultados intermedios.
============================================================================#

"""
    enumeracion(red, X, evidencia = Dict())

`P(X | evidencia)` por ENUMERACIÓN: para cada valor x de X, suma la probabilidad
conjunta de todas las asignaciones completas compatibles con `X = x` y la evidencia
(recorriendo las variables en orden topológico), y al final normaliza.
"""
function enumeracion(red::RedBayesiana, X::Symbol, evidencia::AbstractDict = Dict{Symbol, Any}())
    d = Dict{Any, Float64}()
    for x in red[X].valores
        asignacion = Dict{Symbol, Any}(evidencia)
        asignacion[X] = x
        d[x] = _enumerar(red, 1, asignacion)
    end
    return normalizada(d)
end

# Suma de P(asignaciones completas) a partir de la variable i-ésima (orden topológico)
function _enumerar(red::RedBayesiana, i::Int, asignacion::Dict{Symbol, Any})
    i > length(red.nodos) && return 1.0
    n = red.nodos[i]
    if haskey(asignacion, n.variable)              # variable con valor: un solo término
        return prob_condicional(red, n.variable, asignacion[n.variable], asignacion) *
               _enumerar(red, i + 1, asignacion)
    end
    total = 0.0                                     # variable oculta: se suman sus valores
    for v in n.valores
        asignacion[n.variable] = v
        total += prob_condicional(red, n.variable, v, asignacion) * _enumerar(red, i + 1, asignacion)
    end
    delete!(asignacion, n.variable)
    return total
end

"""
Un factor: una función de unas `variables` en números, dada como tabla:
`tabla[(v1, ..., vk)]`. Al principio cada factor es la tabla de un nodo (con la
evidencia ya fijada); multiplicarlos y sumar variables produce factores nuevos.
"""
struct Factor
    variables::Vector{Symbol}
    tabla::Dict{Tuple, Float64}
end

function Base.show(io::IO, f::Factor)
    print(io, "Factor(", join(f.variables, ", "), ") con ", length(f.tabla), length(f.tabla) == 1 ? " fila" : " filas")
end

"""
    mostrar_factor(f)

Escribe la tabla del factor `f`, una fila por combinación de valores.
"""
function mostrar_factor(f::Factor; digitos = 5)
    println(join(rpad.(string.(f.variables), 10)), "valor")
    for fila in sort(collect(keys(f.tabla)); by = string, rev = true)
        println(join(rpad.(string.(fila), 10)), round(f.tabla[fila], digits = digitos))
    end
end

"""
    factor_de(red, X, evidencia)

El factor inicial del nodo `X`: su tabla P(X | padres(X)) con las variables de la
evidencia ya fijadas (esas variables desaparecen del factor).
"""
function factor_de(red::RedBayesiana, X::Symbol, evidencia::AbstractDict)
    n = red[X]
    todas = vcat(n.padres, X)
    libres = [v for v in todas if !haskey(evidencia, v)]
    tabla = Dict{Tuple, Float64}()
    for valores in Iterators.product((haskey(evidencia, v) ? [evidencia[v]] : red[v].valores for v in todas)...)
        asignacion = Dict(zip(todas, valores))
        p = prob_condicional(red, X, asignacion[X], asignacion)
        tabla[Tuple(asignacion[v] for v in libres)] = p
    end
    return Factor(libres, tabla)
end

"""
    producto(f, g, red)

El producto punto a punto de dos factores: un factor sobre la unión de sus variables
cuyo valor en cada combinación es `f(...) * g(...)`.
"""
function producto(f::Factor, g::Factor, red::RedBayesiana)
    vars = union(f.variables, g.variables)
    tabla = Dict{Tuple, Float64}()
    for valores in Iterators.product((red[v].valores for v in vars)...)
        a = Dict(zip(vars, valores))
        tabla[Tuple(valores)] = f.tabla[Tuple(a[v] for v in f.variables)] * g.tabla[Tuple(a[v] for v in g.variables)]
    end
    return Factor(vars, tabla)
end

"""
    sumar_fuera(f, Y)

Elimina la variable `Y` del factor `f` sumando sus valores: el resultado es un factor
sobre las demás variables.
"""
function sumar_fuera(f::Factor, Y::Symbol)
    i = findfirst(==(Y), f.variables)
    resto = deleteat!(copy(f.variables), i)
    tabla = Dict{Tuple, Float64}()
    for (fila, p) in f.tabla
        clave = Tuple(fila[j] for j in eachindex(fila) if j != i)
        tabla[clave] = get(tabla, clave, 0.0) + p
    end
    return Factor(resto, tabla)
end

"""
    eliminacion_variables(red, X, evidencia = Dict(); orden = nothing, traza = false)

`P(X | evidencia)` por ELIMINACIÓN DE VARIABLES:
  1. un factor por nodo, con la evidencia fijada;
  2. para cada variable oculta Y (en `orden`; por defecto, en orden topológico inverso):
     se multiplican los factores que contienen Y y se suma Y, que desaparece;
  3. se multiplican los factores que quedan (todos sobre X) y se normaliza.
Con `traza = true` escribe cada paso y el tamaño de los factores que se crean: el coste
del método depende del tamaño del mayor de ellos, y este depende del orden.
"""
function eliminacion_variables(red::RedBayesiana, X::Symbol, evidencia::AbstractDict = Dict{Symbol, Any}();
                               orden = nothing, traza::Bool = false)
    factores = [factor_de(red, n.variable, evidencia) for n in red.nodos]
    ocultas = [v for v in variables(red) if v != X && !haskey(evidencia, v)]
    orden = orden === nothing ? reverse(ocultas) : collect(Symbol, orden)
    Set(orden) == Set(ocultas) || error("el orden debe contener exactamente las variables ocultas: $ocultas")
    mayor = maximum(length(f.tabla) for f in factores)
    for Y in orden
        con_Y = [f for f in factores if Y in f.variables]
        filter!(f -> !(Y in f.variables), factores)
        f = reduce((a, b) -> producto(a, b, red), con_Y)
        mayor = max(mayor, length(f.tabla))
        g = sumar_fuera(f, Y)
        traza && println("eliminar ", rpad(Y, 12), ": ", length(con_Y), " factores → producto sobre (",
                         join(f.variables, ", "), "), ", length(f.tabla), " filas → sumar ", Y)
        push!(factores, g)
    end
    final = reduce((a, b) -> producto(a, b, red), factores)
    final = Factor(final.variables, final.tabla)
    traza && println("mayor factor creado: ", mayor, " filas")
    i = findfirst(==(X), final.variables)
    d = Dict{Any, Float64}()
    for (fila, p) in final.tabla
        d[fila[i]] = get(d, fila[i], 0.0) + p
    end
    return normalizada(d)
end


#============================================================================
5. INFERENCIA POR MUESTREO
   La inferencia exacta es NP-difícil en general. Los métodos de muestreo
   generan muchas asignaciones al azar con la red y ESTIMAN las probabilidades
   contando: la estimación mejora al aumentar el número n de muestras (el error
   decrece como 1/√n).
============================================================================#

"""
    muestra_directa(red; rng)

Una asignación completa generada con la red: cada variable, en orden topológico,
toma un valor al azar según su tabla, dados los valores ya elegidos de sus padres.
"""
function muestra_directa(red::RedBayesiana; rng = Random.GLOBAL_RNG)
    a = Dict{Symbol, Any}()
    for n in red.nodos
        a[n.variable] = muestrear(n.tabla[Tuple(a[p] for p in n.padres)]; rng)
    end
    return a
end

"""
    muestras(red, n; semilla = nothing)

`n` muestras directas de la red, como vector de `NamedTuple` (un "dataset" generado
por la red, útil para aprender sus parámetros).
"""
function muestras(red::RedBayesiana, n::Int; semilla = nothing)
    rng = semilla === nothing ? Random.GLOBAL_RNG : MersenneTwister(semilla)
    vars = Tuple(variables(red))
    return [NamedTuple{vars}(Tuple(m[v] for v in vars)) for m in (muestra_directa(red; rng) for _ in 1:n)]
end

"""
    muestreo_directo(red, X, n; semilla)

Estima la distribución A PRIORI de `X` (sin evidencia) con `n` muestras directas.
"""
function muestreo_directo(red::RedBayesiana, X::Symbol, n::Int; semilla = nothing)
    rng = semilla === nothing ? Random.GLOBAL_RNG : MersenneTwister(semilla)
    cuenta = Dict{Any, Float64}(v => 0.0 for v in red[X].valores)
    for _ in 1:n
        cuenta[muestra_directa(red; rng)[X]] += 1
    end
    return normalizada(cuenta)
end

"""
    muestreo_rechazo(red, X, evidencia, n; semilla)

`P(X | evidencia)` por MUESTREO CON RECHAZO: genera `n` muestras directas, DESCARTA las
que no coinciden con la evidencia y cuenta los valores de X en las que quedan. Devuelve
la estimación y el número de muestras aceptadas (si la evidencia es poco probable,
se rechazan casi todas).
"""
function muestreo_rechazo(red::RedBayesiana, X::Symbol, evidencia::AbstractDict, n::Int; semilla = nothing)
    rng = semilla === nothing ? Random.GLOBAL_RNG : MersenneTwister(semilla)
    cuenta = Dict{Any, Float64}(v => 0.0 for v in red[X].valores)
    aceptadas = 0
    for _ in 1:n
        m = muestra_directa(red; rng)
        if all(m[v] == val for (v, val) in evidencia)
            cuenta[m[X]] += 1
            aceptadas += 1
        end
    end
    aceptadas == 0 && error("ninguna muestra coincide con la evidencia: prueba con más muestras")
    return (distribucion = normalizada(cuenta), aceptadas = aceptadas)
end

"""
    ponderacion_verosimilitud(red, X, evidencia, n; semilla)

`P(X | evidencia)` por PONDERACIÓN DE LA VEROSIMILITUD: en cada muestra, las variables
de la evidencia se FIJAN a su valor (no se muestrean) y la muestra recibe un PESO igual
al producto de las probabilidades de esos valores dados sus padres. Se acumula el peso
de cada valor de X. Ninguna muestra se desperdicia.
"""
function ponderacion_verosimilitud(red::RedBayesiana, X::Symbol, evidencia::AbstractDict, n::Int; semilla = nothing)
    rng = semilla === nothing ? Random.GLOBAL_RNG : MersenneTwister(semilla)
    pesos = Dict{Any, Float64}(v => 0.0 for v in red[X].valores)
    for _ in 1:n
        a = Dict{Symbol, Any}()
        w = 1.0
        for nd in red.nodos
            if haskey(evidencia, nd.variable)
                a[nd.variable] = evidencia[nd.variable]
                w *= prob_condicional(red, nd.variable, a[nd.variable], a)    # verosimilitud de la evidencia
            else
                a[nd.variable] = muestrear(nd.tabla[Tuple(a[p] for p in nd.padres)]; rng)
            end
        end
        pesos[a[X]] += w
    end
    return normalizada(pesos)
end

"""
    gibbs(red, X, evidencia, n; quemado = 100, semilla)

`P(X | evidencia)` por MUESTREO DE GIBBS (una cadena de Markov Monte Carlo): parte de
una asignación al azar con la evidencia fijada y, en cada paso, vuelve a muestrear UNA
variable no observada según su distribución dado su MANTO DE MARKOV (que solo depende
de su tabla y de las de sus hijos). Tras `quemado` pasos iniciales, cuenta los valores
de X en los `n` pasos siguientes.
"""
function gibbs(red::RedBayesiana, X::Symbol, evidencia::AbstractDict, n::Int; quemado::Int = 100, semilla = nothing)
    rng = semilla === nothing ? Random.GLOBAL_RNG : MersenneTwister(semilla)
    libres = [v for v in variables(red) if !haskey(evidencia, v)]
    a = Dict{Symbol, Any}(evidencia)
    for v in libres
        a[v] = rand(rng, red[v].valores)
    end
    cuenta = Dict{Any, Float64}(v => 0.0 for v in red[X].valores)
    for paso in 1:(quemado + n)
        v = libres[mod1(paso, length(libres))]                     # las variables libres, por turnos
        dist = Dict{Any, Float64}()
        for val in red[v].valores
            a[v] = val
            p = prob_condicional(red, v, val, a)
            for h in hijos(red, v)
                p *= prob_condicional(red, h, a[h], a)
            end
            dist[val] = p
        end
        a[v] = muestrear(normalizada(dist); rng)
        paso > quemado && (cuenta[a[X]] += 1)
    end
    return normalizada(cuenta)
end


#============================================================================
6. APRENDER LOS PARÁMETROS
   Con la estructura de la red fijada, sus tablas se estiman a partir de datos
   contando: P(x | padres) ≈ N(x, padres) / N(padres) (estimación de MÁXIMA
   VEROSIMILITUD). Si una combinación no aparece en los datos, la estimación es
   0 o no está definida: el SUAVIZADO DE LAPLACE suma k a todas las cuentas.
============================================================================#

"""
    aprender_parametros(estructura, datos; laplace = 0)

Estima las tablas de una red bayesiana contando en `datos`.
- `estructura`: pares `variable => [padres]`, por ejemplo
  `[:Lluvia => [], :Aspersor => [:Lluvia], :Mojado => [:Lluvia, :Aspersor]]`.
- `datos`: un vector de ejemplos con un campo por variable (`NamedTuple`, como los que
  da `muestras`, o las filas de una tabla: `eachrow(df)`).
- `laplace`: el número que se suma a cada cuenta (0: máxima verosimilitud; 1: Laplace).
Los valores de cada variable son los que aparecen en los datos (en las booleanas, siempre
`true` y `false`, aunque uno de los dos no aparezca), salvo que se den en `valores`
(Dict variable => vector de valores).
"""
function aprender_parametros(estructura, datos; laplace::Real = 0, valores = Dict())
    function dominio(v)
        haskey(valores, v) && return collect(valores[v])
        vistos = unique(getproperty(d, v) for d in datos)
        return all(x -> x isa Bool, vistos) ? [true, false] : _ordenar_valores(vistos)
    end
    valores = Dict(v => dominio(v) for (v, _) in estructura)
    nodos = NodoBayes[]
    for (v, ps) in estructura
        ps = Symbol.(ps)
        tabla = Dict{Tuple, Dict{Any, Float64}}()
        for caso in Iterators.product((valores[p] for p in ps)...)
            cuentas = Dict{Any, Float64}(x => laplace for x in valores[v])
            for d in datos
                if all(getproperty(d, p) == c for (p, c) in zip(ps, caso))
                    cuentas[getproperty(d, v)] += 1
                end
            end
            total = sum(values(cuentas))
            tabla[Tuple(caso)] = total > 0 ? Dict(x => c / total for (x, c) in cuentas) :
                                             Dict(x => 1 / length(valores[v]) for x in valores[v])   # caso nunca visto
        end
        push!(nodos, NodoBayes(v, ps, collect(Any, valores[v]), tabla))
    end
    return red_bayesiana(nodos...)
end


#============================================================================
7. NAIVE BAYES
   El clasificador bayesiano "ingenuo" supone que, CONOCIDA LA CLASE, los
   atributos son independientes entre sí (una red bayesiana con la clase como
   único padre de todos los atributos). Así:
       P(clase | x1, ..., xn) = α P(clase) ∏ P(xi | clase)
   Se calcula con LOGARITMOS (el producto de muchas probabilidades pequeñas se
   haría 0 en el ordenador) y con suavizado de Laplace.
============================================================================#

"""
Un clasificador Naive Bayes ya entrenado: probabilidades a priori de las clases y,
para cada atributo y clase, la distribución de sus valores (en logaritmos).
"""
struct NaiveBayes
    clases::Vector{Any}
    log_priori::Dict{Any, Float64}
    log_verosimilitud::Vector{Dict{Any, Dict{Any, Float64}}}   # [atributo][clase][valor]
    log_desconocido::Vector{Dict{Any, Float64}}                # [atributo][clase]: valor no visto
    textos::Bool                                               # ¿modelo de bolsa de palabras?
end

"""
    naive_bayes(X, y; laplace = 1)

Entrena un Naive Bayes con atributos DISCRETOS: `X` es una matriz con un ejemplo por
fila (valores cualesquiera: símbolos, cadenas, números enteros...) e `y` el vector de
clases. Cada `P(xi | clase)` se estima contando, con suavizado de Laplace.
"""
function naive_bayes(X::AbstractMatrix, y::AbstractVector; laplace::Real = 1)
    clases = _ordenar_valores(unique(y))
    m, d = size(X)
    log_priori = Dict{Any, Float64}(c => log(count(==(c), y) / m) for c in clases)
    log_v = [Dict{Any, Dict{Any, Float64}}() for _ in 1:d]
    log_desc = [Dict{Any, Float64}() for _ in 1:d]
    for j in 1:d
        valores = unique(X[:, j])
        for c in clases
            filas = findall(==(c), y)
            total = length(filas) + laplace * (length(valores) + 1)      # (+1: un valor no visto)
            log_v[j][c] = Dict{Any, Float64}(v => log((count(==(v), X[filas, j]) + laplace) / total) for v in valores)
            log_desc[j][c] = log(max(laplace, 1e-9) / total)
        end
    end
    return NaiveBayes(clases, log_priori, log_v, log_desc, false)
end

"""
    palabras(texto)

Las palabras de un texto, en minúsculas y sin signos de puntuación (las letras con
tilde y la ñ se conservan).
"""
palabras(texto::AbstractString) = [String(m.match) for m in eachmatch(r"[[:alpha:]]+", lowercase(texto))]

"""
    naive_bayes_textos(documentos, clases; laplace = 1)

Entrena un Naive Bayes de BOLSA DE PALABRAS (multinomial): cada documento es un texto
(o un vector de palabras) y `P(palabra | clase)` es la frecuencia de la palabra entre
todas las palabras de los documentos de esa clase, con suavizado de Laplace.
"""
function naive_bayes_textos(documentos::AbstractVector, clases::AbstractVector; laplace::Real = 1)
    docs = [d isa AbstractString ? palabras(d) : d for d in documentos]
    cs = _ordenar_valores(unique(clases))
    vocabulario = unique(reduce(vcat, docs))
    log_priori = Dict{Any, Float64}(c => log(count(==(c), clases) / length(clases)) for c in cs)
    log_v = Dict{Any, Dict{Any, Float64}}()
    log_desc = Dict{Any, Float64}()
    for c in cs
        cuenta = Dict{String, Int}()
        for (d, cl) in zip(docs, clases)
            cl == c || continue
            for w in d
                cuenta[w] = get(cuenta, w, 0) + 1
            end
        end
        total = sum(values(cuenta); init = 0) + laplace * (length(vocabulario) + 1)
        log_v[c] = Dict{Any, Float64}(w => log((get(cuenta, w, 0) + laplace) / total) for w in vocabulario)
        log_desc[c] = log(max(laplace, 1e-9) / total)
    end
    return NaiveBayes(cs, log_priori, [log_v], [log_desc], true)
end

"""
    naive_bayes_probabilidades(modelo, x)

La distribución `P(clase | x)` para un ejemplo `x` (un vector de atributos o, en un
modelo de textos, un texto o un vector de palabras).
"""
function naive_bayes_probabilidades(modelo::NaiveBayes, x)
    puntos = Dict{Any, Float64}()
    for c in modelo.clases
        s = modelo.log_priori[c]
        if modelo.textos
            ws = x isa AbstractString ? palabras(x) : x
            for w in ws
                s += get(modelo.log_verosimilitud[1][c], w, modelo.log_desconocido[1][c])
            end
        else
            for (j, v) in enumerate(x)
                s += get(modelo.log_verosimilitud[j][c], v, modelo.log_desconocido[j][c])
            end
        end
        puntos[c] = s
    end
    maximo = maximum(values(puntos))                       # restar el máximo evita exp(muy negativo) = 0
    return normalizada(Dict(c => exp(s - maximo) for (c, s) in puntos))
end

"""
    naive_bayes_predecir(modelo, x)

La clase más probable para un ejemplo:
- atributos discretos: `x` es un vector de atributos; con una MATRIZ, una clase por fila;
- textos: `x` es un texto; con un VECTOR DE TEXTOS, una clase por texto.
"""
function naive_bayes_predecir(modelo::NaiveBayes, x)
    if !modelo.textos && x isa AbstractMatrix
        return [naive_bayes_predecir(modelo, fila) for fila in eachrow(x)]
    elseif modelo.textos && x isa AbstractVector{<:AbstractString}
        return [naive_bayes_predecir(modelo, t) for t in x]
    end
    p = naive_bayes_probabilidades(modelo, x)
    return argmax(p)
end


#============================================================================
8. MODELOS TEMPORALES
   Un proceso que cambia con el tiempo: en cada instante t, un ESTADO X_t.
   - CADENA DE MARKOV: el estado siguiente solo depende del actual,
     P(X_t+1 | X_t), dada por una MATRIZ DE TRANSICIÓN T con T[i, j] = P(j | i).
   - MODELO OCULTO DE MARKOV (HMM): el estado no se ve; en cada instante se
     observa una EVIDENCIA E_t que solo depende del estado, P(E_t | X_t), dada
     por una MATRIZ DE EMISIÓN O con O[i, k] = P(observación k | estado i).
   Tareas: FILTRAR (estado actual dadas las observaciones hasta ahora), SUAVIZAR
   (un estado pasado dadas TODAS las observaciones) y explicar las observaciones
   con la secuencia de estados más probable (VITERBI).
============================================================================#

"""
Una cadena de Markov: los nombres de sus `estados`, la distribución `inicial` y la
matriz de transición `T` (`T[i, j]` = probabilidad de pasar del estado i al j; cada
fila suma 1).
"""
struct CadenaMarkov
    estados::Vector{Any}
    inicial::Vector{Float64}
    T::Matrix{Float64}
end
function CadenaMarkov(estados::AbstractVector, inicial::AbstractVector, T::AbstractMatrix)
    all(abs.(sum(T, dims = 2) .- 1) .< 1e-6) || error("cada fila de la matriz de transición debe sumar 1")
    return CadenaMarkov(collect(Any, estados), Float64.(inicial), Float64.(T))
end

"""
    distribucion_tras(cadena, k)

La distribución del estado tras `k` pasos: `inicial' * T^k` (un vector, en el orden de
`cadena.estados`).
"""
distribucion_tras(c::CadenaMarkov, k::Int) = vec(c.inicial' * c.T^k)

"""
    distribucion_estacionaria(T; iteraciones = 10_000, tol = 1e-12)

La distribución π que no cambia al dar un paso (π' T = π'), a la que tiende la cadena
(si es irreducible y aperiódica) desde cualquier estado inicial. Se calcula repitiendo
el paso desde la distribución uniforme hasta que deja de cambiar (método de la potencia).
"""
function distribucion_estacionaria(T::AbstractMatrix; iteraciones::Int = 10_000, tol = 1e-12)
    π = fill(1 / size(T, 1), size(T, 1))
    for _ in 1:iteraciones
        nueva = vec(π' * T)
        maximum(abs.(nueva .- π)) < tol && return nueva
        π = nueva
    end
    return π
end
distribucion_estacionaria(c::CadenaMarkov; kw...) = distribucion_estacionaria(c.T; kw...)

"""
    simular_cadena(cadena, n; semilla)

Una secuencia de `n` estados generada con la cadena.
"""
function simular_cadena(c::CadenaMarkov, n::Int; semilla = nothing)
    rng = semilla === nothing ? Random.GLOBAL_RNG : MersenneTwister(semilla)
    i = _elegir(c.inicial, rng)
    seq = [c.estados[i]]
    for _ in 2:n
        i = _elegir(c.T[i, :], rng)
        push!(seq, c.estados[i])
    end
    return seq
end
_elegir(p::AbstractVector, rng) = something(findfirst(>=(rand(rng)), cumsum(p)), length(p))

"""
Un modelo oculto de Markov (HMM):
- `estados` y `observaciones`: sus nombres;
- `inicial`: distribución del primer estado, P(X_1) (el filtrado no hace una predicción
  antes de la primera observación);
- `T[i, j]` = P(estado j en t+1 | estado i en t) (matriz de transición);
- `O[i, k]` = P(observación k | estado i)        (matriz de emisión o de sensores).
"""
struct HMM
    estados::Vector{Any}
    observaciones::Vector{Any}
    inicial::Vector{Float64}
    T::Matrix{Float64}
    O::Matrix{Float64}
end
function HMM(estados::AbstractVector, observaciones::AbstractVector, inicial::AbstractVector,
             T::AbstractMatrix, O::AbstractMatrix)
    all(abs.(sum(T, dims = 2) .- 1) .< 1e-6) || error("cada fila de la matriz de transición debe sumar 1")
    all(abs.(sum(O, dims = 2) .- 1) .< 1e-6) || error("cada fila de la matriz de emisión debe sumar 1")
    return HMM(collect(Any, estados), collect(Any, observaciones), Float64.(inicial), Float64.(T), Float64.(O))
end

function _indice_obs(h::HMM, e)
    k = findfirst(==(e), h.observaciones)
    k === nothing && error("observación desconocida: $e (las posibles son $(h.observaciones))")
    return k
end

"""
    simular_hmm(hmm, n; semilla)

Genera `n` instantes con el modelo: la secuencia de estados (oculta) y la de
observaciones.
"""
function simular_hmm(h::HMM, n::Int; semilla = nothing)
    rng = semilla === nothing ? Random.GLOBAL_RNG : MersenneTwister(semilla)
    estados, obs = Any[], Any[]
    i = _elegir(h.inicial, rng)
    for t in 1:n
        t > 1 && (i = _elegir(h.T[i, :], rng))
        push!(estados, h.estados[i])
        push!(obs, h.observaciones[_elegir(h.O[i, :], rng)])
    end
    return (estados = estados, observaciones = obs)
end

"""
    filtrar(hmm, observaciones)

FILTRADO (algoritmo hacia delante): para cada instante t, la distribución del estado
dadas las observaciones hasta t, `P(X_t | e_1..t)`. En cada paso:
  - PREDICCIÓN: se propaga la creencia con la transición, `f' * T`;
  - ACTUALIZACIÓN: se multiplica por la probabilidad de la observación en cada estado
    y se normaliza.
Devuelve una matriz con una fila por instante y una columna por estado.
"""
function filtrar(h::HMM, observaciones::AbstractVector)
    n, k = length(observaciones), length(h.estados)
    F = zeros(n, k)
    f = h.inicial
    for (t, e) in enumerate(observaciones)
        prediccion = t == 1 ? f : vec(f' * h.T)
        f = normalizada(prediccion .* h.O[:, _indice_obs(h, e)])
        F[t, :] = f
    end
    return F
end

"""
    verosimilitud(hmm, observaciones)

La probabilidad de la secuencia de observaciones según el modelo, `P(e_1..n)`
(algoritmo hacia delante sin normalizar; se acumulan los logaritmos de las
constantes de normalización para no perder precisión). Devuelve el LOGARITMO.
"""
function verosimilitud(h::HMM, observaciones::AbstractVector)
    f = h.inicial
    log_p = 0.0
    for (t, e) in enumerate(observaciones)
        prediccion = t == 1 ? f : vec(f' * h.T)
        sin_norm = prediccion .* h.O[:, _indice_obs(h, e)]
        s = sum(sin_norm)
        log_p += log(s)
        f = sin_norm ./ s
    end
    return log_p
end

"""
    suavizar(hmm, observaciones)

SUAVIZADO (algoritmo hacia delante-hacia atrás): para cada instante t, la distribución
del estado dadas TODAS las observaciones, `P(X_t | e_1..n)`: combina el mensaje hacia
delante (filtrado) con uno hacia atrás, `b_t(i) = P(e_t+1..n | X_t = i)`.
Devuelve una matriz con una fila por instante y una columna por estado.
"""
function suavizar(h::HMM, observaciones::AbstractVector)
    F = filtrar(h, observaciones)
    n, k = size(F)
    S = zeros(n, k)
    b = ones(k)
    for t in n:-1:1
        S[t, :] = normalizada(F[t, :] .* b)
        if t > 1
            b = h.T * (h.O[:, _indice_obs(h, observaciones[t])] .* b)
            b = b ./ sum(b)                     # (solo para que no se haga diminuto; no cambia el resultado)
        end
    end
    return S
end

"""
    viterbi(hmm, observaciones)

La secuencia de estados MÁS PROBABLE dadas las observaciones (algoritmo de Viterbi,
programación dinámica): `m_t(j)` es la probabilidad (en logaritmos) del mejor camino
que acaba en el estado j en el instante t, y se guarda de qué estado venía para
reconstruir el camino hacia atrás. Devuelve `(camino, log_probabilidad)`.
"""
function viterbi(h::HMM, observaciones::AbstractVector)
    n, k = length(observaciones), length(h.estados)
    logT, logO = log.(h.T), log.(h.O)
    m = zeros(n, k)
    previo = zeros(Int, n, k)
    m[1, :] = log.(h.inicial) .+ logO[:, _indice_obs(h, observaciones[1])]
    for t in 2:n
        o = _indice_obs(h, observaciones[t])
        for j in 1:k
            candidatos = m[t - 1, :] .+ logT[:, j]
            previo[t, j] = argmax(candidatos)
            m[t, j] = candidatos[previo[t, j]] + logO[j, o]
        end
    end
    camino = zeros(Int, n)
    camino[n] = argmax(m[n, :])
    for t in n:-1:2
        camino[t - 1] = previo[t, camino[t]]
    end
    return (camino = [h.estados[i] for i in camino], log_probabilidad = maximum(m[n, :]))
end


#============================================================================
9. RAZONAMIENTO CAUSAL
   Si las flechas de la red son CAUSALES (cada variable la generan sus padres),
   la red sirve también para predecir qué pasa al INTERVENIR: fijar X = x desde
   fuera, do(X = x), no es lo mismo que OBSERVAR X = x. Intervenir es una
   CIRUGÍA del grafo: X deja de depender de sus padres y toma el valor x; el
   resto de la red no cambia. Con datos (sin poder intervenir), el efecto de X
   en Y se puede calcular AJUSTANDO por un conjunto Z que cumpla el criterio
   de la puerta trasera:
        P(y | do(x)) = Σ_z P(y | x, z) P(z)
============================================================================#

"""
    intervenir(red, intervencion)

La red tras la intervención `do(X = x)` de cada par `X => x` de `intervencion`
(un diccionario): cada X pierde sus padres y su tabla pasa a dar probabilidad 1
al valor `x`. Las demás tablas no cambian. Así, `enumeracion(intervenir(red,
Dict(:X => x)), :Y)` es `P(Y | do(X = x))`.
"""
function intervenir(red::RedBayesiana, intervencion::AbstractDict)
    nodos = NodoBayes[]
    for n in red.nodos
        if haskey(intervencion, n.variable)
            x = intervencion[n.variable]
            x in n.valores || error("$(n.variable) no puede valer $x (sus valores son $(n.valores))")
            tabla = Dict{Tuple, Dict{Any, Float64}}(() => Dict{Any, Float64}(v => (v == x ? 1.0 : 0.0) for v in n.valores))
            push!(nodos, NodoBayes(n.variable, Symbol[], n.valores, tabla))
        else
            push!(nodos, n)
        end
    end
    return red_bayesiana(nodos...)
end

"""
    prob_intervencion(red, Y, intervencion, evidencia = Dict())

`P(Y | do(intervencion), evidencia)`: la distribución de `Y` tras intervenir
(fijar desde fuera las variables de `intervencion`), por enumeración en la red
intervenida.
"""
prob_intervencion(red::RedBayesiana, Y::Symbol, intervencion::AbstractDict,
                  evidencia::AbstractDict = Dict{Symbol, Any}()) =
    enumeracion(intervenir(red, intervencion), Y, evidencia)

"""
    descendientes(red, X)

Las variables a las que se llega desde `X` siguiendo las flechas: sus hijos, los
hijos de sus hijos...
"""
function descendientes(red::RedBayesiana, X::Symbol)
    vistos = Set{Symbol}()
    pendientes = copy(hijos(red, X))
    while !isempty(pendientes)
        v = pop!(pendientes)
        v in vistos && continue
        push!(vistos, v)
        append!(pendientes, hijos(red, v))
    end
    return sort(collect(vistos))
end

"""
    puerta_trasera(red, X, Y, Z)

¿Cumple el conjunto de variables `Z` el CRITERIO DE LA PUERTA TRASERA para el
efecto de `X` en `Y`? Es decir:
  1. ninguna variable de `Z` es descendiente de `X`, y
  2. `Z` bloquea todos los caminos entre `X` e `Y` que entran en `X` por una
     flecha (las "puertas traseras"): se comprueba quitando las flechas que
     SALEN de `X` y mirando si `X` e `Y` quedan d-separadas por `Z`.
Si se cumple, `P(y | do(x)) = Σ_z P(y | x, z) P(z)` (`ajuste_puerta_trasera`).
"""
function puerta_trasera(red::RedBayesiana, X::Symbol, Y::Symbol, Z = Symbol[])
    Z = _vector(Z)
    desc = descendientes(red, X)
    any(z -> z in desc, Z) && return false
    # La misma red (solo importa su forma) sin las flechas que salen de X
    sin_salidas = [NodoBayes(n.variable, filter(!=(X), n.padres), n.valores, n.tabla) for n in red.nodos]
    grafo = RedBayesiana(sin_salidas, red.indice)
    return d_separadas(grafo, X, Y, Z)
end

"""
    frecuencia_condicionada(datos, Y, X)

`P(Y | X)` estimada con FRECUENCIAS en `datos` (vector de `NamedTuple`, como los de
`muestras`, o `eachrow(df)`): para cada valor x de X, la distribución de Y en los
ejemplos con X = x. Es lo que se ve OBSERVANDO; no es un efecto causal.
"""
function frecuencia_condicionada(datos, Y::Symbol, X::Symbol)
    resultado = Dict{Any, Dict{Any, Float64}}()
    for x in _ordenar_valores(unique(getproperty(d, X) for d in datos))
        cuentas = Dict{Any, Float64}()
        for d in datos
            getproperty(d, X) == x || continue
            y = getproperty(d, Y)
            cuentas[y] = get(cuentas, y, 0.0) + 1
        end
        resultado[x] = normalizada(cuentas)
    end
    return resultado
end

"""
    ajuste_puerta_trasera(datos, Y, X, Z)

`P(Y | do(X = x))` para cada valor x de X, estimada con `datos` por la FÓRMULA DE
AJUSTE: `Σ_z P(Y | x, z) P(z)`, con las probabilidades como frecuencias. `Z` es el
conjunto de variables por las que se ajusta (debe cumplir el criterio de la
puerta trasera; `puerta_trasera` lo comprueba en una red). Cada grupo `z` cuenta
con su peso en TODA la población, no en la de los que tienen X = x. Si en algún
grupo `z` no hay ejemplos con X = x, avisa y lo salta (no hay datos para
estimar P(Y | x, z)).
"""
function ajuste_puerta_trasera(datos, Y::Symbol, X::Symbol, Z)
    Z = _vector(Z)
    clave(d) = Tuple(getproperty(d, z) for z in Z)
    n = length(datos)
    peso = Dict{Tuple, Float64}()                     # P(z)
    for d in datos
        peso[clave(d)] = get(peso, clave(d), 0.0) + 1 / n
    end
    valores_y = _ordenar_valores(unique(getproperty(d, Y) for d in datos))
    resultado = Dict{Any, Dict{Any, Float64}}()
    for x in _ordenar_valores(unique(getproperty(d, X) for d in datos))
        efecto = Dict{Any, Float64}(y => 0.0 for y in valores_y)
        for (z, pz) in peso
            grupo = [d for d in datos if getproperty(d, X) == x && clave(d) == z]
            if isempty(grupo)
                @warn "no hay ejemplos con $X = $x y $(Z) = $z: ese grupo no se puede ajustar"
                continue
            end
            for y in valores_y
                efecto[y] += pz * count(d -> getproperty(d, Y) == y, grupo) / length(grupo)
            end
        end
        resultado[x] = normalizada(efecto)
    end
    return resultado
end
