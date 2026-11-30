#============================================================================

Diferenciacion.jl — Diferenciación automática desde cero

Las tres maneras de calcular la derivada de una función escrita como código:

  · con DIFERENCIAS FINITAS (aproximada: error de truncamiento y de redondeo);
  · en MODO DIRECTO, con números duales: cada número lleva su valor y su derivada
    respecto de UNA entrada, y la regla de la cadena se aplica a la vez que se
    calcula la función (es la idea del paquete ForwardDiff);
  · en MODO INVERSO, con una «cinta»: al calcular la función se guarda el grafo de
    computación (cada resultado recuerda de qué números sale y la derivada local
    respecto de cada uno) y después se recorre hacia atrás, de la salida a las
    entradas. Una sola pasada da la derivada respecto de TODAS las entradas: es la
    retropropagación de las redes neuronales.

La librería es DIDÁCTICA: trabaja con números (Float64) uno a uno, sin matrices
especiales, para que cada regla se vea. Para el trabajo real están ForwardDiff
(modo directo) y otros paquetes de Julia para el modo inverso.

Cualquier función escrita con las operaciones que se definen aquí (+, -, *, /, ^,
exp, log, sqrt, sin, cos, tanh, abs, max, min y las comparaciones) se puede derivar
SIN cambiar su código, aunque tenga `if` y bucles.

ÍNDICE
  1. Diferencias finitas ... derivada_numerica, gradiente_numerico
  2. Modo directo ......... Dual, derivada, gradiente_directo
  3. Modo inverso ......... Valor, entrada, retropropagar!, gradiente,
                            orden_topologico, mostrar_cinta, numero_nodos
  4. Funciones de ejemplo . sigmoide, raiz_newton

En Vis.jl: dibujar_grafo_computacion(salida).

CÓMO CARGARLA (desde la carpeta de cualquier práctica):

    include("../../IALib/Diferenciacion.jl")

    f(x, y) = x * (x + y)
    gradiente(v -> f(v[1], v[2]), [2.0, 3.0])     # (10.0, [7.0, 2.0])
    derivada(x -> sin(x) * x, 1.0)                # 1.3817732906760363

============================================================================#

include("Vis.jl")


#============================================================================
1. DIFERENCIAS FINITAS
   La definición de derivada, sin el límite: se elige un h pequeño.
============================================================================#

"""
    derivada_numerica(f, x; h = 1e-6, metodo = :centrada)

Aproxima f′(x) con diferencias finitas:
  · `:adelante`  (f(x + h) - f(x)) / h          error de truncamiento del orden de h
  · `:centrada`  (f(x + h) - f(x - h)) / (2h)   error de truncamiento del orden de h²
Con h demasiado pequeño domina el error de REDONDEO: se restan dos números casi
iguales y se pierden cifras.
"""
function derivada_numerica(f, x::Real; h = 1e-6, metodo = :centrada)
    if metodo == :adelante
        return (f(x + h) - f(x)) / h
    elseif metodo == :centrada
        return (f(x + h) - f(x - h)) / (2h)
    else
        error("metodo debe ser :adelante o :centrada")
    end
end

"""
    gradiente_numerico(f, x::AbstractVector; h = 1e-6)

Gradiente de f: ℝⁿ → ℝ con diferencias centradas, una componente cada vez:
necesita 2n evaluaciones de f.
"""
function gradiente_numerico(f, x::AbstractVector; h = 1e-6)
    g = zeros(length(x))
    for i in eachindex(x)
        mas = float.(copy(x));   mas[i] += h
        menos = float.(copy(x)); menos[i] -= h
        g[i] = (f(mas) - f(menos)) / (2h)
    end
    return g
end


#============================================================================
2. MODO DIRECTO: NÚMEROS DUALES
   Un dual a + bε (con ε² = 0) guarda un valor a y la derivada b de ese valor
   respecto de la entrada elegida. Cada operación aplica su regla de derivación.
============================================================================#

"""
    Dual(valor, derivada)
    Dual(c)                 una constante: derivada 0

Número dual a + bε, con ε² = 0. Evaluar una función sobre `Dual(x, 1)` (la
«semilla» 1 dice que derivamos respecto de x) da `Dual(f(x), f′(x))`.
"""
struct Dual
    valor::Float64
    derivada::Float64
end
Dual(c::Real) = Dual(Float64(c), 0.0)

Base.show(io::IO, u::Dual) = print(io, "Dual(", u.valor, ", ", u.derivada, ")")

# Reglas de derivación, escritas como aritmética de duales
Base.:+(u::Dual, v::Dual) = Dual(u.valor + v.valor, u.derivada + v.derivada)
Base.:-(u::Dual, v::Dual) = Dual(u.valor - v.valor, u.derivada - v.derivada)
Base.:-(u::Dual) = Dual(-u.valor, -u.derivada)
Base.:*(u::Dual, v::Dual) = Dual(u.valor * v.valor, u.derivada * v.valor + u.valor * v.derivada)   # (uv)' = u'v + uv'
Base.:/(u::Dual, v::Dual) = Dual(u.valor / v.valor, (u.derivada * v.valor - u.valor * v.derivada) / v.valor^2)
Base.:^(u::Dual, n::Integer) = Dual(u.valor^n, n * u.valor^(n - 1) * u.derivada)
Base.:^(u::Dual, r::Real) = Dual(u.valor^r, r * u.valor^(r - 1) * u.derivada)
Base.exp(u::Dual) = Dual(exp(u.valor), exp(u.valor) * u.derivada)
Base.log(u::Dual) = Dual(log(u.valor), u.derivada / u.valor)
Base.sqrt(u::Dual) = Dual(sqrt(u.valor), u.derivada / (2 * sqrt(u.valor)))
Base.sin(u::Dual) = Dual(sin(u.valor), cos(u.valor) * u.derivada)
Base.cos(u::Dual) = Dual(cos(u.valor), -sin(u.valor) * u.derivada)
Base.tanh(u::Dual) = Dual(tanh(u.valor), (1 - tanh(u.valor)^2) * u.derivada)
Base.abs(u::Dual) = u.valor >= 0 ? u : -u
Base.max(u::Dual, v::Dual) = u.valor >= v.valor ? u : v
Base.min(u::Dual, v::Dual) = u.valor <= v.valor ? u : v

# Una constante es un dual con derivada 0
for op in (:+, :-, :*, :/, :max, :min)
    @eval Base.$op(u::Dual, c::Real) = $op(u, Dual(c))
    @eval Base.$op(c::Real, u::Dual) = $op(Dual(c), u)
end

# Las comparaciones miran solo el valor (así funcionan los `if`)
for op in (:<, :<=, :>, :>=)
    @eval Base.$op(u::Dual, v::Dual) = $op(u.valor, v.valor)
    @eval Base.$op(u::Dual, c::Real) = $op(u.valor, c)
    @eval Base.$op(c::Real, u::Dual) = $op(c, u.valor)
end
Base.zero(::Type{Dual}) = Dual(0.0)
Base.zero(::Dual) = Dual(0.0)

"""
    derivada(f, x::Real)

Derivada de f: ℝ → ℝ en x, en modo directo: evalúa f(Dual(x, 1)).
"""
derivada(f, x::Real) = f(Dual(x, 1.0)).derivada

"""
    gradiente_directo(f, x::AbstractVector) -> (valor, gradiente)

Gradiente de f: ℝⁿ → ℝ en modo directo: UNA PASADA POR CADA ENTRADA, cada vez con
la semilla 1 en una componente y 0 en las demás.
"""
function gradiente_directo(f, x::AbstractVector)
    n = length(x)
    g = zeros(n)
    valor = 0.0
    for i in 1:n
        xd = [Dual(x[j], j == i ? 1.0 : 0.0) for j in 1:n]
        y = f(xd)
        valor, g[i] = y.valor, y.derivada
    end
    return valor, g
end


#============================================================================
3. MODO INVERSO: LA CINTA
   Cada resultado es un `Valor` que recuerda sus padres (los números de los que
   sale) y la derivada local respecto de cada uno. Así, al terminar de calcular
   la función, queda guardado su grafo de computación (la «cinta»), que
   `retropropagar!` recorre de la salida a las entradas.
============================================================================#

"""
    Valor(x; nombre = "")

Un número que se apunta en la cinta. Campos:
  · `valor`     el número;
  · `grad`      la derivada de la SALIDA respecto de este número (la rellena
                `retropropagar!`; antes vale 0);
  · `padres`    pares (nodo, derivada local ∂este/∂nodo);
  · `operacion` cómo se ha calculado ("entrada", "+", "*", "sin"...);
  · `nombre`    para mostrarlo (las entradas, "x1", "x2"...).
"""
mutable struct Valor
    valor::Float64
    grad::Float64
    padres::Vector{Tuple{Valor, Float64}}
    operacion::String
    nombre::String
end
Valor(x::Real; nombre = "") = Valor(Float64(x), 0.0, Tuple{Valor, Float64}[], "entrada", nombre)

"Una entrada de la función, con nombre (lo mismo que `Valor(x; nombre)`)."
entrada(x::Real, nombre = "") = Valor(x; nombre = nombre)

# Un resultado intermedio: su valor, sus padres con las derivadas locales y la operación
_nodo_cinta(valor, padres, operacion) = Valor(Float64(valor), 0.0, padres, operacion, "")

Base.show(io::IO, v::Valor) = print(io, "Valor(", v.valor, ", grad = ", v.grad, ")")

# Reglas de derivación LOCALES de cada operación: ∂resultado/∂padre
Base.:+(u::Valor, v::Valor) = _nodo_cinta(u.valor + v.valor, [(u, 1.0), (v, 1.0)], "+")
Base.:-(u::Valor, v::Valor) = _nodo_cinta(u.valor - v.valor, [(u, 1.0), (v, -1.0)], "-")
Base.:-(u::Valor) = _nodo_cinta(-u.valor, [(u, -1.0)], "-")
Base.:*(u::Valor, v::Valor) = _nodo_cinta(u.valor * v.valor, [(u, v.valor), (v, u.valor)], "*")
Base.:/(u::Valor, v::Valor) = _nodo_cinta(u.valor / v.valor, [(u, 1 / v.valor), (v, -u.valor / v.valor^2)], "/")
Base.:^(u::Valor, n::Integer) = _nodo_cinta(u.valor^n, [(u, n * u.valor^(n - 1))], "^$n")
Base.:^(u::Valor, r::Real) = _nodo_cinta(u.valor^r, [(u, r * u.valor^(r - 1))], "^$r")
Base.exp(u::Valor) = _nodo_cinta(exp(u.valor), [(u, exp(u.valor))], "exp")
Base.log(u::Valor) = _nodo_cinta(log(u.valor), [(u, 1 / u.valor)], "log")
Base.sqrt(u::Valor) = _nodo_cinta(sqrt(u.valor), [(u, 1 / (2 * sqrt(u.valor)))], "sqrt")
Base.sin(u::Valor) = _nodo_cinta(sin(u.valor), [(u, cos(u.valor))], "sin")
Base.cos(u::Valor) = _nodo_cinta(cos(u.valor), [(u, -sin(u.valor))], "cos")
Base.tanh(u::Valor) = _nodo_cinta(tanh(u.valor), [(u, 1 - tanh(u.valor)^2)], "tanh")
Base.abs(u::Valor) = u.valor >= 0 ? u : -u
Base.max(u::Valor, v::Valor) = u.valor >= v.valor ? u : v
Base.min(u::Valor, v::Valor) = u.valor <= v.valor ? u : v

# Con una constante, la constante es un nodo más (sin padres: su gradiente no se usa)
_constante(c::Real) = Valor(Float64(c), 0.0, Tuple{Valor, Float64}[], "constante", string(c))
for op in (:+, :-, :*, :/, :max, :min)
    @eval Base.$op(u::Valor, c::Real) = $op(u, _constante(c))
    @eval Base.$op(c::Real, u::Valor) = $op(_constante(c), u)
end
for op in (:<, :<=, :>, :>=)
    @eval Base.$op(u::Valor, v::Valor) = $op(u.valor, v.valor)
    @eval Base.$op(u::Valor, c::Real) = $op(u.valor, c)
    @eval Base.$op(c::Real, u::Valor) = $op(c, u.valor)
end
Base.zero(::Type{Valor}) = _constante(0.0)
Base.zero(::Valor) = _constante(0.0)

"""
    orden_topologico(salida) -> Vector{Valor}

Los nodos de la cinta de los que depende `salida`, cada uno DESPUÉS de sus padres
(el orden en que se calcularon). Recorrido en profundidad desde la salida.
"""
function orden_topologico(salida::Valor)
    orden = Valor[]
    visitados = IdDict{Valor, Bool}()       # por identidad: dos nodos pueden valer lo mismo
    function visitar(v)
        haskey(visitados, v) && return
        visitados[v] = true
        for (padre, _) in v.padres
            visitar(padre)
        end
        push!(orden, v)                      # se apunta cuando ya están sus padres
    end
    visitar(salida)
    return orden
end

"""
    retropropagar!(salida)

El paso hacia atrás del modo inverso. Pone a 0 los `grad` de la cinta, da a la
salida grad = 1 (∂f/∂f) y recorre los nodos en orden topológico INVERSO: cada nodo
reparte su `grad` a sus padres, multiplicado por la derivada local (regla de la
cadena). Si un nodo se usa en varios sitios, le llega un sumando por cada camino.
"""
function retropropagar!(salida::Valor)
    orden = orden_topologico(salida)
    for v in orden
        v.grad = 0.0
    end
    salida.grad = 1.0
    for v in reverse(orden)                  # de la salida hacia las entradas
        for (padre, local_) in v.padres
            padre.grad += local_ * v.grad    # regla de la cadena, acumulando caminos
        end
    end
    return salida
end

"""
    gradiente(f, x::AbstractVector) -> (valor, gradiente)

Gradiente de f: ℝⁿ → ℝ en modo inverso: UNA pasada hacia adelante (que graba la
cinta) y UNA hacia atrás, sea cual sea n. Las entradas se llaman x1, x2...

    gradiente(v -> v[1] * (v[1] + v[2]), [2.0, 3.0])     # (10.0, [7.0, 2.0])
"""
function gradiente(f, x::AbstractVector)
    xs = [entrada(x[i], "x$i") for i in eachindex(x)]
    y = f(xs)
    y isa Valor || return (Float64(y), zeros(length(x)))    # f no depende de x
    retropropagar!(y)
    return y.valor, [v.grad for v in xs]
end

"Número de nodos de la cinta de `salida` (entradas, constantes y resultados)."
numero_nodos(salida::Valor) = length(orden_topologico(salida))

# Nombre corto de cada nodo de la cinta: el suyo si lo tiene; si no, v1, v2...
function _nombres_cinta(orden)
    nombres = IdDict{Valor, String}()
    k = 0
    for v in orden
        if v.nombre != ""
            nombres[v] = v.nombre
        else
            k += 1
            nombres[v] = "v$k"
        end
    end
    return nombres
end

_corto(x) = string(round(x; sigdigits = 6))

"""
    mostrar_cinta(salida)

Escribe la cinta en el orden en que se calculó: cada nodo con su operación, su
valor y (si ya se ha llamado a `retropropagar!`) la derivada de la salida respecto
de él. Las constantes se escriben dentro de la operación, sin línea propia.
"""
function mostrar_cinta(salida::Valor)
    orden = orden_topologico(salida)
    nombres = _nombres_cinta(orden)
    texto(p) = p.operacion == "constante" ? p.nombre : nombres[p]
    println(rpad("nodo", 6), rpad("operación", 22), rpad("valor", 12), "∂salida/∂nodo")
    for v in orden
        v.operacion == "constante" && continue
        ps = [texto(p) for (p, _) in v.padres]
        op = v.operacion == "entrada"  ? "entrada" :
             length(ps) == 2           ? "$(ps[1]) $(v.operacion) $(ps[2])" :
             v.operacion == "-"        ? "-$(ps[1])" :
             startswith(v.operacion, "^") ? "$(ps[1])$(v.operacion)" :
                                         "$(v.operacion)($(ps[1]))"
        println(rpad(nombres[v], 6), rpad(op, 22), rpad(_corto(v.valor), 12), _corto(v.grad))
    end
end


#============================================================================
4. FUNCIONES DE EJEMPLO
   Escritas con operaciones normales: sirven con Float64, Dual y Valor.
============================================================================#

"Función sigmoide σ(x) = 1 / (1 + e⁻ˣ), escrita con operaciones elementales."
sigmoide(x) = 1 / (1 + exp(-x))

"""
    raiz_newton(a; pasos = 6)

Raíz cuadrada de `a` por el método de Newton (x ← (x + a/x) / 2), empezando en 1.
Es un BUCLE, no una fórmula; aun así, la diferenciación automática lo deriva.
"""
function raiz_newton(a; pasos = 6)
    x = 1.0                       # punto de partida: una constante
    for _ in 1:pasos
        x = (x + a / x) / 2
    end
    return x
end
