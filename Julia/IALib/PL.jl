module PropositionalLogic

export FormulaPL, Var_PL, Neg_PL, And_PL, Or_PL, Imp_PL, Iff_PL, ⋀, ⋁
export subformulas, formation_tree, subformulas_inmediatas, conectiva_principal
export @formula, truth_table, tabla_verdad, TAUT, UNSAT, SAT, models, LC, EQUIV

export to_CNF, to_DNF, to_CF, apply_val, quitar_constantes, ⊤, ⊥
export evaluate, Valuation, vars_of, vars

export DPLL, DPLL_SAT, DPLL_LC, arbol_DPLL, NodoDPLL

# Tipos abstractos para las fórmulas
"""
    FormulaPL

Tipo abstracto de las fórmulas de la lógica proposicional. Una fórmula es un
ÁRBOL: sus hojas son variables (`Var_PL`) o constantes (`⊤`, `⊥`) y sus nodos
internos, conectivas (`Neg_PL`, `And_PL`, `Or_PL`, `Imp_PL`, `Iff_PL`).
Se construyen cómodamente con los operadores `!`/`-` (¬), `&` (∧), `|` (∨),
`>` (→) y `~` (↔), o con la macro `@formula`:

    p, q = vars("p", "q")
    f = (p & q) > !p
"""
abstract type FormulaPL end

# Tipos concretos
"""
    Var_PL(name)

Variable proposicional (fórmula atómica), identificada por su nombre `name`
(una cadena). Lo más cómodo es crearlas con `vars("p", "q", ...)`.
Las variables se ordenan alfabéticamente por su nombre.
"""
struct Var_PL <: FormulaPL
    name::String        # se representan como cadenas de texto
end

"""
    Neg_PL(operand)

Negación ¬φ de la fórmula `operand`. Se escribe también `!φ` o `-φ`.
"""
struct Neg_PL <: FormulaPL
    operand::FormulaPL
end

"""
    And_PL(left, right)

Conjunción φ ∧ ψ de las fórmulas `left` (φ) y `right` (ψ). Se escribe también `φ & ψ`.
"""
struct And_PL <: FormulaPL
    left::FormulaPL
    right::FormulaPL
end

"""
    Or_PL(left, right)

Disyunción φ ∨ ψ de las fórmulas `left` (φ) y `right` (ψ). Se escribe también `φ | ψ`.
"""
struct Or_PL <: FormulaPL
    left::FormulaPL
    right::FormulaPL
end

"""
    Imp_PL(left, right)

Implicación φ → ψ (`left` es el antecedente φ, `right` el consecuente ψ).
Se escribe también `φ > ψ`.
"""
struct Imp_PL <: FormulaPL
    left::FormulaPL
    right::FormulaPL
end

"""
    Iff_PL(left, right)

Bicondicional (equivalencia) φ ↔ ψ de `left` y `right`. Se escribe también `φ ~ ψ`.
"""
struct Iff_PL <: FormulaPL
    left::FormulaPL
    right::FormulaPL
end

# ==================== CONSTANTES LÓGICAS ====================

"""
    Top_PL() <: FormulaPL

Representa la tautología (⊤), una fórmula siempre verdadera.
"""
struct Top_PL <: FormulaPL end

"""
    Bottom_PL() <: FormulaPL

Representa la contradicción (⊥), una fórmula siempre falsa.
"""
struct Bottom_PL <: FormulaPL end

# Constantes globales para uso conveniente
"""
Constante global para la tautología. Equivale a `Top_PL()`.
"""
const ⊤ = Top_PL()

"""
Constante global para la contradicción. Equivale a `Bottom_PL()`.
"""
const ⊥ = Bottom_PL()

# ==================== SOBRECARGA DE OPERADORES ====================

# Sobrecarga de operadores para crear fórmulas de forma natural

Base.:!(f::FormulaPL) = Neg_PL(f)                       #       !f ≡ ¬f
Base.:-(f::FormulaPL) = Neg_PL(f)                       #       -f ≡ ¬f
Base.:&(f1::FormulaPL, f2::FormulaPL) = And_PL(f1, f2)  # f1 & f2  ≡ f1 ∧ f2
Base.:|(f1::FormulaPL, f2::FormulaPL) = Or_PL(f1, f2)   # f1 | f2  ≡ f1 ∨ f2
Base.:>(f1::FormulaPL, f2::FormulaPL) = Imp_PL(f1, f2)  # f1 > f2  ≡ f1 → f2
Base.:~(f1::FormulaPL, f2::FormulaPL) = Iff_PL(f1, f2)  # f1 ~ f2  ≡ f1 ↔ f2


# Función para comparar variables basados en sus nombres
Base.isless(v1::Var_PL, v2::Var_PL) = isless(v1.name, v2.name)

# `hash` según el CONTENIDO de la fórmula (el de Julia por defecto depende de direcciones de
# memoria que cambian de una sesión a otra): así el orden de los conjuntos (Set) de variables,
# literales, cláusulas y subfórmulas es siempre el mismo, y los resultados son reproducibles.
Base.hash(f::Var_PL, h::UInt)    = hash(f.name, hash(0x01, h))
Base.hash(f::Neg_PL, h::UInt)    = hash(f.operand, hash(0x02, h))
Base.hash(f::And_PL, h::UInt)    = hash(f.right, hash(f.left, hash(0x03, h)))
Base.hash(f::Or_PL, h::UInt)     = hash(f.right, hash(f.left, hash(0x04, h)))
Base.hash(f::Imp_PL, h::UInt)    = hash(f.right, hash(f.left, hash(0x05, h)))
Base.hash(f::Iff_PL, h::UInt)    = hash(f.right, hash(f.left, hash(0x06, h)))
Base.hash(::Top_PL, h::UInt)     = hash(0x07, h)
Base.hash(::Bottom_PL, h::UInt)  = hash(0x08, h)

# Conjunción de todas las fórmulas en Γ
#   ⋀ = \bigwedge
"""
    ⋀(Γ) -> FormulaPL

Conjunción de todas las fórmulas del vector `Γ`: `⋀([φ₁, φ₂, φ₃])` es
`(φ₁ ∧ φ₂) ∧ φ₃`. Sirve para ver un conjunto de fórmulas (una base de
conocimiento) como una sola fórmula. Se escribe con `\\bigwedge` + Tab.
"""
function ⋀(Γ::Vector{<:FormulaPL})
    return reduce(&, Γ)
end

# Disyunción de todas las fórmulas en Γ
#   ⋁ = \bigvee
"""
    ⋁(Γ) -> FormulaPL

Disyunción de todas las fórmulas del vector `Γ`: `⋁([φ₁, φ₂, φ₃])` es
`(φ₁ ∨ φ₂) ∨ φ₃`. Se escribe con `\\bigvee` + Tab.
"""
function ⋁(Γ::Vector{<:FormulaPL})
    return reduce(|, Γ)
end


# Función auxiliar para crear variables de forma más sencilla
"""
    vars(nombres...) -> Vector{Var_PL}

Crea de una vez varias variables proposicionales con los nombres dados
(cadenas o símbolos):

    p, q, r = vars("p", "q", "r")
"""
function vars(names...)
    return [Var_PL(string(name)) for name in names]
end

# Macro para crear fórmulas de forma más natural
"""
    @formula expresión

Construye una fórmula escribiéndola directamente, sin crear antes las variables:
cada nombre se convierte en una `Var_PL` y los operadores `!`/`-` (¬), `&` (∧),
`|` (∨), `>` (→) y `~` (↔) en las conectivas correspondientes.

    f = @formula (p & q) > !r
"""
macro formula(expr)
    return parse_formula(expr)
end

"""
    parse_formula(expr) -> Expr

Traduce una expresión de Julia (símbolos y los operadores `! - & | > ~`) en el
código que construye la `FormulaPL` correspondiente. La usa la macro `@formula`;
da error si encuentra algo que no es una variable ni una conectiva.
"""
function parse_formula(expr)
    if isa(expr, Symbol)
        return :(Var_PL($(string(expr))))
    elseif isa(expr, Expr)
        if expr.head == :call
            op = expr.args[1]
            if (op == :! || op == :-) && length(expr.args) == 2
                return :(Neg_PL($(parse_formula(expr.args[2]))))
            elseif op == :& && length(expr.args) == 3
                return :(And_PL($(parse_formula(expr.args[2])), $(parse_formula(expr.args[3]))))
            elseif op == :| && length(expr.args) == 3
                return :(Or_PL($(parse_formula(expr.args[2])), $(parse_formula(expr.args[3]))))
            elseif op == :> && length(expr.args) == 3
                return :(Imp_PL($(parse_formula(expr.args[2])), $(parse_formula(expr.args[3]))))
            elseif op == :~ && length(expr.args) == 3
                return :(Iff_PL($(parse_formula(expr.args[2])), $(parse_formula(expr.args[3]))))
            end
        end
    end
    error("Expresión no reconocida: $expr")
end

# Función para mostrar las fórmulas de forma legible
function Base.show(io::IO, f::Var_PL)
    print(io, f.name)
end

function Base.show(io::IO, f::Neg_PL)
    print(io, "¬$(f.operand)")
end

function Base.show(io::IO, f::And_PL)
    print(io, "($(f.left) ∧ $(f.right))")
end

function Base.show(io::IO, f::Or_PL)
    print(io, "($(f.left) ∨ $(f.right))")
end

function Base.show(io::IO, f::Imp_PL)
    print(io, "($(f.left) → $(f.right))")
end

function Base.show(io::IO, f::Iff_PL)
    print(io, "($(f.left) ↔ $(f.right))")
end

Base.show(io::IO, ::Top_PL) = print(io, "⊤")
Base.show(io::IO, ::Bottom_PL) = print(io, "⊥")

# Función para obtener todas las variables de una fórmula
"""
    vars_of(f::FormulaPL) -> Set{Var_PL}
    vars_of(Cs::Vector{Clause}) -> Vector{Var_PL}

Las variables proposicionales que aparecen en la fórmula `f` (como conjunto,
sin repeticiones; ⊤ y ⊥ no tienen). Con un vector de cláusulas `Cs` devuelve
la lista de las variables de todos sus literales (puede tener repeticiones).
"""
function vars_of(f::Var_PL)
    return Set([f])
end

# Las constantes ⊤ y ⊥ no tienen variables
vars_of(f::Union{Top_PL, Bottom_PL}) = Set{Var_PL}()

function vars_of(f::Neg_PL)
    return vars_of(f.operand)
end

function vars_of(f::Union{And_PL, Or_PL, Imp_PL, Iff_PL})
    return union(vars_of(f.left), vars_of(f.right))
end

# ==================== ÁRBOL DE FORMACIÓN ====================

"""
    formation_tree(f::FormulaPL, prefix::String, is_last::Bool) -> String

Genera una representación visual del árbol de formación de una fórmula.
Muestra la estructura jerárquica de la fórmula con formato de árbol ASCII.

# Ejemplos de salida
```julia
formation_tree((p & q) | r)
∨
├── ∧
│   ├── p
│   └── q
└── r
```

# Argumentos
- `f`: Fórmula a visualizar
- `prefix`: Prefijo para la indentación (uso interno)
- `is_last`: Si es el último hijo en el nivel actual (uso interno)

# Funcionamiento
- Operadores aparecen como nodos internos
- Variables aparecen como hojas
- Usa caracteres Unicode para dibujar las conexiones del árbol
"""
function formation_tree(f::FormulaPL, prefix::String = "", is_last::Bool = true)
    if isa(f, Var_PL)
        return f.name
    elseif isa(f, Top_PL)
        return "⊤"
    elseif isa(f, Bottom_PL)
        return "⊥"
    elseif isa(f, Neg_PL)
        # Para negaciones simples, mostrar en una línea
        if isa(f.operand, Union{Var_PL, Top_PL, Bottom_PL})
            return "¬ $(f.operand)"
        else
            # Para negaciones complejas, crear subárbol
            operand_tree = formation_tree(f.operand, prefix * "    ", true)
            return "¬\n$(prefix)└── $operand_tree"
        end
    else
        # Para operadores binarios
        operator = if isa(f, And_PL)
            "∧"
        elseif isa(f, Or_PL)
            "∨"
        elseif isa(f, Imp_PL)
            "→"
        elseif isa(f, Iff_PL)
            "↔"
        end
        
        # Construir prefijos para los hijos (manejo de indentación)
        left_prefix = prefix * "│   "    # Continúa la línea vertical
        right_prefix = prefix * "    "   # Espacio en blanco (último hijo)
        
        # Construir árboles para los operandos recursivamente
        left_tree = formation_tree(f.left, left_prefix, false)
        right_tree = formation_tree(f.right, right_prefix, true)
        
        # Formatear la salida con caracteres de conexión
        left_part = "├── $left_tree"    # Rama izquierda (no es la última)
        right_part = "└── $right_tree"  # Rama derecha (es la última)
        
        return "$operator\n$prefix$left_part\n$prefix$right_part"
    end
end

"""
    formation_tree(f::FormulaPL)

Versión de conveniencia que imprime directamente el árbol de formación.
Llama a la versión completa con parámetros por defecto y muestra el resultado.

# Ejemplos
```julia
p, q, r = vars("p", "q", "r")
formation_tree((p & q) > r)
```
"""
function formation_tree(f::FormulaPL)
    println(formation_tree(f, "", true))
end

"""
    subformulas_inmediatas(f::FormulaPL) -> Vector{FormulaPL}

Las subfórmulas INMEDIATAS de `f`, es decir, sus hijos en el árbol de formación:
- una variable (o ⊤, ⊥) no tiene: `[]`
- una negación ¬φ tiene una: `[φ]`
- una fórmula binaria φ ∘ ψ (∘ = ∧, ∨, →, ↔) tiene dos: `[φ, ψ]`

Con ella se puede dibujar el árbol de formación con `dibujar_arbol` (Vis.jl):

    dibujar_arbol(f, subformulas_inmediatas; etiqueta = conectiva_principal)
"""
function subformulas_inmediatas(f::FormulaPL)
    if isa(f, Neg_PL)
        return FormulaPL[f.operand]
    elseif isa(f, Union{And_PL, Or_PL, Imp_PL, Iff_PL})
        return FormulaPL[f.left, f.right]
    else
        return FormulaPL[]          # variables y constantes: hojas del árbol
    end
end

"""
    conectiva_principal(f::FormulaPL) -> String

El símbolo de la raíz del árbol de formación de `f`: su conectiva principal
("¬", "∧", "∨", "→", "↔"), o el nombre de la variable (o "⊤", "⊥") si es atómica.
"""
function conectiva_principal(f::FormulaPL)
    if isa(f, Var_PL)
        return f.name
    elseif isa(f, Neg_PL)
        return "¬"
    elseif isa(f, And_PL)
        return "∧"
    elseif isa(f, Or_PL)
        return "∨"
    elseif isa(f, Imp_PL)
        return "→"
    elseif isa(f, Iff_PL)
        return "↔"
    else
        return string(f)            # ⊤ o ⊥
    end
end

"""
    subformulas(f::FormulaPL) -> Set{FormulaPL}

Obtiene todas las subfórmulas de una fórmula dada.

# Definición
Una subfórmula de φ es cualquier fórmula que aparece como componente de φ,
incluyendo la propia φ.

# Ejemplos
```julia
p, q = vars("p", "q")
formula = p & q
subs = subformulas(formula)  # {p, q, p ∧ q}
```

# Funcionamiento
- Variables son subfórmulas de sí mismas
- Operadores unarios: subfórmulas del operando + la fórmula completa
- Operadores binarios: subfórmulas de ambos operandos + la fórmula completa

# Nota
El resultado incluye siempre la fórmula original como subfórmula de sí misma.
"""
function subformulas(f::FormulaPL)
    if isa(f, Union{Var_PL, Top_PL, Bottom_PL})
        return Set([f])
    elseif isa(f, Neg_PL)
        return union(subformulas(f.operand), Set([f]))
    elseif isa(f, Union{And_PL, Or_PL, Imp_PL, Iff_PL})
        return union(subformulas(f.left), subformulas(f.right), Set([f]))
    else
        return Set{FormulaPL}()
    end
end 


# Una valoración es un diccionario que mapea nombres de variables a valores booleanos:

"""
    Valuation = Dict{Var_PL, Bool}

Tipo alias para representar valoraciones (asignaciones de verdad).
Una valoración mapea variables proposicionales a valores booleanos.

# Ejemplos
```julia
p, q = vars("p", "q")
val = Valuation(p => true, q => false)
```

# Interpretación matemática
Una valoración v: Var → {0,1} asigna valores de verdad a variables,
extendiendo la evaluación a fórmulas complejas de manera composicional.
"""
const Valuation = Dict{Var_PL, Bool}

function Base.show(io::IO, v::Valuation)
    if isempty(v)
        print(io, "∅")
    else
        # Ordenar las variables alfabéticamente para una salida consistente
        sorted_pairs = sort(collect(v), by = pair -> pair[1].name)
        assignments = ["$(var.name) = $(value ? "1" : "0")" for (var, value) in sorted_pairs]
        print(io, "{", join(assignments, ", "), "}")
    end
end

# Función para evaluar una fórmula dada una valoración

"""
    evaluate(f::FormulaPL, val::Valuation) -> Bool

El valor de verdad de la fórmula `f` en la valoración `val`, calculado de forma
COMPOSICIONAL (recorriendo el árbol de la fórmula, según las tablas de verdad de
cada conectiva). Las variables que no aparecen en `val` se toman como falsas.
También se puede escribir `val(f)`.
"""
function evaluate(f::FormulaPL, val::Valuation)
    if isa(f, Var_PL)
        return get(val, f, false)  # false por defecto para variables no asignadas
    elseif isa(f, Top_PL)
        return true  # ⊤ siempre es verdadero
    elseif isa(f, Bottom_PL)
        return false  # ⊥ siempre es falso
    elseif isa(f, Neg_PL)
        return !evaluate(f.operand, val)
    elseif isa(f, And_PL)
        return evaluate(f.left, val) && evaluate(f.right, val)
    elseif isa(f, Or_PL)
        return evaluate(f.left, val) || evaluate(f.right, val)
    elseif isa(f, Imp_PL)
        return !evaluate(f.left, val) || evaluate(f.right, val)  # φ → ψ ≡ ¬φ ∨ ψ
    elseif isa(f, Iff_PL)
        return evaluate(f.left, val) == evaluate(f.right, val)   # φ ↔ ψ ≡ (φ → ψ) ∧ (ψ → φ)
    else
        return false  # Caso por defecto (no debería alcanzarse)
    end
end

"""
    (v::Valuation)(F) -> Bool

Permite usar una valoración como función aplicada a una fórmula.
Equivale a `evaluate(F, v)` pero con sintaxis más natural.

# Ejemplos
```julia
p, q = vars("p", "q")
formula = p > q
val = Valuation(p => true, q => false)

# Ambas formas son equivalentes:
result1 = evaluate(formula, val)
result2 = val(formula)  # Sintaxis funcional más natural
```

# Ventajas
- Sintaxis más legible en algunos contextos
- Permite tratar valoraciones como funciones matemáticas v: FormulaPL → Bool
"""
function (v::Valuation)(F)
    return evaluate(F, v)
end

# Función para mostrar la tabla de verdad de una o más fórmulas
"""
    truth_table(f::FormulaPL)
    truth_table(fs)

IMPRIME la tabla de verdad de la fórmula `f` (o de todas las fórmulas de `fs`,
en columnas): una fila por cada una de las 2ⁿ valoraciones de sus n variables
(en orden alfabético), con 1 = verdadero y 0 = falso. No devuelve nada; para
tener la tabla como datos, `tabla_verdad`.
"""
function truth_table(fs)
    # Obtener todas las variables únicas de todas las fórmulas
    all_vars = Set{Var_PL}()
    for f in fs
        union!(all_vars, vars_of(f))
    end
    vars = sort(collect(all_vars))
    n = length(vars)
    
    # Calcular el ancho necesario para cada columna
    var_width = maximum([length(var.name) for var in vars]; init=3)
    formula_widths = [max(length(string(f)), 3) for f in fs]
    
    println("Tabla de Verdad")
    println("=" ^ (var_width * n + sum(formula_widths) + 3 * (length(fs) - 1) + 5))
    
    # Encabezado con variables
    header_parts = [rpad(var.name, var_width) for var in vars]
    push!(header_parts, "│")  # Separador
    for (i, f) in enumerate(fs)
        push!(header_parts, rpad(string(f), formula_widths[i]))
    end
    println(join(header_parts, " "))
    
    # Línea separadora
    sep_parts = ["-"^var_width for _ in vars]
    push!(sep_parts, "┼")
    for width in formula_widths
        push!(sep_parts, "-"^width)
    end
    println(join(sep_parts, "-"))
    
    # Generar todas las filas
    for i in 0:(2^n - 1)
        val = Valuation()
        binary = string(i, base=2, pad=n)
        
        # Asignar valores a las variables
        for (j, var) in enumerate(vars)
            val[var] = binary[j] == '1'
        end
        
        # Crear la fila
        row_parts = []
        
        # Valores de las variables
        for var in vars
            val_str = val[var] ? "1" : "0"
            push!(row_parts, rpad(val_str, var_width))
        end
        
        push!(row_parts, "│")  # Separador
        
        # Valores de las fórmulas
        for (i, f) in enumerate(fs)
            result = evaluate(f, val)
            result_str = result ? "1" : "0"
            push!(row_parts, rpad(result_str, formula_widths[i]))
        end
        
        println(join(row_parts, " "))
    end
end

# Sobrecarga para una sola fórmula
function truth_table(f::FormulaPL)
    truth_table([f])
end

"""
    tabla_verdad(fs) -> (cabecera, T)

La misma tabla de verdad que imprime `truth_table`, pero como DATOS:
- `cabecera`: vector de textos (las variables, en orden alfabético, y después
  las fórmulas),
- `T`: matriz de valores booleanos con una fila por valoración (2ⁿ filas) y
  una columna por cada elemento de la cabecera.

Útil para dibujarla (p. ej. con `dibujar_tablero` de Vis.jl) o para analizarla.
"""
function tabla_verdad(fs::Vector{<:FormulaPL})
    variables = sort(collect(union(Set{Var_PL}(), [vars_of(f) for f in fs]...)))
    n = length(variables)
    cabecera = vcat([v.name for v in variables], [string(f) for f in fs])
    T = falses(2^n, n + length(fs))
    for i in 0:(2^n - 1)
        # La fila i+1 es la valoración que corresponde a i escrito en binario
        val = Valuation()
        binario = string(i, base = 2, pad = n)
        for (j, v) in enumerate(variables)
            val[v] = binario[j] == '1'
            T[i+1, j] = val[v]
        end
        for (k, f) in enumerate(fs)
            T[i+1, n+k] = evaluate(f, val)
        end
    end
    return cabecera, T
end

tabla_verdad(f::FormulaPL) = tabla_verdad([f])


"""
    models(f::FormulaPL) -> Vector{Valuation}

Los MODELOS de la fórmula `f`: las valoraciones de sus variables que la hacen
verdadera. Se obtienen por fuerza bruta, recorriendo las 2ⁿ filas de su tabla
de verdad. `f` es satisfactible si y solo si la lista no está vacía.
"""
function models(f::FormulaPL)::Vector{Valuation}
    # El orden de las variables se hereda del orden alfabético de sus nombres.
    # Por eso hemos sobrecargado isless para el tipo Var_PL para que compare por 
    # nombre.
    vars = sort(collect(vars_of(f)))
    n = length(vars)
    
    results = []
    
    # Generar todas las combinaciones posibles
    for i in 0:(2^n - 1)
        val = Valuation()   # Asignación de valores para las variables
        binary = string(i, base=2, pad=n)   # Genera una cadena binaria de n bits
        
        for (j, var) in enumerate(vars)     # Asignar valores a las variables leyendo la cadena binaria
            val[var] = binary[j] == '1'
        end
        
        result = evaluate(f, val)    # Evaluar la fórmula con la asignación actual
        if result
            push!(results, val)              # Guardar la asignación si la fórmula es verdadera
        end
    end
    
    return results  # Devolver las valoraciones que hacen verdadera la fórmula
end

"""
    TAUT(f::FormulaPL) -> Bool

¿Es `f` una TAUTOLOGÍA (verdadera en todas las valoraciones)? Se comprueba con
la tabla de verdad: recorre las 2ⁿ valoraciones y se detiene en cuanto una la
hace falsa (un contramodelo).
"""
function TAUT(f::FormulaPL)
    vars = collect(vars_of(f))
    n = length(vars)
    
    for i in 0:(2^n - 1)
        val = Valuation()
        binary = string(i, base=2, pad=n)
        
        for (j, var) in enumerate(vars)
            val[var] = binary[j] == '1'
        end
        
        if !evaluate(f, val)
            return false
        end
    end
    return true
end

"""
    UNSAT(f::FormulaPL) -> Bool

¿Es `f` INSATISFACTIBLE (una contradicción, falsa en todas las valoraciones)?
Usa que `f` es insatisfactible si y solo si ¬f es tautología (`TAUT`).
"""
function UNSAT(f::FormulaPL)
    return TAUT(-f)
end

"""
    SAT(f::FormulaPL) -> Bool

¿Es `f` SATISFACTIBLE (tiene al menos un modelo)? Por tabla de verdad, como
`!UNSAT(f)`. Para fórmulas con muchas variables es mejor `DPLL_SAT`.
"""
function SAT(f::FormulaPL)
    return !UNSAT(f)
end

"""
    LC(Γ, φ) -> Bool

¿Es `φ` CONSECUENCIA LÓGICA del conjunto de fórmulas `Γ` (Γ ⊨ φ)? Se comprueba
por reducción al absurdo: Γ ⊨ φ si y solo si Γ ∪ {¬φ} es insatisfactible
(`UNSAT`, por tabla de verdad). Versión con DPLL: `DPLL_LC`.
"""
function LC(Γ::Vector{<:FormulaPL}, φ::FormulaPL)
    return UNSAT(⋀([Γ...,!φ])) # [Γ..., !φ] es la unión de Γ y ¬φ
end

"""
    EQUIV(f1, f2) -> Bool

¿Son `f1` y `f2` lógicamente EQUIVALENTES (mismo valor en todas las
valoraciones)? Lo son si y solo si `f1 ↔ f2` es una tautología.
"""
function EQUIV(f1::FormulaPL, f2::FormulaPL)
    return TAUT(f1 ~ f2)
end

# Funciones para convertir a formas normales

"""
    demorgan(f::Neg_PL) -> FormulaPL

Aplica UNA VEZ las leyes de De Morgan a la negación `f`:
¬(φ ∧ ψ) ≡ ¬φ ∨ ¬ψ y ¬(φ ∨ ψ) ≡ ¬φ ∧ ¬ψ. Si `f` no es la negación de una
conjunción o disyunción, la devuelve igual. (`move_!_in` lo hace en toda la fórmula.)
"""
function demorgan(f::Neg_PL)
    operand = f.operand
    if isa(operand, And_PL)
        return (!(operand.left) | !(operand.right))
    elseif isa(operand, Or_PL)
        return (!(operand.left) & !(operand.right))
    else
        return f
    end
end

"""
    remove_imp(f::FormulaPL) -> FormulaPL

Primer paso hacia las formas normales: una fórmula equivalente a `f` sin → ni ↔,
usando φ → ψ ≡ ¬φ ∨ ψ y φ ↔ ψ ≡ (¬φ ∨ ψ) ∧ (¬ψ ∨ φ) en todo el árbol.
"""
function remove_imp(f::Var_PL)
    return f
end

function remove_imp(f::Neg_PL)
    return !(remove_imp(f.operand))
end

function remove_imp(f::And_PL)
    return (remove_imp(f.left) & remove_imp(f.right))
end

function remove_imp(f::Or_PL)
    return (remove_imp(f.left) | remove_imp(f.right))
end

function remove_imp(f::Imp_PL)
    # p → q ≡ ¬p ∨ q
    return (!(remove_imp(f.left)) | remove_imp(f.right))
end

function remove_imp(f::Iff_PL)
    # p ↔ q ≡ (p → q) ∧ (q → p) ≡ (¬p ∨ q) ∧ (¬q ∨ p)
    left_imp  = (!(remove_imp(f.left)) | remove_imp(f.right))
    right_imp = (!(remove_imp(f.right)) | remove_imp(f.left))
    return (left_imp & right_imp)
end

# Las constantes ⊤ y ⊥ no tienen implicaciones
remove_imp(f::Union{Top_PL, Bottom_PL}) = f

"""
    quitar_constantes(f::FormulaPL) -> FormulaPL

Elimina las constantes ⊤ y ⊥ de una fórmula sin → ni ↔ (tras `remove_imp`), con
φ ∧ ⊤ ≡ φ, φ ∧ ⊥ ≡ ⊥, φ ∨ ⊤ ≡ ⊤, φ ∨ ⊥ ≡ φ, ¬⊤ ≡ ⊥ y ¬⊥ ≡ ⊤. El resultado es ⊤, ⊥
o una fórmula sin constantes, que ya se puede llevar a forma normal.

    quitar_constantes((p | ⊥) & (q | ⊤))      # p
"""
quitar_constantes(f::Union{Var_PL, Top_PL, Bottom_PL}) = f

function quitar_constantes(f::Neg_PL)
    g = quitar_constantes(f.operand)
    return g isa Top_PL ? ⊥ : g isa Bottom_PL ? ⊤ : !g
end

function quitar_constantes(f::And_PL)
    a, b = quitar_constantes(f.left), quitar_constantes(f.right)
    (a isa Bottom_PL || b isa Bottom_PL) && return ⊥
    a isa Top_PL && return b
    b isa Top_PL && return a
    return a & b
end

function quitar_constantes(f::Or_PL)
    a, b = quitar_constantes(f.left), quitar_constantes(f.right)
    (a isa Top_PL || b isa Top_PL) && return ⊤
    a isa Bottom_PL && return b
    b isa Bottom_PL && return a
    return a | b
end

quitar_constantes(f::Union{Imp_PL, Iff_PL}) = quitar_constantes(remove_imp(f))

# Función para mover negaciones hacia adentro (Forma Normal Negativa)
"""
    move_!_in(f::FormulaPL) -> FormulaPL

Segundo paso hacia las formas normales: lleva las negaciones hacia dentro hasta
que solo afectan a variables (FORMA NORMAL NEGATIVA), con la doble negación
¬¬φ ≡ φ y las leyes de De Morgan. Si encuentra → o ↔, las elimina antes con
`remove_imp`.
"""
function move_!_in(f::Union{Var_PL, Top_PL, Bottom_PL})
    return f
end

function move_!_in(f::Neg_PL)
    f_in = f.operand
    if isa(f_in, Var_PL)
        return f
    elseif isa(f_in, Top_PL)
        return ⊥                  # ¬⊤ ≡ ⊥
    elseif isa(f_in, Bottom_PL)
        return ⊤                  # ¬⊥ ≡ ⊤
    elseif isa(f_in, Neg_PL)
        # Doble negación
        return move_!_in(f_in.operand)
    elseif isa(f_in, And_PL)
        # ¬(p ∧ q) ≡ ¬p ∨ ¬q
        return (move_!_in(!(f_in.left)) | move_!_in(!(f_in.right)))
    elseif isa(f_in, Or_PL)
        # ¬(p ∨ q) ≡ ¬p ∧ ¬q
        return (move_!_in(!(f_in.left)) & move_!_in(!(f_in.right)))
    else
        # ¬(φ → ψ) o ¬(φ ↔ ψ): primero se eliminan → y ↔ dentro de la negación
        # y después se sigue introduciendo la negación
        return move_!_in(!(remove_imp(f_in)))
    end
end

function move_!_in(f::And_PL)
    return (move_!_in(f.left) & move_!_in(f.right))
end

function move_!_in(f::Or_PL)
    return (move_!_in(f.left) | move_!_in(f.right))
end

function move_!_in(f::Imp_PL)
    return move_!_in(remove_imp(f))
end

function move_!_in(f::Iff_PL)
    return move_!_in(remove_imp(f))
end

# Función para distribuir las disyunciones sobre las conjunciones (para FNC)
"""
    dist_and_or(f::FormulaPL) -> FormulaPL

Tercer paso hacia la forma normal CONJUNTIVA: aplica la distributiva
(φ ∧ ψ) ∨ χ ≡ (φ ∨ χ) ∧ (ψ ∨ χ) hasta que ninguna ∨ tiene una ∧ debajo.
Se supone que `f` ya está en forma normal negativa (`move_!_in`).
"""
function dist_and_or(f::FormulaPL)
    if isa(f, Var_PL) || isa(f, Neg_PL) || isa(f, Top_PL) || isa(f, Bottom_PL)
        return f
    elseif isa(f, And_PL)
        left = dist_and_or(f.left)
        right = dist_and_or(f.right)
        return (left & right)
    elseif isa(f, Or_PL)
        left = dist_and_or(f.left)
        right = dist_and_or(f.right)
        
        # Si uno de los operandos es una conjunción, distribuir
        if isa(left, And_PL)
            # (p ∧ q) ∨ r ≡ (p ∨ r) ∧ (q ∨ r)
            return (dist_and_or(left.left | right) & dist_and_or(left.right | right))
        elseif isa(right, And_PL)
            # p ∨ (q ∧ r) ≡ (p ∨ q) ∧ (p ∨ r)
            return (dist_and_or(left | right.left) & dist_and_or(left | right.right))
        else
            return (left | right)
        end
    elseif isa(f, Imp_PL) || isa(f, Iff_PL)
        # Primero eliminar implicaciones y luego distribuir
        return dist_and_or(remove_imp(f))
    end
end

# Función para distribuir las conjunciones sobre las disyunciones (para FND)
"""
    dist_or_and(f::FormulaPL) -> FormulaPL

Tercer paso hacia la forma normal DISYUNTIVA: aplica la distributiva
(φ ∨ ψ) ∧ χ ≡ (φ ∧ χ) ∨ (ψ ∧ χ) hasta que ninguna ∧ tiene una ∨ debajo.
Se supone que `f` ya está en forma normal negativa (`move_!_in`).
"""
function dist_or_and(f::FormulaPL)
    if isa(f, Var_PL) || isa(f, Neg_PL) || isa(f, Top_PL) || isa(f, Bottom_PL)
        return f
    elseif isa(f, Or_PL)
        left = dist_or_and(f.left)
        right = dist_or_and(f.right)
        return (left | right)
    elseif isa(f, And_PL)
        left = dist_or_and(f.left)
        right = dist_or_and(f.right)
        
        # Si uno de los operandos es una disyunción, distribuir
        if isa(left, Or_PL)
            # (p ∨ q) ∧ r ≡ (p ∧ r) ∨ (q ∧ r)
            return (dist_or_and(left.left & right) | dist_or_and(left.right & right))
        elseif isa(right, Or_PL)
            # p ∧ (q ∨ r) ≡ (p ∧ q) ∨ (p ∧ r)
            return (dist_or_and(left & right.left) | dist_or_and(left & right.right))
        else
            return (left & right)
        end
    elseif isa(f, Imp_PL) || isa(f, Iff_PL)
        # Primero eliminar implicaciones y luego distribuir
        return dist_or_and(remove_imp(f))
    end
end

"""
    to_CNF(f::FormulaPL) -> FormulaPL

Una fórmula equivalente a `f` en FORMA NORMAL CONJUNTIVA (conjunción de
disyunciones de literales), en los tres pasos del capítulo: eliminar → y ↔
(`remove_imp`), introducir las negaciones (`move_!_in`) y distribuir ∨ sobre ∧
(`dist_and_or`). Puede crecer exponencialmente. Para pasarla a cláusulas, `to_CF`.

    to_CNF(@formula (p & q) | r)      # ((p ∨ r) ∧ (q ∨ r))
"""
function to_CNF(f::FormulaPL)
    # Paso 1 y 2: Eliminar implicaciones y bicondicionales (y las constantes ⊤ y ⊥)
    step1 = quitar_constantes(remove_imp(f))
    
    # Paso 3: Mover negaciones hacia adentro
    step2 = move_!_in(step1)
    
    # Paso 4a: Distribuir ∨ sobre ∧
    step3 = dist_and_or(step2)
    
    return step3
end

"""
    to_DNF(f::FormulaPL) -> FormulaPL

Una fórmula equivalente a `f` en FORMA NORMAL DISYUNTIVA (disyunción de
conjunciones de literales): elimina → y ↔ (`remove_imp`), introduce las
negaciones (`move_!_in`) y distribuye ∧ sobre ∨ (`dist_or_and`).
"""
function to_DNF(f::FormulaPL)
    # Paso 1 y 2: Eliminar implicaciones y bicondicionales (y las constantes ⊤ y ⊥)
    step1 = quitar_constantes(remove_imp(f))
    
    # Paso 3: Mover negaciones hacia adentro
    step2 = move_!_in(step1)
    
    # Paso 4b: Distribuir ∧ sobre ∨
    step3 = dist_or_and(step2)
    
    return step3
end

# ==================== ALGORITMO DPLL ====================

# Tipo para representar literales en DPLL
"""
    Literal(variable::Var_PL, positive::Bool)

Un LITERAL: una variable proposicional (`positive = true`, se escribe p) o su negación
(`positive = false`, ¬p). Las cláusulas (`Clause`) son conjuntos de literales.
"""
struct Literal
    variable::Var_PL
    positive::Bool
end

Base.hash(L::Literal, h::UInt) = hash(L.positive, hash(L.variable, hash(0x09, h)))   # (ver hash de Var_PL)

function Base.show(io::IO, L::Literal)
    if L.positive
        print(io, L.variable)
    else
        print(io, "¬$(L.variable)")
    end
end

# Tipo para representar cláusulas (disyunción de literales)
"""
    Clause(literals::Set{Literal})

Una CLÁUSULA: disyunción de literales, guardada como el CONJUNTO `literals`
(así el orden y las repeticiones no importan). Cada `Literal` tiene una
`variable` y un signo `positive`. La cláusula vacía (☐) es insatisfactible.
Una forma clausal es un `Vector{Clause}` (ver `to_CF`).
"""
struct Clause
    literals::Set{Literal}
end

Base.hash(C::Clause, h::UInt) = hash(C.literals, hash(0x0a, h))   # (ver hash de Var_PL)

function Base.show(io::IO, C::Clause)
    if isempty(C.literals)
        print(io, "☐")  # Cláusula vacía
    else
        print(io, "(", join(C.literals, " ∨ "), ")")
    end
end

"""
    to_CF(f::FormulaPL) -> Vector{Clause}

La FORMA CLAUSAL de `f`: la pasa a forma normal conjuntiva (`to_CNF`), separa
sus cláusulas (`clauses_of`) y elimina las que son tautologías (`clean_CF`).
Es la entrada que necesita `DPLL`.
"""
function to_CF(f::FormulaPL)
    f_cnf = to_CNF(f)
    CF1 = clauses_of(f_cnf)
    CF2 = clean_CF(CF1)
    return CF2
end

"""
    clauses_of(f::FormulaPL) -> Vector{Clause}

Las cláusulas de una fórmula que YA está en forma normal conjuntiva: cada
conjunción se separa en sus partes y cada disyunción de literales se convierte
en una `Clause`. Da error si `f` no está en FNC.
"""
function clauses_of(f::Var_PL)
    lit = Literal(f, true)
    return [Clause(Set([lit]))]
end

# ⊤ no impone nada (ninguna cláusula); ⊥ es la cláusula vacía, insatisfactible
clauses_of(f::Top_PL) = Clause[]
clauses_of(f::Bottom_PL) = [Clause(Set{Literal}())]

function clauses_of(f::Neg_PL)
    if isa(f.operand, Var_PL)
        lit = Literal(f.operand, false)
        return [Clause(Set([lit]))]
    else
        error("La fórmula no está en FNC correcta")
    end
end

function clauses_of(f::And_PL)
    left_Cs = clauses_of(f.left)
    right_Cs = clauses_of(f.right)
    return vcat(left_Cs, right_Cs)
end

function clauses_of(f::Or_PL)
    # Extraer todos los literales de la disyunción
    Ls = Set{Literal}()
    literals_of!(f, Ls)
    return [Clause(Ls)]
end

"""
    literals_of!(f, Ls::Set{Literal})

Añade al conjunto `Ls` los literales de la disyunción `f` (auxiliar de
`clauses_of`). Da error si dentro hay una conjunción (no está en FNC).
"""
function literals_of!(f::Var_PL, Ls::Set{Literal})
    push!(Ls, Literal(f, true))
end

function literals_of!(f::Neg_PL, Ls::Set{Literal})
    if isa(f.operand, Var_PL)
        push!(Ls, Literal(f.operand, false))
    else
        error("La fórmula no está en FNC correcta")
    end
end

function literals_of!(f::Or_PL, Ls::Set{Literal})
    literals_of!(f.left, Ls)
    literals_of!(f.right, Ls)
end

function literals_of!(f::And_PL, Ls::Set{Literal})
    error("Encontrada conjunción dentro de disyunción - la fórmula no está en FNC")
end

# Función para obtener todas las variables de un conjunto de cláusulas
function vars_of(Cs::Vector{Clause})
    return [L.variable for C in Cs for L in C.literals]
end

"""
    apply_val(Cs::Vector{Clause}, var::Var_PL, value::Bool) -> Vector{Clause}

Simplifica la forma clausal `Cs` al dar a `var` el valor `value` (el paso
básico de `DPLL`): las cláusulas que se hacen verdaderas (contienen el literal
con ese signo) desaparecen, y de las demás se quita el literal opuesto, que se
ha hecho falso. Si una cláusula se queda vacía (☐), no hay solución por ahí.
"""
function apply_val(Cs::Vector{Clause}, var::Var_PL, value::Bool)
    new_Cs = Clause[]
    
    for C in Cs
        new_Ls = Set{Literal}()
        C_sat = false
        
        for L in C.literals
            if L.variable == var
                # Si el literal coincide con la asignación, la cláusula se satisface
                if L.positive == value
                    C_sat = true
                    break
                end
                # Si no coincide, el literal se hace falso y se elimina
            else
                # Mantener literales de otras variables
                push!(new_Ls, L)
            end
        end
        
        # Si la cláusula no se satisfizo completamente, agregar la versión simplificada
        if !C_sat
            push!(new_Cs, Clause(new_Ls))
        end
    end
    
    return new_Cs
end

"""
    is_tautology(C::Clause) -> Bool

¿Es la cláusula `C` una tautología? Lo es si contiene un literal y su
opuesto (p ∨ ¬p ∨ ...), porque entonces es verdadera en cualquier valoración.
"""
function is_tautology(C::Clause)
    # Una cláusula es tautología si contiene tanto un literal como su negación
    # Es decir, si existe una variable que aparece tanto positiva como negativa
    variables_seen = Dict{Var_PL, Set{Bool}}()
    
    for L in C.literals
        if haskey(variables_seen, L.variable)
            # Si ya hemos visto esta variable, agregar la polaridad actual
            push!(variables_seen[L.variable], L.positive)
        else
            # Primera vez que vemos esta variable
            variables_seen[L.variable] = Set([L.positive])
        end
        
        # Si encontramos que una variable tiene ambas polaridades, es tautología
        if length(variables_seen[L.variable]) > 1
            return true
        end
    end
    
    return false
end

"""
    clean_CF(Cs::Vector{Clause}) -> Vector{Clause}

La forma clausal `Cs` sin las cláusulas que son tautologías (`is_tautology`):
no aportan nada, porque siempre son verdaderas.
"""
function clean_CF(Cs::Vector{Clause})
    return [C for C in Cs if !is_tautology(C)]
end

"Lo mismo que `clean_CF`, escrito con `filter` (versión alternativa más concisa)."
function clean_CF_alt(Cs::Vector{Clause})
    return filter(!is_tautology, Cs)
end

"""
    unit_clauses(Cs::Vector{Clause}) -> Vector{Literal}

Los literales de las cláusulas UNITARIAS (con un solo literal) de `Cs`. En
`DPLL` su valor está forzado: para satisfacer la cláusula, el literal debe ser
verdadero (propagación unitaria).
"""
function unit_clauses(Cs::Vector{Clause})
    return [first(C.literals) for C in Cs if length(C.literals) == 1]
end

"""
    pure_literals(Cs::Vector{Clause}) -> Vector{Literal}

Los literales PUROS de `Cs`: los de las variables que aparecen siempre con el
mismo signo (solo positivas o solo negadas). En `DPLL` se pueden hacer
verdaderos sin perder soluciones.
"""
function pure_literals(Cs::Vector{Clause})
    pos_vars = Set{Var_PL}()
    neg_vars = Set{Var_PL}()

    # pos_vars = [L.variable for C in Cs for L in C.literals if L.positive]
    # neg_vars = [L.variable for C in Cs for L in C.literals if !L.positive]
    
    for C in Cs
        for L in C.literals
            if L.positive
                push!(pos_vars, L.variable)
            else
                push!(neg_vars, L.variable)
            end
        end
    end
    
    pure_Ls = Literal[]
    vars = union(pos_vars, neg_vars)
    
    # Literales positivos puros: pos_vars - neg_vars
    # Literales negativos puros: neg_vars - pos_vars
    for var in vars
        if var in pos_vars && !(var in neg_vars)
            push!(pure_Ls, Literal(var, true))
        elseif var in neg_vars && !(var in pos_vars)
            push!(pure_Ls, Literal(var, false))
        end
    end
    
    return pure_Ls
end

# ----------- El árbol de búsqueda de DPLL (opcional) -----------
#
# DPLL es una búsqueda: cada paso (propagar un literal o probar un valor en la
# división) lleva a un nuevo conjunto de cláusulas. Si se le pasa a `DPLL` un
# nodo raíz (argumento `nodo`), el algoritmo va colgando de él un hijo por cada
# paso que da, y al terminar tenemos el árbol completo que ha recorrido.
# Si no se pasa (lo normal), no se guarda nada y DPLL funciona igual.

"""
    NodoDPLL(clausulas, paso)

Nodo del árbol de búsqueda de DPLL (lo construye `arbol_DPLL`). Campos:
- `clausulas`: las cláusulas que quedan en ese punto de la búsqueda;
- `paso`: la asignación que ha llevado hasta él, p. ej. "p = 1 (unitario)";
- `estado`: `:sat` (no quedan cláusulas), `:unsat` (hay ☐) o `:abierto`;
- `hijos`: los nodos a los que se pasa desde él.
"""
mutable struct NodoDPLL
    clausulas::Vector{Clause}   # cláusulas que quedan en este punto de la búsqueda
    paso::String                # asignación que ha llevado hasta aquí, p.ej. "p = 1 (unitario)"
    estado::Symbol              # :sat (no quedan cláusulas), :unsat (hay ☐) o :abierto
    hijos::Vector{NodoDPLL}
end

NodoDPLL(Cs::Vector{Clause}, paso::String) = NodoDPLL(Cs, paso, :abierto, NodoDPLL[])

# Si se está guardando el árbol, crea el hijo de `nodo` al que lleva `paso`
# (con las cláusulas `Cs` resultantes). Si no, no hace nada.
"""
    nuevo_hijo!(nodo, Cs, paso) -> NodoDPLL o nothing

Si se está guardando el árbol de DPLL (`nodo` no es `nothing`), crea y cuelga
de `nodo` el hijo al que lleva `paso`, con las cláusulas `Cs` resultantes, y lo
devuelve. Si no, no hace nada.
"""
function nuevo_hijo!(nodo, Cs, paso)
    if nodo === nothing
        return nothing
    end
    hijo = NodoDPLL(Cs, paso)
    push!(nodo.hijos, hijo)
    return hijo
end

# Si se está guardando el árbol, anota cómo ha terminado la rama de `nodo`
"Si se está guardando el árbol de DPLL, anota en `nodo` cómo ha terminado su rama (`:sat` o `:unsat`)."
function marcar!(nodo, estado)
    if nodo !== nothing
        nodo.estado = estado
    end
end

# Función principal del algoritmo DPLL
#    es recursiva, así que debe manejar los casos base y la propagación de
#       literales unitarios y puros.
#    `nodo` (opcional): nodo del árbol de búsqueda en el que estamos (ver arriba).

"""
    DPLL(Cs::Vector{Clause}, val = Valuation(); nodo = nothing) -> (satisfactible, valoracion)
    DPLL(f::FormulaPL)
    DPLL(fs::Vector{<:FormulaPL})

Algoritmo DPLL (Davis-Putnam-Logemann-Loveland) para decidir si una forma
clausal es SATISFACTIBLE. Es una búsqueda recursiva con vuelta atrás que, en
cada paso:
1. termina con éxito si no quedan cláusulas, o con fracaso si hay una vacía (☐);
2. propaga un literal UNITARIO (`unit_clauses`), si lo hay;
3. si no, hace verdadero un literal PURO (`pure_literals`);
4. si no, DIVIDE: prueba la primera variable libre (en orden alfabético) con
   valor 1 y, si falla, con 0.

Devuelve `(true, valoración)` con un modelo (las variables que no aparecen en
él pueden tomar cualquier valor) o `(false, Valuation())`. Con una fórmula o un
vector de fórmulas, las pasa antes a forma clausal (`to_CF`). La opción `nodo`
(un `NodoDPLL`) guarda el árbol de búsqueda; lo más cómodo es `arbol_DPLL`.
"""
function DPLL(Cs::Vector{Clause}, val::Valuation = Valuation(); nodo = nothing)
    # Caso base: si no hay cláusulas, la fórmula es satisfactible, con la valoración actual
    if isempty(Cs)
        marcar!(nodo, :sat)
        return true, val
    end

    # Si hay una cláusula vacía, la fórmula es insatisfactible. No hay valoración que la satisfaga.
    for C in Cs
        if isempty(C.literals)
            marcar!(nodo, :unsat)
            return false, Valuation()
        end
    end

    # Propagación de literales unitarios
    for L in unit_clauses(Cs)
        new_val = copy(val)
        new_val[L.variable] = L.positive
        new_Cs = apply_val(Cs, L.variable, L.positive)
        hijo = nuevo_hijo!(nodo, new_Cs, "$(L.variable) = $(L.positive ? 1 : 0) (unitario)")
        return DPLL(new_Cs, new_val; nodo = hijo)
    end

    # Eliminación de literales puros
    pure_Ls = pure_literals(Cs)
    for L in pure_Ls
        new_val = copy(val)
        new_val[L.variable] = L.positive
        new_Cs = apply_val(Cs, L.variable, L.positive)
        hijo = nuevo_hijo!(nodo, new_Cs, "$(L.variable) = $(L.positive ? 1 : 0) (puro)")
        return DPLL(new_Cs, new_val; nodo = hijo)
    end

    # Si no hay literales unitarios ni puros, procedemos a la división

    # Backtracking: elegir una variable y probar ambos valores
    vars = vars_of(Cs)
    unassigned_vars = setdiff(vars, keys(val))

    if isempty(unassigned_vars)
        marcar!(nodo, :sat)
        return true, val
    end

    # Elegir una variable no asignada: la primera en orden alfabético (así el árbol es
    #  siempre el mismo). Aquí se puede implementar una heurística más avanzada si se desea
    chosen_var = minimum(unassigned_vars)

    # Probar con valor true
    new_val_true = copy(val)
    new_val_true[chosen_var] = true
    new_Cs_true = apply_val(Cs, chosen_var, true)
    hijo_true = nuevo_hijo!(nodo, new_Cs_true, "$chosen_var = 1")
    satisfiable_true, result_val = DPLL(new_Cs_true, new_val_true; nodo = hijo_true)

    if satisfiable_true
        return true, result_val
    end

    # Probar con valor false (vuelta atrás: la rama anterior ha fracasado)
    new_val_false = copy(val)
    new_val_false[chosen_var] = false
    new_Cs_false = apply_val(Cs, chosen_var, false)
    hijo_false = nuevo_hijo!(nodo, new_Cs_false, "$chosen_var = 0")
    return DPLL(new_Cs_false, new_val_false; nodo = hijo_false)
end

"""
    arbol_DPLL(Cs) -> (raiz, satisfactible, valoracion)

Aplica DPLL a la forma clausal `Cs` (o a una fórmula, o a un vector de
fórmulas) GUARDANDO el árbol de búsqueda que recorre. Cada nodo
(`NodoDPLL`) tiene los campos `clausulas`, `paso`, `estado` e `hijos`.
"""
function arbol_DPLL(Cs::Vector{Clause})
    raiz = NodoDPLL(Cs, "")
    satisfiable, val = DPLL(Cs; nodo = raiz)
    return raiz, satisfiable, val
end

arbol_DPLL(f::FormulaPL) = arbol_DPLL(to_CF(f))
arbol_DPLL(fs::Vector{<:FormulaPL}) = arbol_DPLL(vcat([to_CF(f) for f in fs]...))

"""
    DPLL_SAT(f::FormulaPL) -> Bool

¿Es `f` satisfactible? Lo decide con `DPLL` sobre su forma clausal, en vez de
con la tabla de verdad (`SAT`). Si falla la conversión, escribe el error y
devuelve `false`.
"""
function DPLL_SAT(f::FormulaPL)
    # (sin capturar los errores: un fallo al convertir no debe parecer "insatisfactible")
    satisfiable, val = DPLL(to_CF(f))
    return satisfiable
end

# Función para resolver y obtener la asignación satisfactoria
function DPLL(f::FormulaPL)
    Cs = to_CF(f)
    satisfiable, val = DPLL(Cs)
    return satisfiable, val        
end

function DPLL(fs::Vector{<:FormulaPL})
    Cs = vcat([to_CF(f) for f in fs]...)
    satisfiable, val = DPLL(Cs)
    return satisfiable, val
end

#= Explicación de la línea clave: vcat([to_CF(f) for f in fs]...)

1. [to_CF(f) for f in fs]
    * Es una lista por comprehensión.
    * Itera sobre cada elemento f en la colección fs.
    * Para cada f, aplica la función to_CF(f) que devuelve un vector de cláusulas.
    * El resultado es un vector de vectores: [[clausulas1], [clausulas2], [clausulas3], ...]

2. Los tres puntos ... (operador splat)
    * Desempaqueta el vector de vectores.
    * Convierte [[vec1], [vec2], [vec3]] en argumentos separados: [vec1], [vec2], [vec3]

3. vcat(...)
    * Concatena verticalmente todos los vectores desempaquetados.
    * Resultado final: un solo vector plano con todas las cláusulas.
=#

# ----------- Consecuencia lógica con DPLL -----------

"""
    DPLL_LC(Γ, φ) -> Bool
    DPLL_LC(F::FormulaPL, φ::FormulaPL)

¿Es `φ` consecuencia lógica de `Γ` (un vector de fórmulas o una sola fórmula
`F`)? Por reducción al absurdo, como `LC`, pero usando `DPLL`:
Γ ⊨ φ si y solo si Γ ∪ {¬φ} es insatisfactible.
"""
function DPLL_LC(Γ::Vector{<:FormulaPL}, φ::FormulaPL)
    satisfiable, val = DPLL([Γ..., -φ])
    return !satisfiable
end

# Función auxiliar para casos simples con sintaxis más conveniente
function DPLL_LC(F::FormulaPL, φ::FormulaPL)
    return DPLL_LC([F], φ)
end

end # module

