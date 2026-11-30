#============================================================================

Logica.jl — Lógica Proposicional

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

El fichero `PL.jl` contiene el módulo `PropositionalLogic` con las estructuras
y funciones que usaremos para aplicar los algoritmos del tema de Lógica. En el
módulo hay muchas funciones auxiliares y de uso interno, y solo se exportan
las que sirven directamente para construir soluciones tal y como se presenta
en la teoría. Se aconseja consultar `PL.jl` para ver cómo se diseñan las
estructuras de datos y cómo se implementan los algoritmos del tema (es una
versión abreviada de una librería mayor de Lógica Computacional).

Para VER fórmulas, tablas y soluciones usamos la librería de visualización del
libro, `Vis.jl`.

ÍNDICE
  0. Preparación
  1. Variables, fórmulas y árbol de formación
  2. Valoraciones y tablas de verdad
  3. Modelos, tautologías, satisfactibilidad, equivalencia y consecuencia
  4. Formas normales y formas clausales
  5. El algoritmo DPLL (y su árbol de búsqueda)
  6. Problemas de argumentación
  7. Fórmulas parametrizadas: "exactamente una"
  8. Las N reinas
  9. Sudoku
 10. Coloreado de mapas
 11. El acertijo de Einstein
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/PL.jl")    # Lógica proposicional (módulo PropositionalLogic)
using .PropositionalLogic
include("../../IALib/Vis.jl")   # Visualización (carga también Plots)


#============================================================================
1. VARIABLES, FÓRMULAS Y ÁRBOL DE FORMACIÓN

Si queremos usar una VARIABLE PROPOSICIONAL debemos declararla previamente
(con las normas habituales de los nombres de Julia). Además de la declaración
directa con el tipo `Var_PL`, la función `vars` declara varias variables a la
vez y devuelve un vector que se puede asignar a variables de Julia.
============================================================================#

## ─── 1.1 Variables y fórmulas ────────────────────────────────────────────

s = Var_PL("s")             # Declaración directa
p, q, r = vars(:p, :q, :r)  # Declaración múltiple

#=
Las fórmulas se escriben con notación infija. Para las conectivas se usan
símbolos habituales en programación, relacionados con los operadores booleanos:

    `&` (conjunción, ∧)     `|` (disyunción, ∨)     `>` (implicación, →)
    `~` (doble implicación, ↔)     `!` o `-` (negación, ¬)

Observa que la fórmula se MUESTRA con los símbolos matemáticos habituales.
=#
println(And_PL(p, q))    # Forma prefija
println(p & q)           # Forma infija (la misma fórmula)

# Podemos asignar fórmulas a variables de Julia y combinarlas en otras más complejas:
f1 = p & q
f2 = p | q
f3 = p > q
f4 = p ~ q
f5 = !(p & q)
f6 = -(p & q)
f7 = f1 & -f2 > f3 | (f4 & f5)

#=
CUIDADO con la precedencia: Julia aplica sus propias reglas a `&`, `|`, `>`...
(por ejemplo, `>` liga MENOS que `&` y `|`). Si dudas, pon paréntesis y mira
cómo se muestra la fórmula, o mejor aún, dibuja su árbol de formación.
=#
println(f7)

## ─── 1.2 El árbol de formación ───────────────────────────────────────────

#=
Toda fórmula se construye a partir de sus SUBFÓRMULAS INMEDIATAS aplicando una
conectiva: ¬φ tiene una (φ) y φ ∘ ψ tiene dos (φ y ψ). Repitiendo el proceso
llegamos a las variables: es el ÁRBOL DE FORMACIÓN de la fórmula.

La librería lo muestra en texto (`formation_tree`) y da los dos ingredientes
para dibujarlo con `dibujar_arbol(raiz, hijos; etiqueta)`:
  - hijos    = `subformulas_inmediatas`
  - etiqueta = `conectiva_principal` (la conectiva, o la variable en las hojas)
=#
formation_tree(f7)

dibujar_arbol(f7, subformulas_inmediatas; etiqueta = conectiva_principal,
              max_profundidad = 20, titulo = "Árbol de formación de f7")

## ─── 1.3 Subfórmulas ─────────────────────────────────────────────────────

# Cada nodo del árbol es una subfórmula (las repetidas aparecen una sola vez)
subformulas(f7)


#============================================================================
2. VALORACIONES Y TABLAS DE VERDAD

Una valoración asigna un valor de verdad a cada variable proposicional. Se
representa con un diccionario:

    const Valuation = Dict{Var_PL, Bool}
============================================================================#

## ─── 2.1 Evaluar una fórmula ─────────────────────────────────────────────

val1 = Valuation(p => true, q => false, r => true)  # También: Valuation(p => 1, q => 0, r => 1)

# `evaluate(f, val)` evalúa la fórmula; además, como en la teoría, una valoración
# se puede usar como una FUNCIÓN que se aplica a las fórmulas:
println(evaluate(f1, val1))     # Usando evaluate
println(val1(f1))               # Usando la valoración como función
println(val1(f2), "  ", val1(f3))

## ─── 2.2 La evaluación, sobre el árbol de formación ──────────────────────

#=
El valor de una fórmula se calcula de ABAJO ARRIBA en su árbol de formación:
primero las variables (las da la valoración) y después cada conectiva a partir
de los valores de sus hijos. Coloreamos cada subfórmula según su valor bajo
`val1`: verde = verdadera (1), rojo = falsa (0).
=#
color_verdad(g) = val1(g) ? :palegreen : :lightsalmon

dibujar_arbol(f7, subformulas_inmediatas; etiqueta = conectiva_principal,
              color = color_verdad, max_profundidad = 20,
              titulo = "f7 bajo $(val1)   (verde = 1, rojo = 0)")

## ─── 2.3 Tablas de verdad ────────────────────────────────────────────────

# `truth_table` imprime la tabla de verdad de una fórmula o de un conjunto de fórmulas:
truth_table(f7)
truth_table([p > q, q > r, p > r])

## ─── 2.4 La tabla de verdad, dibujada ────────────────────────────────────

#=
`tabla_verdad` devuelve la misma tabla como datos (cabecera y matriz de
valores), y `dibujar_tablero` la convierte en una figura: cada fila es una
valoración, y las casillas se colorean según su valor.
=#
function dibujar_tabla_verdad(fs; titulo = "Tabla de verdad")
    cabecera, T = tabla_verdad(fs)
    M = vcat(permutedims(cabecera), Int.(T))     # la primera fila, los nombres
    color(v) = v isa AbstractString ? :gray90 : (v == 1 ? :palegreen : :lightsalmon)
    return dibujar_tablero(M; color = color, titulo = titulo, tam_texto = 9,
                           ancho = 90 * length(cabecera))
end

dibujar_tabla_verdad([p > q, q > r, p > r])

#=
Cuando las dos primeras fórmulas son verdaderas (sus casillas en verde), ¿lo
es también la tercera? Eso es lo que significa que p → r sea CONSECUENCIA
LÓGICA de {p → q, q → r} (lo comprobaremos en la sección 3).
=#


#============================================================================
3. MODELOS, TAUTOLOGÍAS, SATISFACTIBILIDAD, EQUIVALENCIA Y CONSECUENCIA
============================================================================#

## ─── 3.1 Modelos ─────────────────────────────────────────────────────────

# `models` devuelve las valoraciones que hacen verdadera una fórmula
models(f2)

## ─── 3.2 Tautología, contradicción y satisfactibilidad ───────────────────

f_taut = p | -p
f_cont = p & -p
f_sat  = p & q

for f in [f_taut, f_cont, f_sat]
    println("Fórmula: $f")
    truth_table(f)
    println("  ¿Es tautología? $(TAUT(f))")
    println("  ¿Es contradicción? $(UNSAT(f))")
    println("  ¿Es satisfactible? $(SAT(f))")
    println("  Modelos: ", models(f))
    println()
end

## ─── 3.3 Equivalencia y consecuencia lógica ──────────────────────────────

# ¿Son equivalentes dos fórmulas? (Leyes de De Morgan)
g1 = !(p & q)
g2 = -p | -q
println("¿Son equivalentes '$(g1)' y '$(g2)'? $(EQUIV(g1, g2))")

# ¿Es una fórmula consecuencia lógica de un conjunto de fórmulas?
Γ = [p > q, p]
φ = q
println("¿Se sigue '$φ' de las premisas $Γ? $(LC(Γ, φ))")

Γ = [p > q, q > r]
println("¿Se sigue 'p → r' de $Γ? $(LC(Γ, p > r))")
println("¿Se sigue 'q' de $Γ? $(LC(Γ, q))")

## ─── 3.4 Conjunción y disyunción de un conjunto de fórmulas ──────────────

#=
Los operadores `⋀` (\bigwedge) y `⋁` (\bigvee) construyen la conjunción y la
disyunción de un conjunto de fórmulas. Con ellos podemos comprobar la
consecuencia lógica con la tabla de verdad o con TAUT:

    Γ ⊨ φ   ⟺   ⋀Γ → φ es tautología
=#
println(⋀([p > q, p, q]))
println(⋁([p > q, p, q]))

Γ = [p > q, p]
φ = q
truth_table(⋀(Γ) > φ)
TAUT(⋀(Γ) > φ)


#============================================================================
4. FORMAS NORMALES Y FORMAS CLAUSALES

Funciones para obtener fórmulas equivalentes en forma normal:
   * Forma Normal Conjuntiva (FNC):  `to_CNF`
   * Forma Normal Disyuntiva (FND):  `to_DNF`
   * Forma Clausal (FC), eliminando las cláusulas que son tautologías: `to_CF`
============================================================================#

## ─── 4.1 FNC y FND ───────────────────────────────────────────────────────

f7 = (p > q) & (q > r)
println("Fórmula original: $f7")
println("FNC: $(to_CNF(f7))")
println("FND: $(to_DNF(f7))")

## ─── 4.2 La FNC, en árbol ────────────────────────────────────────────────

#=
En el árbol de una FNC se ve su estructura: arriba solo hay ∧, debajo solo ∨,
y las negaciones únicamente justo encima de las variables.
=#
dibujar_arbol(to_CNF(f7), subformulas_inmediatas; etiqueta = conectiva_principal,
              max_profundidad = 20, titulo = "FNC de $(f7)")

## ─── 4.3 Forma clausal ───────────────────────────────────────────────────

f8 = (p ~ q) ~ (q | p)
println("Fórmula original: $f8")
println("Forma clausal:")
Cl = to_CF(f8)


#============================================================================
5. EL ALGORITMO DPLL

DPLL trabaja sobre formas clausales. `DPLL` aplicada a una forma clausal (un
vector de cláusulas) devuelve un par:

    (true, val):   si es satisfactible, donde val es una valoración que la hace cierta,
    (false, ∅):    si no es satisfactible (la valoración vacía).

IMPORTANTE: esta implementación no recorre todas las ramas, sino que PARA en
la primera rama satisfactible (y devuelve el modelo asociado). Las variables
que no aparecen en el modelo pueden tomar cualquier valor.
============================================================================#

## ─── 5.1 DPLL sobre una forma clausal ────────────────────────────────────

f8 = (p ~ q) ~ (q | p)
Cl = to_CF(f8)
DPLL(Cl)

## ─── 5.2 DPLL sobre fórmulas ─────────────────────────────────────────────

#=
Gracias al DESPACHO MÚLTIPLE de Julia, `DPLL` también acepta una fórmula
(primero la pasa a forma clausal) o un conjunto de fórmulas (pasa cada una a
forma clausal y une todas las cláusulas).
=#
println(DPLL(f8))          # Es lo mismo que: DPLL(to_CF(f8))
println(DPLL([f7, f8]))    # Es lo mismo que: DPLL(vcat(to_CF(f7), to_CF(f8)))

## ─── 5.3 Consecuencia lógica con DPLL ────────────────────────────────────

#=
Para ver si φ es consecuencia lógica de Γ, podemos usar DPLL con la entrada
correcta (y la interpretación correcta de su respuesta), o la función de
conveniencia `DPLL_LC(Γ, φ)`, que devuelve true si Γ ⊨ φ.
=#
Γ = [
    p > q,          # p → q
    q > r,          # q → r
    p               # p
]
φ = r               # Por tanto, r

# Las siguientes comprobaciones son equivalentes:
println(DPLL(-(⋀(Γ) > φ)))     # ¿Es tautología ⋀Γ → φ?  =  ¿Es insatisfactible ¬(⋀Γ → φ)?
println(DPLL(⋀([Γ..., -φ])))   # ¿Es insatisfactible ⋀(Γ ∪ {¬φ})?
println(DPLL([Γ..., -φ]))      # ¿Es insatisfactible Γ ∪ {¬φ}?
println(DPLL_LC(Γ, φ))         # ¿Es φ consecuencia lógica de Γ? (forma abreviada de lo anterior)

# Hay varios métodos para ver si una fórmula es SAT, TAUT, si hay consecuencia
# lógica... (DPLL, la definición directa, tablas de verdad...). Todos son
# correctos, pero DPLL es, en general, mucho más eficiente.

## ─── 5.4 El árbol de búsqueda de DPLL ────────────────────────────────────

#=
DPLL es una BÚSQUEDA: en cada paso simplifica las cláusulas con un literal
unitario o puro (una sola rama) o, si no hay, elige una variable y prueba sus
dos valores (dos ramas, con vuelta atrás si la primera fracasa).

Para VER ese árbol, PL.jl tiene `arbol_DPLL(Cs)`: ejecuta la misma función
`DPLL`, pero pidiéndole que guarde cada paso que da como un nodo del árbol
(`NodoDPLL`). Devuelve `(raiz, satisfactible, valoracion)`. Cada nodo tiene:
  - `clausulas`: las cláusulas que quedan en ese punto,
  - `paso`: la asignación que ha llevado hasta él,
  - `estado`: :sat (no quedan cláusulas), :unsat (hay una cláusula vacía ☐) o :abierto,
  - `hijos`: los nodos siguientes (2 si hubo división y la primera rama fracasó).
=#
raiz, sat, val = arbol_DPLL(f8)
println("Satisfactible: $sat, con $val")
println("Primer paso: ", raiz.hijos[1].paso)

## ─── 5.5 Dibujar el árbol ────────────────────────────────────────────────

# Para dibujarlo: en cada nodo, las cláusulas que quedan (una por línea)
function etiqueta_DPLL(nodo)
    nodo.estado == :sat   && return "SAT"
    nodo.estado == :unsat && return "☐\nUNSAT"
    if length(nodo.clausulas) > 5
        return "$(length(nodo.clausulas)) cláusulas"
    end
    return join(string.(nodo.clausulas), "\n")
end
color_DPLL(nodo) = nodo.estado == :sat ? :palegreen : (nodo.estado == :unsat ? :lightsalmon : :aliceblue)

function dibujar_DPLL(Cs; titulo = "Árbol de DPLL")
    raiz, sat, _ = arbol_DPLL(Cs)
    figura = dibujar_arbol(raiz, n -> n.hijos; etiqueta = etiqueta_DPLL, color = color_DPLL,
                           etiqueta_arista = (padre, hijo) -> hijo.paso,
                           max_profundidad = 30, tam_texto = 8,
                           titulo = "$titulo: $(sat ? "satisfactible" : "insatisfactible")")
    # Detalle técnico: damos más alto a cada nivel para que las cajas (de tamaño
    # fijo en píxeles) no tapen el texto de las aristas
    niveles(n) = 1 + maximum(niveles.(n.hijos); init = 0)
    hojas(n) = isempty(n.hijos) ? 1 : sum(hojas.(n.hijos))
    plot!(figura, size = (max(420, 220 * hojas(raiz)), 150 * niveles(raiz) + 60))
    return figura
end

## ─── 5.6 Un caso con vuelta atrás ────────────────────────────────────────

# Las 4 cláusulas posibles con p y q: no hay literales unitarios ni puros, así
# que DPLL tiene que dividir... y las dos ramas acaban en la cláusula vacía.
dibujar_DPLL(to_CF((p | q) & (p | -q) & (-p | q) & (-p | -q)))

## ─── 5.7 Consecuencia lógica: solo propagación ───────────────────────────

# Γ ∪ {¬φ} del apartado 5.3: los literales unitarios bastan para llegar a ☐
dibujar_DPLL(vcat([to_CF(g) for g in [Γ..., -φ]]...); titulo = "Γ ∪ {¬r}")

## ─── 5.8 Una fórmula satisfactible ───────────────────────────────────────

dibujar_DPLL(to_CF(f8); titulo = "$(f8)")


#============================================================================
6. PROBLEMAS DE ARGUMENTACIÓN

Formaliza en Lógica Proposicional, y comprueba la validez, de la siguiente
argumentación:

    Si continúa la investigación, surgirán nuevas evidencias. Si surgen nuevas
    evidencias, entonces varios dirigentes se verán implicados. Si varios
    dirigentes están implicados, los periódicos dejarán de hablar del caso. Si
    la continuación de la investigación implica que los periódicos dejen de
    hablar del caso, entonces, el surgimiento de nuevas evidencias implica que
    la investigación continúa. La investigación no continúa. Por tanto, no
    surgirán nuevas evidencias.

Variables:  p : Continúa la investigación      q : Surgen nuevas evidencias
            r : Varios dirigentes implicados   s : Los periódicos dejan de hablar del caso

Premisas: { p → q , q → r , r → s , (p → s) → (q → p) , ¬p }      Conclusión: ¬q

    ¿ { p → q , q → r , r → s , (p → s) → (q → p) , ¬p } ⊨ ¬q ?

Lo implementamos con nombres de variables más representativos.
============================================================================#

## ─── 6.1 Formalización y comprobación ────────────────────────────────────

continua_investigacion, surgen_nuevas_evidencias, varios_dirigentes_implicados, periodicos_dejan_de_hablar =
    vars(:continua_investigacion, :surgen_nuevas_evidencias, :varios_dirigentes_implicados,
         :periodicos_dejan_de_hablar)

premisas = [
    continua_investigacion > surgen_nuevas_evidencias,
    surgen_nuevas_evidencias > varios_dirigentes_implicados,
    varios_dirigentes_implicados > periodicos_dejan_de_hablar,
    (continua_investigacion > periodicos_dejan_de_hablar) > (surgen_nuevas_evidencias > continua_investigacion),
    !continua_investigacion
]

conclusion = -surgen_nuevas_evidencias

println("=== Análisis de validez del argumento ===")
is_valid = DPLL_LC(premisas, conclusion)
println("¿Es el argumento válido? $is_valid")

# En los ejercicios propuestos del libro hay otros problemas de
# argumentación que, por su tamaño, puedes hacer a mano y comprobar con la librería.


#============================================================================
7. FÓRMULAS PARAMETRIZADAS: "EXACTAMENTE UNA"

En los siguientes problemas el número de variables depende de la instancia,
así que no se pueden declarar a mano: usaremos bucles y estructuras de Julia
(arrays, diccionarios...) para crear las variables y las fórmulas.

Los problemas pocas veces se describen completamente: parte de sus restricciones
se basan en un conocimiento no explícito (el "marco" o "contexto" del problema)
que también hay que representar formalmente.

Pasos que seguiremos en cada problema:
   1. Definir las variables proposicionales (normalmente, en una colección).
   2. Definir las fórmulas que representan las restricciones y el marco.
   3. Usar DPLL para ver si la conjunción de todas ellas es satisfactible.
   4. Interpretar la solución obtenida (si la hay).
   5. Visualizar la solución.
   6. Probar con varias instancias del problema.

Comenzamos con una función que expresa "exactamente una" (∃_{=1}): recibe un
conjunto de variables y devuelve la fórmula que es cierta cuando exactamente
una de ellas lo es:

 ∃_{=1}(v_1,...,v_n) = ∃_{≥1}(v_1,...,v_n)  ∧  ∃_{≤1}(v_1,...,v_n)
                     = (⋁_{i} v_i)  ∧  (⋀_{i<j} ¬(v_i ∧ v_j))

Por ejemplo: ∃_{=1}(v1,v2,v3) = (v1 ∨ v2 ∨ v3) ∧ ¬(v1 ∧ v2) ∧ ¬(v1 ∧ v3) ∧ ¬(v2 ∧ v3)
============================================================================#

## ─── 7.1 La función Ex1 ──────────────────────────────────────────────────

function Ex1(vps::Vector{Var_PL})
    if length(vps) == 0
        error("No se puede crear restricción exactamente_una con lista vacía")
    elseif length(vps) == 1
        return vps[1]
    end

    # Al menos una
    al_menos_una = ⋁(vps)

    # A lo sumo una: para cada par de variables vi, vj ∈ vps, se debe verificar ¬(vi ∧ vj)
    a_lo_sumo_una = ⋀([-(vps[i] & vps[j]) for i in 1:length(vps) for j in (i+1):length(vps)])
    return al_menos_una & a_lo_sumo_una
end

v1, v2, v3 = vars(:v1, :v2, :v3)
println(Ex1([v1, v2, v3]))
models(Ex1([v1, v2, v3]))         # exactamente 3 modelos: uno por variable


#============================================================================
8. LAS N REINAS

Matriz de variables r(i,j) con la interpretación:

                r(i,j) = 1  ⟺  hay una reina en la casilla (i,j)

Restricciones:
   * Exactamente una reina por fila:      ⋀_{i} ∃_{=1}(r_{i,j})_{j=1..n}
   * Exactamente una reina por columna:   ⋀_{j} ∃_{=1}(r_{i,j})_{i=1..n}
   * A lo sumo una reina por diagonal principal:  ⋀_{k} ∃_{≤1}(D¹_k)
   * A lo sumo una reina por diagonal secundaria: ⋀_{k} ∃_{≤1}(D²_k)
     (D¹_k y D²_k son los conjuntos de casillas de cada diagonal)
============================================================================#

## ─── 8.1 Las fórmulas ────────────────────────────────────────────────────

function formula_n_reinas(n::Int, r)
    # Restricción 1: Exactamente una reina por fila
    Fila(i) = Ex1([r[i, j] for j in 1:n])
    Filas = [Fila(i) for i in 1:n]

    # Restricción 2: Exactamente una reina por columna
    Columna(j) = Ex1([r[i, j] for i in 1:n])
    Columnas = [Columna(j) for j in 1:n]

    # Restricción 3: A lo sumo una reina por diagonal principal (↘): col - fila = k
    Diags1 = FormulaPL[]
    for k in -(n-2):(n-2)
        D = [r[fila, col] for fila in 1:n, col in 1:n if col - fila == k]
        push!(Diags1, ⋀([!(D[i] & D[j]) for i in 1:length(D) for j in (i+1):length(D)]))
    end

    # Restricción 4: A lo sumo una reina por diagonal secundaria (↙): fila + col = k
    Diags2 = FormulaPL[]
    for k in 3:(2n-1)
        D = [r[fila, col] for fila in 1:n, col in 1:n if fila + col == k]
        push!(Diags2, ⋀([!(D[i] & D[j]) for i in 1:length(D) for j in (i+1):length(D)]))
    end

    return vcat(Filas, Columnas, Diags1, Diags2)
end

# Variables r(i,j) de un tablero n×n
function variables_reinas(n)
    r = Matrix{Var_PL}(undef, n, n)
    for i in 1:n, j in 1:n
        r[i, j] = Var_PL("r($i,$j)")
    end
    return r
end

# Probamos con N = 4
r4 = variables_reinas(4)
sat4, sol4 = DPLL(formula_n_reinas(4, r4))

## ─── 8.2 Interpretar y dibujar la solución ───────────────────────────────

#=
La solución es una valoración. Para dibujarla con `dibujar_reinas`, la
traducimos a la representación habitual: `filas[c]` = fila de la reina de la
columna c. (Una variable que no aparece en la valoración puede tomar cualquier
valor: con `get(..., false)` la tomamos como falsa.)
=#
function filas_reinas(sol, r)
    n = size(r, 1)
    filas = zeros(Int, n)
    for i in 1:n, j in 1:n
        if get(sol, r[i, j], false)
            filas[j] = i
        end
    end
    return filas
end

dibujar_reinas(filas_reinas(sol4, r4); titulo = "4 reinas con DPLL")

## ─── 8.3 Otras instancias ────────────────────────────────────────────────

function resolver_n_reinas(n::Int)
    r = variables_reinas(n)
    sat, sol = DPLL(formula_n_reinas(n, r))
    if !sat
        println("No hay solución para $n reinas.")
        return nothing
    end
    return dibujar_reinas(filas_reinas(sol, r); titulo = "$n reinas con DPLL")
end

resolver_n_reinas(3)      # no tiene solución
resolver_n_reinas(10)


#============================================================================
9. SUDOKU

Variables S(i,j,k) con la interpretación:

            S(i,j,k) = 1  ⟺  en la casilla (i,j) está el número k

Restricciones:
   * Exactamente un número en cada casilla:       ⋀_{i,j} ∃_{=1}({S(i,j,k)}_{k=1..9})
   * Cada número, exactamente una vez por fila:   ⋀_{i,k} ∃_{=1}({S(i,j,k)}_{j=1..9})
   * Cada número, exactamente una vez por columna: ⋀_{j,k} ∃_{=1}({S(i,j,k)}_{i=1..9})
   * Cada número, exactamente una vez por bloque 3×3
   * Además, las casillas que vienen ya rellenas.
============================================================================#

## ─── 9.1 Las fórmulas ────────────────────────────────────────────────────

function formula_sudoku(S, Rellenas::Vector{Tuple{Int, Int, Int}} = Tuple{Int, Int, Int}[])
    # Exactamente un número por celda
    celda(i, j) = Ex1([S[i, j, k] for k in 1:9])
    Celdas = [celda(i, j) for i in 1:9 for j in 1:9]

    # Exactamente una ocurrencia de cada número por fila
    Fila(i, k) = Ex1([S[i, j, k] for j in 1:9])
    Filas = [Fila(i, k) for i in 1:9 for k in 1:9]

    # Exactamente una ocurrencia de cada número por columna
    Columna(j, k) = Ex1([S[i, j, k] for i in 1:9])
    Columnas = [Columna(j, k) for j in 1:9 for k in 1:9]

    # Exactamente una ocurrencia de cada número por bloque (esquina superior izquierda en (i, j))
    Bloque(i, j, k) = Ex1([S[i + bi, j + bj, k] for bi in 0:2 for bj in 0:2])
    Bloques = [Bloque(i, j, k) for i in [1, 4, 7] for j in [1, 4, 7] for k in 1:9]

    # Casillas ya rellenas: (i, j, k) significa "en (i, j) está k"
    Pistas = [S[i, j, k] for (i, j, k) in Rellenas]

    return vcat(Celdas, Filas, Columnas, Bloques, Pistas)
end

# Traduce la valoración solución a una matriz 9×9 de números
function tablero_sudoku(sol, S)
    tablero = zeros(Int, 9, 9)
    for i in 1:9, j in 1:9, k in 1:9
        if get(sol, S[i, j, k], false)
            tablero[i, j] = k
        end
    end
    return tablero
end

## ─── 9.2 Resolver y dibujar ──────────────────────────────────────────────

S = Array{Var_PL}(undef, 9, 9, 9)
for i in 1:9, j in 1:9, k in 1:9
    S[i, j, k] = Var_PL("S($i,$j,$k)")
end

# Pistas: la primera fila es 1 2 3 4 5 6 7 8 9
pistas = [(1, j, j) for j in 1:9]
sat_sudoku, sol_sudoku = DPLL(formula_sudoku(S, pistas))

inicial = zeros(Int, 9, 9)
for (i, j, k) in pistas
    inicial[i, j] = k
end
dibujar_sudoku(tablero_sudoku(sol_sudoku, S); inicial = inicial,
               titulo = "Sudoku resuelto con DPLL (en azul, lo deducido)")


#============================================================================
10. COLOREADO DE MAPAS

Un conjunto de países P, los pares de países que comparten frontera F, y K
colores (numerados 1..K). Variables C(p,c): "el país p tiene el color c".
Restricciones:
   * Cada país tiene exactamente un color:  ⋀_{p ∈ P} ∃_{=1}({C(p,c)}_{c=1..K})
   * Países con frontera, colores distintos: ⋀_{(p1,p2) ∈ F} ⋀_{c} ¬(C(p1,c) ∧ C(p2,c))
============================================================================#

## ─── 10.1 Fórmulas y resolución ──────────────────────────────────────────

function formula_coloreado_mapas(C, paises::Vector{String}, fronteras::Vector{Tuple{String, String}},
                                 num_colores::Int = 4)
    # Restricción 1: Cada país debe tener exactamente un color
    pais_color(pais) = Ex1([C[(pais, color)] for color in 1:num_colores])
    Colores_Paises = [pais_color(pais) for pais in paises]

    # Restricción 2: Países que comparten frontera no pueden tener el mismo color
    Fronteras = [!(C[(p1, c)] & C[(p2, c)]) for (p1, p2) in fronteras for c in 1:num_colores]

    return vcat(Colores_Paises, Fronteras)
end

const NOMBRES_COLORES = ["Rojo", "Azul", "Verde", "Amarillo", "Naranja", "Violeta", "Rosa", "Marrón"]

# Devuelve el coloreado (Dict país => nombre del color) o `nothing` si no existe
function colorear_mapa(paises::Vector{String}, fronteras::Vector{Tuple{String, String}},
                       num_colores::Int = 4)
    # Variables C(país, color)
    C = Dict{Tuple{String, Int}, Var_PL}()
    for pais in paises, color in 1:num_colores
        C[(pais, color)] = Var_PL("C($pais,$color)")
    end
    sat, sol = DPLL(formula_coloreado_mapas(C, paises, fronteras, num_colores))
    if !sat
        println("No hay coloreado de $(length(paises)) países con $num_colores colores.")
        return nothing
    end
    coloreado = Dict{String, String}()
    for pais in paises, c in 1:num_colores
        if get(sol, C[(pais, c)], false)
            coloreado[pais] = NOMBRES_COLORES[c]
        end
    end
    return coloreado
end

# Para dibujarlo: el mapa como grafo (país => países vecinos)
function grafo_fronteras(paises, fronteras)
    G = Dict(p => String[] for p in paises)
    for (a, b) in fronteras
        push!(G[a], b)
        push!(G[b], a)
    end
    return G
end

## ─── 10.2 Un mapa sencillo ───────────────────────────────────────────────

paises_simple = ["España", "Francia", "Italia", "Alemania"]
fronteras_simple = [("España", "Francia"), ("Francia", "Italia"),
                    ("Francia", "Alemania"), ("Italia", "Alemania")]
col_simple = colorear_mapa(paises_simple, fronteras_simple, 3)
dibujar_grafo(grafo_fronteras(paises_simple, fronteras_simple); colores = col_simple,
              titulo = "Mapa sencillo con 3 colores")

## ─── 10.3 Grafo completo K5: necesita 5 colores ──────────────────────────

paises_k5 = ["A", "B", "C", "D", "E"]
fronteras_k5 = [(paises_k5[i], paises_k5[j]) for i in 1:5 for j in (i+1):5]
colorear_mapa(paises_k5, fronteras_k5, 4)              # imposible
col_k5 = colorear_mapa(paises_k5, fronteras_k5, 5)
dibujar_grafo(grafo_fronteras(paises_k5, fronteras_k5); colores = col_k5,
              titulo = "K5 con 5 colores")

## ─── 10.4 Algunos países europeos reales ─────────────────────────────────

paises_europa = ["España", "Francia", "Alemania", "Italia", "Suiza", "Austria", "Bélgica"]
fronteras_europa = [
    ("España", "Francia"),
    ("Francia", "Alemania"), ("Francia", "Italia"), ("Francia", "Suiza"), ("Francia", "Bélgica"),
    ("Alemania", "Austria"), ("Alemania", "Suiza"), ("Alemania", "Bélgica"),
    ("Italia", "Suiza"), ("Italia", "Austria"),
    ("Suiza", "Austria")
]
col_europa = colorear_mapa(paises_europa, fronteras_europa, 4)

# Situamos cada país (aproximadamente) en su posición del mapa: (longitud, latitud)
posiciones = Dict("España" => (-3.7, 40.4), "Francia" => (2.3, 46.6), "Alemania" => (10.4, 51.1),
                  "Italia" => (12.5, 42.8), "Suiza" => (8.2, 46.8), "Austria" => (14.5, 47.5),
                  "Bélgica" => (4.5, 50.6))
dibujar_grafo(grafo_fronteras(paises_europa, fronteras_europa), posiciones;
              colores = col_europa, titulo = "Europa occidental con 4 colores")


#============================================================================
11. EL ACERTIJO DE EINSTEIN

El famoso acertijo de Einstein (o "Zebra Puzzle"): hay 5 casas en fila, cada
una con características diferentes, pero no nos dicen cuál corresponde a cada casa:
 - Nacionalidades: Británico, Sueco, Danés, Noruego, Alemán
 - Colores: Rojo, Verde, Amarillo, Azul, Blanco
 - Mascotas: Perro, Pájaro, Gato, Caballo, Pez (Pez Cebra, de ahí el nombre)
 - Bebidas: Té, Café, Leche, Cerveza, Agua
 - Cigarrillos: Pall Mall, Dunhill, Blend, Blue Master, Prince

Pero sí nos dan relaciones y restricciones:
  1. El británico vive en la casa roja
  2. El sueco tiene un perro
  3. El danés bebe té
  4. La casa verde está inmediatamente a la izquierda de la casa blanca
  5. El dueño de la casa verde bebe café
  6. La persona que fuma Pall Mall tiene un pájaro
  7. El dueño de la casa amarilla fuma Dunhill
  8. El hombre en la casa del medio bebe leche
  9. El noruego vive en la primera casa
 10. El hombre que fuma Blend vive al lado del que tiene un gato
 11. El hombre que tiene un caballo vive al lado del que fuma Dunhill
 12. El hombre que fuma Blue Master bebe cerveza
 13. El alemán fuma Prince
 14. El noruego vive al lado de la casa azul
 15. El hombre que fuma Blend vive al lado del que bebe agua

El objetivo es indicar qué características tiene cada casa.
============================================================================#

## ─── 11.1 Variables y fórmulas ───────────────────────────────────────────

const NACIONALIDADES = ["Britanico", "Sueco", "Danes", "Noruego", "Aleman"]
const COLORES_CASA   = ["Rojo", "Verde", "Amarillo", "Azul", "Blanco"]
const MASCOTAS       = ["Perro", "Pajaro", "Gato", "Caballo", "Pez"]
const BEBIDAS        = ["Te", "Cafe", "Leche", "Cerveza", "Agua"]
const CIGARRILLOS    = ["PallMall", "Dunhill", "Blend", "BlueMaster", "Prince"]

function formula_acertijo_einstein()
    # Variables: X(casa, caracteristica) - la casa tiene esa característica
    N = Dict{Tuple{Int, String}, Var_PL}()  # Nacionalidades
    C = Dict{Tuple{Int, String}, Var_PL}()  # Colores
    M = Dict{Tuple{Int, String}, Var_PL}()  # Mascotas
    B = Dict{Tuple{Int, String}, Var_PL}()  # Bebidas
    S = Dict{Tuple{Int, String}, Var_PL}()  # Cigarrillos (Smoking)

    for casa in 1:5
        for nac in NACIONALIDADES
            N[(casa, nac)] = Var_PL("N($casa,$nac)")
        end
        for col in COLORES_CASA
            C[(casa, col)] = Var_PL("C($casa,$col)")
        end
        for mas in MASCOTAS
            M[(casa, mas)] = Var_PL("M($casa,$mas)")
        end
        for beb in BEBIDAS
            B[(casa, beb)] = Var_PL("B($casa,$beb)")
        end
        for cig in CIGARRILLOS
            S[(casa, cig)] = Var_PL("S($casa,$cig)")
        end
    end

    # RESTRICCIONES BÁSICAS (el "marco" del problema):
    # Cada casa tiene exactamente una nacionalidad, color, mascota, bebida y cigarrillo
    Basicas = vcat([Ex1([N[(casa, nac)] for nac in NACIONALIDADES]) for casa in 1:5],
                   [Ex1([C[(casa, col)] for col in COLORES_CASA]) for casa in 1:5],
                   [Ex1([M[(casa, mas)] for mas in MASCOTAS]) for casa in 1:5],
                   [Ex1([B[(casa, beb)] for beb in BEBIDAS]) for casa in 1:5],
                   [Ex1([S[(casa, cig)] for cig in CIGARRILLOS]) for casa in 1:5])

    # Cada característica aparece en exactamente una casa
    Caracteristicas = vcat([Ex1([N[(casa, nac)] for casa in 1:5]) for nac in NACIONALIDADES],
                           [Ex1([C[(casa, col)] for casa in 1:5]) for col in COLORES_CASA],
                           [Ex1([M[(casa, mas)] for casa in 1:5]) for mas in MASCOTAS],
                           [Ex1([B[(casa, beb)] for casa in 1:5]) for beb in BEBIDAS],
                           [Ex1([S[(casa, cig)] for casa in 1:5]) for cig in CIGARRILLOS])

    # "La casa de al lado de `casa`" tiene la característica X: ⋁ de los vecinos
    al_lado(X, casa, valor) = ⋁(FormulaPL[X[(c, valor)] for c in (casa-1, casa+1) if 1 <= c <= 5])

    # RESTRICCIONES DEL ACERTIJO
    rest = Vector{Vector{FormulaPL}}(undef, 15)
    rest[1]  = [N[(casa, "Britanico")] ~ C[(casa, "Rojo")] for casa in 1:5]
    rest[2]  = [N[(casa, "Sueco")] ~ M[(casa, "Perro")] for casa in 1:5]
    rest[3]  = [N[(casa, "Danes")] ~ B[(casa, "Te")] for casa in 1:5]
    rest[4]  = vcat([C[(casa, "Verde")] > C[(casa+1, "Blanco")] for casa in 1:4],
                    [!C[(1, "Blanco")]],     # la casa blanca no puede ser la 1
                    [!C[(5, "Verde")]])      # la casa verde no puede ser la 5
    rest[5]  = [C[(casa, "Verde")] ~ B[(casa, "Cafe")] for casa in 1:5]
    rest[6]  = [S[(casa, "PallMall")] ~ M[(casa, "Pajaro")] for casa in 1:5]
    rest[7]  = [C[(casa, "Amarillo")] ~ S[(casa, "Dunhill")] for casa in 1:5]
    rest[8]  = [B[(3, "Leche")]]             # la casa del medio es la 3
    rest[9]  = [N[(1, "Noruego")]]
    rest[10] = [S[(casa, "Blend")] > al_lado(M, casa, "Gato") for casa in 1:5]
    rest[11] = [M[(casa, "Caballo")] > al_lado(S, casa, "Dunhill") for casa in 1:5]
    rest[12] = [S[(casa, "BlueMaster")] ~ B[(casa, "Cerveza")] for casa in 1:5]
    rest[13] = [N[(casa, "Aleman")] ~ S[(casa, "Prince")] for casa in 1:5]
    rest[14] = [N[(casa, "Noruego")] > al_lado(C, casa, "Azul") for casa in 1:5]
    rest[15] = [S[(casa, "Blend")] > al_lado(B, casa, "Agua") for casa in 1:5]

    Acertijo = vcat(rest...)
    return vcat(Basicas, Caracteristicas, Acertijo)
end

## ─── 11.2 Resolver ───────────────────────────────────────────────────────

formulas_einstein = formula_acertijo_einstein()
clausulas_einstein = vcat([to_CF(f) for f in formulas_einstein]...)
println("Variables:  ", length(reduce(union, map(vars_of, formulas_einstein))))
println("Fórmulas:   ", length(formulas_einstein))
println("Cláusulas:  ", length(clausulas_einstein))
sat_einstein, sol_einstein = DPLL(clausulas_einstein)
println("¿Satisfactible? ", sat_einstein)

## ─── 11.3 Interpretar y dibujar la solución ──────────────────────────────

#=
Construimos una tabla: una fila por tipo de característica y una columna por
casa. La fila de los colores se pinta con el color de cada casa, y se resalta
la casilla del pez (la respuesta del acertijo).
=#
function tabla_einstein(sol)
    categorias = ["Nacionalidad" => ('N', NACIONALIDADES), "Color" => ('C', COLORES_CASA),
                  "Mascota" => ('M', MASCOTAS), "Bebida" => ('B', BEBIDAS),
                  "Cigarrillo" => ('S', CIGARRILLOS)]
    T = Matrix{Any}(fill("?", 6, 6))         # "?" si alguna casilla quedara sin valor
    T[1, 1] = ""
    for casa in 1:5
        T[1, casa+1] = "Casa $casa"
    end
    for (fila, (nombre, (letra, valores))) in enumerate(categorias)
        T[fila+1, 1] = nombre
        for casa in 1:5, v in valores
            if get(sol, Var_PL("$letra($casa,$v)"), false)
                T[fila+1, casa+1] = v
            end
        end
    end
    return T
end

T_einstein = tabla_einstein(sol_einstein)
casa_pez = findfirst(==("Pez"), T_einstein)
println("¡El $(T_einstein[2, casa_pez[2]]) tiene el PEZ! (", T_einstein[1, casa_pez[2]], ")")

# color = v -> v: las casillas cuyo texto es un color ("Rojo", "Azul"...) se pintan
# de ese color; el resto, en blanco
dibujar_tablero(T_einstein; color = v -> v, tam_texto = 9, ancho = 650,
                resaltar = [casa_pez, (2, casa_pez[2])], color_resaltado = :plum,
                titulo = "Solución del acertijo de Einstein")
