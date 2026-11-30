#============================================================================

Introduccion_a_Julia.jl — JULIA PARA LEER (Y USAR) LAS LIBRERÍAS DEL LIBRO

Esta práctica no es un curso de Julia: es el recorrido MÍNIMO para entender y
usar el código del libro. Cada nivel enseña lo que hace falta para la parte
siguiente, y todos los ejemplos salen de las librerías y prácticas de verdad
(Search.jl, Agentes.jl, Prob.jl, MDP.jl, ML_Basicos.jl, PL.jl, Vis.jl). Si ya
sabes Python, los comentarios «(en Python: …)» señalan las diferencias que más
confunden al principio.

  NIVEL 0 · Cómo se trabaja con estos ficheros
  NIVEL 1 · Julia para quien viene de Python ....... números, cadenas, índices, control, funciones
  NIVEL 2 · Las colecciones de los problemas ....... vectores, matrices, tuplas, símbolos, Dict, Set
  NIVEL 3 · Funciones como argumento ............... la interfaz de TODAS las librerías
  NIVEL 4 · Tipos propios y despacho múltiple ...... cómo están hechas las librerías
  NIVEL 5 · Datos, azar y figuras .................. ML y MDP como los usa el libro
  NIVEL 6 · Leer y ampliar las librerías ........... módulos, ayuda, rendimiento, errores típicos

Para lo que no esté aquí, los apéndices del libro «Programar en Julia»
(Temas/Programar_en_Julia) y «Gráficos con Plots» (Temas/Graficos_con_Plots).

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre la carpeta del libro (o la del paquete de prácticas) con VS Code.
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Ejecuta las celdas EN ORDEN: algunas reutilizan variables anteriores.
  - Antes de ejecutar una celda, intenta prever lo que va a salir.
  - Las líneas marcadas con `# EJERCICIO` son para pensar o para cambiar el código.

============================================================================#


#============================================================================
NIVEL 0 · CÓMO SE TRABAJA CON ESTOS FICHEROS

Julia COMPILA cada función la primera vez que se usa con unos tipos de datos:
la primera ejecución de una celda puede tardar varios segundos (sobre todo si
dibuja: Plots tarda en cargar); las siguientes son inmediatas. No es que tu
código sea lento: es el precio de que luego vaya rápido.

Las librerías del libro se cargan con `include`, con la ruta RELATIVA desde la
carpeta del fichero que la usa. Desde esta práctica (Julia/Practicas/Presentacion)
las librerías están dos carpetas más arriba, en Julia/IALib.
============================================================================#

## ─── 0.1 Cargar una librería ─────────────────────────────────────────────

include("../../IALib/Search.jl")      # búsquedas: BFS, DFS, A*… (capítulo de Espacios de Estados)

# En la consola (REPL), `?BFS` enseña su documentación. Desde un script:
@doc BFS

# EJERCICIO: en la consola de VS Code (la REPL de Julia), escribe `?astar` y lee
# qué argumentos acepta. Los que van tras el `;` son OPCIONALES y con nombre.


#============================================================================
NIVEL 1 · JULIA PARA QUIEN VIENE DE PYTHON
============================================================================#

## ─── 1.1 Números y operadores ────────────────────────────────────────────

7 / 2          # 3.5: la división `/` siempre da un decimal (como en Python 3)
7 ÷ 2          # 3: división entera (se escribe \div + Tab; también div(7, 2)). En Python: 7 // 2
7 % 2          # 1: resto
2^10           # 1024: la potencia es ^ (en Python: **)
n = 4
3n + 1         # 13: un número delante de una variable la multiplica (lo verás en el libro: [3n, n + 7])
√16, π         # (4.0, π): muchos símbolos matemáticos se escriben con \sqrt + Tab, \pi + Tab…
0.1 + 0.2 ≈ 0.3   # true: ≈ (\approx + Tab) compara decimales con tolerancia

## ─── 1.2 Cadenas ─────────────────────────────────────────────────────────

nombre = "A*"
println("El algoritmo $nombre encuentra el camino más corto")   # interpolación con $ (en Python: f"…{nombre}…")
println("3 + 4 = $(3 + 4)")                                       # $( ) para expresiones
# (Ojo: en un FICHERO, una cadena sola justo antes de otra línea se toma como la
# DOCUMENTACIÓN de lo que sigue —así se escriben los docstrings de las librerías—;
# por eso aquí van dentro de println.)
'a'                                                      # comillas SIMPLES: un carácter, no una cadena
"camino" * " " * "óptimo"                                # concatenar con * (en Python: +)

## ─── 1.3 Índices desde 1, rangos y `end` ─────────────────────────────────

v = [10, 20, 30, 40]
v[1]           # 10: el PRIMER elemento es el 1 (en Python, v[0])
v[end]         # 40: `end` es el último (en Python, v[-1])
v[2:3]         # [20, 30]: el rango 2:3 INCLUYE el 3 (en Python, v[1:3])
collect(1:5)   # [1, 2, 3, 4, 5]
1:2:9          # de 1 a 9 de 2 en 2 (en Python: range(1, 10, 2))
length(v)      # 4 (en Python: len(v))

## ─── 1.4 Control: los bloques acaban en `end` ────────────────────────────

# Sin dos puntos ni sangría obligatoria: cada bloque se cierra con `end`
for i in 1:3
    if i == 2
        println("$i es par")
    else
        println("$i es impar")
    end
end

# El condicional en una línea (como `x if c else y` de Python), muy usado en el libro:
paridad(i) = i % 2 == 0 ? "par" : "impar"
paridad(7)

# `&&` como «si…, entonces…»: en Agentes.jl verás `per.sucia && return :aspirar`
x = 5
x > 3 && println("x es mayor que 3")

## ─── 1.5 Funciones ──────────────────────────────────────────────────────

# Forma larga
function doble(x)
    return 2x
end

# Forma corta, en una línea (la más usada en el libro). Esta es la función de
# vecinos del primer ejemplo del capítulo de Espacios de Estados (Busquedas.jl):
# desde un número se puede ir a su triple, a sumarle 7 o (si es mayor que 2) a restarle 2.
vecinos_basico(n) = n > 2 ? [3n, n + 7, n - 2] : [3n, n + 7]

vecinos_basico(4)    # [12, 11, 2]
vecinos_basico(1)    # [3, 8]

# Devolver varios valores es devolver una TUPLA, que se puede desempaquetar
minmax_de(v) = (minimum(v), maximum(v))
menor, mayor = minmax_de([3, 9, 1])

# EJERCICIO: escribe `vecinos_par(n)` que devuelva solo los vecinos pares de n
# (pista: `filter(iseven, vecinos_basico(n))`).


#============================================================================
NIVEL 2 · LAS COLECCIONES CON QUE SE REPRESENTAN LOS PROBLEMAS
============================================================================#

## ─── 2.1 Vectores y comprensiones ───────────────────────────────────────

cuadrados = [k^2 for k in 1:5]                 # comprensión (igual que en Python)
pares = [k for k in 1:10 if iseven(k)]          # con condición
push!(cuadrados, 36)                            # añadir al final (en Python: append). El ! se explica en el nivel 4
sum(cuadrados), maximum(cuadrados)

## ─── 2.2 Matrices: el laberinto del capítulo de Espacios de Estados ─────

# Una matriz se escribe por filas, separando con espacios (sin comas) y con
# saltos de línea entre filas. 0 = libre, 1 = muro.
lab = [
    0 1 0 0 0
    0 1 0 1 0
    0 0 0 1 0
    1 1 0 1 0
    0 0 0 0 0
]
size(lab)        # (5, 5): filas y columnas
lab[2, 4]        # 1: fila 2, columna 4 (en NumPy: lab[1, 3])
lab[3, :]        # la fila 3 entera
count(==(0), lab)  # cuántas casillas libres

## ─── 2.3 Tuplas como estados ────────────────────────────────────────────

# En el laberinto, un estado es una casilla: la tupla (fila, columna)
pos = (1, 1)
fila, col = pos                 # desempaquetar
movs = [(fila - 1, col), (fila + 1, col), (fila, col - 1), (fila, col + 1)]

# Una casilla es válida si está dentro y no es muro. Esta es la función de la práctica:
function valido_lab(p)
    x, y = p
    return 0 < x <= size(lab, 1) && 0 < y <= size(lab, 2) && lab[x, y] == 0
end
vecinos_lab(p) = [q for q in [(p[1] - 1, p[2]), (p[1] + 1, p[2]), (p[1], p[2] - 1), (p[1], p[2] + 1)] if valido_lab(q)]

vecinos_lab((1, 1))    # [(2, 1)]: solo se puede bajar

## ─── 2.4 Símbolos y diccionarios ────────────────────────────────────────

# Un Symbol (:arriba) es un nombre fijo, como una cadena que no se modifica:
# las acciones de los agentes y de los MDP del libro son símbolos.
acciones_robot = [:arriba, :abajo, :izquierda, :derecha]

# Un diccionario se escribe con pares clave => valor (en Python: {clave: valor}).
# Así define Agentes.jl los movimientos:
movimientos = Dict(:arriba => (-1, 0), :abajo => (1, 0), :izquierda => (0, -1), :derecha => (0, 1))
movimientos[:abajo]
haskey(movimientos, :saltar)
for (accion, (di, dj)) in movimientos
    println("$accion mueve $di filas y $dj columnas")
end

## ─── 2.5 Un diccionario como distribución de probabilidad (Prob.jl) ─────

# En el capítulo de Razonamiento Probabilístico una distribución es un Dict
# valor => probabilidad
include("../../IALib/Prob.jl")
tiempo = Dict(:sol => 6, :nubes => 3, :lluvia => 1)
p_tiempo = normalizada(tiempo)           # divide por la suma: 0.6, 0.3, 0.1
mostrar_distribucion(p_tiempo)
using Random
muestrear(p_tiempo; rng = MersenneTwister(1))   # un valor al azar, con esas probabilidades (y semilla: reproducible)

# EJERCICIO: cuenta cuántas veces sale cada valor en 1000 muestras
# (pista: un Dict de contadores y `get(d, k, 0) + 1`). ¿Se parece a p_tiempo?

## ─── 2.6 Conjuntos y tuplas con nombre ──────────────────────────────────

visitados = Set([(1, 1), (2, 1)])
(2, 1) in visitados              # comprobar si está: muy rápido (como el `set` de Python)

# Una TUPLA CON NOMBRE (NamedTuple) agrupa resultados con nombre: casi todas las
# funciones del libro devuelven una. Se lee con un punto.
r = (camino = [(1, 1), (2, 1)], coste = 1)
r.camino
r.coste
keys(r)


#============================================================================
NIVEL 3 · FUNCIONES COMO ARGUMENTO: LA INTERFAZ DE TODAS LAS LIBRERÍAS

Las librerías del libro no saben nada de cada problema: reciben FUNCIONES que
lo describen (cuáles son los vecinos de un estado, cuánto falta hasta la meta,
qué hace un agente…). Escribir esas funciones ES plantear el problema.
============================================================================#

## ─── 3.1 Una búsqueda: los vecinos son una función ──────────────────────

# BFS(vecinos, inicio, objetivo): de 2 a 159 con la función vecinos_basico del nivel 1
sol = BFS(vecinos_basico, 2, 159)
sol.status        # :success (un símbolo)
sol.path          # el camino de estados
length(sol.path) - 1   # cuántos pasos

## ─── 3.2 Argumentos con nombre: A* en el laberinto ──────────────────────

# Los argumentos tras el `;` en la definición son OPCIONALES y CON NOMBRE: se
# pasan como `heuristic = …` en cualquier orden. Aquí, la distancia Manhattan:
manhattan(s, g) = abs(s[1] - g[1]) + abs(s[2] - g[2])

sol_lab = astar(vecinos_lab, (1, 1), (3, 5); heuristic = manhattan)
sol_lab.path

include("../../IALib/Vis.jl")     # dibujos del libro (carga también Plots)
dibujar_rejilla(lab; camino = sol_lab.path, numerar = true)

## ─── 3.3 Funciones anónimas ─────────────────────────────────────────────

# `(s, g) -> 0` es una función sin nombre (en Python: lambda s, g: 0). Con la
# heurística nula, A* es búsqueda de coste uniforme: un camino igual de corto
# (quizá otro: hay empates) y, en general, más trabajo.
sol_cu = astar(vecinos_lab, (1, 1), (3, 5); heuristic = (s, g) -> 0)
length(sol_cu.path) == length(sol_lab.path), sol_cu.path == sol_lab.path

# `registrar_llamadas` (Vis.jl) envuelve una función para apuntar con qué se la
# llama: así se ve qué estados ha EXPANDIDO cada búsqueda, sin tocarla
v_astar, expandidos_astar = registrar_llamadas(vecinos_lab)
v_cu, expandidos_cu = registrar_llamadas(vecinos_lab)
astar(v_astar, (1, 1), (3, 5); heuristic = manhattan)
astar(v_cu, (1, 1), (3, 5); heuristic = (s, g) -> 0)
length(expandidos_astar), length(expandidos_cu)

## ─── 3.4 El punto: aplicar a cada elemento (broadcasting) ───────────────

# `f.(v)` aplica f a cada elemento de v (en Python: [f(x) for x in v], o NumPy).
# La distancia que falta en cada paso del camino:
falta = manhattan.(sol_lab.path, Ref((3, 5)))    # Ref: el segundo argumento es el MISMO para todos
abs.([-1, 2, -3])
[1, 2, 3] .+ 10          # también con operadores: .+ .* .^ .==

dibujar_curvas(falta; x = 0:length(falta)-1, xlabel = "Paso", ylabel = "Manhattan a la meta",
               titulo = "Lo que le falta a A* en cada paso")

## ─── 3.5 Bloques `do`: la función va después ────────────────────────────

# `map(f, v)` con una f de varias líneas se escribe con `do`: el bloque es la
# función. Lo verás, p. ej., al definir herramientas para los agentes con LLM.
descripciones = map(sol_lab.path) do p
    "casilla $p, a $(manhattan(p, (3, 5))) de la meta"
end

# EJERCICIO: cambia la meta a (5, 1) y vuelve a buscar. ¿Cuántas casillas expande
# A* y cuántas la búsqueda de coste uniforme?


#============================================================================
NIVEL 4 · TIPOS PROPIOS Y DESPACHO MÚLTIPLE: CÓMO ESTÁN HECHAS LAS LIBRERÍAS

Julia no tiene clases. Tiene TIPOS (struct), que solo guardan datos, y
FUNCIONES que tienen un método para cada combinación de tipos: al llamar a
`decidir!(agente, percepcion)`, Julia elige el método según el TIPO del agente
(despacho múltiple). Es lo que permite que `ejecutar_agente` (Agentes.jl)
funcione con cualquier agente, incluido el tuyo.
============================================================================#

## ─── 4.1 struct y mutable struct ────────────────────────────────────────

struct Punto
    x::Float64
    y::Float64
end
p = Punto(1.0, 2.0)
p.x
# p.x = 3.0   # ERROR: un struct no se puede modificar…

mutable struct Contador
    n::Int
end
c = Contador(0)
c.n += 1          # …un mutable struct, sí
c

## ─── 4.2 La convención `!`: funciones que modifican su argumento ────────

# Por costumbre (no es obligatorio), una función que MODIFICA alguno de sus
# argumentos lleva ! al final: push!, sort!, decidir! (el agente puede cambiar su memoria)
w = [3, 1, 2]
sort(w), w        # sort devuelve una copia ordenada; w no cambia
sort!(w); w       # sort! ordena w

## ─── 4.3 Escribir un agente para el mundo del robot recolector ──────────

include("../../IALib/Agentes.jl")    # (carga también Search.jl y Vis.jl)

# El mundo del capítulo de Arquitecturas de Agentes: un robot recoge recursos
# que ve a cierta distancia. Su percepción es un struct con, entre otros,
# `pos` (la casilla del robot) y `recursos` (un Dict casilla => valor de lo que ve).
mundo = mundo_recolector(semilla = 7)
dibujar_mundo(mundo)

# Un agente es un tipo que «es un» Agente (<:) y un método de decidir! para él.
# Este va hacia el recurso visible que más vale por casilla de distancia.
mutable struct AgenteGoloso <: Agente
    decisiones::Int
end
AgenteGoloso() = AgenteGoloso(0)

function decidir!(a::AgenteGoloso, per)
    a.decisiones += 1
    isempty(per.recursos) && return rand([:arriba, :abajo, :izquierda, :derecha])   # nada a la vista: explorar
    distancia(r) = abs(r[1] - per.pos[1]) + abs(r[2] - per.pos[2])
    objetivo = argmax(r -> per.recursos[r] / (1 + distancia(r)), collect(keys(per.recursos)))
    di, dj = objetivo[1] - per.pos[1], objetivo[2] - per.pos[2]
    if abs(di) >= abs(dj)
        return di > 0 ? :abajo : :arriba
    else
        return dj > 0 ? :derecha : :izquierda
    end
end

Random.seed!(1)
goloso = ejecutar_agente(mundo_recolector(semilla = 7), AgenteGoloso(); pasos = 300)
azar = ejecutar_agente(mundo_recolector(semilla = 7), AgenteAleatorio(); pasos = 300)
goloso.puntos, azar.puntos

# ¿Cuántos métodos tiene ya decidir!? Uno por cada tipo de agente (el tuyo, también)
length(methods(decidir!))

# EJERCICIO: el goloso no vuelve nunca al cargador (está en per.cargador) y se
# queda sin batería (per.bateria). Haz que vuelva cuando le quede poca.
# Compara después con los agentes del capítulo (AgenteObjetivos, AgenteBDI…).


#============================================================================
NIVEL 5 · DATOS, AZAR Y FIGURAS
============================================================================#

## ─── 5.1 Azar reproducible ──────────────────────────────────────────────

# Con una semilla, el «azar» se repite: los ejemplos del libro llevan semilla
Random.seed!(42); rand(3)
Random.seed!(42); rand(3)        # los mismos tres números
rng = MersenneTwister(1)         # o un generador propio, que se pasa a las funciones
rand(rng, 1:6)                   # una tirada de dado

## ─── 5.2 Datos: una fila por ejemplo (ML_Basicos.jl) ────────────────────

include("../../IALib/ML_Basicos.jl")     # kNN y K-medias (carga también ML_Utils.jl)

# En TODO el ML del libro, X es una matriz con un ejemplo por FILA e y un vector
X, y, nombres = cargar_datos("iris")
size(X), nombres
X[1, :], y[1]                    # el primer ejemplo y su clase

# Ojo si vienes de scikit-learn: aquí el orden es Xtrain, ytrain, Xtest, ytest
Xtr, ytr, Xte, yte = train_test_split(X, y, 0.8; semilla = 1)
predicciones = knn(3, Xtr, ytr, Xte)            # una predicción por fila de Xte
accuracy(yte, predicciones)

dibujar_puntos(X[:, 3:4], y)     # columnas 3 y 4: largo y ancho del pétalo

## ─── 5.3 Un MDP: estados, acciones y diccionarios (MDP.jl) ──────────────

include("../../IALib/MDP.jl")

# El mundo de juguete del capítulo de MDP: casillas (fila, columna), una meta y dos bombas
terminales = Dict((2, 4) => 1.0, (3, 2) => -1.0, (3, 4) => -1.0)
mdp = mundo_rejilla(4, 4; terminales, r_paso = -0.04, γ = 0.99)    # `terminales` = `terminales = terminales`
vi = iteracion_valor(mdp)
vi.U[(1, 1)]                     # la utilidad de la casilla (1, 1): U es un Dict estado => valor
vi.π[(1, 1)]                     # y la política, otro Dict estado => acción
dibujar_valores(vi.U; politica = vi.π, flechas = FLECHAS, titulo = "U* y π*")

# EJERCICIO: repite con r_paso = -0.5 (moverse cuesta mucho). ¿Qué hace la
# política en las casillas cercanas a las bombas?


#============================================================================
NIVEL 6 · LEER Y AMPLIAR LAS LIBRERÍAS
============================================================================#

## ─── 6.1 Módulos: librerías con nombres propios ─────────────────────────

# Casi todas las librerías se cargan con `include` y ya está. Dos son MÓDULOS
# (NN.jl y PL.jl), porque tienen tipos que chocarían con los de otras: después
# del include hay que decir que se usan sus nombres, con `using .Modulo`.
include("../../IALib/PL.jl")
using .PropositionalLogic
p1, q1 = vars(:p, :q)
f = (p1 > q1) & p1 & -q1          # (p → q) ∧ p ∧ ¬q
SAT(f)                            # false: no hay forma de hacerla verdadera

## ─── 6.2 Ayuda e introspección ──────────────────────────────────────────

using InteractiveUtils      # (la consola lo carga sola; un script, no: trae @which, @edit…)

@doc knn                    # la documentación (la misma que la ayuda emergente de las páginas)
methods(knn)                # sus métodos: uno para UN ejemplo y otro para una matriz de ejemplos
@which knn(3, Xtr, ytr, Xte)   # qué método se usa en esta llamada, y en qué fichero y línea

## ─── 6.3 La primera vez compila ─────────────────────────────────────────

@time astar(vecinos_lab, (1, 1), (5, 1); heuristic = manhattan);   # la primera vez: compila
@time astar(vecinos_lab, (1, 1), (5, 1); heuristic = manhattan);   # la segunda: mucho más rápido

## ─── 6.4 Los errores más frecuentes (y qué significan) ──────────────────

# Se muestran con try/catch para que la celda siga; en tu código, saldrán en rojo.
function que_error(f)
    try
        f()
    catch e
        println(first(sprint(showerror, e), 160))
    end
end

que_error(() -> lab[6, 1])            # BoundsError: índice fuera de la matriz (recuerda: de 1 a size)
que_error(() -> BFS(vecinos_lab))     # MethodError: no hay método con esos argumentos (faltan inicio y objetivo)
que_error(() -> manhattan((1, 1)))    # MethodError: manhattan necesita dos estados
que_error(() -> (Punto(1.0, 2.0).x = 3.0))   # no se puede modificar un struct (no es mutable)
que_error(() -> variable_que_no_existe + 1)   # UndefVarError: un nombre sin definir (¿una celda sin ejecutar?)

#============================================================================
Y AHORA

Cada capítulo con código tiene su librería en Julia/IALib y su práctica en
Julia/Practicas/<carpeta del capítulo>: la tabla completa está en Julia/index.html.
Para seguir leyendo código del libro, buenos puntos de partida:

  · Busquedas.jl (Espacios de Estados): problemas planteados con funciones de vecinos
  · Ejemplos_Agentes.jl (Arquitecturas de Agentes): tipos y despacho múltiple
  · Ejemplos_MDP.jl (Procesos de Decisión de Markov): diccionarios estado => valor
  · Tutorial_Fundamentos_ML.jl (Fundamentos de ML): matrices de datos y métricas

Al abrir cualquier librería, empieza por su cabecera: dice qué contiene, cómo
se carga y cómo se usa.
============================================================================#
