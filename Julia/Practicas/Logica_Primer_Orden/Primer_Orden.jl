#============================================================================

Primer_Orden.jl — Lógica de Primer Orden: unificación, un mini-Prolog y resolución

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `LPO.jl`, con:
  * términos (`Var`, `Comp`) escritos con la sintaxis de Prolog: variables con
    MAYÚSCULA inicial; constantes, funciones y predicados con minúscula;
  * `unificar` (con o sin comprobación de ocurrencia) y `aplicar`;
  * un mini-Prolog: `programa` (lee hechos y reglas), `consultar` (todas las
    respuestas, con `traza = true` para ver la búsqueda) y `demostrar`;
    con listas [a, b | R], `X = Y` y negación como fallo `not(G)`;
  * `encadenar_adelante` (de los hechos a las conclusiones);
  * `clausulas` y `resolucion` (refutación con cláusulas generales).

OJO con las cadenas de Julia: `\+` y `\=` no se pueden escribir dentro de
"..." (Julia las toma como secuencias de escape). Usa `not(G)` y `not(X = Y)`,
o escribe el programa con raw"""...""".

ÍNDICE
  0. Preparación
  1. Términos y unificación
  2. Una familia: hechos, reglas y consultas
  3. Listas
  4. Números de Peano
  5. Buscar caminos en un grafo
  6. Negación como fallo
  7. Encadenamiento hacia delante
  8. Resolución con cláusulas generales
  9. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/LPO.jl")


## ═══ 1. TÉRMINOS Y UNIFICACIÓN ════════════════════════════════════════════

t = termino("leal(X, padre(marco))")
t.nombre, t.args                      # un término compuesto: nombre y argumentos
variables_de(t)

σ = unificar("p(X, f(Y), Y)", "p(g(Z), f(a), Z)")
mostrar_sustitucion(σ)
aplicar(σ, termino("p(X, f(Y), Y)"))  # tras aplicar el unificador, los dos términos son iguales
aplicar(σ, termino("p(g(Z), f(a), Z)"))

unificar("p(a, X)", "p(b, Y)")        # nothing: a y b son constantes distintas
unificar("X", "f(X)")                 # nothing: comprobación de ocurrencia
unificar("X", "f(X)"; ocurrencia = false)   # sin comprobarla, se acepta un término "infinito"


## ═══ 2. UNA FAMILIA: HECHOS, REGLAS Y CONSULTAS ═══════════════════════════

familia = programa("""
    padre(juan, ana).    padre(juan, pedro).    padre(carlos, luis).
    padre(pedro, eva).   madre(ana, luis).      madre(maria, ana).
    madre(maria, pedro).

    progenitor(X, Y) :- padre(X, Y).
    progenitor(X, Y) :- madre(X, Y).
    abuelo(X, Z) :- progenitor(X, Y), progenitor(Y, Z).
    hermano(X, Y) :- progenitor(P, X), progenitor(P, Y), not(X = Y).
    tio(T, S) :- progenitor(P, S), hermano(T, P).
    antepasado(X, Y) :- progenitor(X, Y).
    antepasado(X, Y) :- progenitor(X, Z), antepasado(Z, Y).
""")

consultar(familia, "abuelo(juan, N)")
consultar(familia, "abuelo(A, luis)")
consultar(familia, "tio(T, eva)")
consultar(familia, "antepasado(A, luis)")
demostrar(familia, "antepasado(maria, eva)")

# Una consulta con varios objetivos: ¿quién es abuelo de alguien que también es nieto de maria?
consultar(familia, "abuelo(A, N), abuelo(maria, N)")

# La traza muestra la búsqueda en profundidad con vuelta atrás
consultar(familia, "hermano(eva, H)"; traza = true)


## ═══ 3. LISTAS ════════════════════════════════════════════════════════════

listas = programa("""
    concatenar([], L, L).
    concatenar([X | R], L, [X | S]) :- concatenar(R, L, S).

    pertenece(X, [X | _]).
    pertenece(X, [_ | R]) :- pertenece(X, R).

    ultimo(X, [X]).
    ultimo(X, [_ | R]) :- ultimo(X, R).

    inversa([], []).
    inversa([X | R], I) :- inversa(R, IR), concatenar(IR, [X], I).

    % sublista: S es un tramo seguido de L
    sublista(S, L) :- concatenar(_, T, L), concatenar(S, _, T).
""")

consultar(listas, "concatenar([1, 2], [3, 4], L)")
consultar(listas, "concatenar(X, [c], [a, b, c])")      # ¿qué hay que poner delante?
consultar(listas, "ultimo(U, [a, b, c, d])")
consultar(listas, "inversa([a, b, c], I)")
consultar(listas, "sublista([b, c], [a, b, c, d])")
consultar(listas, "sublista(S, [1, 2, 3])")             # todas las sublistas (con repeticiones)


## ═══ 4. NÚMEROS DE PEANO ══════════════════════════════════════════════════

#=
0, s(0) = 1, s(s(0)) = 2... Sin aritmética, los números son términos, y las
operaciones, relaciones definidas por recursión.
=#

peano = programa("""
    nat(0).
    nat(s(N)) :- nat(N).

    suma(0, Y, Y).
    suma(s(X), Y, s(Z)) :- suma(X, Y, Z).

    producto(0, _, 0).
    producto(s(X), Y, Z) :- producto(X, Y, P), suma(P, Y, Z).

    menor(0, s(_)).
    menor(s(X), s(Y)) :- menor(X, Y).

    longitud([], 0).
    longitud([_ | R], s(N)) :- longitud(R, N).
""")

consultar(peano, "nat(N)"; max_respuestas = 5)
consultar(peano, "producto(s(s(0)), s(s(s(0))), P)")           # 2 · 3
consultar(peano, "suma(X, Y, s(s(s(0))))")                      # todas las formas de sumar 3
consultar(peano, "longitud([a, b, c], N)")
consultar(peano, "longitud(L, s(s(0)))")                       # listas de longitud 2 (con variables)


## ═══ 5. BUSCAR CAMINOS EN UN GRAFO ════════════════════════════════════════

#=
El mismo problema que en el tema de Espacios de Estados, en cuatro líneas: un
camino de X a Y es una arista, o una arista a Z seguida de un camino de Z a Y.
La lista de nodos visitados evita los ciclos. Prolog hace, por sí mismo, una
búsqueda en profundidad con vuelta atrás.
=#

grafo = programa("""
    arista(a, b).  arista(a, c).  arista(b, d).  arista(c, d).
    arista(d, e).  arista(e, a).  arista(c, f).

    conectados(X, Y) :- arista(X, Y).
    conectados(X, Y) :- arista(Y, X).

    camino(X, X, _, [X]).
    camino(X, Y, Visitados, [X | Resto]) :-
        conectados(X, Z), not(pertenece(Z, Visitados)),
        camino(Z, Y, [Z | Visitados], Resto).

    pertenece(X, [X | _]).
    pertenece(X, [_ | R]) :- pertenece(X, R).
""")

consultar(grafo, "camino(a, f, [a], C)")                         # todos los caminos sin ciclos de a a f


## ═══ 6. NEGACIÓN COMO FALLO ═══════════════════════════════════════════════

aves = """
    ave(tweety).   ave(piolin).
    pinguino(pingu).
    ave(X) :- pinguino(X).
    excepcion(X) :- pinguino(X).
    vuela(X) :- ave(X), not(excepcion(X)).
"""
consultar(programa(aves), "vuela(X)")
consultar(programa(aves * "pinguino(tweety)."), "vuela(X)")       # no monótono
consultar(programa(aves), "not(excepcion(X)), ave(X)")            # orden incorrecto: X aún sin valor
consultar(programa(aves), "ave(X), not(excepcion(X))")            # orden correcto


## ═══ 7. ENCADENAMIENTO HACIA DELANTE ══════════════════════════════════════

#=
Datalog: sin funciones ni listas, el encadenamiento hacia delante siempre
termina. Aquí calcula TODOS los antepasados de la familia de una vez.
=#

genealogia = programa("""
    progenitor(juan, ana).   progenitor(juan, pedro).   progenitor(ana, luis).
    progenitor(pedro, eva).  progenitor(maria, ana).    progenitor(luis, sara).
    antepasado(X, Y) :- progenitor(X, Y).
    antepasado(X, Y) :- progenitor(X, Z), antepasado(Z, Y).
""")
todos = encadenar_adelante(genealogia; traza = true)
filter(h -> h.nombre == :antepasado, todos)


## ═══ 8. RESOLUCIÓN CON CLÁUSULAS GENERALES ════════════════════════════════

roma = clausulas("""
    pompeyano(marco).
    ¬pompeyano(X) ∨ romano(X).
    ¬romano(X) ∨ leal(X, cesar) ∨ odia(X, cesar).
    leal(X, g(X)).
    ¬intenta(X, Y) ∨ ¬leal(X, Y).
    intenta(marco, cesar).
    ¬pompeyano(X) ∨ leal(X, padre(X)).
""")
resolucion(roma, "odia(marco, cesar)")
resolucion(roma, "leal(marco, padre(marco))")
resolucion(roma, "leal(marco, cesar)"; max_clausulas = 300)       # no es consecuencia

# Un clásico: si todos los humanos son mortales y Sócrates es humano...
resolucion("¬humano(X) ∨ mortal(X). humano(socrates).", "mortal(socrates)")

# Una disyunción que no se puede expresar con cláusulas de Horn
resolucion("""
    llueve ∨ nieva.
    ¬llueve ∨ mojado(suelo).
    ¬nieva ∨ mojado(suelo).
""", "mojado(suelo)")


## ═══ 9. PROPUESTAS ════════════════════════════════════════════════════════

#=
  1. Añade a la familia las relaciones primo/2, sobrino/2 y descendiente/2, y
     comprueba que dan los resultados esperados (¿aparecen respuestas repetidas?).
  2. Define en Prolog ordenada(L) (la lista está ordenada, con los números de
     Peano y menor/2) y permutacion(L, P). Con ellas, ordenar(L, S) :-
     permutacion(L, S), ordenada(S). ¿Cuántas permutaciones prueba para ordenar
     una lista de 5 elementos?
  3. Modifica camino/4 para que no use la lista de visitados. ¿Qué ocurre con
     la consulta camino(a, f, ...)? ¿Y si el grafo no tuviera ciclos?
  4. Escribe el problema del granjero, el lobo, la cabra y la col en Prolog:
     estado(Granjero, Lobo, Cabra, Col) con las orillas, movimientos seguros y
     una búsqueda con lista de visitados como la de la sección 5.
  5. Pasa a forma clausal (a mano) la base de conocimiento: "todo el que ama
     a todos los animales es amado por alguien", "quien mata a un animal no es
     amado por nadie", "Jack ama a todos los animales", "Jack o Curiosidad
     mataron al gato Tuna" y "Tuna es un gato" (con "todo gato es un animal"),
     y demuestra con resolucion que Curiosidad mató a Tuna.
=#
