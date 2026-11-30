#============================================================================

Planificacion.jl — Planificación simbólica (STRIPS / PDDL)

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `Planificacion.jl`, que:
  * lee dominios y problemas escritos en PDDL (subconjunto STRIPS, con tipos,
    igualdad y precondiciones negativas): carpeta `pddl/` de esta práctica;
  * instancia (fundamenta) las acciones sobre los objetos del problema;
  * construye la función `vecinos` de la búsqueda hacia adelante (progresión)
    y hacia atrás (regresión)...
  * ... y PLANIFICA con los algoritmos de búsqueda de `Search.jl` (BFS, A*,
    voraz...), que se pasan como argumento: planificar ES buscar.

ÍNDICE
  0. Preparación
  1. Un dominio y un problema en PDDL
  2. Estados, acciones y planes (a mano)
  3. Planificar hacia adelante
  4. Heurísticas independientes del dominio
  5. Planificar hacia atrás (regresión)
  6. Otro dominio, el mismo planificador: Gripper
  7. Problemas sin PDDL: mundos de bloques al azar
  8. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Planificacion.jl")   # Planificación (carga también Search.jl)
include("../../IALib/Vis.jl")             # Visualización (carga también Plots)

# Los ficheros PDDL de esta práctica
carpeta_pddl = joinpath(@__DIR__, "pddl")


## ═══ 1. UN DOMINIO Y UN PROBLEMA EN PDDL ══════════════════════════════════

#=
El DOMINIO describe la "física" del mundo: predicados y esquemas de acción.
Abre `pddl/blocksworld.pddl` para ver cómo se escribe en PDDL.
=#

bloques = leer_dominio(joinpath(carpeta_pddl, "blocksworld.pddl"))

# Cada esquema de acción: parámetros, precondiciones y efectos (lo que añade y lo que borra)
for e in bloques.esquemas
    display(e)
    println()
end

#=
El PROBLEMA da los objetos, el estado inicial y el objetivo. La anomalía de
Sussman: c está sobre a, y hay que construir la torre a sobre b sobre c.
=#

sussman = leer_problema(joinpath(carpeta_pddl, "sussman.pddl"), bloques)

dibujar_bloques(pilas_bloques(sussman.inicial); titulo = "Sussman: estado inicial")


## ═══ 2. ESTADOS, ACCIONES Y PLANES (A MANO) ═══════════════════════════════

#=
Un ESTADO es el conjunto de hechos ciertos. Las ACCIONES FUNDAMENTADAS son los
esquemas con los parámetros sustituidos por objetos: con 3 bloques hay 3
pick-up, 3 put-down, 6 stack y 6 unstack (las igualdades ?x = ?y descartan
stack(a, a)...).
=#

acciones = acciones_fundamentadas(sussman)
println(length(acciones), " acciones fundamentadas: ", acciones)

# ¿Qué se puede hacer en el estado inicial?
aplicables(sussman, sussman.inicial)

# Aplicar una acción: s' = (s \ borra) ∪ añade
s1 = aplicar(accion(sussman, "unstack c a"), sussman.inicial)
ordenar(s1)

# Un plan escrito a mano, y su simulación
plan = plan_de(sussman, ["unstack c a", "put-down c", "pick-up b", "stack b c", "pick-up a", "stack a b"])
estados = simular(sussman, plan)
println("¿Es un plan? ", es_plan(sussman, plan))
animar(estados, s -> dibujar_bloques(pilas_bloques(s)); archivo = "sussman_a_mano.gif")

#=
La anomalía: si intentamos primero conseguir on(a, b) (lo natural, de abajo
arriba) y después on(b, c), hay que deshacer lo conseguido. Y si empezamos por
on(b, c), a queda debajo de c y tampoco se puede. Los subobjetivos INTERACTÚAN:
no basta con resolverlos uno tras otro. Prueba a simular el plan "ingenuo":
=#

ingenuo = plan_de(sussman, ["unstack c a", "put-down c", "pick-up a", "stack a b"])
println("Tras el plan ingenuo, ¿objetivo? ", cumple_objetivo(sussman, simular(sussman, ingenuo)[end]))


## ═══ 3. PLANIFICAR HACIA ADELANTE ═════════════════════════════════════════

#=
`planificar(prob, algoritmo; opciones...)` busca con un algoritmo de Search.jl
usando `vecinos_progresion(prob)`. Devuelve el plan, los estados por los que
pasa y cuántos estados ha expandido la búsqueda.
=#

sol = planificar(sussman, BFS)
println(sol.plan, "  (", sol.expandidos, " estados expandidos)")
animar(sol.estados, s -> dibujar_bloques(pilas_bloques(s)); archivo = "sussman_bfs.gif")

# Con 6 bloques el espacio de estados crece mucho
seis = leer_problema(joinpath(carpeta_pddl, "bloques-6.pddl"), bloques)
dibujar_bloques(pilas_bloques(seis.inicial); titulo = "Seis bloques: estado inicial")

sol6 = planificar(seis, BFS)
println(length(sol6.plan), " pasos, ", sol6.expandidos, " estados expandidos")


## ═══ 4. HEURÍSTICAS INDEPENDIENTES DEL DOMINIO ════════════════════════════

#=
Se calculan solo con la descripción STRIPS del problema:
  · h_objetivos: hechos del objetivo que faltan (no admisible);
  · h_max y h_add: costes en el problema RELAJADO, sin efectos que borran
    (h_max es admisible; h_add está más informada, pero no es admisible).
=#

println("En el estado inicial: h_objetivos = ", h_objetivos(seis.inicial, seis),
        ", h_max = ", h_max(seis.inicial, seis), ", h_add = ", h_add(seis.inicial, seis))

# Los costes relajados de los hechos del objetivo, con el máximo y con la suma:
# h_max es el mayor de c_max, y h_add, la suma de los c_add
c_max = costes_relajados(seis.inicial, seis, maximum)
c_add = costes_relajados(seis.inicial, seis, sum)
for p in seis.objetivo
    println(rpad(string(p), 10), "c_max = ", c_max[p], "    c_add = ", c_add[p])
end

# Comparación: misma solución óptima con BFS y A* + h_max, muchos menos estados con A* + h_add
for (nombre, sol) in [("BFS", planificar(seis, BFS)),
                      ("A*, h_objetivos", planificar(seis, astar; heuristic = h_objetivos)),
                      ("A*, h_max", planificar(seis, astar; heuristic = h_max)),
                      ("A*, h_add", planificar(seis, astar; heuristic = h_add)),
                      ("voraz, h_add", planificar(seis, voraz; heuristic = h_add))]
    println(rpad(nombre, 18), length(sol.plan), " pasos, ", sol.expandidos, " estados expandidos")
end


## ═══ 5. PLANIFICAR HACIA ATRÁS (REGRESIÓN) ════════════════════════════════

#=
Ahora los nodos son SUBOBJETIVOS (conjuntos de hechos que deben ser ciertos).
Desde el objetivo, cada acción RELEVANTE (añade algún hecho y no borra ninguno)
da el subobjetivo previo:  g' = (g \ añade) ∪ pre.
=#

g0 = Set(sussman.objetivo)
vecinos_regresion(sussman)(g0) .|> ordenar

atras = planificar_hacia_atras(sussman, BFS)
println(atras.plan, "  (", atras.expandidos, " subobjetivos expandidos)")

# Los subobjetivos, desde el objetivo hasta uno que se cumple en el estado inicial
for g in atras.estados
    println(ordenar(g))
end

#=
Muchos subobjetivos de la regresión son IMPOSIBLES (por ejemplo, holding(a) y
handempty a la vez), pero la búsqueda no lo sabe: por eso expande muchos más
nodos que hacia adelante. Una heurística sencilla ayuda: cuántos hechos del
subobjetivo faltan en el estado inicial (h_pendientes).
=#

atras6 = planificar_hacia_atras(seis, voraz; heuristic = h_pendientes)
println(length(atras6.plan), " pasos, ", atras6.expandidos, " subobjetivos expandidos; ¿plan? ", es_plan(seis, atras6.plan))


## ═══ 6. OTRO DOMINIO, EL MISMO PLANIFICADOR: GRIPPER ═══════════════════════

#=
Un robot con dos pinzas (left, right) lleva bolas de la habitación A a la B.
El planificador no sabe nada de robots ni de bloques: solo lee PDDL.
=#

gripper = leer_dominio(joinpath(carpeta_pddl, "gripper.pddl"))
cuatro_bolas = leer_problema(joinpath(carpeta_pddl, "gripper-4.pddl"), gripper)

for (nombre, sol) in [("BFS", planificar(cuatro_bolas, BFS)),
                      ("A*, h_max", planificar(cuatro_bolas, astar; heuristic = h_max)),
                      ("A*, h_add", planificar(cuatro_bolas, astar; heuristic = h_add))]
    println(rpad(nombre, 12), length(sol.plan), " pasos, ", sol.expandidos, " estados expandidos")
end
planificar(cuatro_bolas, astar; heuristic = h_max).plan


## ═══ 7. PROBLEMAS SIN PDDL: MUNDOS DE BLOQUES AL AZAR ══════════════════════

#=
También se pueden construir problemas desde Julia. Esta función escribe los
hechos de unas pilas de bloques, y con ella generamos problemas al azar.
=#

using Random

"Los hechos (en PDDL) que describen unas pilas de bloques, cada una de abajo arriba."
function hechos_pilas(pilas)
    hechos = String[]
    for pila in pilas
        push!(hechos, "(ontable $(pila[1]))", "(clear $(pila[end]))")
        for k in 2:length(pila)
            push!(hechos, "(on $(pila[k]) $(pila[k-1]))")
        end
    end
    return join(hechos, " ")
end

"Reparte los bloques al azar en pilas."
function pilas_al_azar(nombres)
    pilas = Vector{Symbol}[]
    for b in shuffle(nombres)
        if isempty(pilas) || rand() < 0.4
            push!(pilas, [b])                   # empieza una pila nueva
        else
            push!(rand(pilas), b)               # o se pone encima de una existente
        end
    end
    return pilas
end

Random.seed!(7)
nombres = [:a, :b, :c, :d, :e]
inicio, final = pilas_al_azar(nombres), pilas_al_azar(nombres)
azar = Problema(bloques, [b => :block for b in nombres],
                hechos_pilas(inicio) * " (handempty)", hechos_pilas(final))
display(azar)
juntar(dibujar_bloques(inicio; titulo = "Inicio"), dibujar_bloques(final; titulo = "Objetivo"))

sol_azar = planificar(azar, astar; heuristic = h_add)
animar(sol_azar.estados, s -> dibujar_bloques(pilas_bloques(s)); archivo = "bloques_azar.gif")


## ═══ 8. PROPUESTAS ════════════════════════════════════════════════════════

#=
  1. Escribe en PDDL el problema del granjero, el lobo, la cabra y la col (tema
     de Espacios de Estados). Pista: un predicado (en ?x ?orilla) y acciones
     cruzar-solo, cruzar-con; las situaciones peligrosas se pueden evitar con
     precondiciones negativas.
  2. Define un dominio de logística: camiones que llevan paquetes entre
     ciudades (cargar, descargar, conducir). Usa tipos (camion, paquete, ciudad).
  3. Compara, en mundos de bloques al azar con 4, 5, 6 y 7 bloques, los estados
     expandidos por BFS, A* + h_max y A* + h_add. ¿Cómo crece cada uno?
  4. En Gripper (sección 6), A* + h_add da un plan de 13 pasos, y BFS y
     A* + h_max, de 11. ¿Por qué puede ocurrir? (Pista: admisibilidad.) ¿Pasa
     también en alguno de los mundos de bloques al azar?
  5. La regresión explora subobjetivos imposibles. Añade a `vecinos_regresion`
     un filtro que descarte los subobjetivos con holding(x) y handempty a la
     vez, o con dos bloques sobre el mismo. ¿Cuántos nodos se ahorran? ¿Es
     independiente del dominio?
=#
