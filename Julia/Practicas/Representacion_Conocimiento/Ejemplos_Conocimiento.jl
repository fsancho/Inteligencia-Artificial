#============================================================================

Ejemplos_Conocimiento.jl — Representación del Conocimiento

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.
  - Los símbolos de las lógicas descriptivas se escriben en VS Code con
    \sqcap (⊓), \sqcup (⊔), \neg (¬), \exists (∃), \forall (∀), \sqsubseteq (⊑)
    y \equiv (≡), seguidos del tabulador.

Para este tema se ha preparado la librería `Conocimiento.jl`, con:
  * redes semánticas con herencia por defecto: `red_semantica`, `es_un!`,
    `propiedad!`, `heredar`, `valores_heredados`, `ancestros`;
  * la lógica descriptiva ALC: `concepto` (lee un concepto), `fnn`, `tbox`,
    `abox`, `tableau`, `satisfactible`, `subsumido`, `equivalentes`,
    `consistente`, `es_instancia`, `taxonomia` y `mostrar_taxonomia`;
  * grafos de conocimiento: `grafo_conocimiento`, `tripleta!`,
    `consultar_grafo`, `aplicar_reglas!` y las reglas `REGLAS_RDFS`.
Y en `Vis.jl`: `dibujar_red_semantica` y `dibujar_tripletas`.

ÍNDICE
  0. Preparación
  1. Una red semántica de vehículos
  2. Una ontología de pizzas
       2.1 Conceptos y TBox
       2.2 Clasificar
       2.3 Errores de diseño: conceptos insatisfactibles
       2.4 Un restaurante (ABox)
  3. Un grafo de conocimiento de películas
       3.1 Consultas
       3.2 Reglas propias
  4. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Conocimiento.jl")   # representación del conocimiento
include("../../IALib/Vis.jl")            # visualización (carga también Plots)


## ═══ 1. UNA RED SEMÁNTICA DE VEHÍCULOS ════════════════════════════════════

#=
Los vehículos tienen ruedas (4, por defecto), los de dos ruedas son una
excepción, y una bici eléctrica hereda de "bicicleta" (sin motor) y de
"vehículo eléctrico" (con motor): un conflicto de herencia múltiple.
=#

vehiculos = red_semantica()
es_un!(vehiculos, :Coche, :Vehiculo)
es_un!(vehiculos, :Moto, :DosRuedas);         es_un!(vehiculos, :DosRuedas, :Vehiculo)
es_un!(vehiculos, :Bicicleta, :DosRuedas)
es_un!(vehiculos, :VehiculoElectrico, :Vehiculo)
es_un!(vehiculos, :BiciElectrica, :Bicicleta); es_un!(vehiculos, :BiciElectrica, :VehiculoElectrico)
es_un!(vehiculos, :MiCoche, :Coche)
propiedad!(vehiculos, :Vehiculo, :ruedas, 4);   propiedad!(vehiculos, :Vehiculo, :motor, true)
propiedad!(vehiculos, :DosRuedas, :ruedas, 2);  propiedad!(vehiculos, :Bicicleta, :motor, false)
propiedad!(vehiculos, :VehiculoElectrico, :motor, true)

for n in (:MiCoche, :Moto, :Bicicleta, :BiciElectrica), p in (:ruedas, :motor)
    println(rpad(n, 14), rpad(p, 7), "→ ", valores_heredados(vehiculos, n, p))
end
dibujar_red_semantica(vehiculos; titulo = "Vehículos")

#=
La bici eléctrica hereda ruedas = 2 de DosRuedas (a distancia 2; Vehiculo, que
dice 4, está más lejos), pero el motor es ambiguo: Bicicleta y
VehiculoElectrico están a la misma distancia y dicen cosas contrarias.
=#


## ═══ 2. UNA ONTOLOGÍA DE PIZZAS ═══════════════════════════════════════════

#=
Un ejemplo clásico de las ontologías (los cursos de Protégé usan uno
parecido), reducido. Los roles: tieneIngrediente. Las inclusiones (⊑) dicen
de qué tipo es cada ingrediente; las definiciones (≡), qué es cada pizza.
=#

## ─── 2.1 Conceptos y TBox ───────────────────────────────────────────────

pizzas = tbox([
    "Carne ⊑ Ingrediente",
    "Verdura ⊑ Ingrediente ⊓ ¬Carne",
    "Queso ⊑ Ingrediente ⊓ ¬Carne ⊓ ¬Verdura",
    "Jamon ⊑ Carne",
    "Pimiento ⊑ Verdura",
    "Mozzarella ⊑ Queso",
    "Pizza ⊑ ¬Ingrediente",
    "PizzaConCarne ≡ Pizza ⊓ ∃tieneIngrediente.Carne",
    "PizzaVegetariana ≡ Pizza ⊓ ∀tieneIngrediente.¬Carne",
    "PizzaConQueso ≡ Pizza ⊓ ∃tieneIngrediente.Queso",
    "Margarita ≡ Pizza ⊓ ∃tieneIngrediente.Mozzarella ⊓ ∀tieneIngrediente.(Mozzarella ⊔ Tomate)",
    "Tomate ⊑ Verdura",
    "Hawaiana ≡ Pizza ⊓ ∃tieneIngrediente.Jamon ⊓ ∃tieneIngrediente.Pina",
    "Pina ⊑ Verdura",
])

for (c, d) in [("Margarita", "PizzaVegetariana"), ("Margarita", "PizzaConQueso"),
               ("Hawaiana", "PizzaConCarne"), ("Hawaiana", "PizzaVegetariana")]
    println(rpad("¿$c ⊑ $d?", 38), subsumido(c, d; tbox = pizzas))
end

## ─── 2.2 Clasificar ─────────────────────────────────────────────────────

mostrar_taxonomia(taxonomia(pizzas))

#=
Nadie ha escrito que la margarita sea vegetariana: se deduce de que todos sus
ingredientes son mozzarella o tomate, que no son carne.
=#

## ─── 2.3 Errores de diseño: conceptos insatisfactibles ──────────────────

#=
Un concepto insatisfactible es casi siempre un error: nada puede cumplirlo.
Una "pizza vegetariana con jamón" lo es. Con traza, se ve por qué.
=#

println(satisfactible("PizzaVegetariana ⊓ ∃tieneIngrediente.Jamon"; tbox = pizzas))
tableau("PizzaVegetariana ⊓ ∃tieneIngrediente.Jamon"; tbox = pizzas, traza = true)[1]

## ─── 2.4 Un restaurante (ABox) ──────────────────────────────────────────

carta = abox([
    "Pizza(laDeLaCasa)", "tieneIngrediente(laDeLaCasa, jamonSerrano)", "Jamon(jamonSerrano)",
    "Pizza(verde)", "(∀tieneIngrediente.Verdura)(verde)", "tieneIngrediente(verde, pimientoRojo)",
    "Pizza(sorpresa)",
])
println("¿Carta consistente? ", consistente(carta; tbox = pizzas))
for p in (:laDeLaCasa, :verde, :sorpresa), c in ("PizzaConCarne", "PizzaVegetariana")
    println(rpad("¿$p es $c?", 36), es_instancia(carta, p, c; tbox = pizzas))
end

#=
De la "sorpresa" no se sabe nada: no se deduce que sea vegetariana ni que
lleve carne (mundo abierto). Y si añadimos que la "verde" lleva jamón, la carta
deja de ser consistente:
=#

carta_mal = abox(["Pizza(verde)", "(∀tieneIngrediente.Verdura)(verde)", "tieneIngrediente(verde, j)", "Jamon(j)"])
println("¿Consistente con jamón en la verde? ", consistente(carta_mal; tbox = pizzas))


## ═══ 3. UN GRAFO DE CONOCIMIENTO DE PELÍCULAS ══════════════════════════════

#=
Datos inventados, al estilo de Wikidata: tripletas (sujeto, predicado, objeto).
=#

cine = grafo_conocimiento([
    (:Pelicula1, :dirigida_por, :Directora1),   (:Pelicula1, :genero, :Drama),
    (:Pelicula2, :dirigida_por, :Directora1),   (:Pelicula2, :genero, :Comedia),
    (:Pelicula3, :dirigida_por, :Director2),    (:Pelicula3, :genero, :Drama),
    (:Pelicula1, :actua, :ActorA),  (:Pelicula1, :actua, :ActorB),
    (:Pelicula2, :actua, :ActorB),  (:Pelicula3, :actua, :ActorA),
    (:Pelicula3, :actua, :ActorC),
    (:Directora1, :nacida_en, :Sevilla), (:Director2, :nacida_en, :Bilbao),
])

## ─── 3.1 Consultas ──────────────────────────────────────────────────────

println("Dramas y su director:")
for r in consultar_grafo(cine, [("?p", :genero, :Drama), ("?p", :dirigida_por, "?d")])
    println("  ", r["?p"], " — ", r["?d"])
end

println("Parejas de actores que han coincidido en alguna película:")
parejas = Set()
for r in consultar_grafo(cine, [("?p", :actua, "?a"), ("?p", :actua, "?b")])
    string(r["?a"]) < string(r["?b"]) && push!(parejas, (r["?a"], r["?b"], r["?p"]))
end
foreach(x -> println("  ", x[1], " y ", x[2], " en ", x[3]), sort(collect(parejas); by = string))

dibujar_tripletas(cine; titulo = "Películas")

## ─── 3.2 Reglas propias ─────────────────────────────────────────────────

#=
Una regla: si una persona actúa en una película dirigida por alguien, ha
trabajado con esa persona. Otra: trabajar con alguien es simétrico.
=#

reglas = [
    [("?p", :actua, "?a"), ("?p", :dirigida_por, "?d")] => [("?a", :trabajo_con, "?d")],
    [("?x", :trabajo_con, "?y")] => [("?y", :trabajo_con, "?x")],
]
println("Tripletas nuevas: ", aplicar_reglas!(cine, reglas))
println("Con quién ha trabajado Directora1: ",
        sort([string(r["?x"]) for r in consultar_grafo(cine, [(:Directora1, :trabajo_con, "?x")])]))


## ═══ 4. PROPUESTAS ════════════════════════════════════════════════════════

#=
1. Añade a la red de vehículos un `:Patinete` (dos ruedas, eléctrico) y
   resuelve el conflicto del motor de la bici eléctrica dando la propiedad
   directamente a `:BiciElectrica`.
2. En la ontología de pizzas, define `PizzaPicante` (con algún ingrediente
   picante) y comprueba qué pizzas de la carta lo son. ¿Qué tienes que decir de
   los ingredientes para que se deduzca?
3. Escribe una `PizzaSinQueso ≡ Pizza ⊓ ∀tieneIngrediente.¬Queso` y comprueba
   que es disjunta de `PizzaConQueso` (su conjunción es insatisfactible).
4. Implementa la regla de RDFS "si p es simétrica, (x p y) implica (y p x)"
   con un predicado `:tipo` y una clase `:Simetrica`, como datos, en lugar de
   escribir una regla para cada propiedad.
5. Construye el grafo del mapa de conceptos del libro (capítulo, sección «El
   mapa de este libro») y busca los conceptos que más veces aparecen como
   requisito. ¿Son los que esperabas?
=#
