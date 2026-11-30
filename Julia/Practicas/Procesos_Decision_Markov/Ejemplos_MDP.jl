#============================================================================

Ejemplos_MDP.jl — Procesos de Decisión de Markov y Q-learning

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `MDP.jl`, con:
  * la estructura `MDP` (estados, acciones, transiciones T, recompensas R, γ);
  * evaluación de políticas (iterativa y exacta) y política voraz;
  * los métodos de programación dinámica: iteración del valor, de Gauss-Seidel
    y de la política;
  * simulación de políticas y aprendizaje por refuerzo (sin conocer el
    modelo): Q-learning, SARSA, `experiencias` (para entrenar una red que
    aproxime Q) y REINFORCE (gradiente de la política);
  * `mundo_rejilla`, que construye mundos de casillas con terminales y muros;
  * POMDP (el agente no ve el estado): `POMDP`, `actualizar_creencia`, `pbvi`,
    `accion_creencia`, `qmdp`, `simular_pomdp` y `problema_tigre`.
Las funciones de valor y las políticas son diccionarios: U[s] y π[s].

ÍNDICE
  0. Preparación
  1. Un MDP escrito a mano: la cadena
  2. Un mundo de casillas
  3. Evaluar políticas
  4. Iteración del valor, de Gauss-Seidel y de la política
  5. Recompensas, descuento y riesgo
  6. El mundo de 4×3 con un muro
  7. Q-learning
  8. SARSA y el acantilado
  9. Q-learning con una red neuronal
 10. Gradiente de la política: REINFORCE
 11. Un MDP que no es un laberinto: mantenimiento de una máquina
 12. Observabilidad parcial: POMDP
       12.1 El tigre: ¿cuánto hay que escuchar?
       12.2 Un médico que puede pedir una prueba
       12.3 El precio de la prueba
       12.4 QMDP frente a PBVI en el médico
 13. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/MDP.jl")   # Procesos de Decisión de Markov y Q-learning
include("../../IALib/Vis.jl")   # Visualización (carga también Plots)


## ═══ 1. UN MDP ESCRITO A MANO: LA CADENA ══════════════════════════════════

#=
Cinco estados en fila. En cada uno se puede :quedarse o :continuar al
siguiente; solo continuar desde el estado 4 da recompensa (10). El 5 es el
final de la cadena, del que ya no se sale.
T(s, a) devuelve los sucesores posibles con su probabilidad: s′ => T(s′|s,a).
=#

T_cadena(s, a) = (s == 5 || a == :quedarse) ? [s => 1.0] : [s + 1 => 1.0]
R_cadena(s, a) = (s == 4 && a == :continuar) ? 10.0 : 0.0
cadena = MDP(collect(1:5), [:quedarse, :continuar], T_cadena, R_cadena, 0.9)

sol_cadena = iteracion_valor(cadena)
sol_cadena.U        # U(1) = 10 γ³: la recompensa llega 3 pasos después de salir del estado 1
sol_cadena.π


## ═══ 2. UN MUNDO DE CASILLAS ══════════════════════════════════════════════

#=
El mundo de juguete del tema: 4×4 casillas, una meta (+1) y dos bombas (−1).
Cada movimiento sale bien con probabilidad 0.8 y se desvía a cada lado con
probabilidad 0.1. Casilla (i, j) = fila i (la 1, arriba) y columna j.
=#

bombas = Dict((2, 4) => 1.0, (3, 2) => -1.0, (3, 4) => -1.0)
mundo = mundo_rejilla(4, 4; terminales = bombas, r_paso = -0.04, γ = 0.99)

sucesores(mundo, (3, 3), :arriba)      # intentando subir desde (3, 3)
acciones(mundo, (2, 4))                # en una casilla terminal solo se puede salir


## ═══ 3. EVALUAR POLÍTICAS ═════════════════════════════════════════════════

# Una política es un diccionario casilla => acción
arriba = Dict(s => :arriba for s in mundo.estados if s isa Tuple)

U_iterativa = evaluar_politica_iterativa(mundo, arriba; iteraciones = 3000)
U_exacta = evaluar_politica(mundo, arriba)       # resuelve (I − γ T^π) U = R^π
maximum(abs(U_exacta[s] - U_iterativa[s]) for s in mundo.estados)

dibujar_valores(U_exacta; politica = arriba, flechas = FLECHAS, titulo = "Siempre hacia arriba")

# La utilidad es una ESPERANZA: la media de muchas simulaciones se acerca a U
vi = iteracion_valor(mundo)
utilidades = [simular(mundo, vi.π, (4, 1); semilla = k).utilidad for k in 1:5000]
println("Media de las simulaciones: ", sum(utilidades) / length(utilidades), "   U*(4, 1) = ", vi.U[(4, 1)])


## ═══ 4. ITERACIÓN DEL VALOR, DE GAUSS-SEIDEL Y DE LA POLÍTICA ═════════════

vi = iteracion_valor(mundo)
gs = gauss_seidel(mundo)
ip = iteracion_politica(mundo; π = arriba)

println("Iteración del valor: ", length(vi.residuos), " iteraciones")
println("Gauss-Seidel:        ", length(gs.residuos), " iteraciones")
println("Iteración de la política: ", length(ip.historial), " políticas")
println("¿La misma política? ", vi.π == gs.π == ip.π)

dibujar_valores(vi.U; politica = vi.π, flechas = FLECHAS, decimales = 3, titulo = "U* y π*")

# Cómo se propaga la recompensa desde los terminales
animar(vi.historial[1:15], U -> dibujar_valores(U; titulo = "Iteración del valor"); archivo = "iteracion_valor.gif")

# El residuo de Bellman decrece de forma geométrica (una recta en escala logarítmica)
dibujar_curvas(["Iteración del valor" => vi.residuos, "Gauss-Seidel" => gs.residuos];
               escala_log = true, ylabel = "Residuo de Bellman")


## ═══ 5. RECOMPENSAS, DESCUENTO Y RIESGO ═══════════════════════════════════

#=
La política óptima depende mucho de la recompensa por paso: con un coste
grande, compensa arriesgarse (o incluso tirarse a una bomba); con uno pequeño,
dar un rodeo seguro; y con una recompensa positiva, no terminar nunca.
=#

figs = [begin
            sol = iteracion_valor(mundo_rejilla(4, 4; terminales = bombas, r_paso = r, γ = 0.99))
            dibujar_valores(sol.U; politica = sol.π, flechas = FLECHAS, titulo = "r_paso = $r")
        end for r in [-0.6, -0.04, -0.001, 0.02]]
juntar(figs...; columnas = 2)

# Y del factor de descuento: con γ pequeño, el agente es "impaciente"
figs = [begin
            sol = iteracion_valor(mundo_rejilla(4, 4; terminales = bombas, r_paso = 0.0, γ = γ))
            dibujar_valores(sol.U; politica = sol.π, flechas = FLECHAS, titulo = "γ = $γ")
        end for γ in [0.5, 0.9, 0.999]]
juntar(figs...; columnas = 3)


## ═══ 6. EL MUNDO DE 4×3 CON UN MURO ═══════════════════════════════════════

#=
El ejemplo clásico de Russell y Norvig (Artificial Intelligence: A Modern
Approach): 3 filas y 4 columnas, un muro en el centro, la meta (+1) arriba a la
derecha y una trampa (−1) debajo de ella. Con r_paso = −0.04 y γ = 1 se
obtienen los valores del libro (0.812 en la esquina superior izquierda...).
=#

aima = mundo_rejilla(3, 4; terminales = Dict((1, 4) => 1.0, (2, 4) => -1.0), muros = [(2, 2)],
                     r_paso = -0.04, γ = 1.0)
sol_aima = iteracion_valor(aima)
dibujar_valores(sol_aima.U; politica = sol_aima.π, flechas = FLECHAS, decimales = 3, titulo = "Mundo 4×3")


## ═══ 7. Q-LEARNING ════════════════════════════════════════════════════════

#=
Q-learning NO usa T ni R: solo actúa (`paso`) y observa. Con suficientes
episodios, su política se acerca a la óptima.
=#

ql = q_learning(mundo, (4, 1); episodios = 5000, α = 0.1, ε = 0.2, semilla = 1)
π_q = politica_de_Q(mundo, ql.Q)
println("Casillas con una acción distinta de la óptima: ", [s for s in keys(vi.π) if π_q[s] != vi.π[s]])
juntar(dibujar_valores(valores_de_Q(mundo, ql.Q); politica = π_q, flechas = FLECHAS, titulo = "Q-learning"),
       dibujar_valores(vi.U; politica = vi.π, flechas = FLECHAS, titulo = "Iteración del valor"))

# Cómo influyen la exploración (ε) y la tasa de aprendizaje (α): media móvil de la utilidad
media_movil(v; n = 200) = [sum(v[k-n+1:k]) / n for k in n:length(v)]
curvas = [("ε = $ε, α = $α" => media_movil(q_learning(mundo, (4, 1); episodios = 5000, α = α, ε = ε, semilla = 1).utilidades))
          for (ε, α) in [(0.05, 0.1), (0.2, 0.1), (0.5, 0.1), (0.2, 0.5)]]
dibujar_curvas(curvas; xlabel = "Episodio", ylabel = "Utilidad media", umbral = vi.U[(4, 1)])


## ═══ 8. SARSA Y EL ACANTILADO ═════════════════════════════════════════════

#=
SARSA corrige Q con la acción que el agente VA A HACER (con su exploración),
no con la mejor: aprende el valor de la política que sigue ("on-policy").
En el acantilado (Sutton y Barto), Q-learning aprende el camino óptimo junto
al borde, pero se cae mientras explora; SARSA aprende un camino más seguro.
=#

borde = merge(Dict((4, 12) => 0.0), Dict((4, j) => -100.0 for j in 2:11))
acantilado = mundo_rejilla(4, 12; terminales = borde, r_paso = -1.0, γ = 1.0, exito = 1.0)
ql_ac = q_learning(acantilado, (4, 1); episodios = 500, α = 0.5, ε = 0.1, semilla = 1)
sa_ac = sarsa(acantilado, (4, 1); episodios = 500, α = 0.5, ε = 0.1, semilla = 1)
juntar(dibujar_valores(valores_de_Q(acantilado, ql_ac.Q); politica = politica_de_Q(acantilado, ql_ac.Q),
                       flechas = FLECHAS, valores = false, titulo = "Q-learning"),
       dibujar_valores(valores_de_Q(acantilado, sa_ac.Q); politica = politica_de_Q(acantilado, sa_ac.Q),
                       flechas = FLECHAS, valores = false, titulo = "SARSA"); columnas = 1)
media_movil20(v) = [sum(v[k-19:k]) / 20 for k in 20:length(v)]
dibujar_curvas(["Q-learning" => media_movil20(ql_ac.utilidades), "SARSA" => media_movil20(sa_ac.utilidades)];
               xlabel = "Episodio", ylabel = "Utilidad (media móvil)", ylims = (-120, 0))


## ═══ 9. Q-LEARNING CON UNA RED NEURONAL ════════════════════════════════════

#=
Q-learning AJUSTADO: el agente explora al azar y guarda las transiciones
(experiencias); después, una red aprende Q con ellas, como un problema de
regresión que se repite (los objetivos r + γ max Q(s′, ·) se recalculan con la
red de cada ronda). La red solo ve las coordenadas de la casilla: tiene que
generalizar.
=#

include("../../IALib/NN.jl")
using .NN
Random.seed!(1)

casillas = [s for s in mundo.estados if s isa Tuple && acciones(mundo, s) != [:salir]]
memoria = filter(e -> e[2] != :salir, experiencias(mundo, casillas; n = 3000))
ACCIONES = [:arriba, :abajo, :izquierda, :derecha]
describir(s) = Float32[(s[1] - 2.5) / 1.5, (s[2] - 2.5) / 1.5]
X = reduce(vcat, [permutedims(describir(s)) for (s, a, r, s′) in memoria])
sig_red = [i for (i, e) in enumerate(memoria) if acciones(mundo, e[4]) != [:salir]]
X_sig = reduce(vcat, [permutedims(describir(memoria[i][4])) for i in sig_red])
valor_final = [acciones(mundo, e[4]) == [:salir] ? Float32(recompensa(mundo, e[4], :salir)) : 0f0 for e in memoria]

red = Network([2, 32, 32, 4], [relu, relu, lineal])
for ronda in 1:20
    siguiente = copy(valor_final)
    siguiente[sig_red] = vec(maximum(predecir(red, X_sig), dims = 2))
    Y = predecir(red, X)
    for (k, (s, a, r, s′)) in enumerate(memoria)
        Y[k, findfirst(==(a), ACCIONES)] = r + Float32(mundo.γ) * siguiente[k]
    end
    fit!(red, X, Y; epochs = 15, batch_size = 64, optimizer = Adam(eta = 0.003), verbose = false)
end
Q_red = predecir(red, reduce(vcat, [permutedims(describir(s)) for s in casillas]))
π_red = Dict(s => ACCIONES[argmax(Q_red[i, :])] for (i, s) in enumerate(casillas))
println("Casillas en las que la red no elige la acción óptima: ", [s for s in casillas if π_red[s] != vi.π[s]])


## ═══ 10. GRADIENTE DE LA POLÍTICA: REINFORCE ═══════════════════════════════

#=
Se aprende DIRECTAMENTE una política estocástica (softmax con una preferencia
por acción y estado): tras cada episodio, sube la probabilidad de lo que salió
mejor que la media (la línea base) y baja la de lo que salió peor.
=#

rf = reinforce(mundo, (4, 1); episodios = 3000, α = 0.1, semilla = 1)
rf_sin = reinforce(mundo, (4, 1); episodios = 3000, α = 0.1, linea_base = false, semilla = 1)
politica_softmax(mundo, rf.θ, (4, 1))           # probabilidades de cada acción en la salida
movil(v) = [sum(v[k-99:k]) / 100 for k in 100:length(v)]
juntar(dibujar_valores(evaluar_politica(mundo, rf.π); politica = rf.π, flechas = FLECHAS, titulo = "REINFORCE"),
       dibujar_curvas(["con línea base" => movil(rf.utilidades), "sin línea base" => movil(rf_sin.utilidades)];
                      xlabel = "Episodio", ylabel = "Utilidad (media móvil)", umbral = vi.U[(4, 1)]))


## ═══ 11. UN MDP QUE NO ES UN LABERINTO: MANTENIMIENTO DE UNA MÁQUINA ══════

#=
Una máquina puede estar :nueva, :usada o :averiada. Cada día produce un
beneficio (10, 6 o 0) y se puede :seguir, :revisar (cuesta 3 y la deja como
usada) o :reparar (cuesta 15 y la deja nueva). Si se sigue, la máquina se
desgasta con cierta probabilidad. ¿Cuándo compensa revisarla o repararla?
=#

beneficio = Dict(:nueva => 10.0, :usada => 6.0, :averiada => 0.0)

function T_maquina(s, a)
    a == :reparar && return [:nueva => 1.0]
    a == :revisar && return [:usada => 1.0]
    s == :nueva && return [:nueva => 0.7, :usada => 0.3]
    s == :usada && return [:usada => 0.6, :averiada => 0.4]
    return [:averiada => 1.0]                 # averiada y sin reparar, sigue averiada
end

function R_maquina(s, a)
    coste = a == :reparar ? 15.0 : (a == :revisar ? 3.0 : 0.0)
    return beneficio[s] - coste
end

maquina = MDP([:nueva, :usada, :averiada], [:seguir, :revisar, :reparar], T_maquina, R_maquina, 0.95)
sol_maquina = iteracion_valor(maquina)
sol_maquina.π
sol_maquina.U


## ═══ 12. OBSERVABILIDAD PARCIAL: POMDP ════════════════════════════════════

#=
En un POMDP el agente no ve el estado: decide con su CREENCIA b (un vector de
probabilidades, en el orden de `p.estados`), que actualiza tras cada acción y
observación con `actualizar_creencia`. `pbvi` aproxima la función de valor con
vectores alfa en un conjunto de creencias; `accion_creencia(alfas, b)` es la
política. `qmdp` es la aproximación barata que supone que el estado se verá
tras un paso.
=#

## ─── 12.1 El tigre: ¿cuánto hay que escuchar? ───────────────────────────

# Con un oído menos fiable, hay que escuchar más veces antes de abrir.
# La creencia solo depende de la diferencia entre las veces que se oye a cada
# lado: contamos cuántas veces seguidas hay que oírlo en el mismo lado para abrir.
B_tigre = [[x, 1 - x] for x in 0:0.01:1]
for acierto in (0.65, 0.75, 0.85, 0.95)
    tigre_a = problema_tigre(; acierto = acierto)
    alfas_a = pbvi(tigre_a, B_tigre)
    umbral = minimum(x for x in 0:0.001:1 if accion_creencia(alfas_a, [x, 1 - x]) == :abrir_der)
    b, veces = [0.5, 0.5], 0
    while accion_creencia(alfas_a, b) == :escuchar && veces < 50
        b = actualizar_creencia(tigre_a, b, :escuchar, :oye_izq)
        veces += 1
    end
    println("acierto = ", acierto, ":  abre si b ≥ ", rpad(umbral, 6), "  tras oírlo ", veces,
            " veces en el mismo lado;  U(0,5) = ", round(valor_creencia(alfas_a, [0.5, 0.5]), digits = 2))
end

## ─── 12.2 Un médico que puede pedir una prueba ──────────────────────────

#=
Un problema de diseño propio (los números son inventados). Llega un paciente
que está enfermo con probabilidad 0,3. El médico puede:
  :tratar     → +10 si está enfermo (se cura); −5 si está sano (tratamiento inútil)
  :dar_alta   → +2 si está sano; −20 si está enfermo
  :prueba     → coste `c`; da :positivo o :negativo con una sensibilidad de 0,9
                (positivo si está enfermo) y una especificidad de 0,8 (negativo
                si está sano)
Tras tratar o dar el alta llega un paciente nuevo. ¿Cuándo merece la pena la
prueba? Como en el capítulo de Razonamiento Probabilístico, una prueba
positiva no da la certeza: hay que combinarla con la prevalencia.
=#

function problema_medico(; coste_prueba = 1.0, prevalencia = 0.3, γ = 0.95)
    estados = [:enfermo, :sano]
    nuevo = [:enfermo => prevalencia, :sano => 1 - prevalencia]
    T(s, a) = a == :prueba ? [s => 1.0] : nuevo
    function O(a, s′)
        a != :prueba && return [:nada => 1.0]
        return s′ == :enfermo ? [:positivo => 0.9, :negativo => 0.1] : [:positivo => 0.2, :negativo => 0.8]
    end
    function R(s, a)
        a == :prueba && return -coste_prueba
        a == :tratar && return s == :enfermo ? 10.0 : -5.0
        return s == :sano ? 2.0 : -20.0
    end
    return POMDP(estados, [:tratar, :dar_alta, :prueba], [:positivo, :negativo, :nada], T, O, R, γ)
end

medico = problema_medico()
alfas_medico = pbvi(medico, B_tigre)      # (B_tigre: 101 creencias de dos estados)
dibujar_vectores_alfa(alfas_medico; titulo = "El médico (prueba de coste 1)", xlabel = "b(enfermo)")

## ─── 12.3 El precio de la prueba ────────────────────────────────────────

for c in (0.5, 1.0, 2.0, 4.0, 8.0)
    med = problema_medico(; coste_prueba = c)
    al = pbvi(med, B_tigre)
    zona = [x for x in 0:0.01:1 if accion_creencia(al, [x, 1 - x]) == :prueba]
    texto = isempty(zona) ? "nunca pide la prueba" : "pide la prueba si b(enfermo) está entre $(minimum(zona)) y $(maximum(zona))"
    println("coste ", rpad(c, 4), ": ", texto, ";  con b = 0,3 hace ", accion_creencia(al, [0.3, 0.7]))
end

#=
Al encarecerse, la prueba solo compensa en una franja cada vez más estrecha de
creencias, las más dudosas; fuera de ella, el médico decide sin probarla.
Es el VALOR DE LA INFORMACIÓN: informarse merece la pena cuando puede cambiar
la decisión y lo que se arriesga al equivocarse supera lo que cuesta.
=#

## ─── 12.4 QMDP frente a PBVI en el médico ───────────────────────────────

Q_medico = qmdp(medico)
for (nombre, π) in [("QMDP", politica_qmdp(medico, Q_medico)), ("PBVI", b -> accion_creencia(alfas_medico, b))]
    u = [simular_pomdp(medico, π, k % 10 < 3 ? :enfermo : :sano, [0.3, 0.7]; pasos = 300, semilla = k).utilidad
         for k in 1:200]
    println(rpad(nombre, 5), " con b = 0,3 hace ", rpad(π([0.3, 0.7]), 9), "   utilidad media: ", round(sum(u) / 200, digits = 2))
end

#=
QMDP cree que verá el estado en el siguiente paso, así que para él la prueba
solo cuesta: nunca la pide, y decide con la prevalencia.
=#


## ═══ 13. PROPUESTAS ═══════════════════════════════════════════════════════

#=
  1. En el mundo de 4×4, busca el valor de r_paso a partir del cual la política
     óptima deja de dar el rodeo por la izquierda en la casilla (3, 1).
  2. Cambia la probabilidad de éxito de los movimientos (`exito` en
     `mundo_rejilla`): ¿qué pasa con exito = 1 (mundo determinista)? ¿Y con 0.5?
  3. Compara el número de iteraciones de la iteración del valor y de
     Gauss-Seidel en mundos más grandes (10×10, 20×20) y con γ = 0.9, 0.99, 0.999.
  4. En el MDP de la máquina, ¿a partir de qué coste de reparación deja de
     compensar repararla? Hazlo variando el coste y resolviendo de nuevo.
  5. Q-learning con una política ε-voraz con ε DECRECIENTE (por ejemplo,
     ε = 1/k en el episodio k): copia `q_learning` y modifícalo. ¿Aprende antes?
  6. En el acantilado, compara Q-learning y SARSA con ε = 0.01, 0.1 y 0.3:
     ¿cómo cambian los caminos aprendidos y la utilidad durante el aprendizaje?
     ¿Y si ε disminuye con los episodios?
  7. En la red de la sección 9, cambia la descripción de la casilla (añade, por
     ejemplo, la distancia a la meta) o el número de experiencias: ¿mejora la
     política? (Ver el proyecto "Q-learning con una red neuronal".)
  8. REINFORCE con una política lineal: en lugar de una preferencia θ[s, a]
     por cada estado, usa θ_a · describir(s). ¿Generaliza a las casillas que
     visita poco?
  9. En el médico, cambia la prevalencia (0,05; 0,3; 0,6): ¿cambia la franja de
     creencias en la que pide la prueba? ¿Y si la prueba es más sensible?
 10. Haz que, en el tigre, el tigre cambie de puerta con probabilidad 0,1 en
     cada paso en que se escucha (cambia T). ¿Cómo cambia la creencia tras
     varias observaciones iguales? ¿Y la política? (Ver el proyecto "Decidir
     sin ver el estado".)
=#
