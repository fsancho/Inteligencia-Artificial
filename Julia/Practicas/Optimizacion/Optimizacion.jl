#============================================================================

Optimizacion.jl — Optimización: Templado Simulado y Descenso por Gradiente

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado una librería propia, `Opt.jl`, con los
algoritmos de optimización vistos en clase:
  * Ascenso de colinas (`ascenso_colinas`, `ascenso_colinas_estocastico`)
  * Templado Simulado (`SA`)
  * Descenso por gradiente (`gradient_descent`) y SGD por mini-batches (`sgd`)
  * Variantes: `gd_momentum`, `nesterov`, `adagrad`, `rmsprop`, `adam`
  * (Complemento) Enjambre de partículas (`swarmFit`), usado en
    `aplicaciones_practicas.jl`
Todos reciben como ARGUMENTO la función a minimizar (y el generador de vecinos
o el gradiente). Para VER lo que hacen usamos la librería de visualización del
libro, `Vis.jl`, y "espiamos" esas funciones sin tocar los algoritmos.

ÍNDICE
  0. Preparación
  PARTE I. TEMPLADO SIMULADO (Y ALGORITMOS GENÉTICOS)
  1. Las N reinas (y el ascenso de colinas frente al templado)
  2. Subconjunto de suma nula
  3. Coloreado de grafos
  4. Cuadrados mágicos
  5. El ganadero (mochila), también con un algoritmo genético
  6. Cartas 36/360
  7. El viajante (TSP), también con un algoritmo genético
  8. Corte máximo de un grafo (max-cut)
  9. Optimización de funciones reales
  PARTE II. DESCENSO POR GRADIENTE
 10. El ejemplo de la teoría: efecto de la tasa de aprendizaje
 11. Regresión lineal: GD y SGD
 12. Comparación de variantes en la función de Rosenbrock
 13. Diferenciación automática por dentro: números duales
  PARTE III. MODELAR PROBLEMAS PARA EL DESCENSO POR GRADIENTE
 14. ¿Dónde pongo el almacén?
 15. Localización de un visor VR con balizas
 16. Ley de enfriamiento de un café (y las unidades)
 17. Mezcla de piensos al mínimo coste (restricciones como penalizaciones)
 18. Ruta de un dron esquivando un obstáculo
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

using Random, Statistics, LinearAlgebra
using ForwardDiff            # Derivadas automáticas (para no calcular gradientes a mano)
include("../../IALib/Opt.jl")   # Algoritmos de optimización
include("../../IALib/Vis.jl")   # Visualización (carga también Plots)

#=
ESPIAR SIN TOCAR LOS ALGORITMOS

`SA` solo devuelve el mejor estado y su energía, y los métodos de gradiente
devuelven `history = [(f(θ), ‖∇f(θ)‖), ...]`, pero no los puntos θ por los que
pasan. Como los algoritmos reciben FUNCIONES como argumento, podemos darles
versiones "espía" que, además de hacer su trabajo, apuntan lo que ven:

  - `registrar_llamadas(f)` (de Vis.jl) apunta el argumento de CADA llamada.
    Con el gradiente nos da la trayectoria del descenso.
  - El Templado Simulado hace cientos de miles de llamadas: guardarlas todas
    sería demasiado. `registrar_llamadas(f; cada = k)` guarda solo una de cada
    k llamadas. Espiando `vecino`, que recibe en cada llamada el ESTADO
    ACTUAL, vemos cómo avanza el templado.
=#


#============================================================================
PARTE I. TEMPLADO SIMULADO

Recordatorio de la llamada (ver `?SA`):

    SA(Energia, s0, Rep, vecino, T_min, tasa_T, ac_eq; T0 = 1.0)

En cada temperatura se prueban `Rep` vecinos; la temperatura baja un `tasa_T` %
en cada ciclo, desde `T0` hasta `T_min`. Un vecino peor se acepta con
probabilidad exp(-ΔE/T), así que `T0` debe estar en la escala de los ΔE del
problema: en varios ejemplos la ajustamos.
============================================================================#


#============================================================================
1. LAS N REINAS

En un tablero de ajedrez de tamaño N×N, situar N reinas de manera que ninguna
amenace a otra (una reina amenaza a cualquier figura que esté en su misma fila,
columna, o diagonales).

Representación: un vector de N posiciones donde la posición i indica la fila de
la reina i-ésima (así, cada reina ocupa una columna distinta).
============================================================================#

## ─── 1.1 Vecinos, energía y templado ─────────────────────────────────────

# Un vecino: modificar al azar uno de los valores (también elegido al azar)
function vecino(s)
    N = length(s)
    s1 = copy(s)
    i = rand(1:N)       # Elegimos una reina al azar
    s1[i] = rand(1:N)   # y la cambiamos de fila (en la misma columna)
    return s1
end

# ¿La reina de la columna i amenaza a la de la columna j en el estado s?
function amenaza(i, j, s)
    eli = s[i]
    elj = s[j]
    return (eli == elj || abs(elj - eli) == abs(j - i)) ? 1 : 0
end

# Energía: número total de pares de reinas que se amenazan (0 ⇔ solución)
function amenazas(s)
    N = length(s)
    res = 0
    for i in 1:N
        for j in (i+1):N
            res += amenaza(i, j, s)
        end
    end
    return res
end

# Estado inicial aleatorio
N_reinas = 20
s0_reinas = rand(1:N_reinas, N_reinas)

# Ejecutamos Templado simulado a partir del estado anterior
solReinas, amReinas = SA(amenazas, s0_reinas, 1000, vecino, 0.0001, 1.0, true)

## ─── 1.2 La solución, dibujada ───────────────────────────────────────────

# Las reinas que se amenazan aparecen en rojo, unidas por una línea
plot(dibujar_reinas(s0_reinas; titulo = "Estado inicial: $(amenazas(s0_reinas)) amenazas"),
     dibujar_reinas(solReinas; titulo = "Templado simulado: $amReinas amenazas"),
     size = (1000, 500))

## ─── 1.3 ¿Cómo evoluciona la energía? ────────────────────────────────────

# Espiamos `vecino`, que en cada llamada recibe el ESTADO ACTUAL del templado.
# Guardamos uno de cada 1000 (son casi un millón de llamadas) y calculamos su
# energía: así vemos cómo evoluciona el estado actual sin tocar SA.
vecino_espia, estados_reinas = registrar_llamadas(vecino; cada = 1000)
sol_espiada, am_espiada = SA(amenazas, s0_reinas, 1000, vecino_espia, 0.0001, 1.0, true)
energias_reinas = amenazas.(estados_reinas)

# Al principio (T alta) se aceptan muchos empeoramientos y la energía oscila;
# al enfriarse, casi solo se aceptan mejoras y la curva se estabiliza.
# `accumulate(min, v)` da el mínimo acumulado: la mejor energía vista hasta cada momento
dibujar_curvas(["estado actual" => energias_reinas,
                "mejor hasta el momento" => accumulate(min, energias_reinas)];
               x = 1000 .* (0:length(energias_reinas)-1),
               xlabel = "Vecinos evaluados", ylabel = "Amenazas",
               titulo = "Templado simulado en las $N_reinas reinas")

# EJERCICIO: cambia tasa_T (1.0 → 10.0, enfriamiento rápido) y compara la curva.

## ─── 1.4 Animación: el estado actual a lo largo del templado ─────────────

# Con los mismos estados espiados: uno de cada 36 (unos 25 fotogramas) y,
# al final, el mejor estado que ha devuelto SA
fotogramas_reinas = vcat(estados_reinas[1:36:end], [sol_espiada])
animar(fotogramas_reinas, dibujar_reinas; fps = 3, archivo = "reinas_SA.gif")

## ─── 1.5 Ascenso de colinas frente a templado simulado ───────────────────

#=
El ASCENSO DE COLINAS solo se mueve a vecinos MEJORES, así que se detiene en
el primer óptimo local. Lo probamos en sus dos versiones:
  - de máxima pendiente: mira TODOS los vecinos (cambiar una reina de fila:
    N·(N-1) vecinos) y va al mejor;
  - estocástico: prueba vecinos al azar (con la misma función `vecino` que el
    templado) y se mueve al primero que mejore.
Una forma sencilla de escapar de los óptimos locales es REINICIAR desde otro
estado aleatorio y quedarnos con el mejor resultado.
=#

# Todos los vecinos: cambiar la reina de una columna a cualquier otra fila
function todos_los_vecinos(s)
    N = length(s)
    resultado = Vector{Int}[]
    for i in 1:N, fila in 1:N
        if fila != s[i]
            s1 = copy(s)
            s1[i] = fila
            push!(resultado, s1)
        end
    end
    return resultado
end

s_max, E_max, pasos_max = ascenso_colinas(amenazas, s0_reinas, todos_los_vecinos)
s_est, E_est, pasos_est = ascenso_colinas_estocastico(amenazas, s0_reinas, vecino)
println("Máxima pendiente: $E_max amenazas tras $pasos_max pasos")
println("Estocástico:      $E_est amenazas tras $pasos_est mejoras")
println("Templado simulado: $amReinas amenazas")

plot(dibujar_reinas(s_max; titulo = "Ascenso de colinas: $E_max amenazas"),
     dibujar_reinas(solReinas; titulo = "Templado simulado: $amReinas amenazas"),
     size = (1000, 500))

##
# ¿Con qué frecuencia llega cada método a una solución (0 amenazas)?
# Repetimos desde 20 estados iniciales aleatorios distintos.
# (El templado tarda unos segundos en cada intento: unos 30 s en total.)
intentos = 20
exitos_colinas = 0
exitos_SA = 0
for _ in 1:intentos
    s_ini = rand(1:N_reinas, N_reinas)
    _, E_c, _ = ascenso_colinas(amenazas, s_ini, todos_los_vecinos)
    _, E_s = SA(amenazas, s_ini, 1000, vecino, 0.0001, 1.0, true)
    global exitos_colinas += (E_c == 0)
    global exitos_SA += (E_s == 0)
end
println("Soluciones encontradas en $intentos intentos:")
println("  ascenso de colinas: $exitos_colinas")
println("  templado simulado:  $exitos_SA")

# EJERCICIO: ascenso de colinas CON REINICIOS. Repite ascenso_colinas desde
# estados aleatorios hasta encontrar una solución. ¿Cuántos reinicios hacen
# falta, en media? ¿Es más rápido que el templado?


#============================================================================
2. SUBCONJUNTO DE SUMA NULA

Dado un conjunto I ⊂ Z, encontrar un subconjunto suyo de suma nula. Es decir,
S ⊂ I tal que  Σ_{c ∈ S} c = 0.

Generamos al azar un conjunto I de enteros (entre -50 y 50) de tamaño ≤ 100, y
lo representamos como un vector con sus elementos. Un subconjunto se representa
con un vector de 0/1 del mismo tamaño:  S = { I[i] : s[i] = 1 }.
============================================================================#

## ─── 2.1 Modelo y templado ───────────────────────────────────────────────

conjunto_I = rand(-50:50, rand(1:100))

# Primer subconjunto/estado al azar
s0_subc = rand(0:1, length(conjunto_I))

# Vecino: añadir o quitar un elemento al azar de I (cambiar un 0 ↔ 1)
function cambia_set(s)
    s1 = copy(s)
    i = rand(1:length(s))
    s1[i] = 1 - s1[i]
    return s1
end

# Energía: valor absoluto de la suma de los elementos elegidos
function peso_subconjunto(s)
    return abs(sum(s .* conjunto_I))
end

# Los ΔE son del orden de las decenas (los elementos van de -50 a 50): T0 = 10
sol_sum_nula, suma_nula = SA(peso_subconjunto, s0_subc, 10, cambia_set, 0.001, 1.0, true; T0 = 10.0)

# Construimos el subconjunto de I que se ha encontrado como solución
subconjunto = conjunto_I[sol_sum_nula .== 1]
println("Subconjunto: $subconjunto\nSuma: $(sum(subconjunto))")

# OJO: el subconjunto vacío también suma 0. ¿Cómo modificarías la energía para
# evitar esa solución trivial?


#============================================================================
3. COLOREADO DE GRAFOS

Fijado un grafo G, determinar si existe un coloreado válido de G con K colores
(una asignación de colores a nodos tal que nodos conectados tengan colores
distintos), y en caso positivo, proporcionarlo.
============================================================================#

## ─── 3.1 Un grafo al azar y el templado ──────────────────────────────────

N_col = rand(10:20)        # Número de nodos
M_col = rand(N_col:2N_col) # Número de aristas
K_col = 4                  # Número de colores

todas_aristas_col = [(i, j) for i in 1:N_col for j in (i+1):N_col]
aristas_col = shuffle(todas_aristas_col)[1:M_col]
println("N = $N_col nodos, K = $K_col colores, M = $M_col aristas")

# Los estados son vectores s = [s1,...,sN], con si ∈ 1:K.
# Vecino: cambiar al azar el color de uno de los nodos
function vecino_col(s)
    s1 = copy(s)
    i = rand(1:N_col)
    s1[i] = rand(1:K_col)
    return s1
end

# Energía: número de aristas cuyos extremos tienen el mismo color
function errores_col(s)
    total_err = 0
    for (n1, n2) in aristas_col
        if s[n1] == s[n2]
            total_err += 1
        end
    end
    return total_err
end

s0_col = rand(1:K_col, N_col)
sol_col, err_col = SA(errores_col, s0_col, 100, vecino_col, 0.001, 1.0, true)
println("Coloreado: $sol_col\nNº de errores: $err_col")

## ─── 3.2 El coloreado, dibujado ──────────────────────────────────────────

# Lista de adyacencias Dict(nodo => vecinos), que es lo que recibe dibujar_grafo
G_col = Dict(v => Int[] for v in 1:N_col)
for (u, v) in aristas_col
    push!(G_col[u], v)
    push!(G_col[v], u)
end

dibujar_grafo(G_col; colores = Dict(v => sol_col[v] for v in 1:N_col),
              titulo = "Coloreado con $K_col colores: $err_col aristas con conflicto")


#============================================================================
4. CUADRADOS MÁGICOS

Un cuadrado mágico es una distribución de los números 1, ..., n² en un cuadrado
n×n de forma que los números de cada fila, columna y diagonal suman lo mismo
(la "constante mágica", n(n²+1)/2).
============================================================================#

## ─── 4.1 Modelo y templado ───────────────────────────────────────────────

N_mag = 4

# Un estado es una distribución de 1:N^2 en una matriz de N×N.
# Un vecino se consigue intercambiando 2 elementos cualesquiera de la matriz
function vecino_mag(s)
    s1 = copy(s)
    i1, j1, i2, j2 = rand(1:N_mag, 4)
    s1[i1, j1], s1[i2, j2] = s1[i2, j2], s1[i1, j1]
    return s1
end

# Energía: suma de los errores en todas las filas, columnas y diagonales
function err_mag(s)
    obj = sum(1:N_mag^2) / N_mag
    total_err = 0
    for i in 1:N_mag
        total_err += abs(sum(s[:, i]) - obj) + abs(sum(s[i, :]) - obj)
    end
    d1 = abs(sum([s[i, i] for i in 1:N_mag]) - obj)
    d2 = abs(sum([s[i, N_mag-i+1] for i in 1:N_mag]) - obj)
    total_err += d1 + d2
    return total_err
end

s0_mag = reshape(collect(1:N_mag^2), N_mag, N_mag)
sol_mag, err_mag_final = SA(err_mag, s0_mag, 100, vecino_mag, 0.001, 1.0, true; T0 = 10.0)
display(sol_mag)

## ─── 4.2 El cuadrado, dibujado ───────────────────────────────────────────

# Resaltamos las casillas de las filas que NO suman la constante mágica
obj_mag = sum(1:N_mag^2) ÷ N_mag
filas_mal = [(i, j) for i in 1:N_mag for j in 1:N_mag if sum(sol_mag[i, :]) != obj_mag]
dibujar_tablero(sol_mag; resaltar = filas_mal, color_resaltado = :mistyrose, ancho = 400,
                titulo = "Constante mágica $obj_mag · error $(round(Int, err_mag_final))")


#============================================================================
5. EL GANADERO (problema de la mochila)

Un ganadero tiene un rebaño de ovejas. Cada oveja tiene un peso y se vende por
un precio prefijado. Su camión puede cargar un peso máximo. ¿Qué ovejas llevar
al mercado para maximizar el precio total sin superar la carga del camión?
============================================================================#

## ─── 5.1 Modelo y templado ───────────────────────────────────────────────

N_ovejas = rand(10:50)
carga_max = rand(500:1000)
pesos_ovj = rand(20:80, N_ovejas)
precios_ovj = rand(50:300, N_ovejas)
println("$N_ovejas ovejas, carga máxima = $carga_max\n  Pesos: $pesos_ovj\n  Precios: $precios_ovj")

# Un estado es una lista binaria de longitud N indicando qué ovejas se llevan.
# Un vecino: cambiar la decisión sobre una oveja al azar
function vecino_ovj(s)
    s1 = copy(s)
    i = rand(1:N_ovejas)
    s1[i] = 1 - s[i]
    return s1
end

# Energía: -precio (minimizar -precio = maximizar precio) + penalización si
# se supera la carga (es una restricción manejada por penalización)
function energia_ovj(s)
    peso_total = sum(s .* pesos_ovj)
    precio_total = sum(s .* precios_ovj)
    penalizacion = peso_total > carga_max ? (peso_total - carga_max) : 0
    return -precio_total + 100 * penalizacion
end

# Quitar o poner una oveja cambia la energía en ~50-300: T0 = 100
s0_ovj = rand(0:1, N_ovejas)
sol_ovj, en_ovj = SA(energia_ovj, s0_ovj, 10, vecino_ovj, 0.001, 1.0, true; T0 = 100.0)
println("Peso final: $(sum(sol_ovj .* pesos_ovj)) (máximo $carga_max)")
println("Precio final: $(sum(sol_ovj .* precios_ovj))")

## ─── 5.2 Con un algoritmo genético ──────────────────────────────────────

# Una POBLACIÓN de 60 rebaños (cadenas de N_ovejas bits: Bool) evoluciona con
# selección por torneo, cruce de un punto y mutación de bits. La energía es la
# misma del templado (sirve igual con Bool que con 0/1).
sol_ag, en_ag, hist_ag = algoritmo_genetico(energia_ovj, () -> rand(Bool, N_ovejas), cruce_un_punto,
                                            x -> mutacion_bits(x); tamaño = 60, generaciones = 200)
println("Algoritmo genético: peso $(sum(sol_ag .* pesos_ovj)), precio $(sum(sol_ag .* precios_ovj))")
dibujar_curvas(["mejor" => hist_ag.mejor, "media de la población" => hist_ag.media];
               xlabel = "generación", ylabel = "energía (-precio + penalización)",
               titulo = "El ganadero con un algoritmo genético")
# EJERCICIO: ¿cuál de los dos métodos encuentra mejores rebaños? Repite varias
#            veces (sin semilla). Para saber el ÓPTIMO, resuelve la mochila con
#            programación dinámica (como en el tema).


#============================================================================
6. CARTAS 36/360

Tenemos las cartas numeradas del 1 al 10. Queremos dividirlas en 2 montones de
forma que la suma de las cartas del primero sea 36 y el producto de las del
segundo sea 360 (o lo más cerca posible).

Representación: (m1, m2), con m1 ∪ m2 = [1..10], m1 ∩ m2 = ∅
Objetivo: sum(m1) ≈ 36, prod(m2) ≈ 360
============================================================================#

## ─── 6.1 Modelo y templado ───────────────────────────────────────────────

# Vecino: cambiar una carta al azar de montón (devuelve copias nuevas)
function cambia_monton(s)
    m1, m2 = s
    i = rand(1:10)
    if i in m1
        return (filter(x -> x != i, m1), vcat(m2, i))
    else
        return (vcat(m1, i), filter(x -> x != i, m2))
    end
end

# Energía: distancia a (suma = 36, producto = 360)
function energia_cartas(s)
    m1, m2 = s
    suma = isempty(m1) ? 0 : sum(m1)
    pr   = isempty(m2) ? 0 : prod(m2)
    return abs(suma - 36) + abs(pr - 360)
end

# Inicio: distribución aleatoria en 2 montones de 5 cartas
barajadas = shuffle(1:10)
s0_cartas = (barajadas[1:5], barajadas[6:10])

# El producto hace que los ΔE sean enormes (miles): con T0 = 1 sería casi un
# descenso voraz. Con T0 = 1000 explora más al principio.
sol_cartas, en_cartas = SA(energia_cartas, s0_cartas, 10, cambia_monton, 0.001, 1.0, true; T0 = 1000.0)
m1, m2 = sol_cartas
println("Montón 1 = $(sort(m1)) : Montón 2 = $(sort(m2))")
println("sum(m1) = $(sum(m1)) : prod(m2) = $(prod(m2))")


#============================================================================
7. EL VIAJANTE (TSP)

Dado un conjunto de N ciudades (todas conectadas con todas), encontrar una ruta
que pase por todas y cada una de ellas una sola vez, volviendo al inicio, con
recorrido total mínimo. Las ciudades se generan al azar en [0,1]².

Estructura que representa un tour:
- `orden::Vector{Int}`: orden en el que se visita cada ciudad.
- `D::Matrix`: matriz de distancias. Se almacena para no recalcularla cada vez.
============================================================================#

## ─── 7.1 Estados, energía y vecinos ──────────────────────────────────────

struct Ruta
    orden::Vector{Int}
    D::Matrix{Float64}
end

# Un tour con un orden aleatorio de las ciudades (randcycle es de Random)
RandomRuta(D::Matrix) = Ruta(randcycle(size(D, 1)), D)

# Energía: coste total del tour (sumando también la vuelta al inicio)
function coste(ruta::Ruta)
    c = 0.0
    for (k, c1) in enumerate(ruta.orden)
        c2 = ruta.orden[mod1(k + 1, length(ruta.orden))]
        c += ruta.D[c1, c2]
    end
    return c
end

# Vecino: invertir el orden de las ciudades entre dos índices aleatorios (2-opt)
function cambia_tour(ruta::Ruta)
    n = length(ruta.orden)
    orden = copy(ruta.orden)
    # El orden se invertirá entre los índices i1 e i2 (incluidos)
    i1 = rand(1:n)
    i2 = mod1(rand(1:n-1) + i1, n)  # Así se asegura que i1 != i2
    if i1 > i2                      # y que i1 < i2
        i1, i2 = i2, i1
    end
    if i1 == 1 && i2 == n           # invertir todo da el mismo ciclo
        return Ruta(orden, ruta.D)
    end
    orden[i1:i2] = reverse(orden[i1:i2])
    return Ruta(orden, ruta.D)
end

## ─── 7.2 Resolver ────────────────────────────────────────────────────────

# Ciudades al azar: matriz 2×N (fila 1 = x, fila 2 = y). Coste mínimo desconocido
num_ciudades = 50
ciudades = [transpose(rand(num_ciudades)); transpose(rand(num_ciudades))]

# Matriz de distancias (no cambia a lo largo del experimento)
D = sqrt.((ciudades[1, :] .- ciudades[1, :]').^2 +
          (ciudades[2, :] .- ciudades[2, :]').^2)

s0_ruta = RandomRuta(D)
coste_s0 = coste(s0_ruta)

# Espiamos `cambia_tour` (recibe la ruta actual) para animar después la búsqueda.
# (Unos 9 millones de vecinos: tarda unos segundos)
cambia_espia, rutas_visitadas = registrar_llamadas(cambia_tour; cada = 300_000)
sol_ruta, sol_coste = SA(coste, s0_ruta, 1000, cambia_espia, 0.0001, 0.1, true)
println("Coste inicial: $(round(coste_s0, digits = 3)) → final: $(round(sol_coste, digits = 3))")

## ─── 7.3 Dibujar el resultado ────────────────────────────────────────────

# dibujar_ruta_tsp quiere una ciudad por FILA: trasponemos la matriz 2×N
plot(dibujar_ruta_tsp(permutedims(ciudades), s0_ruta.orden; etiquetas = false,
                      titulo = "Ruta inicial: $(round(coste_s0, digits = 2))"),
     dibujar_ruta_tsp(permutedims(ciudades), sol_ruta.orden; etiquetas = false,
                      titulo = "Templado simulado: $(round(sol_coste, digits = 2))"),
     size = (1000, 480))

## ─── 7.4 Animación de la búsqueda ────────────────────────────────────────

push!(rutas_visitadas, sol_ruta)
animar(rutas_visitadas, r -> dibujar_ruta_tsp(permutedims(ciudades), r.orden; etiquetas = false);
       fps = 3, archivo = "tsp_SA.gif")

## ─── 7.5 Con un algoritmo genético ──────────────────────────────────────

# Los individuos son permutaciones (el orden de las ciudades, sin la matriz):
# cruce de ORDEN (el hijo sigue siendo una permutación) y, como mutación,
# invertir un tramo (el mismo cambio que hace cambia_tour).
coste_orden(o) = coste(Ruta(o, D))
ruta_ag, coste_ag, hist_tsp = algoritmo_genetico(coste_orden, () -> randperm(num_ciudades), cruce_orden,
                                                 mutacion_inversion; tamaño = 100, generaciones = 1000,
                                                 p_mutacion = 0.3)
println("Templado: $(round(sol_coste, digits = 3))   algoritmo genético: $(round(coste_ag, digits = 3))")
plot(dibujar_curvas(["mejor" => hist_tsp.mejor, "media" => hist_tsp.media];
                    xlabel = "generación", titulo = "Longitud de la ruta"),
     dibujar_curvas(["individuos distintos" => hist_tsp.diversidad]; xlabel = "generación",
                    titulo = "Diversidad de la población"),
     dibujar_ruta_tsp(permutedims(ciudades), ruta_ag; etiquetas = false,
                      titulo = "Algoritmo genético: $(round(coste_ag, digits = 2))"),
     size = (1200, 400), layout = (1, 3))
# EJERCICIO: repite con p_mutacion = 0 y mira la diversidad (convergencia
#            prematura). ¿Y con torneo = 1 (selección al azar)? ¿Y con torneo = 10?


#============================================================================
8. CORTE MÁXIMO DE UN GRAFO (max-cut)

Dado un grafo G=(V,E) con un peso entero positivo en cada arista, encontrar una
partición de V en dos conjuntos disjuntos, V0 y V1, tal que la suma de los
pesos de las aristas que tienen un extremo en V0 y el otro en V1 sea máxima
(problema max-cut) o mínima (min-cut; en este caso hay que añadir restricciones
para que no valga tomar uno de los dos conjuntos muy pequeño, o vacío).
============================================================================#

## ─── 8.1 Un grafo al azar y el templado ──────────────────────────────────

N_cut = rand(6:15)
M_cut = rand(N_cut:(N_cut*(N_cut-1)÷2))
todas_aristas_cut = [(i, j) for i in 1:(N_cut-1) for j in (i+1):N_cut]
aristas_cut = shuffle(todas_aristas_cut)[1:M_cut]
pesos_cut = rand(1:100, M_cut)
println("Grafo: N = $N_cut nodos, M = $M_cut aristas")

# Un estado es un vector binario de longitud N: 1 si el nodo está en V0, 0 si en V1.
# Vecino: pasar un nodo al azar al otro conjunto
function vecino_cut(s)
    s1 = copy(s)
    i = rand(1:N_cut)
    s1[i] = 1 - s[i]
    return s1
end

# Energía: -(suma de los pesos de las aristas entre V0 y V1)
function energia_cut(s)
    total = 0
    for (k, (n1, n2)) in enumerate(aristas_cut)
        if s[n1] != s[n2]
            total += pesos_cut[k]
        end
    end
    return -total
end

s0_cut = rand(0:1, N_cut)
# Los pesos van de 1 a 100: T0 = 50
sol_cut, en_cut = SA(energia_cut, s0_cut, 10, vecino_cut, 0.001, 1.0, true; T0 = 50.0)
println("V0 = $(findall(==(1), sol_cut))\nV1 = $(findall(==(0), sol_cut))")
println("Peso del corte: $(-en_cut)  (inicial: $(-energia_cut(s0_cut)))")

## ─── 8.2 El corte, dibujado ──────────────────────────────────────────────

G_cut = Dict(v => Int[] for v in 1:N_cut)
for (u, v) in aristas_cut
    push!(G_cut[u], v)
    push!(G_cut[v], u)
end
# Peso de cada arista (en cualquiera de los dos sentidos), para escribirlo
peso_arista = Dict{Tuple{Int,Int},Int}()
for (k, (u, v)) in enumerate(aristas_cut)
    peso_arista[(u, v)] = pesos_cut[k]
    peso_arista[(v, u)] = pesos_cut[k]
end

dibujar_grafo(G_cut; colores = Dict(v => (sol_cut[v] == 1 ? "V0" : "V1") for v in 1:N_cut),
              peso = (u, v) -> peso_arista[(u, v)], titulo = "Corte de peso $(-en_cut)")

# EJERCICIO: ¿cuánto pesa el corte? Comprueba sumando a mano las aristas que
# unen un nodo de V0 con uno de V1.


#============================================================================
9. OPTIMIZACIÓN DE FUNCIONES REALES

El Templado Simulado también sirve en espacios continuos: basta con que el
vecino sea una pequeña variación del punto actual. También aquí podemos ver el
problema general de los métodos de optimización: quedarse en óptimos locales.
============================================================================#

## ─── 9.1 Función real: f: R → R ──────────────────────────────────────────

f(x) = 1 + cos(x)^2 - sin(x)
vecino_real(x) = x + rand([-0.01, 0.01])

x1, y1 = SA(f, 0, 100, vecino_real, 0.001, 1.0, true)
x2, y2 = SA(f, -2.5, 100, vecino_real, 0.001, 1.0, false)
# Según la ejecución, desde -2.5 puede acabar en el mínimo global (x ≈ -4.71)
# o quedarse en el mínimo LOCAL x ≈ -1.57 (f = 2). Ejecútalo varias veces.

# La función en [-2π, 2π] con los dos mínimos encontrados encima
In = -2π:0.05:2π
p_real = dibujar_curvas(f.(In); x = In, xlabel = "x", ylabel = "f(x)",
                        titulo = "SA desde x = 0 y desde x = -2.5")
scatter!(p_real, [x1, x2], [y1, y2], color = [:red, :green], markersize = 6, label = "")

## ─── 9.2 Función de Himmelblau: f: R² → R ────────────────────────────────

# Tiene 4 mínimos globales (f = 0). ¿A cuál llega SA según desde dónde empiece?
himmelblau(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2
himmelblau(z) = himmelblau(z...) # uso vectorial de himmelblau

# Vecino: pequeño paso al azar en cada coordenada
vecino_plano(z) = [z[1] + rand([-0.01, 0.01]), z[2] + rand([-0.01, 0.01])]

# Lanzamos SA desde las 4 esquinas espiando `vecino_plano`, que recibe el
# punto actual: así obtenemos el camino seguido por cada ejecución.
trayectorias_SA = []
for inicio in ([-5.0, -5.0], [-5.0, 5.0], [5.0, 5.0], [5.0, -5.0])
    vecino_espia_2d, camino = registrar_llamadas(vecino_plano)
    zmin, fmin = SA(himmelblau, inicio, 10, vecino_espia_2d, 0.001, 1.0, true)
    println("Desde $inicio → mínimo en $(round.(zmin, digits = 2)), f = $(round(fmin, digits = 4))")
    push!(trayectorias_SA, "desde $inicio" => camino)
end

p_himmel = dibujar_curvas_nivel(himmelblau, -6:0.05:6, -6:0.05:6; trayectorias = trayectorias_SA,
                                escala_log = true, titulo = "Templado simulado en la función de Himmelblau")
plot!(p_himmel, legend = :bottom)    # leyenda abajo, donde no tapa ningún camino


#============================================================================
PARTE II. DESCENSO POR GRADIENTE

Los métodos de gradiente de Opt.jl se llaman todos igual:

    θ, history = metodo(f, grad_f, θ₀; η, max_iter, tol, ...)

y devuelven el punto final y `history = [(f(θ), ‖∇f(θ)‖), ...]`, uno por
iteración. Para ver la trayectoria (los θ), espiamos el gradiente con
`registrar_llamadas`: el método lo llama una vez en cada punto por el que pasa.
============================================================================#


#============================================================================
10. EL EJEMPLO DE LA TEORÍA: EFECTO DE LA TASA DE APRENDIZAJE

    J(x, y) = x² + 2y² + 2x + 4y + 5,    ∇J(x, y) = (2x + 2, 4y + 4)

Mínimo en (-1, -1), con J = 2. Partimos de θ₀ = (3, 2).
============================================================================#

## ─── 10.1 η = 0.2 frente a η = 0.4 ───────────────────────────────────────

J_teoria(θ) = θ[1]^2 + 2θ[2]^2 + 2θ[1] + 4θ[2] + 5
∇J_teoria(θ) = [2θ[1] + 2, 4θ[2] + 4]       # gradiente calculado a mano

∇J_02, tray_02 = registrar_llamadas(∇J_teoria)
θ_02, hist_02 = gradient_descent(J_teoria, ∇J_02, [3.0, 2.0]; η = 0.2, max_iter = 30)

∇J_04, tray_04 = registrar_llamadas(∇J_teoria)
θ_04, hist_04 = gradient_descent(J_teoria, ∇J_04, [3.0, 2.0]; η = 0.4, max_iter = 30)

# Los primeros puntos coinciden con la tabla de la teoría: (3, 2), (1.4, -0.4), ...
for t in 1:4
    println("θ_$(t-1) = ", round.(tray_02[t], digits = 2), "   J = ", round(hist_02[t][1], digits = 2))
end

# Con η = 0.4 la coordenada y "rebota" de un lado a otro del valle (zigzag)
dibujar_curvas_nivel(J_teoria, -2:0.05:4, -2:0.05:3;
                     trayectorias = ["η = 0.2" => tray_02, "η = 0.4" => tray_04],
                     titulo = "Descenso de gradiente desde (3, 2)")

## ─── 10.2 Convergencia ────────────────────────────────────────────────────

# J - 2 es la distancia al valor mínimo: en escala logarítmica se ve una recta.
# ¡Las dos curvas casi coinciden! Con η = 0.2, en cada paso x+1 se multiplica
# por 0.6 e y+1 por 0.2; con η = 0.4, x+1 por 0.2 e y+1 por -0.6 (cambia de
# signo: el zigzag). En ambos casos lo más lento es un factor 0.6 por paso.
dibujar_curvas(["η = 0.2" => first.(hist_02) .- 2, "η = 0.4" => first.(hist_04) .- 2];
               escala_log = true, ylabel = "J(θ) − J(θ*)", titulo = "Convergencia")

# EJERCICIO: prueba η = 0.5 y η = 0.6. ¿Qué ocurre? ¿Por qué con η ≥ 0.5 la
# coordenada y no converge? (Pista: y+1 se multiplica por 1 - 4η en cada paso.)


#============================================================================
11. REGRESIÓN LINEAL COMO PROBLEMA DE OPTIMIZACIÓN

La regresión lineal busca los parámetros θ que minimizan el error cuadrático
medio (MSE) del modelo lineal ŷ = Xθ sobre los datos.

Datos sintéticos (100 muestras, 3 características): los parámetros verdaderos
se usan solo para GENERAR los datos (con ruido), no en la búsqueda.
============================================================================#

## ─── 11.1 Descenso de gradiente (lote completo) ──────────────────────────

n_muestras, n_features = 100, 3
X_reg = randn(n_muestras, n_features)
θ_real = [2.0, -1.5, 0.5]
y_reg = X_reg * θ_real + 0.1 * randn(n_muestras)

# Función de error: MSE
mse(θ) = sum((X_reg * θ .- y_reg).^2) / n_muestras

# Gradiente analítico: ∇MSE = (2/n) Xᵀ (Xθ - y)
∇mse(θ) = (2 / n_muestras) * X_reg' * (X_reg * θ .- y_reg)

θ_gd_reg, hist_gd_reg = gradient_descent(mse, ∇mse, zeros(n_features); η = 0.1, max_iter = 500)

println("Parámetros verdaderos:  $θ_real")
println("Parámetros estimados:   $(round.(θ_gd_reg, digits = 3))")
println("Error final (MSE):      $(hist_gd_reg[end][1])")

# history[k] = (f(θ), ‖∇f(θ)‖): el error es el PRIMER elemento
dibujar_curvas(first.(hist_gd_reg); ylabel = "MSE", escala_log = true,
               titulo = "Regresión lineal con descenso de gradiente")

## ─── 11.2 SGD: el gradiente de un trozo de los datos ─────────────────────

# sgd necesita el error y el gradiente sobre un subconjunto (batch) de filas
mse_batch(θ, idx) = sum((X_reg[idx, :] * θ .- y_reg[idx]).^2) / length(idx)
∇mse_batch(θ, idx) = (2 / length(idx)) * X_reg[idx, :]' * (X_reg[idx, :] * θ .- y_reg[idx])

θ_sgd_reg, hist_sgd_reg = sgd(mse_batch, ∇mse_batch, zeros(n_features), (X_reg, y_reg);
                              η = 0.05, batch_size = 10, epochs = 30, verbose = false)
println("Parámetros con SGD:     $(round.(θ_sgd_reg, digits = 3))")

# Comparamos por ÉPOCAS (pasadas completas por los datos): GD da 1 paso por
# época, SGD da 10 (uno por batch). hist_sgd_reg[k] = (iteración, error, ‖∇f‖)
n_epocas = min(30, length(hist_gd_reg) - 1)
dibujar_curvas(["GD (1 paso por época)" => first.(hist_gd_reg)[2:n_epocas+1],
                "SGD, batch 10 (10 pasos por época)" => getindex.(hist_sgd_reg, 2)[1:n_epocas]];
               xlabel = "Época", ylabel = "MSE", escala_log = true,
               titulo = "GD frente a SGD")

# SGD baja antes, pero se estanca en el nivel del ruido de los datos (≈ 0.01):
# su gradiente nunca es exactamente el del error total.


#============================================================================
12. COMPARACIÓN DE VARIANTES EN LA FUNCIÓN DE ROSENBROCK

    f(x, y) = (a - x)² + b(y - x²)²,   con a = 1, b = 100

Tiene un único mínimo, en (a, a²) = (1, 1), pero está al fondo de un valle
estrecho y curvado: llegar al valle es fácil, recorrerlo hasta el mínimo no.
La convergencia es lenta y muy sensible a los hiperparámetros.
============================================================================#

## ─── 12.1 Ejecutar todos los métodos desde el mismo punto ────────────────

rosenbrock(θ) = (1.0 - θ[1])^2 + 100.0 * (θ[2] - θ[1]^2)^2

# Gradiente a mano (también valdría ForwardDiff.gradient(rosenbrock, θ))
function ∇rosenbrock(θ)
    x, y = θ[1], θ[2]
    dx = -2 * (1 - x) - 400 * x * (y - x^2)
    dy = 200 * (y - x^2)
    return [dx, dy]
end

θ₀_ros = [-1.5, 2.5]  # lejos del mínimo

# Cada método recibe su propio gradiente espía, para guardar su trayectoria.
# OJO: Nesterov evalúa el gradiente en el punto "adelantado", no en θ. Para él
# espiamos la función f, que todos los métodos evalúan en cada θ visitado.
∇_gd, tray_gd = registrar_llamadas(∇rosenbrock)
θ_gd, hist_gd = gradient_descent(rosenbrock, ∇_gd, θ₀_ros; η = 0.001, max_iter = 5000, tol = 1e-8)

∇_mom, tray_mom = registrar_llamadas(∇rosenbrock)
θ_mom, hist_mom = gd_momentum(rosenbrock, ∇_mom, θ₀_ros; η = 0.001, β = 0.9, max_iter = 5000, tol = 1e-8)

rosenbrock_nes, tray_nes = registrar_llamadas(rosenbrock)
θ_nes, hist_nes = nesterov(rosenbrock_nes, ∇rosenbrock, θ₀_ros; η = 0.001, β = 0.9, max_iter = 5000, tol = 1e-8)

∇_rms, tray_rms = registrar_llamadas(∇rosenbrock)
θ_rms, hist_rms = rmsprop(rosenbrock, ∇_rms, θ₀_ros; η = 0.01, max_iter = 5000, tol = 1e-8)

∇_adam, tray_adam = registrar_llamadas(∇rosenbrock)
θ_adam, hist_adam = adam(rosenbrock, ∇_adam, θ₀_ros; η = 0.05, max_iter = 5000, tol = 1e-8)

for (nombre, θ) in ("GD" => θ_gd, "Momentum" => θ_mom, "Nesterov" => θ_nes,
                    "RMSprop" => θ_rms, "Adam" => θ_adam)
    println(rpad(nombre, 10), " → θ = ", round.(θ, digits = 4), ",  f = ", rosenbrock(θ))
end

## ─── 12.2 Convergencia del valor y del gradiente ─────────────────────────

historias_ros = ["GD" => hist_gd, "Momentum" => hist_mom, "Nesterov" => hist_nes,
                 "RMSprop" => hist_rms, "Adam" => hist_adam]
plot(dibujar_curvas([nombre => first.(h) for (nombre, h) in historias_ros];
                    escala_log = true, ylabel = "f(θ)", titulo = "Rosenbrock: convergencia"),
     dibujar_curvas([nombre => last.(h) for (nombre, h) in historias_ros];
                    escala_log = true, ylabel = "‖∇f‖", titulo = "Norma del gradiente"),
     size = (1100, 420), left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)

## ─── 12.3 Las trayectorias sobre las curvas de nivel ─────────────────────

# Con escala_log los niveles se concentran cerca del mínimo y se ve el valle
dibujar_curvas_nivel(rosenbrock, -2:0.02:2, -1:0.02:3; escala_log = true,
                     trayectorias = ["GD" => tray_gd, "Momentum" => tray_mom,
                                     "Nesterov" => tray_nes, "RMSprop" => tray_rms,
                                     "Adam" => tray_adam],
                     titulo = "Rosenbrock desde (-1.5, 2.5): mínimo en (1, 1)")

# EJERCICIO: añade AdaGrad (adagrad, prueba η = 0.5) a la comparación.
# EJERCICIO: ¿qué pasa con GD si usas η = 0.003?


#============================================================================
13. DIFERENCIACIÓN AUTOMÁTICA POR DENTRO: NÚMEROS DUALES

En la Parte III calcularemos los gradientes con `ForwardDiff.gradient(f, x)`,
sin derivar a mano. ¿Cómo lo hace? Con el MODO DIRECTO de la diferenciación
automática (capítulo «Diferenciación Automática», con su librería
Diferenciacion.jl y el modo inverso): en vez de números normales, evalúa la
función sobre NÚMEROS DUALES a + bε, con ε² = 0. Las cuentas con duales son

    (a + bε) + (c + dε) = (a + c) + (b + d)ε
    (a + bε) · (c + dε) = ac + (ad + bc)ε        ← la regla del producto

y, en general, f(a + bε) = f(a) + f'(a)·b·ε. Es decir: si evaluamos f en
x + 1ε, obtenemos a la vez el valor f(x) y la derivada EXACTA f'(x).

Aquí construimos una versión en miniatura de ForwardDiff: un tipo `Dual` y
las reglas de unas pocas operaciones. Gracias al multiple dispatch de Julia,
cualquier función escrita con esas operaciones calcula su derivada SIN CAMBIAR
SU CÓDIGO.
============================================================================#

## ─── 13.1 El tipo Dual y sus reglas de derivación ───────────────────────

# Un número dual a + bε guarda un valor (a) y su derivada (b)
struct Dual
    valor::Float64
    derivada::Float64
end

# Reglas de derivación, escritas como aritmética de duales (ε² = 0)
Base.:+(u::Dual, v::Dual) = Dual(u.valor + v.valor, u.derivada + v.derivada)
Base.:*(u::Dual, v::Dual) = Dual(u.valor * v.valor, u.derivada * v.valor + u.valor * v.derivada)
Base.sin(u::Dual) = Dual(sin(u.valor), cos(u.valor) * u.derivada)    # regla de la cadena

# Una constante es un dual con derivada 0
Base.:+(u::Dual, c::Real) = u + Dual(c, 0.0)
Base.:+(c::Real, u::Dual) = Dual(c, 0.0) + u
Base.:*(u::Dual, c::Real) = u * Dual(c, 0.0)
Base.:*(c::Real, u::Dual) = Dual(c, 0.0) * u

## ─── 13.2 El ejemplo del tema: f(x, y) = x·(x + y) en (2, 3) ────────────

f_dual(x, y) = x * (x + y)

# Para ∂f/∂x, x lleva derivada 1 (la "semilla") e y derivada 0 (no varía)
println("∂f/∂x: ", f_dual(Dual(2, 1), Dual(3, 0)))     # Dual(10.0, 7.0)
# Para ∂f/∂y, cambiamos la semilla: una pasada por cada variable de entrada
println("∂f/∂y: ", f_dual(Dual(2, 0), Dual(3, 1)))     # Dual(10.0, 2.0)

# ForwardDiff hace lo mismo (para todas las funciones de Julia y muchas
# variables a la vez):
println("ForwardDiff: ", ForwardDiff.gradient(v -> f_dual(v[1], v[2]), [2.0, 3.0]))

## ─── 13.3 Una función cualquiera, sin cambiar su código ──────────────────

g_dual(x) = sin(x) * x + 3x

println("g'(1) con duales:      ", g_dual(Dual(1.0, 1.0)).derivada)
println("g'(1) con ForwardDiff: ", ForwardDiff.derivative(g_dual, 1.0))
println("g'(1) a mano:          ", cos(1) * 1 + sin(1) + 3)

# Comparación con la derivada NUMÉRICA (diferencias finitas): es solo una
# aproximación, y empeora si h es demasiado pequeño (errores de redondeo)
for h in (1e-2, 1e-6, 1e-12)
    aprox = (g_dual(1.0 + h) - g_dual(1.0)) / h
    println("h = $h → diferencias finitas: $aprox   (error = ", abs(aprox - (cos(1) + sin(1) + 3)), ")")
end

# EJERCICIO: añade las reglas de `-`, `/` (regla del cociente), `exp` y `cos`
#            para Dual, y deriva h(x) = exp(x) / (1 + cos(x)) en x = 0.5.
#            Compara con ForwardDiff.derivative.
# EJERCICIO: ¿cuántas pasadas con duales necesitas para el gradiente de una
#            función de 1000 variables? ¿Y en modo inverso? (ver el tema)


#============================================================================
PARTE III. MODELAR PROBLEMAS PARA EL DESCENSO POR GRADIENTE

Todos siguen el mismo esquema, como ya hicimos con el Templado Simulado:

1. Variables: ¿qué puedo decidir o qué desconozco?
2. Objetivo: ¿qué número quiero minimizar o maximizar?
3. Restricciones: ¿qué no puedo violar? (si las hay, como penalizaciones)
4. Gradiente: a mano, o con ForwardDiff (diferenciación automática).
5. Método: ¿GD básico basta o hace falta algo más sofisticado? ¿Por qué?
============================================================================#


#============================================================================
14. ¿DÓNDE PONGO EL ALMACÉN?

Una empresa de logística reparte a 6 clientes situados en distintas coordenadas
(en R²) y con distintos volúmenes semanales de pedidos. El coste de transporte
es proporcional a la distancia hasta el cliente y al volumen de su pedido.
¿Dónde instalar el almacén para minimizar el coste de reparto?

Formalización:
   Variable x = (x1, x2).
   Objetivo: Σ wᵢ · ‖x − pᵢ‖ (x y pᵢ son vectores de R²)
============================================================================#

## ─── 14.1 Modelo y descenso ──────────────────────────────────────────────

P_clientes = [0.0 0.0; 10.0 2.0; 4.0 8.0; 9.0 9.0; 1.0 6.0; 7.0 -3.0]   # filas = clientes
w_pedidos = [5.0, 2.0, 8.0, 1.0, 3.0, 4.0]                             # pedidos/semana

coste_almacen(x) = sum(w_pedidos[i] * norm(x .- P_clientes[i, :]) for i in 1:6)
∇coste_almacen(x) = ForwardDiff.gradient(coste_almacen, x)

∇alm_espia, tray_almacen = registrar_llamadas(∇coste_almacen)
x_almacen, hist_almacen = gradient_descent(coste_almacen, ∇alm_espia, [5.0, 5.0];
                                           η = 0.02, max_iter = 2000, tol = 1e-5)
println("Almacén en $(round.(x_almacen, digits = 3)), coste = $(round(coste_almacen(x_almacen), digits = 3))")

## ─── 14.2 Dibujo ─────────────────────────────────────────────────────────

p_alm = dibujar_curvas_nivel(coste_almacen, -1:0.1:11, -4:0.1:10; trayectorias = tray_almacen,
                             titulo = "Coste de reparto (tamaño del cliente ∝ pedidos)")
scatter!(p_alm, P_clientes[:, 1], P_clientes[:, 2], markersize = 2 .* w_pedidos,
         color = :gray, alpha = 0.6, label = "clientes")

##
dibujar_curvas(first.(hist_almacen); ylabel = "coste", titulo = "Convergencia (almacén)")

# CUIDADO: el gradiente de ‖x − pᵢ‖ mide 1 aunque x esté pegado a pᵢ (y no
# existe en x = pᵢ). Si el óptimo cayera sobre un cliente, GD con η fija no
# "frenaría" y se quedaría oscilando. EJERCICIO: prueba con w_pedidos[3] = 20.


#============================================================================
15. LOCALIZACIÓN DE UN VISOR VR CON BALIZAS

En una sala hay 4 balizas en posiciones conocidas. Cada una mide su distancia
al visor, con algo de ruido (aparato de medición, interferencias...). Estima la
posición del visor.

Formalización:
   Variable x = (x1, x2).
   Objetivo: Σ (‖x − aᵢ‖ − dᵢ)², el error entre la distancia que predice la
             posición candidata y la medida.
============================================================================#

## ─── 15.1 Modelo, descenso y dibujo ──────────────────────────────────────

balizas = [0.0 0.0; 10.0 0.0; 10.0 8.0; 0.0 8.0]
x_visor_real = [3.0, 5.0]                          # desconocida en la práctica
d_medidas = [norm(x_visor_real .- balizas[i, :]) for i in 1:4] .+ 0.1 .* randn(4)

error_balizas(x) = sum((norm(x .- balizas[i, :]) - d_medidas[i])^2 for i in 1:4)
∇error_balizas(x) = ForwardDiff.gradient(error_balizas, x)

∇bal_espia, tray_balizas = registrar_llamadas(∇error_balizas)
x_visor, hist_visor = gradient_descent(error_balizas, ∇bal_espia, [5.0, 4.0];
                                       η = 0.05, max_iter = 5000, tol = 1e-8)
println("Posición estimada $(round.(x_visor, digits = 3)) (real: $x_visor_real)")

p_bal = dibujar_curvas_nivel(error_balizas, -1:0.05:11, -1:0.05:9; trayectorias = tray_balizas,
                             escala_log = true, titulo = "Localización con 4 balizas")
scatter!(p_bal, balizas[:, 1], balizas[:, 2], markershape = :square, markersize = 7,
         color = :black, label = "balizas")
scatter!(p_bal, [x_visor_real[1]], [x_visor_real[2]], markershape = :xcross,
         markersize = 9, color = :red, label = "posición real")


#============================================================================
16. CALIBRAR LA LEY DE ENFRIAMIENTO DE UN CAFÉ (y el problema de las unidades)

Medimos la temperatura de una taza de café cada 5 minutos durante una hora.
Sabemos que se enfría hacia la temperatura ambiente, pero no conocemos ni esta
ni la velocidad de enfriamiento. Estímalas.

Formalización:
   Modelo físico T(t) = Tₐ + (T₀ − Tₐ)·e^(−k·t).
   Incógnitas θ = (Tₐ, k).
   Objetivo: error cuadrático medio entre modelo y medidas.
============================================================================#

## ─── 16.1 Datos y modelo ─────────────────────────────────────────────────

t_cafe = collect(0.0:5.0:60.0)                     # minutos
# Simulamos las mediciones: solo "vemos" y_cafe, no los valores Tₐ≈21, k≈0.08
y_cafe = 21 .+ (85 - 21) .* exp.(-0.08 .* t_cafe) .+ 0.5 .* randn(length(t_cafe))
T₀_cafe = y_cafe[1]                                # temperatura inicial medida

# Modelo físico, del que no conocemos los parámetros (es lo que hay que ajustar)
modelo_cafe(θ, t) = θ[1] .+ (T₀_cafe - θ[1]) .* exp.(-θ[2] .* t)
# Error medio entre las mediciones y el modelo (en función de θ)
error_cafe(θ) = mean(abs2, modelo_cafe(θ, t_cafe) .- y_cafe)
∇error_cafe(θ) = ForwardDiff.gradient(error_cafe, θ)

## ─── 16.2 GD, RMSprop y Adam ─────────────────────────────────────────────

θ₀_cafe = [15.0, 0.2]
∇c_gd, tray_c_gd = registrar_llamadas(∇error_cafe)
θ_c_gd, hist_c_gd = gradient_descent(error_cafe, ∇c_gd, θ₀_cafe; η = 1e-5, max_iter = 50_000)
∇c_rms, tray_c_rms = registrar_llamadas(∇error_cafe)
θ_c_rms, hist_c_rms = rmsprop(error_cafe, ∇c_rms, θ₀_cafe; η = 0.01, max_iter = 5000)
∇c_adam, tray_c_adam = registrar_llamadas(∇error_cafe)
θ_c_adam, hist_c_adam = adam(error_cafe, ∇c_adam, θ₀_cafe; η = 0.05, max_iter = 5000)

for (nombre, θ) in ("GD" => θ_c_gd, "RMSprop" => θ_c_rms, "Adam" => θ_c_adam)
    println(rpad(nombre, 8), " → Tₐ = $(round(θ[1], digits = 2)), k = $(round(θ[2], digits = 4)), error = $(round(error_cafe(θ), digits = 4))")
end

# El valle es muy estrecho en la dirección de k y muy largo en la de Tₐ:
# GD (que necesita η diminuta para no salirse en k) apenas avanza en Tₐ.
p_cafe = dibujar_curvas_nivel(error_cafe, 10:0.1:30, 0.0:0.002:0.25; escala_log = true,
                              trayectorias = ["GD" => tray_c_gd, "RMSprop" => tray_c_rms,
                                              "Adam" => tray_c_adam],
                              titulo = "Error del modelo del café")
plot!(p_cafe, xlabel = "Tₐ (temperatura ambiente)", ylabel = "k (velocidad de enfriamiento)")

# RMSprop con η fija acaba dando pasos de tamaño ≈ η en cada coordenada: no se
# detiene en el mínimo, sino que oscila a su alrededor (la banda verde).

## ─── 16.3 Reparametrización: medir el tiempo en decenas de minutos ───────

#=
Con t en decenas de minutos (t = 0:0.5:6), k pasa a valer ≈ 0.8: los dos
parámetros tienen escalas parecidas, el valle deja de ser tan estrecho y GD
básico admite una η 100 veces mayor. La lección: las unidades también son
hiperparámetros.
=#
t_decenas = t_cafe ./ 10
error_cafe_dec(θ) = mean(abs2, modelo_cafe(θ, t_decenas) .- y_cafe)
∇error_cafe_dec(θ) = ForwardDiff.gradient(error_cafe_dec, θ)

θ_dec, hist_dec = gradient_descent(error_cafe_dec, ∇error_cafe_dec, [15.0, 2.0];
                                   η = 1e-3, max_iter = 50_000)
println("GD (t en decenas) → Tₐ = $(round(θ_dec[1], digits = 2)), k = $(round(θ_dec[2] / 10, digits = 4)) por minuto")

dibujar_curvas(["GD, t en minutos (η = 1e-5)" => first.(hist_c_gd),
                "GD, t en decenas (η = 1e-3)" => first.(hist_dec)];
               escala_log = true, ylabel = "error", titulo = "Las unidades importan")


#============================================================================
17. MEZCLA DE PIENSOS AL MÍNIMO COSTE

Una empresa mezcla maíz, soja y cebada para crear pienso. La mezcla debe tener
al menos un 16 % de proteína y 2,9 Kcal/kg de energía. ¿Qué proporción de cada
ingrediente minimiza el coste?

|        | Coste (€/kg) | Proteína (fracción) | Energía (Kcal/kg) |
|--------|--------------|---------------------|-------------------|
| Maíz   | 0,25         | 0,08                | 3,4               |
| Soja   | 0,55         | 0,44                | 2,5               |
| Cebada | 0,20         | 0,11                | 2,8               |

Formalización:
   Variables x = fracciones de cada ingrediente.
   Objetivo: c·x.
   Restricciones: Σxᵢ = 1, xᵢ ≥ 0, prot·x ≥ 0,16, ener·x ≥ 2,9.
Como GD no maneja restricciones, las convertimos en penalizaciones, con un
peso μ: cuanto mayor es μ, más "cara" sale una mezcla que las incumple.
============================================================================#

## ─── 17.1 Distintos pesos de penalización ────────────────────────────────

coste_pienso = [0.25, 0.55, 0.20]
prot_pienso  = [0.08, 0.44, 0.11]
ener_pienso  = [3.4, 2.5, 2.8]

# Devuelve la función penalizada (y su gradiente) para un μ dado
function problema_pienso(μ; p_min = 0.16, e_min = 2.9)
    f_pen(x) = dot(coste_pienso, x) + μ * ((sum(x) - 1)^2 + sum(abs2, max.(-x, 0)) +
                                           max(p_min - dot(prot_pienso, x), 0)^2 +
                                           max(e_min - dot(ener_pienso, x), 0)^2)
    ∇f_pen(x) = ForwardDiff.gradient(f_pen, x)
    return f_pen, ∇f_pen
end

curvas_pienso = []
for μ in (1.0, 10.0, 100.0)
    f_pen, ∇f_pen = problema_pienso(μ)
    x_mezcla, h_mezcla = adam(f_pen, ∇f_pen, fill(1/3, 3); η = 0.01, max_iter = 20_000, tol = 1e-8)
    println("μ = $μ → x = $(round.(x_mezcla, digits = 3)), coste = $(round(dot(coste_pienso, x_mezcla), digits = 4)), ",
            "suma = $(round(sum(x_mezcla), digits = 3)), proteína = $(round(dot(prot_pienso, x_mezcla), digits = 3)), ",
            "energía = $(round(dot(ener_pienso, x_mezcla), digits = 3))")
    push!(curvas_pienso, "μ = $μ" => first.(h_mezcla))
end

# (Los picos de μ = 100: Adam "rebota" contra las paredes, muy empinadas, que
# crea la penalización alrededor de la zona permitida.)
dibujar_curvas(curvas_pienso; ylabel = "coste penalizado", titulo = "Adam con distintos μ")

#=
La solución exacta (se puede comprobar como programa lineal) es aproximadamente
x ≈ (0.254, 0.175, 0.571), con coste ≈ 0,274 €/kg.

Con μ pequeño, la solución es más barata pero incumple las restricciones, porque
compensa pagar la penalización.
=#


#============================================================================
18. RUTA DE UN DRON ESQUIVANDO UN OBSTÁCULO

Un dron debe ir de A=(0,0) a B=(10,0) y hay un obstáculo circular (radio 1,5)
en (5, 0.2). Queremos una ruta corta y suave que lo esquive con un margen de
seguridad (0,3).

Formalización:
   Variables = coordenadas de N puntos intermedios, qᵢ (2N números).
   Objetivo: Σ ‖qᵢ₊₁ − qᵢ‖² (longitud/suavidad) más una penalización por cada
   punto que entre en la zona prohibida.
============================================================================#

## ─── 18.1 Modelo y descenso ──────────────────────────────────────────────

A_dron = [0.0, 0.0];  B_dron = [10.0, 0.0]    # Inicio y fin de la ruta
centro_obs = [5.0, 0.2];  R_obs = 1.5         # Centro y radio del obstáculo
N_dron = 8                                    # Número de puntos intermedios

# θ guarda los 2N números; la ruta completa es una matriz 2 × (N+2)
ruta_dron(θ) = hcat(A_dron, reshape(θ, 2, N_dron), B_dron)

function coste_dron(θ; μ = 100.0)
    Q = ruta_dron(θ)
    longitud = sum(sum(abs2, Q[:, i+1] .- Q[:, i]) for i in 1:N_dron+1)
    penal = sum(max(0.0, R_obs + 0.3 - norm(Q[:, i] .- centro_obs))^2 for i in 2:N_dron+1)
    return longitud + μ * penal
end
∇coste_dron(θ) = ForwardDiff.gradient(coste_dron, θ)

# Ruta inicial: la recta de A a B, que atraviesa el obstáculo
xs_dron = range(0, 10, length = N_dron + 2)[2:end-1]
θ₀_dron = vec([xs_dron'; zeros(1, N_dron)])

∇dron_espia, rutas_dron = registrar_llamadas(∇coste_dron)
θ_dron, hist_dron = gradient_descent(coste_dron, ∇dron_espia, θ₀_dron; η = 0.005, max_iter = 20_000, tol = 1e-6)

## ─── 18.2 Dibujo y animación ─────────────────────────────────────────────

# No hay una función de Vis.jl para esto: lo dibujamos con Plots (es sencillo)
function dibujar_dron(θ; titulo = "")
    Q = ruta_dron(θ)
    p = plot(aspect_ratio = :equal, legend = :topright, title = titulo, titlefontsize = 11,
             xlims = (-0.5, 10.5), ylims = (-3, 3), size = (700, 330))
    ang = range(0, 2π, length = 100)
    plot!(p, Shape(centro_obs[1] .+ R_obs .* cos.(ang), centro_obs[2] .+ R_obs .* sin.(ang)),
          color = :gray, alpha = 0.5, label = "obstáculo")
    plot!(p, centro_obs[1] .+ (R_obs + 0.3) .* cos.(ang), centro_obs[2] .+ (R_obs + 0.3) .* sin.(ang),
          color = :gray, linestyle = :dash, label = "margen")
    plot!(p, Q[1, :], Q[2, :], color = :royalblue, linewidth = 2, marker = :circle, label = "ruta")
    return p
end

dibujar_dron(θ_dron; titulo = "Ruta final: coste $(round(coste_dron(θ_dron), digits = 2))")

##
# Cómo se va deformando la ruta: uno de cada 500 pasos del descenso
animar(rutas_dron[1:500:end], dibujar_dron; fps = 4, archivo = "dron.gif")
