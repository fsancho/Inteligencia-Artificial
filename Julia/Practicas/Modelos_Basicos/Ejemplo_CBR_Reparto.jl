#============================================================================

Ejemplo_CBR_Reparto.jl — Razonamiento Basado en Casos (CBR) con kNN + A*

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos (y las animaciones) aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Un robot de reparto se mueve por una cuadrícula 40×40 con muros y zonas de
barro (coste 4). Hace trayectos entre 9 puntos de interés (con algo de
variación en origen y destino). En lugar de planificar siempre desde cero,
usa su EXPERIENCIA: cada caso guarda un trayecto (origen, destino) y el plan
que funcionó. Ante un problema nuevo:

  1. RECUPERAR: busca en su base de casos los k trayectos más parecidos
     (kNN sobre el vector [origen, destino]).
  2. ADAPTAR: reutiliza el plan recuperado y repara con A* (Search.jl) solo
     los extremos: del nuevo origen al plan, y del plan al nuevo destino.
  3. EVALUAR: se queda con el candidato más barato de los k.
  4. RETENER: guarda el nuevo caso (aprende de la experiencia, sin fase de
     entrenamiento).

Se compara con planificar desde cero con A* en nodos expandidos (esfuerzo) y
coste del plan (calidad). Une kNN con búsqueda y deja ver que "parecido" no
es lo mismo que "útil", una de las ideas centrales del CBR: el caso más
cercano en coordenadas puede quedar al otro lado de un muro.

Resultados orientativos (A* desde cero: ~170 nodos de media):
  - Tamaño de la base (k = 3): con muy pocos casos CBR gasta MÁS que A*
    (las reparaciones son largas); con 100 casos baja a ~1/3 de los nodos con
    ~2 % más de coste, y con 400 casos a ~1/10.
  - Valor de k (100 casos): k = 1 es casi gratis pero da planes peores (~+9 %);
    k grande da planes casi óptimos pero gasta más nodos que A* desde cero.
  - Aprendizaje en línea (300 problemas): retener todos los casos reduce
    mucho los nodos; retener solo los casos "nuevos" (los que costó adaptar)
    guarda muchos menos casos con resultados parecidos (trade-off
    memoria/velocidad de la condensación).

ÍNDICE
  0. Preparación
  1. El mundo
  2. Problemas
  3. CBR: recuperar, adaptar, evaluar
  4. Un ejemplo, paso a paso
  5. Experimentos (tamaño de la base, k)
  6. Aprendizaje en línea (retener casos)
  7. Animación
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/ML_Basicos.jl") # eucl2 y manh (de ML_Utils.jl)
include("../../IALib/Search.jl")    # astar
include("../../IALib/Vis.jl")       # Visualización (carga también Plots)
using Random, Statistics


#============================================================================
1. EL MUNDO

Matriz `terreno`: 0 = muro, 1 = suelo normal, 4 = barro (cuesta 4 pasar).
Las posiciones son tuplas (i, j) = (fila, columna), como en Vis.jl.
============================================================================#

## ─── 1.1 Terreno, vecinos y A* ───────────────────────────────────────────

const N = 40
terreno = ones(Int, N, N)
for j in 1:N
    j in 17:20 || j in 33:35 || (terreno[13, j] = 0)     # muro con dos puertas
    j in 7:9 || j in 26:28 || (terreno[27, j] = 0)
end
for i in 14:26
    i in 19:21 || (terreno[i, 22] = 0)
end
terreno[5:10, 5:10] .= 4                                   # zonas de barro
terreno[30:36, 12:20] .= 4
terreno[16:24, 28:34] .= 4

libre(p) = 1 <= p[1] <= N && 1 <= p[2] <= N && terreno[p[1], p[2]] > 0

vecinos(p) = [q for q in ((p[1]+1, p[2]), (p[1]-1, p[2]), (p[1], p[2]+1), (p[1], p[2]-1)) if libre(q)]
coste_mov(a, b) = terreno[b[1], b[2]]
# Heurística de A*: distancia de Manhattan entre casillas, `manh` (ML_Utils.jl)

# A* (de Search.jl). Se puede pasar otra función de vecinos (para espiarla)
planificar(s, g; vecinos = vecinos) = astar(vecinos, s, g; heuristic = manh, cost = coste_mov)
coste_plan(plan) = sum(coste_mov(plan[i-1], plan[i]) for i in 2:length(plan); init = 0)

## ─── 1.2 Dibujar el mapa ─────────────────────────────────────────────────

#=
Usamos `dibujar_tablero` de Vis.jl con un color por casilla. Los planes se
dibujan como líneas que pasan por el centro de las casillas: en el tablero,
la casilla (i, j) está centrada en el punto (j - 0.5, N - i + 0.5) (la
fila 1 se dibuja arriba).
=#
color_terreno(v) = v == 0 ? :gray25 : (v == 4 ? :burlywood : :white)

function dibujar_mapa(; explorados = [], titulo = "")
    colores = [color_terreno(terreno[i, j]) for i in 1:N, j in 1:N]
    for (i, j) in explorados
        colores[i, j] = terreno[i, j] == 4 ? :lightsteelblue : :lightblue
    end
    return dibujar_tablero(terreno; color = colores, texto = v -> "", titulo)
end

centro_casilla(p) = (p[2] - 0.5, N - p[1] + 0.5)

function trazar!(fig, plan; kwargs...)
    centros = [centro_casilla(p) for p in plan]
    plot!(fig, first.(centros), last.(centros); linewidth = 3, kwargs...)
end

function marcar!(fig, posiciones; kwargs...)
    centros = [centro_casilla(p) for p in posiciones]
    scatter!(fig, first.(centros), last.(centros); kwargs...)
end


#============================================================================
2. PROBLEMAS: trayectos entre puntos de interés con variación local
============================================================================#

## ─── 2.1 Puntos de interés y problemas ───────────────────────────────────

const HUBS = [(4, 4), (5, 35), (20, 10), (20, 36), (20, 16), (34, 5), (35, 30), (34, 38), (7, 20)]
@assert all(libre, HUBS)

# Una casilla libre a menos de 2 pasos del punto de interés h
function cerca(h, rng)
    while true
        p = (h[1] + rand(rng, -2:2), h[2] + rand(rng, -2:2))
        libre(p) && return p
    end
end

function nuevo_problema(rng)
    a, b = rand(rng, 1:length(HUBS), 2)
    while b == a
        b = rand(rng, 1:length(HUBS))
    end
    return (s = cerca(HUBS[a], rng), g = cerca(HUBS[b], rng))
end

fig_mapa = dibujar_mapa(titulo = "Mundo: muros (gris), barro (marrón) y puntos de interés")
marcar!(fig_mapa, HUBS; color = :gold, markersize = 7, label = "")


#============================================================================
3. CBR: RECUPERAR, ADAPTAR, EVALUAR
============================================================================#

## ─── 3.1 Casos y recuperación (kNN) ──────────────────────────────────────

caracteristicas(s, g) = Float64[s[1], s[2], g[1], g[2]]

nuevo_caso(s, g, plan) = (s = s, g = g, plan = plan, x = caracteristicas(s, g))

#=
Recuperación: los k casos más cercanos en el espacio [origen, destino].
Es la idea de kNN, pero no usamos la función `knn` de ML_Basicos.jl porque
esta devuelve la clase más votada y aquí queremos los propios VECINOS.
=#
function recuperar(base, p, k)
    x = caracteristicas(p.s, p.g)
    d = [eucl2(x, c.x) for c in base]
    orden = sortperm(d)                           # índices de menor a mayor distancia
    return base[orden[1:min(k, length(base))]]
end

## ─── 3.2 Adaptación y resolución ─────────────────────────────────────────

# Adaptación: engancha el nuevo origen/destino al punto más próximo del plan
# del caso y repara los dos extremos con A*.
# Devuelve (plan, coste, nodos expandidos por A*).
function adaptar(caso, p; vecinos = vecinos)
    plan = caso.plan
    i = argmin([manh(p.s, q) for q in plan])
    j = i - 1 + argmin([manh(q, p.g) for q in plan[i:end]])
    r1 = planificar(p.s, plan[i]; vecinos)
    r2 = planificar(plan[j], p.g; vecinos)
    nuevo = vcat(r1.path, plan[i+1:j], r2.path[2:end])
    return nuevo, coste_plan(nuevo), r1.closedsetsize + r2.closedsetsize
end

# Resolver con CBR: adapta los k candidatos y devuelve el más barato
# (el esfuerzo es la suma de los nodos de todas las adaptaciones)
function resolver_cbr(p, base, k; vecinos = vecinos)
    if isempty(base)
        r = planificar(p.s, p.g; vecinos)
        return r.path, r.cost, r.closedsetsize
    end
    candidatos = [adaptar(c, p; vecinos) for c in recuperar(base, p, k)]
    mejor = argmin([c[2] for c in candidatos])
    return candidatos[mejor][1], candidatos[mejor][2], sum(c[3] for c in candidatos)
end

## ─── 3.3 Base de casos y problemas de prueba ─────────────────────────────

rng = MersenneTwister(11)
problemas_base = [nuevo_problema(rng) for _ in 1:400]
problemas_test = [nuevo_problema(rng) for _ in 1:60]

# Referencia: A* desde cero (plan óptimo)
ref = [planificar(p.s, p.g) for p in problemas_test]
nodos_ref = [r.closedsetsize for r in ref]
coste_ref = [r.cost for r in ref]
println("A* desde cero: ", round(mean(nodos_ref), digits = 1), " nodos de media, coste medio ",
        round(mean(coste_ref), digits = 1))

# 400 casos ya resueltos (con A*), que forman la experiencia del robot
casos_resueltos = [nuevo_caso(p.s, p.g, planificar(p.s, p.g).path) for p in problemas_base]


#============================================================================
4. UN EJEMPLO, PASO A PASO

Espiamos la función `vecinos` con `registrar_llamadas` (Vis.jl): A* la llama
una vez por cada nodo que EXPANDE, así que el registro son los nodos
explorados, sin tocar el algoritmo.
============================================================================#

## ─── 4.1 A* desde cero frente a CBR ──────────────────────────────────────

p_ej = problemas_test[1]
base_100 = casos_resueltos[1:100]

vecinos_a, explorados_a = registrar_llamadas(vecinos)
sol_a = planificar(p_ej.s, p_ej.g; vecinos = vecinos_a)

vecinos_c, explorados_c = registrar_llamadas(vecinos)
plan_cbr, coste_cbr, nodos_cbr = resolver_cbr(p_ej, base_100, 3; vecinos = vecinos_c)
caso_cercano = recuperar(base_100, p_ej, 1)[1]

fig_a = dibujar_mapa(explorados = explorados_a,
                     titulo = "A* desde cero: $(sol_a.closedsetsize) nodos, coste $(sol_a.cost)")
trazar!(fig_a, sol_a.path; color = :royalblue, label = "")
marcar!(fig_a, [p_ej.s, p_ej.g]; color = :black, markersize = 6, label = "")

fig_c = dibujar_mapa(explorados = explorados_c,
                     titulo = "CBR (k = 3): $nodos_cbr nodos, coste $coste_cbr")
trazar!(fig_c, caso_cercano.plan; color = :gray50, linestyle = :dash, label = "")
trazar!(fig_c, plan_cbr; color = :red, label = "")
marcar!(fig_c, [p_ej.s, p_ej.g]; color = :black, markersize = 6, label = "")

# Azul claro: nodos expandidos por A*. Gris discontinuo: caso recuperado.
plot(fig_a, fig_c, layout = (1, 2), size = (1300, 680))


#============================================================================
5. EXPERIMENTOS

Para cada configuración se resuelven los 60 problemas de prueba y se mide:
  - nodos: esfuerzo, en % de los nodos de A* desde cero (100 % = igual),
  - exceso: cuánto más caro es el plan que el óptimo (0 % = óptimo).
============================================================================#

## ─── 5.1 Tamaño de la base de casos (k = 3) ─────────────────────────────

function evaluar_cbr(base, k)
    res = [resolver_cbr(p, base, k) for p in problemas_test]
    return (nodos = mean([r[3] for r in res]) / mean(nodos_ref) * 100,
            exceso = mean([r[2] / c for (r, c) in zip(res, coste_ref)]) * 100 - 100)
end

tam = [1, 5, 10, 25, 50, 100, 200, 400]
res_N = map(tam) do n
    r = evaluar_cbr(casos_resueltos[1:n], 3)
    println("  casos = ", lpad(n, 3), " → nodos ", round(r.nodos, digits = 1), " % del A* | coste +",
            round(r.exceso, digits = 1), " %")
    r
end

dibujar_curvas(["nodos (% de A*)" => [r.nodos for r in res_N], "exceso de coste (%)" => [r.exceso for r in res_N]];
               x = tam, xlabel = "casos en la base", ylabel = "%", titulo = "Efecto del tamaño de la base (k = 3)")

## ─── 5.2 Nº de vecinos k (base de 100 casos) ────────────────────────────

ks = [1, 2, 3, 5, 10, 20]
res_k = map(ks) do k
    r = evaluar_cbr(base_100, k)
    println("  k = ", lpad(k, 2), " → nodos ", round(r.nodos, digits = 1), " % del A* | coste +",
            round(r.exceso, digits = 1), " %")
    r
end

dibujar_curvas(["nodos (% de A*)" => [r.nodos for r in res_k], "exceso de coste (%)" => [r.exceso for r in res_k]];
               x = ks, xlabel = "k", ylabel = "%", titulo = "Efecto de k (100 casos)")


#============================================================================
6. APRENDIZAJE EN LÍNEA

El robot empieza sin casos y va resolviendo 300 problemas. Dos políticas de
RETENCIÓN:
  - "siempre": guarda todos los casos resueltos.
  - "novedad": solo guarda el caso si adaptarlo costó más de 100 nodos
    (el caso aportaba algo nuevo). Es la idea de la CONDENSACIÓN.
============================================================================#

## ─── 6.1 Retener siempre o solo lo nuevo ─────────────────────────────────

function aprender_en_linea(problemas, k; retener)
    base = []
    nodos, excesos, tam_base = Float64[], Float64[], Int[]
    for p in problemas
        plan, c, n = resolver_cbr(p, base, k)
        opt = planificar(p.s, p.g).cost
        push!(nodos, n)
        push!(excesos, c / opt)
        retener(n) && push!(base, nuevo_caso(p.s, p.g, plan))
        push!(tam_base, length(base))
    end
    return (nodos = nodos, exceso = excesos, tam = tam_base)
end

flujo = problemas_base[1:300]
en_linea_siempre = aprender_en_linea(flujo, 3; retener = n -> true)
en_linea_novedad = aprender_en_linea(flujo, 3; retener = n -> n > 100)
nodos_astar = [planificar(p.s, p.g).closedsetsize for p in flujo]

println("\nAprendizaje en línea (300 problemas, media de los últimos 100):")
for (nombre, r) in (("siempre", en_linea_siempre), ("novedad", en_linea_novedad))
    println("  retener ", rpad(nombre, 8), "→ casos guardados ", r.tam[end], " | nodos ",
            round(mean(r.nodos[end-99:end]), digits = 1), " | coste x",
            round(mean(r.exceso[end-99:end]), digits = 3))
end
println("  A* siempre desde cero → nodos ", round(mean(nodos_astar[end-99:end]), digits = 1))

## ─── 6.2 Curvas de aprendizaje ───────────────────────────────────────────

# Media móvil de los últimos w valores (suaviza las curvas)
media_movil(v, w = 20) = [mean(v[max(1, i - w + 1):i]) for i in eachindex(v)]

plot(dibujar_curvas(["A* desde cero" => media_movil(nodos_astar),
                     "CBR, retener siempre" => media_movil(en_linea_siempre.nodos),
                     "CBR, retener por novedad" => media_movil(en_linea_novedad.nodos)];
                    xlabel = "problema nº", ylabel = "nodos (media móvil)", titulo = "Esfuerzo"),
     dibujar_curvas(["retener siempre" => en_linea_siempre.tam, "retener por novedad" => en_linea_novedad.tam];
                    xlabel = "problema nº", ylabel = "casos en la base", titulo = "Crecimiento de la memoria"),
     dibujar_curvas(["retener siempre" => media_movil(en_linea_siempre.exceso),
                     "retener por novedad" => media_movil(en_linea_novedad.exceso)];
                    xlabel = "problema nº", ylabel = "coste / coste óptimo", titulo = "Calidad de los planes (1 = óptimo)"),
     layout = (1, 3), size = (1600, 420))


#============================================================================
7. ANIMACIÓN

Un problema resuelto por CBR, en tres fases:
  1. el caso más parecido recuperado (gris),
  2. el plan adaptado por CBR (rojo) frente al óptimo de A* (azul),
  3. el robot recorriendo el plan CBR.
Con `animar(fotogramas, dibujar)` de Vis.jl: cada fotograma es una pareja
(fase, t) y `dibujar` pinta esa fase hasta el paso t.
============================================================================#

## ─── 7.1 GIF de un problema ──────────────────────────────────────────────

function animar_cbr(p; base = base_100, k = 3, archivo = "cbr.gif", fps = 15)
    caso = recuperar(base, p, 1)[1]
    plan, coste, nodos = resolver_cbr(p, base, k)
    opt = planificar(p.s, p.g)

    function dibujar_fotograma((fase, t))
        if fase == 1
            fig = dibujar_mapa(titulo = "1) Caso recuperado (origen/destino parecidos)")
            trazar!(fig, caso.plan[1:t]; color = :gray50, linestyle = :dash, label = "")
        elseif fase == 2
            fig = dibujar_mapa(titulo = "2) Adaptado (rojo, coste $coste) vs A* (azul, coste $(opt.cost))")
            trazar!(fig, caso.plan; color = :gray50, linestyle = :dash, label = "")
            trazar!(fig, opt.path[1:min(t, end)]; color = :royalblue, label = "")
            trazar!(fig, plan[1:min(t, end)]; color = :red, label = "")
        else
            fig = dibujar_mapa(titulo = "3) Ejecución del plan CBR ($nodos nodos de A* para repararlo)")
            trazar!(fig, plan[1:t]; color = :red, label = "")
            marcar!(fig, [plan[t]]; color = :red, markersize = 8, label = "")
        end
        marcar!(fig, [p.s, p.g]; color = :black, markersize = 6, label = "")
        return fig
    end

    # (un fotograma cada 4 pasos: cada uno dibuja las 1600 casillas, y el GIF tarda ~10 s)
    fotogramas = vcat([(1, t) for t in 1:4:length(caso.plan)],
                      [(2, t) for t in 1:4:max(length(plan), length(opt.path))],
                      [(3, t) for t in 1:4:length(plan)])
    return animar(fotogramas, dibujar_fotograma; fps, archivo, pasos = false)
end

animar_cbr(problemas_test[4]; k = 3)
