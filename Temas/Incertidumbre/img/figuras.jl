#=
FIGURAS DEL TEMA "ADVERSARIOS E INCERTIDUMBRE"
==============================================

Genera las figuras propias del tema (Temas/Incertidumbre/index.html) con las
librerías del libro: MCTS.jl (el árbol de MCTS y sus cuatro fases),
JuegoGenerico.jl (que carga MCTS.jl) y Vis.jl (dibujar_arbol, dibujar_tres_en_raya,
juntar, animar). Todo usa semillas fijas, así que el resultado es siempre el mismo.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda un par de minutos):

    julia --project=. Temas/Incertidumbre/img/figuras.jl

Escribe en esta misma carpeta (img/):

    minimax_animacion.gif       minimax paso a paso sobre un árbol de dos niveles
    tres_en_raya_minimax.png    árbol completo de un final de 3 en raya con sus valores
    tres_en_raya_evaluacion.png búsqueda a profundidad 2 con la evaluación
                                "líneas abiertas para X − líneas abiertas para O"
    alfa_beta_animacion.gif     la poda alfa-beta paso a paso (con α y β en cada nodo)
    tres_en_raya_heuristica.png la heurística +3/+1 del ejemplo, en tres posiciones
    expectimax_poda.png         ExpectiMinimax con utilidades acotadas: qué se puede podar
    mcts_crecimiento.gif        cómo crece el árbol de MCTS en el 3 en raya
    mcts_arbol_asimetrico.png   el árbol de MCTS tras 1500 iteraciones (asimétrico)
    mcts_iteraciones.gif        las cuatro fases de MCTS, iteración a iteración (Nim)
    mcts_fases.png              las cuatro fases de una iteración, en cuatro paneles
    ucb1_carrera.gif            UCB1 con cuatro tragaperras: medias y cotas superiores
    montecarlo_pi.gif           aproximación de π con puntos al azar (Monte Carlo)
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "MCTS.jl"))     # incluye JuegoGenerico.jl
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))
using Random

const CARPETA = @__DIR__

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end

# GIF en la carpeta de las figuras
animar_en(estados, dibujar, nombre; fps = 1, pausa_final = 3) =
    (animar(estados, dibujar; archivo = joinpath(CARPETA, nombre), fps, pasos = false, pausa_final);
     println("Escrita: ", joinpath(CARPETA, nombre)))

# Números con coma decimal (y ∞ para los infinitos), como en el texto del tema
function fmt(x)
    x == Inf && return "∞"
    x == -Inf && return "−∞"
    s = isinteger(x) ? string(Int(x)) : string(round(x, digits = 2))
    return replace(replace(s, "." => ","), "-" => "−")
end


##
#= 1. ÁRBOLES DE JUEGO CON NÚMEROS ===========================================
Un nodo de juego: su nombre, su tipo (:max, :min, :azar u :hoja), el valor (solo
en las hojas), la probabilidad con la que se llega a él (si su padre es de azar)
y sus hijos. Es MUTABLE para poder usarlo como clave de un diccionario (cada nodo
es distinto aunque tenga los mismos datos).
=============================================================================#

mutable struct NodoJ
    nombre::String
    tipo::Symbol
    valor::Float64
    prob::Float64
    hijos::Vector{NodoJ}
end

hoja(v; prob = 1.0) = NodoJ("", :hoja, v, prob, NodoJ[])
nodo(nombre, tipo, hijos...; prob = 1.0) = NodoJ(nombre, tipo, NaN, prob, collect(hijos))

const COLOR_MAX = :lightskyblue
const COLOR_MIN = :lightpink
const COLOR_AZAR = :palegreen
const COLOR_ACTIVO = :gold
const COLOR_PODADO = :gray80

color_tipo(n) = n.tipo == :max ? COLOR_MAX : n.tipo == :min ? COLOR_MIN :
                n.tipo == :azar ? COLOR_AZAR : :lightyellow

# Todos los nodos de un subárbol (para marcar como podada una rama entera)
subarbol(n) = vcat([n], [m for h in n.hijos for m in subarbol(h)]...)


##
#= 2. MINIMAX PASO A PASO ====================================================
El árbol de dos niveles: MAX elige entre tres jugadas y MIN responde. Cada vez
que un nodo recibe el valor de un hijo, se guarda una "foto" (los textos y los
colores de todos los nodos). Mientras un nodo no ha terminado, su valor es una
cota: MAX lleva "≥ v" (no puede valer menos) y MIN "≤ v".
=============================================================================#

arbol_mm = nodo("A", :max,
                nodo("B", :min, hoja(3), hoja(12), hoja(8)),
                nodo("C", :min, hoja(2), hoja(4), hoja(6)),
                nodo("D", :min, hoja(14), hoja(5), hoja(2)))

function fotos_minimax(raiz)
    texto = Dict{NodoJ, String}()
    color = Dict{NodoJ, Symbol}()
    for n in subarbol(raiz)
        texto[n] = n.tipo == :hoja ? fmt(n.valor) : "$(n.nombre) · $(uppercase(string(n.tipo)))\n?"
        color[n] = n.tipo == :hoja ? :gray92 : :white
    end
    fotos = []
    foto(explicacion) = push!(fotos, (copy(texto), copy(color), explicacion))
    foto("Minimax: valores desde las hojas hacia la raíz")

    function visitar(n)
        if n.tipo == :hoja
            color[n] = :lightyellow
            return n.valor
        end
        es_max = n.tipo == :max
        mejor = es_max ? -Inf : Inf
        for h in n.hijos
            v = visitar(h)
            mejor = es_max ? max(mejor, v) : min(mejor, v)
            texto[n] = "$(n.nombre) · $(uppercase(string(n.tipo)))\n$(es_max ? "≥" : "≤") $(fmt(mejor))"
            color[n] = COLOR_ACTIVO
            de_quien = h.tipo == :hoja ? "" : "$(h.nombre) = "
            foto("$(n.nombre) ($(es_max ? "MAX" : "MIN")) recibe $(de_quien)$(fmt(v))")
        end
        texto[n] = "$(n.nombre) · $(uppercase(string(n.tipo)))\n$(fmt(mejor))"
        color[n] = color_tipo(n)
        foto("$(n.nombre) vale $(fmt(mejor)): el $(es_max ? "máximo" : "mínimo") de sus hijos")
        return mejor
    end
    visitar(raiz)
    return fotos
end

function dibujar_foto_juego(raiz, foto; ancho = 640, alto = 330, tam_texto = 9,
                            etiqueta_arista = nothing, tam_interno = 26)
    texto, color, explicacion = foto
    # hojas pequeñas (solo un número) y nodos internos más grandes
    return dibujar_arbol(raiz, n -> n.hijos; etiqueta = n -> texto[n], color = n -> color[n],
                         etiqueta_arista, max_profundidad = 5, tam_texto, titulo = explicacion,
                         tam_nodo = n -> n.tipo == :hoja ? 13 : tam_interno, ancho, alto)
end

fotos = fotos_minimax(arbol_mm)
animar_en(fotos, f -> dibujar_foto_juego(arbol_mm, f), "minimax_animacion.gif"; fps = 1)


##
#= 3. TRES EN RAYA: UTILIDADES ===============================================
Tablero = matriz 3×3 con 1 (X, MAX), -1 (O, MIN) y 0 (vacía), como en el tema.
=============================================================================#

const LINEAS = vcat([[(i, 1), (i, 2), (i, 3)] for i in 1:3],
                    [[(1, j), (2, j), (3, j)] for j in 1:3],
                    [[(1, 1), (2, 2), (3, 3)], [(1, 3), (2, 2), (3, 1)]])

function ganador(M)
    for l in LINEAS
        s = sum(M[i, j] for (i, j) in l)
        abs(s) == 3 && return sign(s)
    end
    return 0
end

casillas_libres(M) = [(i, j) for i in 1:3 for j in 1:3 if M[i, j] == 0]

function mover(M, (i, j), ficha)
    N = copy(M)
    N[i, j] = ficha
    return N
end

# Las 8 simetrías del tablero; la forma canónica es la menor de ellas
simetrias(M) = (R = [M, rotr90(M), rot180(M), rotl90(M)]; vcat(R, [reverse(A, dims = 2) for A in R]))
canonica(M) = minimum(vec.(simetrias(M)))

# Hijos de un tablero quitando los que son simétricos entre sí (como hacen los
# libros clásicos para que el árbol quepa en una página)
function hijos_distintos(M, ficha)
    vistos = Set{Vector{Int}}()
    hijos = Matrix{Int}[]
    for c in casillas_libres(M)
        N = mover(M, c, ficha)
        k = canonica(N)
        if !(k in vistos)
            push!(vistos, k)
            push!(hijos, N)
        end
    end
    return hijos
end


##
#= 4. UN ÁRBOL CUYOS NODOS SON TABLEROS ======================================
`dibujar_arbol` escribe texto en los nodos; aquí cada nodo es un tablero
pequeño, así que lo colocamos a mano con la misma regla que `dibujar_arbol`:
las hojas, una tras otra de izquierda a derecha, y cada padre, centrado sobre
sus hijos.
=============================================================================#

mutable struct NodoT
    tablero::Matrix{Int}
    texto::String
    hijos::Vector{NodoT}
    resaltado::Bool
end
NodoT(M, texto = "") = NodoT(M, texto, NodoT[], false)

function dibujar_arbol_tableros(raiz; titulo = "", px = 78, sep_nivel = 1.75, tam_ficha = 11,
                                tam_texto = 9, rotulos_nivel = nothing, sep_hoja = 1.0)
    nodos = NodoT[]
    padre = Int[]
    nivel = Int[]
    function visitar(n, p, prof)
        push!(nodos, n); push!(padre, p); push!(nivel, prof)
        yo = length(nodos)
        for h in n.hijos
            visitar(h, yo, prof + 1)
        end
    end
    visitar(raiz, 0, 0)
    n = length(nodos)
    hijos_de = [Int[] for _ in 1:n]
    for k in 2:n
        push!(hijos_de[padre[k]], k)
    end
    x = zeros(n)
    siguiente = 0
    for k in 1:n
        if isempty(hijos_de[k])
            x[k] = siguiente * sep_hoja
            siguiente += 1
        end
    end
    for k in n:-1:1
        isempty(hijos_de[k]) || (x[k] = (x[first(hijos_de[k])] + x[last(hijos_de[k])]) / 2)
    end
    y = -sep_nivel .* nivel
    margen_izq = rotulos_nivel === nothing ? 0.6 : 1.6
    xmin, xmax = -margen_izq, (siguiente - 1) * sep_hoja + 0.6
    ymin, ymax = minimum(y) - 0.85, 0.55
    p = plot(legend = false, axis = false, grid = false, ticks = false, aspect_ratio = :equal,
             xlims = (xmin, xmax), ylims = (ymin, ymax), title = titulo, titlefontsize = 11,
             size = (round(Int, px * (xmax - xmin)), round(Int, px * (ymax - ymin)) + 30))
    lado = 0.8
    # Aristas: del pie del texto del padre a la parte de arriba del hijo
    for k in 2:n
        q = padre[k]
        en_camino = nodos[k].resaltado && nodos[q].resaltado
        plot!(p, [x[q], x[k]], [y[q] - lado / 2 - 0.3, y[k] + lado / 2],
              color = en_camino ? COLOR_LINEA : :gray60, linewidth = en_camino ? 3 : 1)
    end
    # Tableros
    celda = lado / 3
    for k in 1:n
        M = nodos[k].tablero
        x0, y0 = x[k] - lado / 2, y[k] + lado / 2           # esquina superior izquierda
        fondo = nodos[k].resaltado ? :lightgoldenrod : :white
        plot!(p, Shape([x0, x0 + lado, x0 + lado, x0], [y0, y0, y0 - lado, y0 - lado]),
              fillcolor = fondo, linecolor = :gray30, linewidth = 1)
        for t in 1:2
            plot!(p, [x0 + t * celda, x0 + t * celda], [y0, y0 - lado], color = :gray50, linewidth = 1)
            plot!(p, [x0, x0 + lado], [y0 - t * celda, y0 - t * celda], color = :gray50, linewidth = 1)
        end
        for i in 1:3, j in 1:3
            M[i, j] == 0 && continue
            annotate!(p, x0 + (j - 0.5) * celda, y0 - (i - 0.5) * celda,
                      text(M[i, j] == 1 ? "X" : "O", tam_ficha, M[i, j] == 1 ? :royalblue : :crimson, :center))
        end
        annotate!(p, x[k], y[k] - lado / 2 - 0.17, text(nodos[k].texto, tam_texto, :black, :center))
    end
    if rotulos_nivel !== nothing
        for (l, r) in enumerate(rotulos_nivel)
            l - 1 > maximum(nivel) && break
            annotate!(p, xmin + 0.05, -sep_nivel * (l - 1), text(r, tam_texto, :gray30, :left))
        end
    end
    return p
end


##
#= 5. FINAL DE PARTIDA DEL 3 EN RAYA, RESUELTO CON MINIMAX ===================
Le toca a X (MAX) con tres casillas libres; el árbol llega hasta el final de la
partida y la utilidad es +1 si gana X, −1 si gana O y 0 si es empate.
=============================================================================#

function arbol_completo(M, ficha)
    g = ganador(M)
    if g != 0 || isempty(casillas_libres(M))
        n = NodoT(M, g == 1 ? "gana X: +1" : g == -1 ? "gana O: −1" : "empate: 0")
        return n, g
    end
    hijos = [arbol_completo(mover(M, c, ficha), -ficha) for c in casillas_libres(M)]
    valores = [v for (_, v) in hijos]
    v = ficha == 1 ? maximum(valores) : minimum(valores)
    n = NodoT(M, "$(ficha == 1 ? "MAX" : "MIN"): $(v > 0 ? "+" : "")$(fmt(v))")
    n.hijos = [h for (h, _) in hijos]
    return n, v
end

# Resalta la partida que se juega si los dos juegan bien
function resaltar_optimo!(n, ficha)
    n.resaltado = true
    isempty(n.hijos) && return
    # el hijo cuyo valor coincide con el del padre (el primero que lo consiga)
    v_padre = split(n.texto, ": ")[end]
    for h in n.hijos
        if split(h.texto, ": ")[end] == v_padre
            resaltar_optimo!(h, -ficha)
            return
        end
    end
end

final = [1 -1 1; -1 -1 0; 0 1 0]           # X O X / O O · / · X ·, le toca a X
raiz_final, valor_final = arbol_completo(final, 1)
resaltar_optimo!(raiz_final, 1)
println("Valor minimax del final de partida: ", valor_final)
guardar(dibujar_arbol_tableros(raiz_final; titulo = "Minimax hasta el final de la partida (le toca a X)",
                               rotulos_nivel = ["MAX", "MIN", "MAX"], sep_hoja = 1.3),
        "tres_en_raya_minimax.png")


##
#= 6. FUNCIÓN DE EVALUACIÓN: LÍNEAS ABIERTAS ==================================
e(s) = (líneas que X todavía puede completar) − (líneas que O todavía puede
completar). Desde una posición de apertura, MAX busca a profundidad 2: sus
jugadas y las respuestas de MIN, que se evalúan con e; los valores suben con
minimax (sin repetir posiciones simétricas).
=============================================================================#

abiertas(M, ficha) = count(l -> all(M[i, j] != -ficha for (i, j) in l), LINEAS)
evaluacion(M) = abiertas(M, 1) - abiertas(M, -1)

inicio = [0 -1 0; 0 1 0; 0 0 0]            # X en el centro, O arriba; le toca a X
raiz_eval = NodoT(inicio)
for M1 in hijos_distintos(inicio, 1)
    n1 = NodoT(M1)
    for M2 in hijos_distintos(M1, -1)
        push!(n1.hijos, NodoT(M2, "$(abiertas(M2, 1))−$(abiertas(M2, -1)) = $(fmt(evaluacion(M2)))"))
    end
    v1 = minimum(evaluacion(h.tablero) for h in n1.hijos)
    n1.texto = "MIN: $(fmt(v1))"
    push!(raiz_eval.hijos, n1)
end
valores_1 = [parse(Int, replace(split(h.texto, ": ")[end], "−" => "-")) for h in raiz_eval.hijos]
mejor = argmax(valores_1)
raiz_eval.texto = "MAX: $(fmt(maximum(valores_1)))"
raiz_eval.resaltado = true
raiz_eval.hijos[mejor].resaltado = true
println("Evaluación a profundidad 2: valores de las jugadas de X = ", valores_1)
guardar(dibujar_arbol_tableros(raiz_eval; px = 70,
                               titulo = "Búsqueda a profundidad 2 con e = líneas abiertas para X − para O",
                               rotulos_nivel = ["MAX", "MIN", "e(s)"]),
        "tres_en_raya_evaluacion.png")


##
#= 7. LA HEURÍSTICA +3/+1 DEL EJEMPLO ========================================
+3 por cada línea con dos X y la tercera vacía, +1 por cada línea con una X y
dos vacías; lo mismo, con signo negativo, para O.
=============================================================================#

function heuristica_3_1(M)
    h = 0
    for l in LINEAS
        v = [M[i, j] for (i, j) in l]
        nx, no, nv = count(==(1), v), count(==(-1), v), count(==(0), v)
        if no == 0
            h += nx == 2 && nv == 1 ? 3 : nx == 1 && nv == 2 ? 1 : 0
        end
        if nx == 0
            h -= no == 2 && nv == 1 ? 3 : no == 1 && nv == 2 ? 1 : 0
        end
    end
    return h
end

posiciones = [[0 0 0; 0 1 0; 0 0 0],
              [-1 0 0; 0 1 0; 0 0 0],
              [-1 0 1; 0 1 0; 0 0 -1]]
paneles = [dibujar_tres_en_raya(M; titulo = "h = $(fmt(heuristica_3_1(M)))") for M in posiciones]
for M in posiciones
    println("Heurística +3/+1: ", heuristica_3_1(M))
end
fig = juntar(paneles...; columnas = 3)
plot!(fig, size = (720, 260), titlefontsize = 13)
guardar(fig, "tres_en_raya_heuristica.png")


##
#= 8. LA PODA ALFA-BETA PASO A PASO ==========================================
Cada nodo muestra su valor provisional v y la ventana (α, β) con la que se
explora. En cuanto α ≥ β, los hijos que quedan se podan (en gris).
=============================================================================#

arbol_ab = nodo("A", :max,
                nodo("B", :min,
                     nodo("D", :max, hoja(3), hoja(5)),
                     nodo("E", :max, hoja(6), hoja(9))),
                nodo("C", :min,
                     nodo("F", :max, hoja(1), hoja(2)),
                     nodo("G", :max, hoja(0), hoja(-1))))

function fotos_alfa_beta(raiz)
    texto = Dict{NodoJ, String}()
    color = Dict{NodoJ, Symbol}()
    for n in subarbol(raiz)
        texto[n] = n.tipo == :hoja ? fmt(n.valor) : "$(n.nombre) · $(uppercase(string(n.tipo)))\n\n\n"
        color[n] = n.tipo == :hoja ? :gray92 : :white
    end
    fotos = []
    foto(explicacion) = push!(fotos, (copy(texto), copy(color), explicacion))
    rotulo(n, v, α, β) = "$(n.nombre) · $(uppercase(string(n.tipo)))\nv = $(fmt(v))\nα=$(fmt(α)) β=$(fmt(β))"
    foto("Alfa-beta: se empieza con α = −∞ y β = ∞")

    function alfabeta(n, α, β)
        if n.tipo == :hoja
            color[n] = :lightyellow
            return n.valor
        end
        es_max = n.tipo == :max
        local v = es_max ? -Inf : Inf      # `local`: cada llamada recursiva tiene su v
        texto[n] = rotulo(n, v, α, β)
        color[n] = COLOR_ACTIVO
        foto("Se entra en $(n.nombre) con α = $(fmt(α)), β = $(fmt(β))")
        for (k, h) in enumerate(n.hijos)
            vh = alfabeta(h, α, β)
            if es_max
                v = max(v, vh); α = max(α, v)
            else
                v = min(v, vh); β = min(β, v)
            end
            texto[n] = rotulo(n, v, α, β)
            color[n] = COLOR_ACTIVO
            if α >= β && k < length(n.hijos)
                for resto in n.hijos[k+1:end], m in subarbol(resto)
                    color[m] = COLOR_PODADO
                    m.tipo == :hoja || (texto[m] = "$(m.nombre) · $(uppercase(string(m.tipo)))\npodado\n")
                end
                foto("En $(n.nombre), α ≥ β: se poda lo que queda")
                break
            end
            foto("$(n.nombre) recibe $(fmt(vh))")
        end
        color[n] = color_tipo(n)
        return v
    end
    valor_raiz = alfabeta(raiz, -Inf, Inf)
    foto("Valor de la raíz: $(fmt(valor_raiz)), sin mirar las ramas grises")
    return fotos
end

fotos = fotos_alfa_beta(arbol_ab)
animar_en(fotos, f -> dibujar_foto_juego(arbol_ab, f; ancho = 760, alto = 480, tam_texto = 8,
                                          tam_interno = 30),
          "alfa_beta_animacion.gif"; fps = 1)


##
#= 9. EXPECTIMAX CON UTILIDADES ACOTADAS =====================================
MAX elige entre tres nodos de azar; detrás de cada uno, MIN responde. Las
utilidades están en [−10, 10], así que de un nodo de azar a medio calcular
sabemos una COTA SUPERIOR: lo ya visto, más 10 por cada probabilidad que falta.
Si esa cota no supera lo que MAX ya tiene asegurado (α), el resto se poda. Un
nodo MIN también puede parar antes: en cuanto su valor es tan bajo que, aunque
lo demás valiera 10, el nodo de azar no llegaría a α.
=============================================================================#

const COTA = 10.0

arbol_ex = nodo("", :max,
    nodo("", :azar, nodo("", :min, hoja(4), hoja(7); prob = 0.2),
                    nodo("", :min, hoja(6), hoja(9); prob = 0.5),
                    nodo("", :min, hoja(3), hoja(8); prob = 0.3)),
    nodo("", :azar, nodo("", :min, hoja(1), hoja(8); prob = 0.5),
                    nodo("", :min, hoja(2), hoja(10); prob = 0.5)),
    nodo("", :azar, nodo("", :min, hoja(-3), hoja(5); prob = 0.6),
                    nodo("", :min, hoja(7), hoja(9); prob = 0.4)))

function expectimax_con_poda(raiz)
    texto = Dict{NodoJ, String}()
    color = Dict{NodoJ, Symbol}()
    for n in subarbol(raiz)
        texto[n] = n.tipo == :hoja ? fmt(n.valor) : ""
        color[n] = COLOR_PODADO                     # lo que no se visite queda gris
    end
    α = -Inf
    for azar in raiz.hijos
        conocido = 0.0                               # Σ p·v de los hijos ya calculados
        resto = sum(h.prob for h in azar.hijos)      # probabilidad que falta por ver
        exacto = true
        color[azar] = COLOR_AZAR
        for mn in azar.hijos
            resto -= mn.prob
            # MIN puede parar si su valor baja de este umbral
            umbral = (α - conocido - resto * COTA) / mn.prob
            v = Inf
            color[mn] = COLOR_MIN
            for (k, h) in enumerate(mn.hijos)
                color[h] = :lightyellow
                v = min(v, h.valor)
                if v <= umbral && k < length(mn.hijos)
                    exacto = false
                    texto[mn] = "MIN\n≤ $(fmt(v))"
                    break
                end
            end
            texto[mn] == "" && (texto[mn] = "MIN\n$(fmt(v))")
            conocido += mn.prob * v
            cota_superior = conocido + resto * COTA
            if cota_superior <= α && resto > 0
                exacto = false
                conocido = cota_superior
                break
            end
        end
        texto[azar] = exacto ? "azar\n$(fmt(conocido))" : "azar\n≤ $(fmt(conocido))"
        exacto && (α = max(α, conocido))
    end
    texto[raiz] = "MAX\n$(fmt(α))"
    color[raiz] = COLOR_MAX
    return texto, color, α
end

texto_ex, color_ex, valor_ex = expectimax_con_poda(arbol_ex)
println("ExpectiMinimax con poda: valor de la raíz = ", valor_ex)
guardar(dibujar_foto_juego(arbol_ex, (texto_ex, color_ex,
                                      "ExpectiMinimax con utilidades en [−10, 10] (en gris, lo podado)");
                           ancho = 820, alto = 380, tam_texto = 9,
                           etiqueta_arista = (p, h) -> p.tipo == :azar ? fmt(h.prob) : ""),
        "expectimax_poda.png")


##
#= 10. MCTS EN EL 3 EN RAYA: UN ÁRBOL QUE CRECE DE FORMA ASIMÉTRICA ===========
El juego para MCTS.jl: estado = (tablero, turno). La recompensa es 1 si gana
el jugador que pregunta, 0 si pierde y 0,5 si empatan.
=============================================================================#

ttt_acciones(s) = casillas_libres(s.tablero)
ttt_aplicar(s, c) = (tablero = mover(s.tablero, c, s.turno), turno = -s.turno)
ttt_terminal(s) = ganador(s.tablero) != 0 || isempty(casillas_libres(s.tablero))
ttt_resultado(s, p) = (g = ganador(s.tablero); g == p ? 1.0 : g == 0 ? 0.5 : 0.0)
juego_ttt = JuegoGenerico(ttt_acciones, ttt_aplicar, ttt_terminal, ttt_resultado)

# Posición: O amenaza con hacer tres en raya en la primera fila; le toca a X
s_ttt = (tablero = [-1 -1 0; 0 1 0; 0 0 1], turno = 1)

# Solo se dibujan los nodos con suficientes visitas (el resto, casi vacío, no cabe)
const VISITAS_MIN = 4
hijos_visibles(n) = [h for h in n.hijos if h.visitas >= VISITAS_MIN]
tam_por_visitas(n, total) = 4 + 26 * sqrt(n.visitas / total)

function dibujar_mcts_ttt(raiz; titulo = "", ancho = 900, alto = 380)
    return dibujar_arbol(raiz, hijos_visibles; etiqueta = n -> n.visitas >= 40 ? string(n.visitas) : "",
                         color = n -> :aliceblue,
                         tam_nodo = n -> tam_por_visitas(n, max(raiz.visitas, 1)),
                         max_profundidad = 6, tam_texto = 7, titulo, ancho, alto,
                         ordenar_hijos = n -> n.visitas)
end

Random.seed!(4)
raiz_ttt = Nodo(s_ttt)
paradas = [10, 20, 40, 70, 100, 150, 200, 300, 400, 550, 700, 900, 1100, 1300, 1500]
hechas = Ref(0)
function avanzar_y_dibujar(k)
    while hechas[] < k
        iteracion_mcts!(raiz_ttt, juego_ttt, s_ttt.turno)
        hechas[] += 1
    end
    return dibujar_mcts_ttt(raiz_ttt; titulo = "MCTS tras $k iteraciones (tamaño del nodo = visitas)")
end
animar_en(paradas, avanzar_y_dibujar, "mcts_crecimiento.gif"; fps = 2, pausa_final = 4)
guardar(dibujar_mcts_ttt(raiz_ttt; titulo = "Árbol de MCTS tras 1500 iteraciones (solo los nodos con ≥ $VISITAS_MIN visitas)",
                         ancho = 900, alto = 420),
        "mcts_arbol_asimetrico.png")
for h in sort(raiz_ttt.hijos, by = h -> -h.visitas)
    println("  jugada $(h.accion): $(h.visitas) visitas, valor medio $(round(h.recompensa / h.visitas, digits = 2))")
end


##
#= 11. LAS CUATRO FASES DE MCTS, ITERACIÓN A ITERACIÓN (NIM) ==================
Nim con 5 piedras: cada jugador quita 1, 2 o 3 y gana quien se lleva la última.
Hacemos las fases a mano con las funciones de MCTS.jl (seleccionaUCB1, expande,
retropropaga) para poder fotografiar el árbol entre una y otra. La simulación
reproduce `simula`, pero guardando las piedras que van quedando.
=============================================================================#

nim_acciones(s) = [k for k in 1:3 if k <= s.piedras]
nim_aplicar(s, k) = (piedras = s.piedras - k, turno = 3 - s.turno)
nim_terminal(s) = s.piedras == 0
nim_resultado(s, p) = (3 - s.turno) == p ? 1.0 : 0.0     # gana quien hizo la última jugada
juego_nim = JuegoGenerico(nim_acciones, nim_aplicar, nim_terminal, nim_resultado)

texto_nim(n) = "$(n.estado.piedras)\n$(fmt(n.recompensa))/$(n.visitas)"
arista_nim(p, h) = "−$(h.accion)"

function camino_desde_raiz(n)
    c = Nodo[]
    while n !== nothing
        pushfirst!(c, n)
        n = n.padre
    end
    return c
end

function dibujar_nim(raiz, colores, titulo; ancho = 820, alto = 440)
    return dibujar_arbol(raiz, n -> n.hijos; etiqueta = texto_nim,
                         color = n -> get(colores, n, n.visitas == 0 ? :white : :aliceblue),
                         etiqueta_arista = arista_nim, max_profundidad = 6, tam_texto = 8,
                         tam_nodo = 17, titulo, ancho, alto)
end

# Una iteración de MCTS en cuatro fotos (cada foto = una función que dibuja)
function fotos_iteracion!(raiz, it; ancho = 820, alto = 440)
    fotos = []
    hoja_sel = seleccionaUCB1(raiz)
    camino = camino_desde_raiz(hoja_sel)
    cols = Dict(n => COLOR_ACTIVO for n in camino)
    push!(fotos, dibujar_nim(raiz, cols, "Iteración $it · 1. Selección (UCB1 desde la raíz)"; ancho, alto))

    expande(hoja_sel, juego_nim)
    nuevo = isempty(hoja_sel.hijos) ? hoja_sel : rand(hoja_sel.hijos)
    cols = Dict{Nodo, Symbol}(h => :palegreen for h in hoja_sel.hijos)
    cols[nuevo] = COLOR_ACTIVO
    push!(fotos, dibujar_nim(raiz, cols, "Iteración $it · 2. Expansión (hijos nuevos, en verde)"; ancho, alto))

    s = nuevo.estado
    piedras = [s.piedras]
    while !nim_terminal(s)
        s = nim_aplicar(s, rand(nim_acciones(s)))
        push!(piedras, s.piedras)
    end
    r = nim_resultado(s, 1)
    quien = 3 - s.turno
    cols = Dict{Nodo, Symbol}(nuevo => :orange)
    push!(fotos, dibujar_nim(raiz, cols,
          "Iteración $it · 3. Simulación al azar: $(join(piedras, " → ")), gana J$quien"; ancho, alto))

    retropropaga(nuevo, r, true)
    cols = Dict{Nodo, Symbol}(n => :lightsalmon for n in camino_desde_raiz(nuevo))
    push!(fotos, dibujar_nim(raiz, cols, "Iteración $it · 4. Retropropagación (visitas y victorias)"; ancho, alto))
    return fotos
end

Random.seed!(11)
raiz_nim = Nodo((piedras = 5, turno = 1))
fotos_nim = []
for it in 1:7
    append!(fotos_nim, fotos_iteracion!(raiz_nim, it))
end
animar_en(fotos_nim, f -> f, "mcts_iteraciones.gif"; fps = 1, pausa_final = 2)

# Las cuatro fases de la iteración siguiente, en una sola figura
fases = fotos_iteracion!(raiz_nim, 8; ancho = 760, alto = 440)
for f in fases
    plot!(f, title = replace(f[1][:title], "Iteración 8 · " => ""), titlefontsize = 10)
end
fig = plot(fases..., layout = (2, 2), size = (1520, 880))
guardar(fig, "mcts_fases.png")


##
#= 12. UCB1 CON CUATRO TRAGAPERRAS ============================================
Cada máquina da 1 con probabilidad μᵢ (desconocida). En cada jugada se elige la
máquina con mayor cota superior media + √(2 ln n / Tᵢ). La barra azul es la
media observada; la naranja, lo que le suma la exploración; la raya negra, μᵢ.
=============================================================================#

Random.seed!(3)
μ = [0.3, 0.45, 0.55, 0.7]
K = length(μ)
T = zeros(Int, K)
S = zeros(K)
fotos_ucb = []
paradas_ucb = Set(unique(round.(Int, exp.(range(log(4), log(2000), length = 40)))))
for n in 1:2000
    i = n <= K ? n : argmax([S[j] / T[j] + sqrt(2 * log(n) / T[j]) for j in 1:K])
    T[i] += 1
    S[i] += rand() < μ[i] ? 1.0 : 0.0
    if n in paradas_ucb
        push!(fotos_ucb, (n, copy(T), copy(S)))
    end
end

function dibujar_ucb((n, T, S))
    medias = S ./ T
    cotas = medias .+ sqrt.(2 * log(n) ./ T)
    p = bar(1:K, cotas, fillrange = medias, color = :darkorange, alpha = 0.55, linecolor = :darkorange,
            label = "exploración √(2 ln n / Tᵢ)", bar_width = 0.6)
    bar!(p, 1:K, medias, color = :royalblue, linecolor = :royalblue, label = "media observada", bar_width = 0.6)
    for i in 1:K
        plot!(p, [i - 0.38, i + 0.38], [μ[i], μ[i]], color = :black, linewidth = 2.5,
              label = i == 1 ? "μᵢ real" : "")
        annotate!(p, i, cotas[i] + 0.12, text("Tᵢ = $(T[i])", 8, :black, :center))
    end
    elegida = argmax(cotas)
    plot!(p, title = "UCB1 · n = $n jugadas · la siguiente, máquina $elegida", titlefontsize = 10,
          xticks = (1:K, ["máquina $i" for i in 1:K]), ylims = (0, 3.0), ylabel = "premio medio",
          legend = :topright, legendfontsize = 7, size = (600, 380), grid = :y)
    return p
end
animar_en(fotos_ucb, dibujar_ucb, "ucb1_carrera.gif"; fps = 4, pausa_final = 8)
println("UCB1: veces que se jugó cada máquina = ", T)


##
#= 13. π CON PUNTOS AL AZAR ===================================================
Puntos uniformes en el cuadrado [0, 1]²: la proporción que cae dentro del
cuarto de círculo de radio 1 se acerca a π/4.
=============================================================================#

Random.seed!(1)
N = 3000
P = rand(N, 2)
dentro = [P[k, 1]^2 + P[k, 2]^2 <= 1 for k in 1:N]
paradas_pi = unique(round.(Int, exp.(range(log(20), log(N), length = 30))))
function dibujar_pi(n)
    d = dentro[1:n]
    estimacion = 4 * count(d) / n
    p = scatter(P[1:n, 1][d], P[1:n, 2][d], color = :green3, markersize = 2.5, markerstrokewidth = 0)
    scatter!(p, P[1:n, 1][.!d], P[1:n, 2][.!d], color = :darkorange, markersize = 2.5, markerstrokewidth = 0)
    t = range(0, π / 2, length = 100)
    plot!(p, cos.(t), sin.(t), color = :black, linewidth = 2)
    plot!(p, legend = false, aspect_ratio = :equal, xlims = (0, 1), ylims = (0, 1),
          title = "n = $n · π ≈ $(fmt(round(estimacion, digits = 3)))", titlefontsize = 11,
          size = (380, 400), ticks = [0, 0.5, 1])
    return p
end
animar_en(paradas_pi, dibujar_pi, "montecarlo_pi.gif"; fps = 3, pausa_final = 6)
println("π ≈ ", 4 * count(dentro) / N)
