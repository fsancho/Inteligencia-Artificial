#=
FIGURAS DEL TEMA "LÓGICA PROPOSICIONAL"
========================================

Genera las figuras propias del tema (Temas/Logica_Proposicional/index.html) con las librerías
del libro: PL.jl (fórmulas, valoraciones, forma clausal, DPLL) y Vis.jl
(dibujar_arbol, dibujar_tablero). No hay nada aleatorio.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda menos de un minuto):

    julia --project=. Temas/Logica_Proposicional/img/figuras.jl
    julia --project=. Temas/Logica_Proposicional/img/figuras.jl dpll    # solo las que contienen "dpll"

Escribe en esta misma carpeta (img/):

    mapa_logica_proposicional.png  mapa conceptual: sintaxis, semántica e inferencia
    arbol_valor_verdad.png         árbol de formación de ¬(¬(p ∨ q) ∨ (¬r ∨ s)) con el
                                   valor de cada subfórmula para v(p)=v(q)=1, v(r)=v(s)=0
    dpll_arbol_completo.png        árbol COMPLETO de DPLL (todas las ramas, sin literales
                                   puros) para el conjunto de cláusulas S del ejemplo
    mundo_wumpus.png               una cueva de 4×4 del mundo de Wumpus
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "PL.jl"))
using .PropositionalLogic
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))

const CARPETA = @__DIR__

# Con argumentos, solo se generan las figuras cuyo nombre contiene alguno de ellos
quiero(nombre) = isempty(ARGS) || any(a -> occursin(a, nombre), ARGS)

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end


##
#= 1. MAPA CONCEPTUAL DE LA LÓGICA PROPOSICIONAL ===============================
Cajas con texto unidas por flechas con rótulo. Las dos funciones auxiliares
(caja y flecha) dibujan con Plots en un lienzo con coordenadas: 1 unidad = 100 px.
=============================================================================#

# Medio ancho y media altura de una caja con el texto `t` (varias líneas con \n)
function medidas_caja(t; letra = 0.075)
    lineas = split(t, '\n')
    return 0.12 + letra * maximum(length, lineas) / 2, 0.1 + 0.11 * length(lineas)
end

function caja!(p, (x, y), t; color = "#eef2f7", borde = "#1d3a5f", tam = 9)   # azul tinta, el acento del libro
    w, h = medidas_caja(t)
    plot!(p, Shape([x - w, x + w, x + w, x - w], [y - h, y - h, y + h, y + h]),
          fillcolor = color, linecolor = borde, linewidth = 1.5, label = "")
    annotate!(p, x, y, text(t, tam, :black, :center))
end

# Flecha del borde de la caja a (con texto ta) al borde de la caja b (con texto tb);
# el rótulo se escribe en la fracción `donde` del segmento
function flecha!(p, (xa, ya), ta, (xb, yb), tb; rotulo = "", donde = 0.5)
    recorte(w, h, dx, dy) = min(dx == 0 ? Inf : w / abs(dx), dy == 0 ? Inf : h / abs(dy))
    dx, dy = xb - xa, yb - ya
    sa = recorte(medidas_caja(ta)..., dx, dy)          # fracción del segmento dentro de a
    sb = recorte(medidas_caja(tb)..., dx, dy)          # ... y dentro de b
    x1, y1 = xa + sa * dx, ya + sa * dy
    x2, y2 = xb - sb * dx, yb - sb * dy
    plot!(p, [x1, x2], [y1, y2], color = :gray35, linewidth = 1.2,
          arrow = arrow(:closed, :head, 0.25, 0.25), label = "")
    if rotulo != ""
        annotate!(p, x1 + donde * (x2 - x1), y1 + donde * (y2 - y1), text(rotulo, 8, :gray20, :center))
    end
end

if quiero("mapa_logica")
    cajas = Dict(
        :lp     => ((5.0, 7.4), "LÓGICA PROPOSICIONAL"),
        :sint   => ((2.0, 6.0), "Sintaxis"),
        :sem    => ((4.8, 6.0), "Semántica"),
        :inf    => ((8.0, 6.0), "Inferencia"),
        :estr   => ((0.9, 4.6), "estructura\nde las fórmulas"),
        :atom   => ((2.1, 3.3), "Atómicas"),
        :comp   => ((3.5, 3.3), "Compuestas"),
        :vars   => ((2.1, 1.9), "variables\nproposicionales"),
        :conec  => ((3.6, 1.9), "conectivas\n¬  ∧  ∨  →  ↔"),
        :valor  => ((5.0, 4.6), "valor de verdad\nde una fórmula"),
        :recur  => ((5.0, 3.2), "recursión\nestructural"),
        :deriv  => ((9.5, 7.3), "derivar nuevas fórmulas\na partir de las conocidas"),
        :equiv  => ((6.5, 3.3), "Equivalencia"),
        :valid  => ((8.0, 3.3), "Validez"),
        :sat    => ((9.7, 3.3), "Satisfactibilidad"),
        :model  => ((8.0, 1.2), "valoraciones\n(modelos)"))
    relaciones = [(:lp, :sint, "elementos"), (:lp, :sem, "elementos"), (:lp, :inf, "utiliza"),
                  (:sint, :estr, "especifica"), (:sint, :atom, "fórmulas"), (:sint, :comp, "fórmulas"),
                  (:atom, :vars, "contienen"), (:comp, :conec, "se construyen con"),
                  (:sem, :valor, "permite calcular"), (:valor, :recur, "mediante"),
                  (:inf, :deriv, "consiste en"), (:inf, :equiv, "estudia"), (:inf, :valid, "estudia"),
                  (:inf, :sat, "estudia"), (:equiv, :model, "mismo valor\nen todas las"),
                  (:valid, :model, "verdadera en\ntodas las"), (:sat, :model, "verdadera en\nalguna de las")]
    p = plot(aspect_ratio = :equal, legend = false, axis = false, grid = false, ticks = false,
             xlims = (0.0, 10.8), ylims = (0.7, 7.8), size = (1080, 710))
    for (a, b, r) in relaciones
        flecha!(p, cajas[a][1], cajas[a][2], cajas[b][1], cajas[b][2]; rotulo = r,
                donde = b == :model ? 0.3 : 0.5)
    end
    for (clave, (pos, t)) in cajas
        principal = clave in (:lp, :sint, :sem, :inf)
        caja!(p, pos, t; color = principal ? "#cfd9e6" : "#eef2f7", tam = 9)
    end
    guardar(p, "mapa_logica_proposicional.png")
end

# Árbol con cada nodo dentro de una caja de su tamaño (dibujar_arbol de Vis.jl usa
# nodos cuadrados del mismo tamaño, demasiado grandes para etiquetas largas).
# Misma colocación que dibujar_arbol: hojas en 0, 1, 2... (por `separacion`) y cada
# nodo interno centrado sobre sus hijos; la altura es la profundidad.
function dibujar_arbol_cajas(raiz, hijos; etiqueta, color, etiqueta_arista = nothing,
                             separacion = 1.6, titulo = "", tam = 9)
    nodos, padre, nivel = [], Int[], Int[]
    function visitar(n, k_padre, prof)
        push!(nodos, n); push!(padre, k_padre); push!(nivel, prof)
        yo = length(nodos)
        for h in hijos(n)
            visitar(h, yo, prof + 1)
        end
    end
    visitar(raiz, 0, 0)
    m = length(nodos)
    hijos_de = [[k for k in 2:m if padre[k] == j] for j in 1:m]
    x = zeros(m)
    hoja = 0
    for k in 1:m
        if isempty(hijos_de[k])
            x[k] = separacion * hoja
            hoja += 1
        end
    end
    for k in m:-1:1
        isempty(hijos_de[k]) || (x[k] = (x[first(hijos_de[k])] + x[last(hijos_de[k])]) / 2)
    end
    y = -1.1 .* nivel
    textos = [etiqueta(n) for n in nodos]
    xmin = minimum(x[k] - medidas_caja(textos[k])[1] for k in 1:m) - 0.2
    xmax = maximum(x[k] + medidas_caja(textos[k])[1] for k in 1:m) + 0.2
    ymin, ymax = minimum(y) - 0.6, 0.6
    p = plot(aspect_ratio = :equal, legend = false, axis = false, grid = false, ticks = false,
             xlims = (xmin, xmax), ylims = (ymin, ymax), title = titulo, titlefontsize = 10,
             size = (round(Int, 100 * (xmax - xmin)) + 20, round(Int, 100 * (ymax - ymin)) + 50))
    for k in 2:m
        plot!(p, [x[padre[k]], x[k]], [y[padre[k]], y[k]], color = :gray50, linewidth = 1.2, label = "")
    end
    if etiqueta_arista !== nothing
        for k in 2:m
            annotate!(p, (x[padre[k]] + x[k]) / 2 + 0.12, (y[padre[k]] + y[k]) / 2,
                      text(etiqueta_arista(nodos[padre[k]], nodos[k]), tam, :firebrick, :left))
        end
    end
    for k in 1:m
        caja!(p, (x[k], y[k]), textos[k]; color = color(nodos[k]), borde = :gray40, tam)
    end
    return p
end

##
#= 2. EL VALOR DE VERDAD SOBRE EL ÁRBOL DE FORMACIÓN ============================
Cada nodo es una subfórmula con su valor bajo v (entre paréntesis); se calcula de
abajo arriba, como en el ejemplo del tema.
=============================================================================#
if quiero("arbol_valor")
    p, q, r, s = vars(:p, :q, :r, :s)
    F = !(!(p | q) | (!r | s))
    v = Valuation(p => true, q => true, r => false, s => false)
    figura = dibujar_arbol_cajas(F, subformulas_inmediatas; separacion = 1.4,
                           etiqueta = g -> string(g) * "\n(" * string(Int(v(g))) * ")",
                           color = g -> v(g) ? :palegreen : :lightsalmon,
                           titulo = "v(p) = v(q) = 1,  v(r) = v(s) = 0   ⇒   v(F) = $(Int(v(F)))")
    guardar(figura, "arbol_valor_verdad.png")
end

##
#= 3. EL ÁRBOL COMPLETO DE DPLL ==================================================
El DPLL de PL.jl se detiene en la primera rama satisfactible y usa literales puros
(su árbol se dibuja en el "Pruébalo" del tema con arbol_DPLL). Para el ejemplo
hecho a mano, que explora TODAS las ramas usando solo propagación de unidades y
división, construimos aquí el árbol con las funciones de PL.jl `unit_clauses`
y `apply_val`, y lo guardamos en nodos `NodoDPLL` (los mismos de arbol_DPLL).
=============================================================================#

# Literales y cláusulas como en el tema: {p, ¬q, r} (ordenados por variable)
texto_literal(L) = (L.positive ? "" : "¬") * string(L.variable)
function texto_clausula(C)
    isempty(C.literals) && return "□"
    lits = sort(collect(C.literals); by = L -> string(L.variable))
    return "{" * join(texto_literal.(lits), ", ") * "}"
end

function arbol_completo(Cs, paso)
    nodo = PropositionalLogic.NodoDPLL(Cs, paso)
    if isempty(Cs)
        nodo.estado = :sat
    elseif any(C -> isempty(C.literals), Cs)
        nodo.estado = :unsat
    else
        unidades = PropositionalLogic.unit_clauses(Cs)
        if !isempty(unidades)
            # Propagación de una unidad (la primera por orden de variable)
            L = first(sort(unidades; by = L -> string(L.variable)))
            push!(nodo.hijos, arbol_completo(apply_val(Cs, L.variable, L.positive), texto_literal(L)))
        else
            # División por la primera variable (en orden alfabético): L y su complementario
            x = minimum(vars_of(Cs))
            push!(nodo.hijos, arbol_completo(apply_val(Cs, x, true), string(x)))
            push!(nodo.hijos, arbol_completo(apply_val(Cs, x, false), "¬" * string(x)))
        end
    end
    return nodo
end

if quiero("dpll")
    p, q, r = vars(:p, :q, :r)
    S = (p | q | r) & (-p | q | r) & (p | -q) & (p | r) & (-p | -q | r) & (-p | q | -r) & (-p | -q | -r)
    Cs = to_CF(S)
    raiz = arbol_completo(Cs, "")
    function etiqueta(n)
        n.estado == :sat && return "∅\n¡satisfactible!"
        n === raiz && return "S"
        textos = unique(texto_clausula.(n.clausulas))   # sin repetir cláusulas
        # Dos cláusulas por línea
        lineas = [join(textos[k:min(k + 1, end)], ", ") for k in 1:2:length(textos)]
        return "{" * join(lineas, ",\n") * "}"
    end
    color(n) = n.estado == :sat ? :palegreen : (n.estado == :unsat ? :lightsalmon : :aliceblue)
    figura = dibujar_arbol_cajas(raiz, n -> n.hijos; etiqueta, color, separacion = 2.2,
                                 etiqueta_arista = (a, b) -> b.paso,
                                 titulo = "S = " * join(texto_clausula.(Cs), ", "))
    guardar(figura, "dpll_arbol_completo.png")
end

##
#= 4. UN MUNDO DE WUMPUS ========================================================
Cueva de 4×4 con la casilla (x, y) en la columna x y la fila y (y = 1 abajo), como
en el texto. Pozos en (3,1), (3,3) y (4,4); el Wumpus en (1,3); el oro en (2,3).
Las brisas y la peste se calculan a partir de ellos (casillas adyacentes).
=============================================================================#
if quiero("wumpus")
    pozos = [(3, 1), (3, 3), (4, 4)]
    wumpus, oro, inicio = (1, 3), (2, 3), (1, 1)
    adyacentes(a, b) = abs(a[1] - b[1]) + abs(a[2] - b[2]) == 1
    # Contenido de cada casilla (x, y) → texto y color de fondo
    function casilla(x, y)
        c = (x, y)
        partes = String[]
        c in pozos && push!(partes, "POZO")
        c == wumpus && push!(partes, "WUMPUS")
        c == oro && push!(partes, "Oro")
        any(pz -> adyacentes(c, pz), pozos) && push!(partes, "brisa")
        adyacentes(c, wumpus) && push!(partes, "peste")
        c == inicio && push!(partes, "Inicio")
        return join(partes, "\n")
    end
    function fondo(x, y)
        c = (x, y)
        c in pozos && return :gray35
        c == wumpus && return :indianred
        c == oro && return :gold
        c == inicio && return :lightgreen
        return :white
    end
    # Matriz del tablero: fila i = 5 - y (la fila 4 arriba), columna j = x
    M = [casilla(j, 5 - i) for i in 1:4, j in 1:4]
    colores = [fondo(j, 5 - i) for i in 1:4, j in 1:4]
    tinta = [colores[i, j] == :gray35 ? :white : :black for i in 1:4, j in 1:4]
    figura = dibujar_tablero(M; color = colores, color_texto = tinta, texto = identity,
                             tam_texto = 9, ancho = 420)
    for k in 1:4                                         # coordenadas x (abajo) e y (izquierda)
        annotate!(figura, k - 0.5, -0.22, text(string(k), 10, :gray30, :center))
        annotate!(figura, -0.22, k - 0.5, text(string(k), 10, :gray30, :center))
    end
    plot!(figura, xlims = (-0.45, 4.05), ylims = (-0.45, 4.05), size = (440, 440))
    guardar(figura, "mundo_wumpus.png")
end
