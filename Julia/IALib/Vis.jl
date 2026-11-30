#============================================================================

Vis.jl — Librería transversal de visualización del libro

Funciones de ALTO NIVEL para dibujar, en una sola línea, los objetos que
aparecen en los temas: tableros, laberintos, grafos, árboles, curvas,
fronteras de decisión y animaciones. Se apoya únicamente en Plots, pero
el alumno NO necesita conocer Plots: cada función devuelve una figura que
VS Code muestra en su panel de gráficos. Para guardarla en un fichero:

    fig = dibujar_reinas([2, 4, 1, 3])
    savefig(fig, "reinas.png")

CÓMO CARGARLA (desde la carpeta de cualquier práctica):

    include("../../IALib/Vis.jl")

IDEA CENTRAL: las funciones reciben los MISMOS datos que producen las librerías
del libro (el `path` de una búsqueda, la asignación de un CSP, el
`history` de un optimizador...). Cuando hace falta más información (qué estados
se expandieron, por qué puntos pasó el descenso), no tocamos los algoritmos:
"espiamos" la función que reciben con `registrar_llamadas`.

ÍNDICE
  1. Utilidades internas (colores, casillas, textos)
  2. Tableros ......... dibujar_tablero, dibujar_reinas, dibujar_sudoku,
                        dibujar_puzzle, dibujar_tres_en_raya, dibujar_bloques,
                        dibujar_valores (MDP en rejilla)
  3. Rejillas ......... dibujar_rejilla (laberintos: explorados vs. camino)
  4. Espiar funciones . registrar_llamadas
  5. Grafos y árboles . dibujar_grafo, dibujar_arbol, texto_matriz, dibujar_red_bayesiana,
                        dibujar_red_semantica, dibujar_tripletas, dibujar_grafo_computacion
  6. CSP .............. dibujar_dominios, dibujar_grafo_restricciones
  7. Optimización ..... dibujar_curvas, dibujar_curvas_nivel, dibujar_ruta_tsp
  8. Aprendizaje ...... dibujar_puntos, dibujar_dendrograma, dibujar_frontera,
                        dibujar_matriz_confusion, dibujar_gaussianas, dibujar_atencion,
                        dibujar_imagenes, dibujar_svm, dibujar_vectores_alfa,
                        dibujar_importancias, dibujar_dependencia,
                        dibujar_cajas, dibujar_emparejados, dibujar_bandas,
                        dibujar_puntuacion, dibujar_valoraciones
  9. Secuencias ....... dibujar_secuencia, animar, juntar

CONVENIO DE COORDENADAS EN TABLEROS: la casilla (i, j) es la fila i y la
columna j, exactamente como en una matriz de Julia. La fila 1 se dibuja
ARRIBA, así el dibujo coincide con lo que muestra el REPL al imprimir la matriz.
Las posiciones pueden darse como tuplas `(i, j)`, vectores `[i, j]` o
`CartesianIndex(i, j)`.

============================================================================#

using Plots
using Random, Statistics     # (dibujar_cajas y dibujar_bandas: cuantiles y un poco de azar)


#============================================================================
1. UTILIDADES INTERNAS
   (empiezan por `_`: el alumno no necesita usarlas directamente)
============================================================================#

# Nombres de colores en español → colores de Plots. Así un CSP que asigna
# "Rojo", "Verde"... se puede dibujar directamente con esos colores.
const COLORES_ES = Dict(
    "rojo" => :red, "verde" => :green3, "azul" => :royalblue,
    "amarillo" => :gold, "naranja" => :darkorange, "morado" => :purple,
    "violeta" => :violet, "rosa" => :hotpink, "negro" => :black,
    "blanco" => :white, "gris" => :gray, "marrón" => :saddlebrown,
    "marron" => :saddlebrown, "cian" => :cyan)

# Paleta para valores que NO son colores (clases, números, símbolos...).
# Versión clara de la paleta (mismo orden), para fondos de casillas o nodos con
# texto encima: la clase k usa PALETA[k] en los puntos y PALETA_CLARA[k] de fondo.
const PALETA_CLARA = [:lightskyblue, :navajowhite, :palegreen, :lightpink, :plum,
                      :tan, :pink, :gray85, :khaki, :lightcyan]

const PALETA = [:royalblue, :darkorange, :green3, :crimson, :purple,
                :saddlebrown, :hotpink, :gray50, :olive, :cyan]

# Colores fijos usados por varias funciones (un único sitio para cambiarlos)
const COLOR_CAMINO    = :gold
const COLOR_LINEA     = :darkorange
const COLOR_EXPLORADO = :lightblue
const COLOR_INICIO    = :green3
const COLOR_META      = :tomato
const COLOR_MURO      = :gray25

"Devuelve `c` como color de Plots si se puede interpretar como tal; si no, `nothing`."
function _como_color(c)
    if c isa Plots.Colorant
        return c
    end
    if !(c isa Union{Symbol, AbstractString})
        return nothing              # números, tuplas... no son colores
    end
    nombre = lowercase(string(c))
    if haskey(COLORES_ES, nombre)
        return COLORES_ES[nombre]
    end
    try
        return parse(Plots.Colorant, nombre)
    catch
        return nothing
    end
end

"""
Asigna un color a cada valor de `valores`:
  - si todos son colores (`:red`, "Rojo"...), se usan tal cual;
  - si son muchos números distintos, se usa un degradado (rojo = bajo, verde = alto);
  - en otro caso, a cada valor distinto le toca un color de la PALETA.
"""
function _colores_para(valores)
    convertidos = [_como_color(v) for v in valores]
    if all(c -> c !== nothing, convertidos)
        return convertidos
    end
    distintos = unique(valores)
    if all(v -> v isa Real, valores) && length(distintos) > length(PALETA)
        mini, maxi = extrema(valores)
        degradado = cgrad(:RdYlGn)
        return [degradado[maxi == mini ? 0.5 : (v - mini) / (maxi - mini)] for v in valores]
    end
    indice = Dict(v => k for (k, v) in enumerate(distintos))
    return [PALETA[mod1(indice[v], length(PALETA))] for v in valores]
end

# Color del texto que se lee bien sobre un fondo: blanco sobre colores oscuros,
# negro sobre claros (según la luminosidad percibida del fondo)
function _tinta_sobre(fondo)
    c = _como_color(fondo)
    c === nothing && return :black
    rgb = convert(Plots.RGB, c isa Symbol ? parse(Plots.Colorant, string(c)) : c)
    luminosidad = 0.299 * Plots.red(rgb) + 0.587 * Plots.green(rgb) + 0.114 * Plots.blue(rgb)
    return luminosidad < 0.5 ? :white : :black
end

# Convierte una posición (tupla, vector o CartesianIndex) en la tupla (fila, columna)
_posicion(p) = (p[1], p[2])

# La casilla (i, j) ocupa el cuadrado [j-1, j] × [nf-i, nf-i+1] (fila 1 arriba)
_casilla(i, j, nf) = Shape([j - 1, j, j, j - 1], [nf - i, nf - i, nf - i + 1, nf - i + 1])
_centro(i, j, nf) = (j - 0.5, nf - i + 0.5)

# Ancho en píxeles de un tablero de nc columnas
_ancho_tablero(nc) = clamp(60 * nc, 300, 650)

# Tamaño de letra (en puntos) para que un texto ocupe ~`proporcion` de la casilla
_tam_fuente(ancho, nc, proporcion = 0.45) = max(6, round(Int, proporcion * 0.72 * ancho / nc))

# Figura vacía, sin ejes, preparada para dibujar un tablero de nf × nc casillas
function _lienzo(nf, nc, ancho; titulo = "")
    alto = round(Int, ancho * nf / nc) + (titulo == "" ? 10 : 40)
    return plot(aspect_ratio = :equal, legend = false, axis = false, grid = false,
                ticks = false, xlims = (-0.05, nc + 0.05), ylims = (-0.05, nf + 0.05),
                title = titulo, titlefontsize = 11, size = (ancho, alto))
end

# Pinta todas las casillas de una vez (una sola serie: rápido incluso en tableros grandes)
function _pintar_casillas!(p, colores::AbstractMatrix; borde = :gray40)
    nf, nc = size(colores)
    formas = [_casilla(i, j, nf) for i in 1:nf for j in 1:nc]
    relleno = [colores[i, j] for i in 1:nf for j in 1:nc]
    plot!(p, formas, fillcolor = permutedims(relleno), linecolor = borde, label = "")
    return p
end

# Escribe una lista de textos (x, y, cadena, tamaño, color)
function _escribir!(p, textos)
    if !isempty(textos)
        annotate!(p, [(x, y, text(s, t, c, :center)) for (x, y, s, t, c) in textos])
    end
    return p
end

# Un parámetro de dibujo puede ser una FUNCIÓN del valor de la casilla, o una
# MATRIZ con un dato por casilla. Esta función unifica los dos casos.
_dato_casilla(f::AbstractMatrix, M, i, j) = f[i, j]
_dato_casilla(f, M, i, j) = f(M[i, j])

# Ordenación "natural": :r2 antes que :r10 (útil con variables de CSP)
function _clave_natural(v)
    s = string(v)
    numero = tryparse(Int, filter(isdigit, s))
    return (filter(!isdigit, s), numero === nothing ? 0 : numero, s)
end

# Ordena si se puede: los números, de menor a mayor; los nombres, en orden
# natural. Si los elementos no son comparables, deja el orden original.
function _ordenar(xs)
    xs = collect(xs)
    if all(x -> x isa Real, xs)
        return sort(xs)
    end
    try
        return sort(xs; by = _clave_natural)
    catch
        return xs
    end
end

# Añade un texto delante del título actual de una figura (para secuencias y animaciones)
function _anteponer_titulo!(p, texto)
    actual = string(p[1][:title])
    plot!(p, title = actual == "" ? texto : texto * " · " * actual)
    return p
end


#============================================================================
2. TABLEROS
============================================================================#

"""
    dibujar_tablero(M; color, texto, color_texto, resaltar, color_resaltado,
                    ajedrez, titulo, tam_texto, ancho)

Dibuja la matriz `M` como un tablero: la casilla (i, j) muestra `M[i, j]`.
Es la función base de todos los tableros (reinas, sudoku, puzzle, 3 en raya...).

- `color`: función valor → color de fondo, o matriz de colores (por defecto, blanco).
- `texto`: función valor → texto de la casilla (por defecto `string`; "" no escribe nada).
- `color_texto`: función valor → color del texto, o matriz de colores.
- `resaltar`: lista de casillas `(i, j)` que se pintan con `color_resaltado`.
- `ajedrez = true`: alterna casillas claras y oscuras (ignora `color`).

Ejemplos:

    dibujar_tablero([1 2 3; 4 5 6])
    dibujar_tablero(rand(0:1, 6, 6); color = v -> v == 1 ? :black : :white, texto = v -> "")
    dibujar_tablero(zeros(Int, 4, 4); texto = v -> "", resaltar = [(1, 1), (4, 4)])
"""
function dibujar_tablero(M::AbstractMatrix; color = v -> :white, texto = string,
                         color_texto = v -> :black, resaltar = [], color_resaltado = :gold,
                         ajedrez = false, titulo = "", tam_texto = nothing, ancho = nothing)
    nf, nc = size(M)
    ancho = ancho === nothing ? _ancho_tablero(nc) : ancho
    p = _lienzo(nf, nc, ancho; titulo)

    # 1. Color de fondo de cada casilla
    fondo = Matrix{Any}(undef, nf, nc)
    for i in 1:nf, j in 1:nc
        if ajedrez
            fondo[i, j] = iseven(i + j) ? :wheat : :burlywood3
        else
            c = _como_color(_dato_casilla(color, M, i, j))
            fondo[i, j] = c === nothing ? :white : c
        end
    end
    for posicion in resaltar
        i, j = _posicion(posicion)
        fondo[i, j] = color_resaltado
    end
    _pintar_casillas!(p, fondo)

    # 2. Texto de cada casilla
    tam = tam_texto === nothing ? _tam_fuente(ancho, nc) : tam_texto
    textos = []
    for i in 1:nf, j in 1:nc
        s = _dato_casilla(texto, M, i, j)
        if s !== nothing && s != ""
            x, y = _centro(i, j, nf)
            push!(textos, (x, y, string(s), tam, _dato_casilla(color_texto, M, i, j)))
        end
    end
    _escribir!(p, textos)
    return p
end

"""
    dibujar_reinas(filas; amenazas = true, titulo)

Dibuja el problema de las N reinas. `filas[c]` es la fila de la reina de la
columna `c` (la representación usada en Search y en CSP). Las reinas que se
amenazan aparecen en rojo y, si `amenazas = true`, unidas por una línea: el
número de líneas es justo la heurística "número de amenazas".

También acepta directamente la asignación de un CSP (`Dict(:r1 => 2, :r2 => 4, ...)`).

    dibujar_reinas([2, 4, 1, 3])
    dibujar_reinas(sol.path[end])          # tras una búsqueda con Search
    dibujar_reinas(solve_BT(csp_reinas))   # tras resolver el CSP
"""
function dibujar_reinas(filas::AbstractVector; amenazas = true, titulo = nothing)
    n = length(filas)

    # 1. ¿Qué pares de reinas se amenazan? (misma fila o misma diagonal;
    #    en la misma columna no puede haber dos por cómo se representa el estado)
    pares = []
    for c1 in 1:n-1, c2 in c1+1:n
        if filas[c1] == filas[c2] || abs(filas[c1] - filas[c2]) == c2 - c1
            push!(pares, (c1, c2))
        end
    end
    amenazadas = Set{Int}()
    for (c1, c2) in pares
        push!(amenazadas, c1, c2)
    end

    # 2. Tablero de ajedrez con una reina por columna. En la matriz M guardamos
    #    el número de columna de la reina (0 = casilla vacía) para saber su color.
    M = zeros(Int, n, n)
    for c in 1:n
        M[filas[c], c] = c
    end
    if titulo === nothing
        titulo = "$n reinas · $(length(pares)) " * (length(pares) == 1 ? "amenaza" : "amenazas")
    end
    p = dibujar_tablero(M; ajedrez = true, titulo,
                        texto = v -> v == 0 ? "" : "♛",
                        color_texto = v -> v in amenazadas ? :red : :black,
                        tam_texto = _tam_fuente(_ancho_tablero(n), n, 0.6))

    # 3. Una línea roja por cada par de reinas que se amenazan
    if amenazas
        for (c1, c2) in pares
            x1, y1 = _centro(filas[c1], c1, n)
            x2, y2 = _centro(filas[c2], c2, n)
            plot!(p, [x1, x2], [y1, y2], color = :red, linewidth = 2, alpha = 0.5, label = "")
        end
    end
    return p
end

# Versión para la asignación de un CSP: las variables :r1, :r2, ... indican la columna
function dibujar_reinas(asignacion::AbstractDict; kwargs...)
    filas = zeros(Int, length(asignacion))
    for (variable, fila) in asignacion
        columna = parse(Int, filter(isdigit, string(variable)))
        filas[columna] = fila
    end
    return dibujar_reinas(filas; kwargs...)
end

dibujar_reinas(::Nothing; kwargs...) = error("No hay solución que dibujar (se ha recibido `nothing`).")

"""
    dibujar_sudoku(M; inicial = nothing, candidatos = nothing, titulo = "")

Dibuja un sudoku (n²×n², normalmente 9×9). `M` es una matriz de enteros con 0
en las casillas vacías.

- `inicial`: el sudoku de partida. Sus números (las pistas) se dibujan en negro
  sobre gris, y los añadidos por el algoritmo, en azul.
- `candidatos`: matriz de vectores con los valores aún posibles en cada casilla
  (por ejemplo, los dominios tras aplicar AC-3). Se escriben en pequeño en las
  casillas vacías: así se ve cuánto trabajo ha hecho la propagación.

    dibujar_sudoku(S)
    dibujar_sudoku(solucion; inicial = S)
"""
function dibujar_sudoku(M::AbstractMatrix; inicial = nothing, candidatos = nothing, titulo = "")
    n = size(M, 1)
    b = isqrt(n)                       # tamaño de cada caja (3 en un sudoku 9×9)
    pistas = inicial === nothing ? (M .!= 0) : (inicial .!= 0)

    fondo = [pistas[i, j] ? :gray90 : :white for i in 1:n, j in 1:n]
    tinta = [pistas[i, j] ? :black : :royalblue for i in 1:n, j in 1:n]
    p = dibujar_tablero(M; color = fondo, color_texto = tinta, titulo,
                        texto = v -> v == 0 ? "" : string(v))

    # Candidatos: el valor v se escribe en la posición que ocuparía en una mini-rejilla b×b
    if candidatos !== nothing
        tam = _tam_fuente(_ancho_tablero(n), n, 0.18)
        textos = []
        for i in 1:n, j in 1:n
            if M[i, j] == 0
                for v in candidatos[i, j]
                    fila_mini, col_mini = divrem(v - 1, b)
                    x = (j - 1) + (col_mini + 0.5) / b
                    y = (n - i + 1) - (fila_mini + 0.5) / b
                    push!(textos, (x, y, string(v), tam, :gray40))
                end
            end
        end
        _escribir!(p, textos)
    end

    # Líneas gruesas que separan las cajas b×b
    for k in 0:b:n
        plot!(p, [k, k], [0, n], color = :black, linewidth = 3, label = "")
        plot!(p, [0, n], [k, k], color = :black, linewidth = 3, label = "")
    end
    return p
end

"""
    dibujar_puzzle(M; objetivo = nothing, titulo = "")

Dibuja un puzzle deslizante (8-puzzle, 15-puzzle...). `M` es la matriz de
fichas con 0 en el hueco. Si se da `objetivo`, las fichas que ya están en su
sitio se pintan en verde y las demás en naranja: a simple vista se "ve" la
heurística de fichas descolocadas.

Acepta también cualquier estado con un campo `table` (como el `Estado` de
`Busquedas.jl`).

    dibujar_puzzle([1 2 3; 4 0 5; 7 8 6])
    dibujar_puzzle(sol.path[end]; objetivo = OBJETIVO)
"""
function dibujar_puzzle(M::AbstractMatrix; objetivo = nothing, titulo = "")
    objetivo = (objetivo !== nothing && !(objetivo isa AbstractMatrix)) ? objetivo.table : objetivo
    nf, nc = size(M)
    fondo = Matrix{Any}(undef, nf, nc)
    for i in 1:nf, j in 1:nc
        if M[i, j] == 0
            fondo[i, j] = :gray30                       # el hueco
        elseif objetivo === nothing
            fondo[i, j] = :lightyellow
        else
            fondo[i, j] = M[i, j] == objetivo[i, j] ? :palegreen : :lightsalmon
        end
    end
    # Letra más pequeña si hay fichas de dos cifras (15-puzzle)
    proporcion = maximum(M) >= 10 ? 0.3 : 0.45
    return dibujar_tablero(M; color = fondo, titulo, texto = v -> v == 0 ? "" : string(v),
                           tam_texto = _tam_fuente(_ancho_tablero(nc), nc, proporcion))
end

# Estados que guardan la matriz en un campo `table` (p. ej. `Estado` de Busquedas.jl)
dibujar_puzzle(s; kwargs...) = dibujar_puzzle(s.table; kwargs...)

# Traduce el contenido de una casilla del 3 en raya a "X", "O" o ""
function _ficha_3r(v)
    if v in (1, 'X', "X", :X, 'x', "x", :x)
        return "X"
    elseif v in (2, -1, 'O', "O", :O, 'o', "o", :o)
        return "O"
    else
        return ""
    end
end

"""
    dibujar_tres_en_raya(s; resaltar = [], titulo = "")

Dibuja un tablero de 3 en raya. `s` puede ser una matriz 3×3 o un vector de 9
casillas por filas (como en `Incertidumbre.jl`). Se entiende como X: `1`, `'X'`,
`:X`; como O: `2`, `-1`, `'O'`, `:O`; cualquier otro valor es casilla vacía.
Si hay tres en raya, la línea ganadora se resalta automáticamente.

    dibujar_tres_en_raya([1, 2, 0, 0, 1, 0, 2, 0, 1])
"""
function dibujar_tres_en_raya(s; resaltar = [], titulo = "")
    # Si llega un vector, se reparte por filas: s[1:3] es la fila 1, etc.
    M = s isa AbstractMatrix ? s : permutedims(reshape(collect(s), 3, 3))
    fichas = [_ficha_3r(M[i, j]) for i in 1:3, j in 1:3]

    # Buscamos una línea ganadora (3 filas, 3 columnas y 2 diagonales)
    lineas = [[(i, 1), (i, 2), (i, 3)] for i in 1:3]
    append!(lineas, [[(1, j), (2, j), (3, j)] for j in 1:3])
    push!(lineas, [(1, 1), (2, 2), (3, 3)], [(1, 3), (2, 2), (3, 1)])
    ganadora = []
    for linea in lineas
        f = [fichas[i, j] for (i, j) in linea]
        if f[1] != "" && f[1] == f[2] == f[3]
            ganadora = linea
        end
    end

    color_ficha = Dict("X" => :royalblue, "O" => :crimson, "" => :black)
    return dibujar_tablero(fichas; titulo, resaltar = vcat(ganadora, collect(resaltar)),
                           color_resaltado = :lightgoldenrod,
                           color_texto = f -> color_ficha[f],
                           tam_texto = _tam_fuente(_ancho_tablero(3), 3, 0.35))
end

"""
    dibujar_bloques(pilas; mano = nothing, titulo = "")

Dibuja el mundo de bloques: `pilas` es un vector de pilas, cada una de abajo
arriba (`[[:a, :b], [:c]]`: b sobre a, y c solo sobre la mesa), y `mano` el
bloque que sujeta el brazo (o `nothing`). El tamaño de la figura depende solo
del número de bloques, así que los fotogramas de una animación coinciden.
Con Planificacion.jl:

    dibujar_bloques(pilas_bloques(s))
    animar(sol.estados, s -> dibujar_bloques(pilas_bloques(s)))
"""
function dibujar_bloques(pilas; mano = nothing, titulo = "")
    bloques = sort(vcat([string(b) for p in pilas for b in p], mano === nothing ? String[] : [string(mano)]))
    n = max(length(bloques), 1)
    color = Dict(b => PALETA_CLARA[mod1(k, length(PALETA_CLARA))] for (k, b) in enumerate(bloques))
    ancho_total = 1.4 * n + 0.4                      # sitio para n pilas de un bloque
    fig = plot(aspect_ratio = :equal, legend = false, axis = false, grid = false, ticks = false,
               xlims = (-0.2, ancho_total), ylims = (-0.4, n + 2.2), title = titulo,
               titlefontsize = 11, size = (60 * ancho_total + 80, 60 * (n + 2.6) + 40))
    caja(x, y) = Shape([x, x + 1, x + 1, x], [y, y, y + 1, y + 1])
    fuente = 12
    # La mesa
    plot!(fig, [0, ancho_total - 0.2], [0, 0], linewidth = 4, color = :saddlebrown)
    # Las pilas, una al lado de otra
    for (k, pila) in enumerate(pilas), (altura, b) in enumerate(pila)
        x, y = 0.3 + 1.4 * (k - 1), altura - 1
        plot!(fig, caja(x, y), fillcolor = color[string(b)], linecolor = :gray30)
        annotate!(fig, x + 0.5, y + 0.5, text(string(b), fuente, :black, :center))
    end
    # El brazo, arriba a la derecha, con el bloque que sujete
    xb = ancho_total - 1.5
    plot!(fig, [xb + 0.5, xb + 0.5], [n + 2.2, n + 1.4], linewidth = 3, color = :gray40)
    plot!(fig, [xb + 0.1, xb + 0.9], [n + 1.4, n + 1.4], linewidth = 3, color = :gray40)
    if mano !== nothing
        plot!(fig, caja(xb, n + 0.4), fillcolor = color[string(mano)], linecolor = :gray30)
        annotate!(fig, xb + 0.5, n + 0.9, text(string(mano), fuente, :black, :center))
    end
    return fig
end

# Una tupla con campos `pilas` y `mano` (lo que devuelve `pilas_bloques` de Planificacion.jl)
dibujar_bloques(x::NamedTuple; titulo = "") = dibujar_bloques(x.pilas; mano = x.mano, titulo)

"""
    dibujar_valores(U; politica = nothing, flechas = Dict(), filas, columnas,
                    decimales = 2, titulo = "")

Dibuja una función de valor sobre una rejilla: `U` es un diccionario casilla
`(i, j)` => valor (las claves que no son casillas se ignoran). Cada casilla se
colorea según su valor (rojo, negativo; verde, positivo) y muestra el valor y,
si se da `politica` (diccionario casilla => acción), la acción, escrita con
`flechas` (diccionario acción => texto). Las casillas sin valor (muros) se
pintan de gris. Con `valores = false` solo se escriben las acciones (útil en
rejillas grandes). Con MDP.jl:

    dibujar_valores(sol.U; politica = sol.π, flechas = FLECHAS)
"""
function dibujar_valores(U; politica = nothing, flechas = Dict(), filas = nothing,
                         columnas = nothing, decimales = 2, valores = true, titulo = "")
    casillas = [s for s in keys(U) if s isa Tuple && length(s) == 2]
    filas = filas === nothing ? maximum(first.(casillas)) : filas
    columnas = columnas === nothing ? maximum(last.(casillas)) : columnas
    escala = max(maximum(abs(U[s]) for s in casillas), 1e-9)
    degradado = cgrad(:RdYlGn)
    color = Matrix{Any}(undef, filas, columnas)
    textos = fill("", filas, columnas)
    for i in 1:filas, j in 1:columnas
        if haskey(U, (i, j))
            v = U[(i, j)]
            color[i, j] = get(degradado, 0.5 + 0.45 * v / escala)   # 0 → amarillo claro
            accion = politica === nothing ? nothing : get(politica, (i, j), nothing)
            flecha = accion === nothing ? "" : get(flechas, accion, string(accion))
            numero = valores ? string(round(v, digits = decimales)) : ""
            textos[i, j] = numero * (flecha == "" || numero == "" ? "" : "\n") * flecha
        else
            color[i, j] = COLOR_MURO
        end
    end
    return dibujar_tablero(textos; color, texto = identity, titulo,
                           tam_texto = _tam_fuente(_ancho_tablero(columnas), columnas, valores ? 0.28 : 0.5))
end


#============================================================================
3. REJILLAS (laberintos y caminos)
============================================================================#

"""
    dibujar_rejilla(lab; camino = [], explorados = [], inicio, meta, numerar = false, titulo)

Dibuja un laberinto dado por una matriz con 0 (libre) y 1 (obstáculo), y sobre
él el resultado de una búsqueda:

- `camino`: vector de posiciones (i, j), p. ej. `sol.path` (se dibuja en amarillo,
  con una línea que lo recorre).
- `explorados`: posiciones que el algoritmo ha expandido (en azul claro). Se
  obtienen con `registrar_llamadas` (ver sección 4).
- `inicio`, `meta`: por defecto, el primer y el último estado del camino.
- `numerar = true`: escribe el número de paso en cada casilla del camino.

Comparar los explorados de BFS y de A* sobre el mismo laberinto es la mejor
forma de ver para qué sirve una heurística.

    dibujar_rejilla(lab)
    dibujar_rejilla(lab; camino = sol.path, explorados = expandidos)
"""
function dibujar_rejilla(lab::AbstractMatrix; camino = [], explorados = [], inicio = nothing,
                         meta = nothing, numerar = false, titulo = nothing)
    nf, nc = size(lab)
    inicio = (inicio === nothing && !isempty(camino)) ? first(camino) : inicio
    meta = (meta === nothing && !isempty(camino)) ? last(camino) : meta

    # 1. Colores por capas: cada capa pisa a la anterior
    #    (libre/muro → explorados → camino → inicio y meta)
    fondo = Matrix{Any}(undef, nf, nc)
    for i in 1:nf, j in 1:nc
        fondo[i, j] = lab[i, j] == 0 ? :white : COLOR_MURO
    end
    for posicion in explorados
        i, j = _posicion(posicion)
        fondo[i, j] = COLOR_EXPLORADO
    end
    for posicion in camino
        i, j = _posicion(posicion)
        fondo[i, j] = COLOR_CAMINO
    end
    if inicio !== nothing
        i, j = _posicion(inicio)
        fondo[i, j] = COLOR_INICIO
    end
    if meta !== nothing
        i, j = _posicion(meta)
        fondo[i, j] = COLOR_META
    end

    if titulo === nothing
        n_explorados = length(unique(_posicion.(explorados)))
        partes = String[]
        isempty(explorados) || push!(partes, "Explorados: $n_explorados")
        isempty(camino) || push!(partes, "Pasos: $(length(camino) - 1)")
        titulo = join(partes, " · ")
    end
    ancho = _ancho_tablero(nc)
    p = dibujar_tablero(lab; color = fondo, texto = v -> "", titulo, ancho)

    # 2. Línea que recorre el camino por el centro de las casillas
    if length(camino) > 1
        centros = [_centro(_posicion(c)..., nf) for c in camino]
        plot!(p, first.(centros), last.(centros), color = COLOR_LINEA, linewidth = 3, label = "")
    end

    # 3. Número de paso en cada casilla del camino
    if numerar
        tam = _tam_fuente(ancho, nc, 0.35)
        _escribir!(p, [(_centro(_posicion(c)..., nf)..., string(k - 1), tam, :black)
                       for (k, c) in enumerate(camino)])
    end
    return p
end


#============================================================================
4. ESPIAR FUNCIONES
============================================================================#

"""
    f_registrada, registro = registrar_llamadas(f; cada = 1, guardar = :argumento)

Devuelve una versión de `f` que hace exactamente lo mismo, pero que además
apunta en `registro` (un vector) el argumento de cada llamada, en orden.

- `cada = k`: guarda solo una de cada k llamadas (la 1ª, la k+1-ésima...).
  Imprescindible en algoritmos que hacen cientos de miles de llamadas, como
  el enfriamiento simulado.
- `guardar = :resultado`: guarda lo que DEVUELVE `f` en lugar de su argumento
  (p. ej. espiando la función objetivo, los valores que va evaluando).

Sirve para ver lo que hace un algoritmo SIN modificarlo, porque los algoritmos
del libro reciben funciones como argumento:

- Búsquedas: el algoritmo llama a `vecinos(s)` una vez por cada estado que
  EXPANDE. Registrando `vecinos` obtenemos los estados explorados, en orden:

      vecinos_reg, explorados = registrar_llamadas(vecinos)
      sol = astar(vecinos_reg, inicio, meta; heuristic = h)
      dibujar_rejilla(lab; camino = sol.path, explorados)

- Optimización: el descenso de gradiente llama a `grad_f(θ)` en cada punto por
  el que pasa. Registrando `grad_f` obtenemos la trayectoria:

      grad_reg, trayectoria = registrar_llamadas(grad_f)
      gradient_descent(f, grad_reg, θ₀)
      dibujar_curvas_nivel(f, -2:0.05:2, -2:0.05:2; trayectorias = trayectoria)

  (Ojo: Nesterov evalúa el gradiente en un punto ADELANTADO, no en θ; para su
  trayectoria conviene espiar `f`, que se evalúa en cada θ visitado.)

- Enfriamiento simulado: `vecino(s)` recibe en cada llamada el estado ACTUAL,
  así que espiándolo (1 de cada 1000 llamadas) vemos avanzar el templado:

      vecino_reg, estados = registrar_llamadas(vecino; cada = 1000)
      SA(Energia, s0, Rep, vecino_reg, T_min, tasa_T, true)
      animar(estados, dibujar_reinas)

Si la función recibe varios argumentos, se guarda la tupla con todos ellos.
"""
function registrar_llamadas(f; cada = 1, guardar = :argumento)
    guardar in (:argumento, :resultado) ||
        error("`guardar` debe ser :argumento o :resultado")
    registro = []
    llamadas = Ref(0)      # contador de llamadas (un Ref se puede modificar dentro de la función)
    function f_registrada(args...; kwargs...)
        resultado = f(args...; kwargs...)
        llamadas[] += 1
        if (llamadas[] - 1) % cada == 0          # solo 1 de cada `cada` llamadas
            if guardar == :resultado
                push!(registro, deepcopy(resultado))
            elseif length(args) == 1
                # Guardamos una COPIA: si el algoritmo modifica después el
                # argumento, el registro no debe cambiar
                push!(registro, deepcopy(args[1]))
            else
                push!(registro, deepcopy(args))
            end
        end
        return resultado
    end
    return f_registrada, registro
end


#============================================================================
5. GRAFOS Y ÁRBOLES
============================================================================#

"""
    dibujar_grafo(G, coords = nothing; camino = [], colores = nothing, peso = nothing,
                  dirigido = false, titulo = "", tam_nodo = 22)

Dibuja un grafo dado como lista de adyacencias: `G = Dict(v => [vecinos de v])`.

- `coords`: `Dict(v => (x, y))` con la posición de cada vértice. Si no se da,
  los vértices se colocan en círculo.
- `camino`: vector de vértices (p. ej. `sol.path`); se resaltan sus aristas.
- `colores`: `Dict(v => valor)` o función `v -> valor`. El valor puede ser un
  color ("Rojo", :red...) o cualquier otra cosa (a cada valor distinto le
  toca un color). Ideal para dibujar la solución de un coloreado con CSP.
- `peso`: función `(u, v) -> número` que se escribe sobre cada arista.
- `dirigido = true`: dibuja flechas.

    dibujar_grafo(G, coord; camino = sol.path, peso = coste)
    dibujar_grafo(adyacencias; colores = solucion_csp)
"""
function dibujar_grafo(G::AbstractDict, coords = nothing; camino = [], colores = nothing,
                       peso = nothing, dirigido = false, titulo = "", tam_nodo = 22)
    # 1. Vértices: los que tienen lista de vecinos y los que solo aparecen como vecinos
    vertices = collect(keys(G))
    for vs in values(G), v in vs
        v in vertices || push!(vertices, v)
    end
    vertices = _ordenar(vertices)

    # 2. Posiciones: las dadas, o repartidas en un círculo
    if coords === nothing
        n = length(vertices)
        coords = Dict(v => (cos(π / 2 - 2π * (k - 1) / n), sin(π / 2 - 2π * (k - 1) / n))
                      for (k, v) in enumerate(vertices))
    end
    x(v) = coords[v][1]
    y(v) = coords[v][2]

    # 3. Aristas (si el grafo no es dirigido, cada arista se dibuja una sola vez)
    aristas = []
    for u in vertices, v in get(G, u, [])
        if dirigido || !((v, u) in aristas)
            push!(aristas, (u, v))
        end
    end
    aristas_camino = Set([(camino[k], camino[k+1]) for k in 1:length(camino)-1])
    en_camino(u, v) = (u, v) in aristas_camino || (!dirigido && (v, u) in aristas_camino)

    p = plot(aspect_ratio = :equal, legend = false, axis = false, grid = false, ticks = false,
             title = titulo, titlefontsize = 11, size = (600, 500))
    for (u, v) in aristas
        resaltada = en_camino(u, v)
        xs, ys = [x(u), x(v)], [y(u), y(v)]
        if dirigido
            # Acortamos la flecha para que la punta no quede tapada por el vértice
            xs[2] = x(u) + 0.85 * (x(v) - x(u))
            ys[2] = y(u) + 0.85 * (y(v) - y(u))
        end
        plot!(p, xs, ys, color = resaltada ? COLOR_LINEA : :gray60,
              linewidth = resaltada ? 4 : 1.5, arrow = dirigido, label = "")
    end

    # 4. Pesos en el punto medio de cada arista
    if peso !== nothing
        textos = []
        for (u, v) in aristas
            w = peso(u, v)
            w = w isa AbstractFloat ? round(w, digits = 2) : w
            push!(textos, ((x(u) + x(v)) / 2, (y(u) + y(v)) / 2, string(w), 8, :gray20))
        end
        _escribir!(p, textos)
    end

    # 5. Vértices (con su color) y sus nombres
    if colores === nothing
        relleno = [v in camino ? COLOR_CAMINO : :lightblue for v in vertices]
    else
        valor(v) = colores isa AbstractDict ? get(colores, v, nothing) : colores(v)
        valores = [valor(v) for v in vertices]
        relleno = _colores_para(valores)
        # Leyenda: qué valor representa cada color (una entrada por valor distinto)
        for val in _ordenar(unique(valores))
            k = findfirst(==(val), valores)
            scatter!(p, [NaN], [NaN], markercolor = relleno[k], markerstrokecolor = :gray30,
                     markersize = 8, label = string(val))
        end
        plot!(p, legend = :outerright)
    end
    scatter!(p, x.(vertices), y.(vertices), markersize = tam_nodo,
             markercolor = relleno, markerstrokecolor = :gray30, label = "")
    _escribir!(p, [(x(v), y(v), string(v), 9, _tinta_sobre(relleno[k])) for (k, v) in enumerate(vertices)])

    # Margen para que los vértices de los extremos no queden cortados
    xmin, xmax = extrema(x.(vertices))
    ymin, ymax = extrema(y.(vertices))
    mx, my = 0.12 * max(xmax - xmin, 1), 0.12 * max(ymax - ymin, 1)
    plot!(p, xlims = (xmin - mx, xmax + mx), ylims = (ymin - my, ymax + my))
    return p
end

"""
    dibujar_red_semantica(red; titulo = "")

Dibuja una red semántica (de Conocimiento.jl) por niveles: arriba los nodos más
generales y una flecha "es un" de cada nodo a cada uno de sus padres. Debajo de cada
nodo (abajo a la derecha), sus propiedades PROPIAS (las que no hereda).
"""
function dibujar_red_semantica(red; titulo = "")
    nodos = sort(collect(keys(red.padres)); by = string)
    nivel = Dict{Symbol, Int}()
    function nivel_de(n)
        haskey(nivel, n) && return nivel[n]
        ps = red.padres[n]
        nivel[n] = isempty(ps) ? 0 : 1 + maximum(nivel_de(p) for p in ps)
        return nivel[n]
    end
    foreach(nivel_de, nodos)
    coords = Dict{Symbol, Tuple{Float64, Float64}}()
    for l in 0:maximum(values(nivel))
        fila = [n for n in nodos if nivel[n] == l]
        for (k, n) in enumerate(fila)
            coords[n] = ((k - (length(fila) + 1) / 2) * 2.0, -1.6 * l)
        end
    end
    G = Dict(n => red.padres[n] for n in nodos)
    p = dibujar_grafo(G, coords; dirigido = true, titulo = titulo, peso = (u, v) -> "es un",
                      tam_nodo = clamp(4 * maximum(length ∘ string, nodos), 22, 38))
    textos = [(coords[n][1] + 0.95, coords[n][2] - 0.35, join(["$k = $v" for (k, v) in sort(collect(red.propiedades[n]); by = string ∘ first)], "\n"), 8, :darkred)
              for n in nodos if !isempty(red.propiedades[n])]
    isempty(textos) || _escribir!(p, textos)
    xs, ys = first.(values(coords)), last.(values(coords))
    plot!(p, xlims = (minimum(xs) - 1.2, maximum(xs) + 1.8), ylims = (minimum(ys) - 0.9, maximum(ys) + 0.6))
    return p
end

"""
    dibujar_tripletas(tripletas; titulo = "", coords = nothing)

Dibuja un grafo de conocimiento: un nodo por cada sujeto u objeto y una flecha de
cada sujeto a su objeto con el nombre del predicado (si hay varios entre los mismos
nodos, se escriben juntos). `tripletas` es un vector de `(s, p, o)` o un grafo con
campo `tripletas`. Los nodos se colocan en círculo, salvo que se den `coords`.
"""
function dibujar_tripletas(tripletas; titulo = "", coords = nothing)
    ts = hasproperty(tripletas, :tripletas) ? collect(tripletas.tripletas) : collect(tripletas)
    etiquetas = Dict{Tuple{Any, Any}, Vector{String}}()
    G = Dict{Any, Vector{Any}}()
    for (s, pr, o) in ts
        push!(get!(etiquetas, (s, o), String[]), string(pr))
        v = get!(G, s, Any[])
        o in v || push!(v, o)
        get!(G, o, Any[])
    end
    return dibujar_grafo(G, coords; dirigido = true, titulo = titulo,
                         peso = (u, v) -> join(sort(etiquetas[(u, v)]), ", "),
                         tam_nodo = clamp(4 * maximum(length ∘ string, collect(keys(G))), 22, 40))
end

"""
    dibujar_grafo_computacion(salida; gradientes = true, titulo = "")

Dibuja el grafo de computación (la cinta) que lleva a `salida`, un `Valor` de
Diferenciacion.jl: de izquierda a derecha, las entradas primero y cada nodo una
columna a la derecha de su padre más lejano. Cada caja lleva la operación y el
valor; con `gradientes = true`, debajo y en rojo, la derivada de la salida respecto
de ese nodo (la que rellena `retropropagar!`). Las constantes, en gris.
"""
function dibujar_grafo_computacion(salida; gradientes = true, titulo = "")
    orden = orden_topologico(salida)
    nivel = IdDict{Any, Int}()
    for v in orden
        nivel[v] = isempty(v.padres) ? 0 : 1 + maximum(nivel[p] for (p, _) in v.padres)
    end
    # Las constantes, justo antes del nodo que las usa (no todas en la primera columna)
    for v in orden, (p, _) in v.padres
        p.operacion == "constante" && (nivel[p] = nivel[v] - 1)
    end
    nombres = _nombres_cinta(orden)
    coords = IdDict{Any, Tuple{Float64, Float64}}()
    for l in 0:maximum(values(nivel))
        fila = [v for v in orden if nivel[v] == l]
        for (k, v) in enumerate(fila)
            coords[v] = (3.2 * l, -1.5 * (k - (length(fila) + 1) / 2))
        end
    end
    ancho, alto = 2.5, gradientes ? 1.05 : 0.75
    p = plot(legend = false, axis = false, grid = false, ticks = false, title = titulo, titlefontsize = 10,
             size = (max(500, 190 * (maximum(values(nivel)) + 1)), max(300, 120 * maximum(count(==(l), values(nivel)) for l in 0:maximum(values(nivel))))))
    # Flechas de cada padre a su hijo, de borde a borde
    for v in orden, (padre, _) in v.padres
        (x1, y1), (x2, y2) = coords[padre], coords[v]
        largo = hypot(x2 - x1, y2 - y1)
        dx, dy = (x2 - x1) / largo, (y2 - y1) / largo
        t1 = min(abs(dx) > 0 ? (ancho / 2) / abs(dx) : Inf, abs(dy) > 0 ? (alto / 2) / abs(dy) : Inf)
        plot!(p, [x1 + t1 * dx, x2 - t1 * dx], [y1 + t1 * dy, y2 - t1 * dy],
              arrow = arrow(:closed, :head, 0.4, 0.4), color = :gray45, linewidth = 1.3, label = "")
    end
    corto(x) = string(round(x; sigdigits = 4))
    for v in orden
        x, y = coords[v]
        constante = v.operacion == "constante"
        relleno = constante ? :gray92 : v.operacion == "entrada" ? :palegreen : :aliceblue
        plot!(p, Shape([x - ancho / 2, x + ancho / 2, x + ancho / 2, x - ancho / 2],
                       [y - alto / 2, y - alto / 2, y + alto / 2, y + alto / 2]),
              fillcolor = relleno, linecolor = constante ? :gray60 : :gray30, label = "")
        cabecera = constante ? "constante" :
                   v.operacion == "entrada" ? nombres[v] : "$(nombres[v]): $(v.operacion)"
        if gradientes && !constante
            annotate!(p, x, y + 0.27, text(cabecera, 9))
            annotate!(p, x, y, text("= " * corto(v.valor), 9))
            annotate!(p, x, y - 0.29, text("∂ = " * corto(v.grad), 9, :crimson))
        else
            annotate!(p, x, y + 0.15, text(cabecera, 9, constante ? :gray40 : :black))
            annotate!(p, x, y - 0.17, text("= " * corto(v.valor), 9, constante ? :gray40 : :black))
        end
    end
    xs, ys = [c[1] for c in values(coords)], [c[2] for c in values(coords)]
    plot!(p, xlims = (minimum(xs) - 1.5, maximum(xs) + 1.5), ylims = (minimum(ys) - 0.8, maximum(ys) + 0.8))
    return p
end

"""
    dibujar_red_bayesiana(red; evidencia = Dict(), consulta = nothing, titulo = "")

Dibuja una red bayesiana (de Prob.jl) por NIVELES: arriba las variables sin padres y
cada variable un nivel por debajo de su padre más bajo, con una flecha de cada padre a
su hijo. Si se dan la `evidencia` (Dict variable => valor) y la variable de `consulta`,
los nodos se colorean según su papel: observadas, consultada u ocultas.

    dibujar_red_bayesiana(alarma; evidencia = Dict(:Juan => true), consulta = :Robo)
"""
function dibujar_red_bayesiana(red; evidencia = Dict(), consulta = nothing, titulo = "")
    vars = [n.variable for n in red.nodos]
    padres_de = Dict(n.variable => n.padres for n in red.nodos)
    # Nivel: 0 sin padres; si no, uno más que el padre de mayor nivel (los nodos ya
    # vienen en orden topológico, así que los padres se calculan antes)
    nivel = Dict{Symbol, Int}()
    for v in vars
        nivel[v] = isempty(padres_de[v]) ? 0 : 1 + maximum(nivel[p] for p in padres_de[v])
    end
    coords = Dict{Symbol, Tuple{Float64, Float64}}()
    for l in 0:maximum(values(nivel))
        fila = [v for v in vars if nivel[v] == l]
        for (k, v) in enumerate(fila)
            coords[v] = ((k - (length(fila) + 1) / 2) * 1.6, -1.2 * l)
        end
    end
    papel(v) = v == consulta ? "consultada" : haskey(evidencia, v) ? "observada" : "oculta"
    colores = (isempty(evidencia) && consulta === nothing) ? nothing : papel
    # Los nodos (sin aristas) con dibujar_grafo; las flechas, aparte, recortadas para que
    # la punta quede en el borde del nodo y no debajo de él
    p = dibujar_grafo(Dict(v => Symbol[] for v in vars), coords; colores = colores, titulo = titulo,
                      tam_nodo = clamp(4 * maximum(length ∘ string, vars), 22, 40))
    radio = 0.36
    # ¿Pasa el segmento de a a b por encima de otro nodo? (entonces la flecha se curva)
    function tapa_nodo(a, b, excluidos)
        (x1, y1), (x2, y2) = a, b
        L2 = (x2 - x1)^2 + (y2 - y1)^2
        for (v, (x, y)) in coords
            v in excluidos && continue
            t = clamp(((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / L2, 0, 1)
            hypot(x - (x1 + t * (x2 - x1)), y - (y1 + t * (y2 - y1))) < radio + 0.05 && return true
        end
        return false
    end
    for n in red.nodos, padre in n.padres
        (x1, y1), (x2, y2) = coords[padre], coords[n.variable]
        if tapa_nodo(coords[padre], coords[n.variable], (padre, n.variable))
            # Curva de Bézier cuadrática que se aparta hacia un lado
            largo = hypot(x2 - x1, y2 - y1)
            cx, cy = (x1 + x2) / 2 + 0.9 * (y2 - y1) / largo, (y1 + y2) / 2 - 0.9 * (x2 - x1) / largo
            ts = range(0, 1, length = 60)
            xs = @. (1 - ts)^2 * x1 + 2 * (1 - ts) * ts * cx + ts^2 * x2
            ys = @. (1 - ts)^2 * y1 + 2 * (1 - ts) * ts * cy + ts^2 * y2
            dentro = [hypot(x - x1, y - y1) > radio && hypot(x - x2, y - y2) > radio for (x, y) in zip(xs, ys)]
            plot!(p, xs[dentro], ys[dentro], arrow = arrow(:closed, :head, 0.4, 0.4), color = :gray45,
                  linewidth = 1.5, label = "")
        else
            largo = hypot(x2 - x1, y2 - y1)
            ux, uy = (x2 - x1) / largo, (y2 - y1) / largo
            plot!(p, [x1 + radio * ux, x2 - radio * ux], [y1 + radio * uy, y2 - radio * uy],
                  arrow = arrow(:closed, :head, 0.4, 0.4), color = :gray45, linewidth = 1.5, label = "")
        end
    end
    # Las variables observadas, con su valor debajo
    textos = [(coords[v][1], coords[v][2] - 0.5, "= $(evidencia[v])", 8, :gray25) for v in vars if haskey(evidencia, v)]
    isempty(textos) || _escribir!(p, textos)
    # Márgenes amplios: los nodos son grandes (llevan el nombre dentro)
    xs, ys = first.(values(coords)), last.(values(coords))
    plot!(p, xlims = (minimum(xs) - 0.9, maximum(xs) + 0.9), ylims = (minimum(ys) - 0.75, maximum(ys) + 0.5))
    return p
end

"""
    dibujar_distribucion(d; titulo = "", xlabel = "", ylabel = "probabilidad")
    dibujar_distribucion(["exacta" => d1, "estimada" => d2]; ...)

Diagrama de barras de una distribución discreta (`Dict` valor => probabilidad, o un
vector de probabilidades con `valores = [...]`). Con varias distribuciones con nombre,
las barras de cada valor se dibujan juntas para compararlas.

    dibujar_distribucion(enumeracion(red, :Robo, e); titulo = "P(Robo | e)")
"""
function dibujar_distribucion(d; valores = nothing, titulo = "", xlabel = "", ylabel = "probabilidad")
    series = d isa AbstractVector && !isempty(d) && first(d) isa Pair ? d : ["" => d]
    como_dict(x) = x isa AbstractDict ? x : Dict(zip(valores === nothing ? (1:length(x)) : valores, x))
    dicts = [nombre => como_dict(x) for (nombre, x) in series]
    claves = _ordenar(unique(vcat([collect(keys(x)) for (_, x) in dicts]...)))
    if eltype(claves) == Bool || all(c -> c isa Bool, claves)
        claves = sort(claves; rev = true)                      # true antes que false
    end
    k = length(dicts)
    ancho = 0.8 / k
    p = plot(legend = k > 1 ? :outerright : false, title = titulo, titlefontsize = 11,
             xlabel = xlabel, ylabel = ylabel, ylims = (0, 1.08), size = (k > 1 ? 720 : 600, 380),
             xticks = (1:length(claves), string.(claves)), grid = :y)
    for (j, (nombre, x)) in enumerate(dicts)
        xs = (1:length(claves)) .+ (j - (k + 1) / 2) * ancho
        ys = [get(x, c, 0.0) for c in claves]
        bar!(p, xs, ys, bar_width = ancho, label = nombre, color = PALETA[mod1(j + 1, length(PALETA))],
             linecolor = :white)
        _escribir!(p, [(xs[i], ys[i] + 0.04, string(round(ys[i], digits = 3)), 7, :gray25) for i in eachindex(xs)])
    end
    return p
end

"""
    texto_matriz(M; hueco = nothing)

Convierte una matriz pequeña en un texto de varias líneas. Útil como etiqueta
de los nodos de un árbol cuando los estados son tableros:

    texto_matriz([1 2 3; 4 0 5; 7 8 6]; hueco = 0)   # "1 2 3\\n4 · 5\\n7 8 6"
"""
function texto_matriz(M::AbstractMatrix; hueco = nothing)
    celda(v) = v == hueco ? "·" : string(v)
    return join([join([celda(v) for v in M[i, :]], " ") for i in 1:size(M, 1)], "\n")
end

"""
    dibujar_arbol(raiz, hijos; etiqueta = string, color = nothing, camino = nothing,
                  etiqueta_arista = nothing, max_profundidad = 4, max_hijos = typemax(Int),
                  tam_nodo = nothing, tam_texto = 8, titulo = "")

Dibuja un árbol a partir de su raíz y de una función `hijos(nodo)` que devuelve
los hijos de un nodo. Con esa misma interfaz sirve para muchos árboles:

- Árbol de búsqueda: la raíz es el estado inicial y `hijos` es la función de
  vecinos del problema. `camino = sol.path` resalta la rama de la solución.
      dibujar_arbol(inicio, vecinos; max_profundidad = 3, camino = sol.path)
- Árbol MCTS: `dibujar_arbol(raiz, n -> n.hijos; etiqueta = n -> string(n.visitas))`
- Árbol de formación de una fórmula, árbol ID3... (basta decir cuáles son los hijos)

Parámetros:
- `etiqueta`: función nodo → texto (puede tener varias líneas, ver `texto_matriz`).
- `color`: función nodo → valor (un color, o cualquier valor que se colorea por categorías
  o, si son muchos números, con un degradado rojo → verde).
- `etiqueta_arista`: función `(padre, hijo) -> texto` que se escribe en cada arista.
- `max_profundidad`, `max_hijos`: cortan el árbol (los árboles de búsqueda crecen muy rápido).
- `ordenar_hijos`: función nodo → número; los hijos se dibujan de mayor a menor
  según ella (y `max_hijos` se queda con los mayores). Ej.: `ordenar_hijos = n -> n.visitas`.
- `tam_nodo`: número o función nodo → número (p. ej. proporcional a las visitas en MCTS).
- `ancho`, `alto`: tamaño de la figura en píxeles (por defecto se calcula a partir
  del número de hojas, de niveles y del tamaño de los nodos).

CÓMO SE COLOCAN LOS NODOS: las hojas se reparten de izquierda a derecha en
posiciones 0, 1, 2, ... y cada nodo interno se centra sobre sus hijos.
La altura de cada nodo es su profundidad.
"""
function dibujar_arbol(raiz, hijos; etiqueta = string, color = nothing, camino = nothing,
                       etiqueta_arista = nothing, max_profundidad = 4,
                       max_hijos = typemax(Int), tam_nodo = nothing, tam_texto = 8, titulo = "",
                       ancho = nothing, alto = nothing, ordenar_hijos = nothing)
    # 1. Recorremos el árbol en profundidad guardando, para cada nodo, su
    #    padre (índice) y su nivel. La raíz es el nodo 1 y no tiene padre (0).
    nodos = []
    padre = Int[]
    nivel = Int[]
    resaltado = Bool[]
    function visitar(nodo, indice_padre, profundidad, en_camino)
        push!(nodos, nodo)
        push!(padre, indice_padre)
        push!(nivel, profundidad)
        push!(resaltado, en_camino)
        yo = length(nodos)
        if profundidad < max_profundidad
            todos = collect(hijos(nodo))
            if ordenar_hijos !== nothing
                # De mayor a menor según la clave (p. ej. visitas en MCTS): así
                # `max_hijos` se queda con los más importantes
                todos = sort(todos; by = ordenar_hijos, rev = true)
            end
            for h in todos[1:min(end, max_hijos)]
                # Un hijo está en el camino si su padre lo está y coincide con el
                # estado del camino en su profundidad
                h_en_camino = en_camino && profundidad + 2 <= length(camino) &&
                              h == camino[profundidad+2]
                visitar(h, yo, profundidad + 1, h_en_camino)
            end
        end
    end
    raiz_en_camino = camino !== nothing && !isempty(camino) && raiz == camino[1]
    visitar(raiz, 0, 0, raiz_en_camino)
    n = length(nodos)

    # 2. Posiciones: hojas consecutivas; cada padre, centrado sobre sus hijos.
    #    Como cada hijo tiene un índice mayor que su padre, basta recorrer los
    #    nodos de atrás hacia delante para tener los hijos colocados antes.
    hijos_de = [Int[] for _ in 1:n]
    for k in 2:n
        push!(hijos_de[padre[k]], k)
    end
    x = zeros(n)
    siguiente_hoja = 0
    for k in 1:n
        if isempty(hijos_de[k])
            x[k] = siguiente_hoja
            siguiente_hoja += 1
        end
    end
    for k in n:-1:1
        if !isempty(hijos_de[k])
            x[k] = (x[first(hijos_de[k])] + x[last(hijos_de[k])]) / 2
        end
    end
    y = -1.0 .* nivel

    # 3. Tamaño de cada nodo (suficiente para que quepa la etiqueta más grande)
    textos_nodo = [string(etiqueta(nd)) for nd in nodos]
    lineas = [split(t, '\n') for t in textos_nodo]
    ancho_letras = maximum(maximum(length, ls) for ls in lineas)
    alto_letras = maximum(length, lineas)
    if tam_nodo === nothing
        tamaños = fill(clamp(6 + 0.45 * tam_texto * max(ancho_letras, 2.2 * alto_letras), 12, 60), n)
    elseif tam_nodo isa Function
        tamaños = [tam_nodo(nd) for nd in nodos]
    else
        tamaños = fill(tam_nodo, n)
    end

    # 4. Tamaño de la figura: cada hoja necesita sitio para su nodo (que tiene un
    #    tamaño fijo en píxeles) y cada nivel, además, para las etiquetas de las aristas
    caja = maximum(tamaños)
    if ancho === nothing
        ancho = clamp(round(Int, siguiente_hoja * (2caja + 30)), 400, 2000)
    end
    if alto === nothing
        alto = clamp(round(Int, (maximum(nivel) + 1) * (2caja + (etiqueta_arista === nothing ? 40 : 70))), 250, 1200)
    end
    p = plot(legend = false, axis = false, grid = false, ticks = false, title = titulo,
             titlefontsize = 11, size = (ancho, alto),
             xlims = (-0.6, siguiente_hoja - 0.4), ylims = (minimum(y) - 0.5, 0.5))

    # 5. Aristas (las del camino, más gruesas y en naranja)
    for k in 2:n
        q = padre[k]
        en_camino = resaltado[k] && resaltado[q]
        plot!(p, [x[q], x[k]], [y[q], y[k]], color = en_camino ? COLOR_LINEA : :gray60,
              linewidth = en_camino ? 3 : 1, label = "")
    end
    if etiqueta_arista !== nothing
        _escribir!(p, [((x[padre[k]] + x[k]) / 2, (y[padre[k]] + y[k]) / 2,
                        string(etiqueta_arista(nodos[padre[k]], nodos[k])), tam_texto - 1, :gray20)
                       for k in 2:n])
    end

    # 6. Nodos y etiquetas
    if color === nothing
        relleno = [resaltado[k] ? COLOR_CAMINO : :aliceblue for k in 1:n]
    else
        relleno = _colores_para([color(nd) for nd in nodos])
    end
    forma = alto_letras > 1 ? :rect : :circle
    scatter!(p, x, y, markersize = tamaños, markershape = forma, markercolor = relleno,
             markerstrokecolor = :gray40, label = "")
    _escribir!(p, [(x[k], y[k], textos_nodo[k], tam_texto, _tinta_sobre(relleno[k])) for k in 1:n])
    return p
end


#============================================================================
6. CSP
============================================================================#

"""
    dibujar_dominios(dominios; original = nothing, variables = nothing, titulo = "")

Dibuja los dominios de un CSP como una tabla: una fila por variable y una
columna por valor. Una casilla verde indica que el valor sigue en el dominio.
Si se da `original` (los dominios antes de propagar), los valores eliminados
aparecen en rojo con una ✗: se ve de un vistazo qué ha podado AC-3 o GAC.

    ok, D = AC3!(csp)
    dibujar_dominios(D; original = csp.domains)
"""
function dibujar_dominios(dominios::AbstractDict; original = nothing, variables = nothing,
                          titulo = "")
    variables = variables === nothing ? _ordenar(keys(dominios)) : variables
    referencia = original === nothing ? dominios : original
    valores = _ordenar(unique(vcat([collect(referencia[v]) for v in variables]...)))
    nf, nc = length(variables), length(valores)

    # Estado de cada (variable, valor): :sigue, :podado o :nunca
    estado = Matrix{Symbol}(undef, nf, nc)
    for (i, var) in enumerate(variables), (j, val) in enumerate(valores)
        if val in dominios[var]
            estado[i, j] = :sigue
        elseif val in referencia[var]
            estado[i, j] = :podado
        else
            estado[i, j] = :nunca
        end
    end
    color_estado = Dict(:sigue => :palegreen, :podado => :lightcoral, :nunca => :white)
    ancho = clamp(45 * nc, 250, 800)
    p = dibujar_tablero(estado; titulo, ancho, color = e -> color_estado[e],
                        texto = e -> e == :podado ? "✗" : "",
                        tam_texto = _tam_fuente(ancho, nc, 0.4))

    # Nombres de las variables (a la izquierda) y de los valores (arriba)
    tam = clamp(_tam_fuente(ancho, nc, 0.3), 6, 11)
    _escribir!(p, [(-0.5, nf - i + 0.5, string(v), tam, :black) for (i, v) in enumerate(variables)])
    _escribir!(p, [(j - 0.5, nf + 0.4, string(v), tam, :black) for (j, v) in enumerate(valores)])
    plot!(p, xlims = (-1.1, nc + 0.05), ylims = (-0.05, nf + 0.8),
          size = (ancho + 60, round(Int, ancho * (nf + 0.85) / (nc + 1.15)) + 40))
    return p
end


"""
    dibujar_grafo_restricciones(csp; asignacion = nothing, coords = nothing, titulo = "")

Dibuja el GRAFO DE RESTRICCIONES de un CSP: un vértice por variable y una arista
entre cada par de variables que aparecen juntas en alguna restricción (una
restricción n-aria une a todas sus variables entre sí).

Si se da una `asignacion` (la solución que devuelven `solve_BT`, `solve_BT_with_AC3`...),
cada vértice se colorea según su valor: en un problema de coloreado se ve
directamente que los vecinos tienen colores distintos.

Solo usa los campos `csp.variables` y `csp.constraints[k].vars`, así que sirve
para cualquier CSP de la librería CSP.jl.

    dibujar_grafo_restricciones(csp)
    dibujar_grafo_restricciones(csp; asignacion = solve_BT(csp))
"""
function dibujar_grafo_restricciones(csp; asignacion = nothing, coords = nothing, titulo = "")
    # Lista de adyacencias: para cada variable, las que comparten restricción con ella
    G = Dict(v => [] for v in csp.variables)
    for restriccion in csp.constraints
        for a in restriccion.vars, b in restriccion.vars
            if a != b && !(b in G[a])
                push!(G[a], b)
            end
        end
    end
    colores = asignacion === nothing ? nothing : (v -> get(asignacion, v, "sin asignar"))
    return dibujar_grafo(G, coords; colores, titulo)
end


#============================================================================
7. CURVAS Y OPTIMIZACIÓN
============================================================================#

# Convierte los datos de entrada en una lista de (nombre, datos):
#   - un vector de números          → una sola serie sin nombre
#   - Dict / NamedTuple / vector de pares nombre => datos → varias series
function _series_con_nombre(datos)
    if datos isa AbstractDict || datos isa NamedTuple
        return [(string(k), v) for (k, v) in pairs(datos)]
    elseif datos isa AbstractVector && !isempty(datos) && first(datos) isa Pair
        return [(string(k), v) for (k, v) in datos]
    else
        return [("", datos)]
    end
end

"""
    dibujar_curvas(datos; x = nothing, titulo = "", xlabel = "Iteración", ylabel = "Valor",
                   escala_log = false)

Dibuja la evolución de uno o varios valores a lo largo de las iteraciones
(energía en el enfriamiento simulado, pérdida en el descenso de gradiente,
temperatura, error de entrenamiento...). Por defecto el eje horizontal es
1, 2, 3, ...; con `x` se pueden dar otros valores (p. ej. `x = 0:n-1`).

    dibujar_curvas(energias)
    dibujar_curvas(["Adam" => perdidas_adam, "SGD" => perdidas_sgd]; escala_log = true)
    dibujar_curvas(first.(history); ylabel = "f(θ)")     # history de Opt.jl

Cada serie puede llevar su propio eje x con `nombre => (x, y)`, por ejemplo para
comparar métodos que registran a ritmos distintos:

    dibujar_curvas(["GD" => (1:100, perdidas_gd), "SGD" => (1:10:100, perdidas_sgd)])

`umbral`: un valor (o vector de valores) que se marca con una línea horizontal
discontinua (un objetivo, un límite de seguridad, el óptimo conocido...).

Otros parámetros: `marcadores = true` marca cada punto (útil con pocos valores,
p. ej. el acierto para k = 1, 3, 5...); `escala_log_x = true` usa escala
logarítmica en el eje horizontal; `ylims = (a, b)` fija el rango vertical.
"""
function dibujar_curvas(datos; x = nothing, titulo = "", xlabel = "Iteración", ylabel = "Valor",
                        escala_log = false, umbral = nothing, marcadores = false,
                        escala_log_x = false, ylims = nothing)
    series = _series_con_nombre(datos)
    con_leyenda = any(nombre != "" for (nombre, _) in series)
    p = plot(title = titulo, titlefontsize = 11, xlabel = xlabel, ylabel = ylabel,
             legend = con_leyenda ? :best : false, yscale = escala_log ? :log10 : :identity,
             xscale = escala_log_x ? :log10 : :identity, size = (650, 400),
             left_margin = 3Plots.mm, bottom_margin = 3Plots.mm)
    if ylims !== nothing
        plot!(p, ylims = ylims)
    end
    for (k, (nombre, valores)) in enumerate(series)
        if valores isa Tuple && length(valores) == 2
            # Serie con su propio eje x: nombre => (x, y)
            xs, ys = collect(valores[1]), collect(valores[2])
        else
            ys = collect(valores)
            xs = x === nothing ? (1:length(ys)) : collect(x)[1:length(ys)]
        end
        plot!(p, xs, ys, label = nombre, linewidth = 2, color = PALETA[mod1(k, length(PALETA))],
              marker = marcadores ? :circle : :none, markersize = 4, markerstrokewidth = 0)
    end
    if umbral !== nothing
        hline!(p, collect(umbral), color = :gray30, linestyle = :dash, linewidth = 1.5, label = "")
    end
    return p
end

"""
    juntar(figuras...; columnas = length(figuras), titulo = "")

Pone varias figuras una al lado de otra (o en una cuadrícula de `columnas`
columnas). Útil para comparar "antes / después" o dos algoritmos:

    juntar(dibujar_tres_en_raya(antes), dibujar_tres_en_raya(despues))
    juntar(fig_bfs, fig_astar; columnas = 1)
"""
function juntar(figuras...; columnas = length(figuras), titulo = "")
    n = length(figuras)
    columnas = min(columnas, n)
    filas = cld(n, columnas)
    figuras = collect(figuras)
    while length(figuras) < filas * columnas          # huecos vacíos al final
        push!(figuras, plot(axis = false, grid = false, ticks = false, legend = false))
    end
    p = plot(figuras..., layout = (filas, columnas), size = (380 * columnas, 360 * filas))
    if titulo != ""
        plot!(p, plot_title = titulo, plot_titlefontsize = 12)
    end
    return p
end

# Coordenadas x e y de una trayectoria dada como vector de puntos o como matriz k×2
# (se aceptan matrices n×2 —un punto por fila— y 2×n —un punto por columna,
#  como en la teoría del TSP—)
function _coordenadas(t::AbstractMatrix)
    if size(t, 2) == 2
        return (t[:, 1], t[:, 2])
    elseif size(t, 1) == 2
        return (t[1, :], t[2, :])
    else
        error("Se esperaba una matriz n×2 o 2×n de puntos, y es $(size(t, 1))×$(size(t, 2))")
    end
end
_coordenadas(t) = ([q[1] for q in t], [q[2] for q in t])

"""
    dibujar_curvas_nivel(f, rango_x, rango_y; trayectorias = nothing, niveles = 30,
                         relleno = false, titulo = "")

Dibuja las curvas de nivel de una función de dos variables y, encima, las
trayectorias que siguen uno o varios métodos de optimización.

- `f`: puede definirse como `f(x, y)` o como `f(θ)` con `θ = [x, y]` (la forma de Opt.jl).
- `trayectorias`: una trayectoria (vector de puntos o matriz k×2) o varias con
  nombre: `["GD" => t1, "Adam" => t2]`. Se marca el inicio (●) y el final (★).
  Para obtenerlas sin tocar el optimizador, ver `registrar_llamadas`.
- `escala_log = true`: reparte los niveles en escala logarítmica. Imprescindible en
  funciones con valles muy planos (Rosenbrock), donde casi todos los niveles
  lineales quedan lejos del mínimo.
- `puntos`: puntos fijos del problema que se dibujan encima (en negro), como
  matriz o vector de puntos, o con nombre: `["clientes" => P, "mínimo" => [[1, 1]]]`.
- `xlabel`, `ylabel`: nombres de los ejes.

    dibujar_curvas_nivel(rosenbrock, -2:0.02:2, -1:0.02:3; trayectorias = ["GD" => t_gd])
"""
function dibujar_curvas_nivel(f, rango_x, rango_y; trayectorias = nothing, niveles = 30,
                              relleno = false, escala_log = false, titulo = "",
                              xlabel = "x", ylabel = "y", puntos = nothing)
    valor(x, y) = applicable(f, x, y) ? f(x, y) : f([x, y])
    Z = [valor(x, y) for y in rango_y, x in rango_x]     # Z[fila = y, columna = x]
    if escala_log
        Z = log10.(Z .- minimum(Z) .+ 1)                 # ≥ 0, y el mínimo pasa a valer 0
    end
    p = contour(rango_x, rango_y, Z, levels = niveles, fill = relleno, color = :viridis,
                title = titulo, titlefontsize = 11, xlabel = xlabel, ylabel = ylabel,
                size = (650, 500), colorbar = relleno)
    # Puntos fijos del problema (clientes, balizas, mínimos conocidos...)
    if puntos !== nothing
        for (k, (nombre, q)) in enumerate(_series_con_nombre(puntos))
            qx, qy = _coordenadas(q)
            scatter!(p, qx, qy, color = :black, markershape = [:diamond, :utriangle, :square][mod1(k, 3)],
                     markersize = 6, label = nombre == "" ? "puntos" : nombre)
        end
    end
    if trayectorias !== nothing
        for (k, (nombre, t)) in enumerate(_series_con_nombre(trayectorias))
            xs, ys = _coordenadas(t)
            c = PALETA[mod1(k + 1, length(PALETA))]
            plot!(p, xs, ys, color = c, linewidth = 2, marker = :circle, markersize = 2,
                  markerstrokewidth = 0, label = nombre == "" ? "trayectoria" : nombre)
            scatter!(p, [xs[1]], [ys[1]], color = c, markersize = 6, label = "")
            scatter!(p, [xs[end]], [ys[end]], color = c, markershape = :star5,
                     markersize = 10, label = "")
        end
    end
    plot!(p, xlims = extrema(rango_x), ylims = extrema(rango_y))
    return p
end

"""
    dibujar_superficie(f, rango_x, rango_y; trayectorias = nothing, escala_log = false,
                       titulo = "", xlabel = "x", ylabel = "y", zlabel = "f", camara = (30, 30))

La misma información que `dibujar_curvas_nivel`, pero como un PAISAJE en 3D: la altura de cada
punto (x, y) es f(x, y). Encima se dibujan las trayectorias de los métodos de optimización, que
"bajan" por la superficie. Los argumentos son los mismos que en `dibujar_curvas_nivel`;
`camara = (giro, elevación)` es el punto de vista, en grados.

En las páginas del libro, en un bloque `~~~~ Julia live interactivo`, la figura se puede girar
con el ratón.

    dibujar_superficie(J, -2:0.1:4, -2:0.1:3; trayectorias = ["GD" => t_gd])
"""
function dibujar_superficie(f, rango_x, rango_y; trayectorias = nothing, escala_log = false,
                            titulo = "", xlabel = "x", ylabel = "y", zlabel = "f", camara = (30, 30))
    valor(x, y) = applicable(f, x, y) ? f(x, y) : f([x, y])
    transformar = identity
    if escala_log
        fmin = minimum(valor(x, y) for y in rango_y, x in rango_x)
        transformar = z -> log10(z - fmin + 1)
        zlabel = "log₁₀(" * zlabel * " - mín + 1)"
    end
    Z = [transformar(valor(x, y)) for y in rango_y, x in rango_x]     # Z[fila = y, columna = x]
    p = surface(rango_x, rango_y, Z, color = :viridis, alpha = 0.85, colorbar = false,
                title = titulo, titlefontsize = 11, xlabel = xlabel, ylabel = ylabel, zlabel = zlabel,
                size = (650, 500), camera = camara, legend = :topright)
    if trayectorias !== nothing
        for (k, (nombre, t)) in enumerate(_series_con_nombre(trayectorias))
            xs, ys = _coordenadas(t)
            zs = [transformar(valor(x, y)) for (x, y) in zip(xs, ys)]
            c = PALETA[mod1(k + 1, length(PALETA))]
            plot!(p, xs, ys, zs, color = c, linewidth = 3, marker = :circle, markersize = 2,
                  markerstrokewidth = 0, label = nombre == "" ? "trayectoria" : nombre)
            scatter!(p, [xs[1]], [ys[1]], [zs[1]], color = c, markersize = 4, label = "")
            scatter!(p, [xs[end]], [ys[end]], [zs[end]], color = c, markershape = :star5, markersize = 6, label = "")
        end
    end
    return p
end

"""
    dibujar_ruta_tsp(ciudades, ruta = nothing; etiquetas = true, titulo = nothing)

Dibuja un recorrido del viajante (TSP). `ciudades` es una matriz n×2 (o 2×n,
como en la teoría) o un vector de puntos `(x, y)`; `ruta` es el orden de visita (una permutación de
1:n). El recorrido se cierra volviendo a la ciudad de partida, y el título
muestra su longitud total.

    dibujar_ruta_tsp(ciudades, mejor_ruta)
"""
function dibujar_ruta_tsp(ciudades, ruta = nothing; etiquetas = true, titulo = nothing)
    xs, ys = _coordenadas(ciudades)
    n = length(xs)
    p = plot(aspect_ratio = :equal, legend = false, grid = false, size = (600, 550),
             titlefontsize = 11)
    if ruta !== nothing
        cerrada = vcat(collect(ruta), first(ruta))           # volvemos al inicio
        longitud = sum(hypot(xs[cerrada[k+1]] - xs[cerrada[k]], ys[cerrada[k+1]] - ys[cerrada[k]])
                       for k in 1:length(cerrada)-1)
        plot!(p, xs[cerrada], ys[cerrada], color = COLOR_LINEA, linewidth = 2, label = "")
        scatter!(p, [xs[first(ruta)]], [ys[first(ruta)]], markersize = 11,
                 color = COLOR_INICIO, label = "")
        titulo = titulo === nothing ? "Longitud: $(round(longitud, digits = 2))" : titulo
    end
    scatter!(p, xs, ys, markersize = 6, color = :royalblue, label = "")
    if etiquetas
        _escribir!(p, [(xs[k], ys[k] + 0.03 * (maximum(ys) - minimum(ys)), string(k), 8, :black)
                       for k in 1:n])
    end
    plot!(p, title = titulo === nothing ? "$n ciudades" : titulo)
    return p
end


#============================================================================
8. APRENDIZAJE
============================================================================#

"""
    dibujar_puntos(X, grupos = nothing; centros = nothing, ruido = nothing,
                   titulo = "", xlabel = "x₁", ylabel = "x₂")

Dibuja los puntos de una matriz `X` (n×2, una fila por punto), coloreados según
`grupos` (clase real, cluster asignado...; cualquier tipo de valor), con leyenda.
Si `grupos` son números con muchos valores distintos (un valor continuo, como en
regresión), se colorean con un degradado y una barra de color.

- `centros`: matriz k×2 (o vector de puntos) con los centroides, que se marcan
  con una estrella del color de su grupo (el centro k corresponde al k-ésimo
  grupo en orden).
- `ruido`: valor de `grupos` que significa "ruido" (p. ej. `-1` en DBSCAN):
  esos puntos se dibujan pequeños y en gris.
- `resaltar`: índices de puntos que se marcan con una cruz (p. ej. los mal
  clasificados por un modelo).

    dibujar_puntos(X)                                  # solo los datos
    dibujar_puntos(X, asignaciones; centros = C)       # resultado de k-medias
    dibujar_puntos(X, etiquetas_dbscan; ruido = -1)
    dibujar_puntos(X, y; resaltar = findall(y_pred .!= y))
"""
function dibujar_puntos(X::AbstractMatrix, grupos = nothing; centros = nothing, ruido = nothing,
                        resaltar = Int[], titulo = "", xlabel = "x₁", ylabel = "x₂")
    p = plot(title = titulo, titlefontsize = 11, xlabel = xlabel, ylabel = ylabel,
             legend = grupos === nothing ? false : :outertopright, size = (700, 500),
             left_margin = 3Plots.mm, bottom_margin = 3Plots.mm)
    if !isempty(resaltar)
        # Primero las cruces, para que queden debajo de los puntos de color
        scatter!(p, X[resaltar, 1], X[resaltar, 2], markershape = :xcross, color = :black,
                 markersize = 10, markerstrokewidth = 2, label = "resaltados")
    end
    if grupos === nothing
        scatter!(p, X[:, 1], X[:, 2], color = :royalblue, markerstrokecolor = :white,
                 markersize = 5, label = "")
        return p
    end
    # Valores numéricos continuos (regresión): un degradado de color en vez de grupos
    if all(g -> g isa Real, grupos) && length(unique(grupos)) > length(PALETA)
        scatter!(p, X[:, 1], X[:, 2], marker_z = Float64.(grupos), color = :viridis,
                 markerstrokecolor = :white, markersize = 5, label = "", colorbar = true,
                 legend = false)
        return p
    end
    distintos = [g for g in _ordenar(unique(grupos)) if g != ruido]
    for (k, g) in enumerate(distintos)
        filas = findall(==(g), grupos)
        scatter!(p, X[filas, 1], X[filas, 2], color = PALETA[mod1(k, length(PALETA))],
                 markerstrokecolor = :white, markersize = 5, label = string(g))
    end
    if ruido !== nothing && any(==(ruido), grupos)
        filas = findall(==(ruido), grupos)
        scatter!(p, X[filas, 1], X[filas, 2], color = :gray70, markerstrokewidth = 0,
                 markersize = 3, label = "ruido")
    end
    if centros !== nothing
        cx, cy = _coordenadas(centros)
        for k in eachindex(cx)
            scatter!(p, [cx[k]], [cy[k]], color = PALETA[mod1(k, length(PALETA))],
                     markershape = :star5, markersize = 14, markerstrokecolor = :black,
                     label = k == 1 ? "centros" : "")
        end
    end
    return p
end

"""
    dibujar_dendrograma(fusiones; etiquetas = nothing, corte = nothing,
                        titulo = "Dendrograma", xlabel = "distancia")

Dibuja el DENDROGRAMA de un clustering jerárquico a partir de la historia de
fusiones que devuelve `agnes(D, 1)` (Clust.jl): cada elemento es una tupla
`(c1, c2, c12, d)`, que indica que se unieron los clusters `c1` y `c2` (vectores
de índices de D), a distancia `d`, formando `c12`.

Las hojas (los puntos de D) se escriben a la izquierda, y cada fusión es un
corchete situado a la distancia a la que se produjo: cuanto más a la derecha se
unen dos grupos, más distintos son. (A diferencia de `dibujar_arbol`, donde la
altura de un nodo es su profundidad, aquí la posición SÍ es la distancia.)

- `etiquetas`: nombre de cada punto de D (por defecto, su índice).
- `corte`: dibuja una línea vertical a esa distancia y colorea los grupos que
  quedan a su izquierda: son los clusters que habría si AGNES se detuviera al
  llegar a esa distancia.

    Cls, fusiones = agnes(D, 1; conexion = conexion_media)
    dibujar_dendrograma(fusiones; etiquetas = nombres, corte = 2.5)
"""
function dibujar_dendrograma(fusiones; etiquetas = nothing, corte = nothing,
                             titulo = "Dendrograma", xlabel = "distancia")
    isempty(fusiones) && error("No hay fusiones que dibujar (¿AGNES con un solo punto?)")

    # 1. Los dos hijos y la distancia de fusión (altura) de cada cluster; las hojas, altura 0
    hijos = Dict{Vector{Int}, Tuple{Vector{Int}, Vector{Int}}}()
    altura = Dict{Vector{Int}, Float64}()
    for (c1, c2, c12, d) in fusiones
        hijos[c12] = (c1, c2)
        altura[c12] = d
    end
    puntos = sort(unique(vcat([c12 for (_, _, c12, _) in fusiones]...)))
    for i in puntos
        altura[[i]] = 0.0
    end
    # Raíces: clusters que no se unen a ningún otro (solo una si AGNES llegó a K = 1)
    unidos = Set(vcat([[c1, c2] for (c1, c2, _, _) in fusiones]...))
    raices = sort([c for c in keys(hijos) if !(c in unidos)], by = c -> altura[c])

    # 2. Orden de las hojas: recorrido en profundidad, así las ramas no se cruzan
    orden = Int[]
    function recorrer(c)
        if haskey(hijos, c)
            recorrer(hijos[c][1])
            recorrer(hijos[c][2])
        else
            push!(orden, c[1])
        end
    end
    foreach(recorrer, raices)
    fila = Dict(p => k for (k, p) in enumerate(orden))

    # 3. Posición vertical: la hoja, su fila; un cluster, la media de las de sus hijos
    function posicion(c)
        haskey(hijos, c) || return float(fila[c[1]])
        return (posicion(hijos[c][1]) + posicion(hijos[c][2])) / 2
    end

    # 4. Color: cada cluster que ya está formado al llegar al `corte` (y todo lo que
    #    cuelga de él) recibe un color; lo que se une después, en negro
    color = Dict{Vector{Int}, Any}()
    n_grupos = Ref(0)
    function colorear(c, col)
        if col === nothing && corte !== nothing && altura[c] <= corte
            n_grupos[] += 1
            col = PALETA[mod1(n_grupos[], length(PALETA))]
        end
        color[c] = col === nothing ? :black : col
        if haskey(hijos, c)
            colorear(hijos[c][1], col)
            colorear(hijos[c][2], col)
        end
    end
    foreach(c -> colorear(c, nothing), raices)

    # 5. Dibujo: para cada fusión, una línea horizontal desde cada hijo hasta la
    #    distancia de la fusión, y una vertical que une las dos
    nombres = etiquetas === nothing ? string.(orden) : [string(etiquetas[i]) for i in orden]
    n = length(orden)
    p = plot(title = titulo, titlefontsize = 11, xlabel = xlabel, legend = false,
             yticks = (1:n, nombres), yflip = true, ylims = (0.3, n + 0.7), grid = :x,
             size = (700, 120 + 24 * n), left_margin = 3Plots.mm, bottom_margin = 3Plots.mm)
    for (c12, (c1, c2)) in hijos
        for c in (c1, c2)
            plot!(p, [altura[c], altura[c12]], [posicion(c), posicion(c)], color = color[c], linewidth = 2)
        end
        plot!(p, [altura[c12], altura[c12]], [posicion(c1), posicion(c2)], color = color[c12], linewidth = 2)
    end
    if corte !== nothing
        vline!(p, [corte], color = :gray40, linestyle = :dash, linewidth = 1.5)
    end
    return p
end

"""
    dibujar_frontera(f, X, y; resolucion = 150, titulo = "Frontera de decisión",
                     xlabel = "x₁", ylabel = "x₂")

Dibuja un clasificador con 2 características: el fondo muestra la clase que
predice `f` en cada punto del plano, y encima se dibujan los datos `X` (matriz
n×2) coloreados por su clase real `y`. Las clases pueden ser de cualquier tipo
(números, símbolos, cadenas...), y puede haber más de dos.

Sigue el convenio de ML.jl: `f` recibe una MATRIZ k×2 (k puntos) y devuelve el
vector de k predicciones. Si devuelve números con muchos valores distintos
(probabilidades), el fondo se dibuja como un degradado.

    dibujar_frontera(Xm -> clasificar(Xm, W), X, y)
    dibujar_frontera(Xm -> knn(5, X, y, Xm), X, y)
"""
function dibujar_frontera(f, X::AbstractMatrix, y::AbstractVector; resolucion = 150,
                          titulo = "Frontera de decisión", xlabel = "x₁", ylabel = "x₂")
    size(X, 2) == 2 || error("dibujar_frontera solo funciona con 2 características")
    r = resolucion
    margen1 = 0.05 * (maximum(X[:, 1]) - minimum(X[:, 1]))
    margen2 = 0.05 * (maximum(X[:, 2]) - minimum(X[:, 2]))
    x1 = range(minimum(X[:, 1]) - margen1, maximum(X[:, 1]) + margen1, length = r)
    x2 = range(minimum(X[:, 2]) - margen2, maximum(X[:, 2]) + margen2, length = r)

    # 1. Rejilla de r×r puntos (una fila por punto) y predicción en todos a la vez
    rejilla = [[a b] for b in x2 for a in x1]       # x1 varía más rápido
    Xg = vcat(rejilla...)
    predicciones = collect(f(Xg))

    # 2. Fondo: clases → números (o degradado si la salida es continua)
    clases = _ordenar(unique(vcat(collect(y), predicciones)))
    continua = all(v -> v isa Real, predicciones) && length(unique(predicciones)) > length(PALETA)
    if continua
        Z = permutedims(reshape(Float64.(predicciones), r, r))   # Z[i, j] ↔ (x2[i], x1[j])
        p = heatmap(x1, x2, Z, color = :RdBu, alpha = 0.35, colorbar = false)
        clases = _ordenar(unique(y))
        # Con dos clases, usamos los extremos del degradado: rojo (bajo) y azul (alto)
        colores_puntos = length(clases) == 2 ? [:crimson, :royalblue] : PALETA
    else
        indice = Dict(c => k for (k, c) in enumerate(clases))
        K = length(clases)
        Z = permutedims(reshape([indice[v] for v in predicciones], r, r))
        colores = [PALETA[mod1(k, length(PALETA))] for k in 1:max(K, 2)]
        p = heatmap(x1, x2, Z, color = cgrad(colores, categorical = true), clims = (0.5, max(K, 2) + 0.5),
                    alpha = 0.3, colorbar = false)
        colores_puntos = PALETA
    end

    # 3. Datos reales, una serie por clase (así aparecen en la leyenda)
    for (k, c) in enumerate(clases)
        filas = findall(==(c), y)
        isempty(filas) && continue
        scatter!(p, X[filas, 1], X[filas, 2], color = colores_puntos[mod1(k, length(colores_puntos))],
                 markerstrokecolor = :white, markersize = 5, label = string(c))
    end
    plot!(p, title = titulo, titlefontsize = 11, xlabel = xlabel, ylabel = ylabel,
          legend = :outertopright, size = (700, 500), xlims = extrema(x1), ylims = extrema(x2),
          left_margin = 3Plots.mm, bottom_margin = 3Plots.mm)
    return p
end

"""
    dibujar_svm(f, X, y; soporte = Int[], resolucion = 200, titulo = "SVM", xlabel = "x₁", ylabel = "x₂",
                leyenda = true)

Dibuja un clasificador binario con FUNCIÓN DE DECISIÓN (como una SVM): `f(Xm)`
recibe una matriz con un punto por fila y devuelve un número por punto (su
signo es la clase). Pinta el fondo con el color de la clase predicha, la
frontera `f = 0` (línea continua), los bordes del margen `f = ±1` (líneas
discontinuas) y rodea con un círculo los puntos de las filas `soporte` de `X`
(los vectores soporte). La clase menor de `y` es la del lado `f < 0`. Con
`leyenda = false` no hay leyenda (útil al juntar varias figuras).

    modelo = svm_entrenar(X, y; C = 1.0)
    dibujar_svm(Xm -> svm_decision(modelo, Xm), X, y; soporte = vectores_soporte(modelo))
"""
function dibujar_svm(f, X::AbstractMatrix, y::AbstractVector; soporte = Int[], resolucion = 200,
                     titulo = "SVM", xlabel = "x₁", ylabel = "x₂", leyenda = true)
    size(X, 2) == 2 || error("dibujar_svm solo funciona con 2 características")
    clases = _ordenar(unique(y))
    length(clases) == 2 || error("dibujar_svm es para dos clases")
    r = resolucion
    margen1 = 0.05 * (maximum(X[:, 1]) - minimum(X[:, 1]))
    margen2 = 0.05 * (maximum(X[:, 2]) - minimum(X[:, 2]))
    x1 = range(minimum(X[:, 1]) - margen1, maximum(X[:, 1]) + margen1, length = r)
    x2 = range(minimum(X[:, 2]) - margen2, maximum(X[:, 2]) + margen2, length = r)

    # 1. La función de decisión en una rejilla de r×r puntos
    Xg = vcat([[a b] for b in x2 for a in x1]...)     # x1 varía más rápido
    Z = permutedims(reshape(Float64.(collect(f(Xg))), r, r))   # Z[i, j] ↔ (x2[i], x1[j])

    # 2. Fondo: el color de la clase predicha (f < 0 → primera clase)
    #    (con −1 y +1, y unos límites de color que incluyan −1, 0 y 1: Plots no
    #     dibuja las curvas de nivel que caen fuera de ellos)
    p = heatmap(x1, x2, ifelse.(Z .>= 0, 1.0, -1.0), color = cgrad(PALETA[1:2], categorical = true),
                clims = (-1.5, 1.5), alpha = 0.25, colorbar = false)

    # 3. Frontera (f = 0) y bordes del margen (f = ±1)
    contour!(p, x1, x2, Z, levels = [0.0], color = :black, linewidth = 2, colorbar = false)
    contour!(p, x1, x2, Z, levels = [-1.0, 1.0], color = :black, linewidth = 1, linestyle = :dash,
             colorbar = false)

    # 4. Los datos, una serie por clase, y los vectores soporte rodeados
    for (k, c) in enumerate(clases)
        filas = findall(==(c), y)
        scatter!(p, X[filas, 1], X[filas, 2], color = PALETA[k], markerstrokecolor = :white,
                 markersize = 5, label = string(c))
    end
    # (los vectores soporte, otra vez, más grandes y con borde negro)
    rotulo = "vectores soporte ($(length(soporte)))"
    for (k, c) in enumerate(clases)
        filas = [i for i in soporte if y[i] == c]
        isempty(filas) && continue
        scatter!(p, X[filas, 1], X[filas, 2], color = PALETA[k], markerstrokecolor = :black,
                 markerstrokewidth = 2, markersize = 7, label = rotulo)
        rotulo = ""                                   # una sola entrada en la leyenda
    end
    plot!(p, title = titulo, titlefontsize = 11, xlabel = xlabel, ylabel = ylabel,
          legend = leyenda ? :outertopright : false, size = (700, 500), xlims = extrema(x1), ylims = extrema(x2),
          left_margin = 3Plots.mm, bottom_margin = 3Plots.mm)
    return p
end

"""
    dibujar_vectores_alfa(alfas; titulo = "Vectores alfa", xlabel = "b(primer estado)")

Para un POMDP de DOS estados: dibuja cada vector alfa (pares `accion => α`)
como la recta `α[1]·x + α[2]·(1 − x)`, donde `x` es la probabilidad del primer
estado, con un color por acción, y encima, en negro, su máximo: la función de
valor sobre las creencias (lineal a trozos y convexa). Debajo, una franja con
la acción que elige la política en cada creencia.
"""
function dibujar_vectores_alfa(alfas; titulo = "Vectores alfa", xlabel = "b(primer estado)")
    all(length(last(x)) == 2 for x in alfas) || error("dibujar_vectores_alfa es para POMDP de dos estados")
    x = range(0, 1, length = 401)
    acciones_ = unique([first(a) for a in alfas])
    color = Dict(a => PALETA[mod1(k, length(PALETA))] for (k, a) in enumerate(acciones_))
    p = plot(; title = titulo, titlefontsize = 11, xlabel = xlabel, ylabel = "valor", legend = :outertopright,
             size = (700, 450), left_margin = 3Plots.mm, bottom_margin = 3Plots.mm)
    vistas = Set()
    for (a, α) in alfas
        plot!(p, x, α[1] .* x .+ α[2] .* (1 .- x), color = color[a], linewidth = 1, alpha = 0.7,
              label = a in vistas ? "" : string(a))
        push!(vistas, a)
    end
    valores = [maximum(α[1] * xi + α[2] * (1 - xi) for (_, α) in alfas) for xi in x]
    plot!(p, x, valores, color = :black, linewidth = 2.5, label = "U(b)")
    # La acción elegida en cada creencia, como una franja en la parte de abajo
    elegida = [first(alfas[argmax([α[1] * xi + α[2] * (1 - xi) for (_, α) in alfas])]) for xi in x]
    abajo = minimum(valores) - 0.08 * (maximum(valores) - minimum(valores) + 1)
    for a in acciones_
        xs = [xi for (xi, e) in zip(x, elegida) if e == a]
        isempty(xs) || scatter!(p, xs, fill(abajo, length(xs)), color = color[a], markersize = 2,
                                markerstrokewidth = 0, label = "")
    end
    lo, hi = extrema(valores)
    plot!(p, ylims = (abajo - 0.05 * (hi - lo + 1), hi + 0.25 * (hi - lo + 1)))
    return p
end

"""
    dibujar_importancias(nombres, valores; desviaciones = nothing, titulo = "", xlabel = "importancia")

Diagrama de barras HORIZONTALES, ordenado de mayor a menor valor absoluto: una barra
por característica (`nombres`) con su `valor` (positivos en azul, negativos en rojo) y,
si se dan, las `desviaciones` como barras de error. Sirve para la importancia por
permutación y para las aportaciones de una explicación local (Shapley, LIME).
"""
function dibujar_importancias(nombres, valores; desviaciones = nothing, titulo = "", xlabel = "importancia")
    orden = sortperm(abs.(collect(valores)))                  # de menor a mayor: la mayor, arriba
    v = collect(valores)[orden]
    etiquetas = string.(collect(nombres)[orden])
    colores = [x >= 0 ? PALETA[1] : PALETA[4] for x in v]
    p = bar(1:length(v), v, orientation = :horizontal, color = colores, legend = false,
            yticks = (1:length(v), etiquetas), title = titulo, titlefontsize = 11, xlabel = xlabel,
            size = (650, 120 + 35 * length(v)), left_margin = 3Plots.mm, bottom_margin = 3Plots.mm, grid = :x)
    if desviaciones !== nothing
        d = collect(desviaciones)[orden]
        for k in eachindex(v)
            plot!(p, [v[k] - d[k], v[k] + d[k]], [k, k], color = :black, linewidth = 1.5, label = "")
        end
    end
    vline!(p, [0], color = :gray40, label = "")
    # Límites del eje de los valores (si no, Plots los toma de las posiciones de las barras)
    d = desviaciones === nothing ? zeros(length(v)) : collect(desviaciones)[orden]
    lo, hi = min(0.0, minimum(v .- d)), max(0.0, maximum(v .+ d))
    margen = 0.08 * max(hi - lo, eps())
    plot!(p, xlims = (lo - margen, hi + margen), ylims = (0.4, length(v) + 0.6))
    return p
end

"""
    dibujar_dependencia(dp; curvas = 20, titulo = "Dependencia parcial", xlabel = "", ylabel = "predicción")

Dibuja una dependencia parcial (el resultado de `dependencia_parcial` de
Explicabilidad.jl, o cualquier objeto con campos `valores`, `media` y `curvas`): las
primeras `curvas` curvas individuales (ICE), finas y en gris, y su media, la
dependencia parcial, gruesa.
"""
function dibujar_dependencia(dp; curvas::Int = 20, titulo = "Dependencia parcial", xlabel = "", ylabel = "predicción")
    p = plot(title = titulo, titlefontsize = 11, xlabel = xlabel, ylabel = ylabel, legend = :bottomright,
             size = (650, 420), left_margin = 3Plots.mm, bottom_margin = 3Plots.mm)
    for k in 1:min(curvas, size(dp.curvas, 1))
        plot!(p, dp.valores, dp.curvas[k, :], color = :gray70, linewidth = 1, label = k == 1 ? "curvas individuales (ICE)" : "")
    end
    plot!(p, dp.valores, dp.media, color = COLOR_LINEA, linewidth = 3, label = "dependencia parcial (media)")
    return p
end

"""
    dibujar_puntuacion(puntuar, X; y = nothing, marcar = 0, resolucion = 60, titulo = "")

Dibuja una PUNTUACIÓN DE ANOMALÍA sobre el plano: `puntuar(Xnuevos)` devuelve la
puntuación de cada fila de una matriz de puntos (más alta = más raro), y se
dibuja como un mapa de color (claro = normal, oscuro = raro) con los datos `X`
encima. Con `y` (true en las anomalías conocidas), las anomalías se dibujan como
estrellas rojas; con `marcar = k`, se rodean los k datos con más puntuación.
"""
function dibujar_puntuacion(puntuar, X::AbstractMatrix; y = nothing, marcar = 0, resolucion = 60, titulo = "")
    size(X, 2) == 2 || error("dibujar_puntuacion solo funciona con 2 características")
    m1, m2 = 0.08 * (maximum(X[:, 1]) - minimum(X[:, 1])), 0.08 * (maximum(X[:, 2]) - minimum(X[:, 2]))
    x1 = range(minimum(X[:, 1]) - m1, maximum(X[:, 1]) + m1, length = resolucion)
    x2 = range(minimum(X[:, 2]) - m2, maximum(X[:, 2]) + m2, length = resolucion)
    Xg = vcat([[a b] for b in x2 for a in x1]...)
    Z = permutedims(reshape(Float64.(collect(puntuar(Xg))), resolucion, resolucion))
    p = heatmap(x1, x2, Z, color = :YlOrRd, colorbar = false, title = titulo, titlefontsize = 10,
                legend = :topleft, xlabel = "x₁", ylabel = "x₂")
    normales = y === nothing ? (1:size(X, 1)) : findall(.!y)
    scatter!(p, X[normales, 1], X[normales, 2], color = :gray30, markersize = 2.5, markerstrokewidth = 0, label = "normales")
    if marcar > 0                     # (antes que las anomalías, para que sus estrellas queden encima)
        arriba = sortperm(collect(puntuar(X)); rev = true)[1:marcar]
        scatter!(p, X[arriba, 1], X[arriba, 2], color = :royalblue, markersize = 11, markerstrokewidth = 0,
                 alpha = 0.6, label = "las $marcar más raras")
    end
    if y !== nothing
        raras = findall(y)
        scatter!(p, X[raras, 1], X[raras, 2], color = :crimson, markershape = :star5, markersize = 7,
                 markerstrokecolor = :white, label = "anomalías")
    end
    return p
end

"""
    dibujar_valoraciones(R; titulo = "")

Dibuja una matriz de valoraciones (usuarios × ítems, con `missing` donde no hay
valoración): cada valoración, con un color de 1 (morado) a 5 (amarillo), y los
huecos en blanco. Muestra lo vacía que está la matriz que un sistema de
recomendación tiene que rellenar.
"""
function dibujar_valoraciones(R; titulo = "")
    Z = [ismissing(v) ? NaN : Float64(v) for v in R]
    return heatmap(Z, color = :viridis, clims = (1, 5), yflip = true, title = titulo, titlefontsize = 10,
                   xlabel = "ítem", ylabel = "usuario", colorbar_title = "valoración")
end

"""
    dibujar_cajas(["A" => x, "B" => y, ...]; titulo = "", ylabel = "", puntos = true)

Diagrama de CAJAS de varias muestras (los resultados de varios algoritmos): la caja
va del primer al tercer cuartil, la línea gruesa es la mediana y los bigotes llegan
hasta el dato más extremo que esté a menos de 1,5 veces la altura de la caja; los
que quedan más allá (valores atípicos) se dibujan como círculos. Con `puntos = true`
se dibujan además todos los datos, un poco desplazados al azar para que no se tapen.
"""
function dibujar_cajas(muestras; titulo = "", ylabel = "", puntos = true)
    p = plot(legend = false, title = titulo, ylabel = ylabel, grid = :y, titlefontsize = 10,
             xticks = (1:length(muestras), [string(n) for (n, _) in muestras]), xlims = (0.4, length(muestras) + 0.6))
    rng = MersenneTwister(0)
    for (k, (_, x)) in enumerate(muestras)
        v = sort(collect(Float64, x))
        q1, m, q3 = quantile(v, [0.25, 0.5, 0.75])
        rango = q3 - q1
        dentro = [a for a in v if q1 - 1.5rango <= a <= q3 + 1.5rango]
        bajo, alto = minimum(dentro), maximum(dentro)
        color = PALETA[mod1(k, length(PALETA))]
        plot!(p, Shape([k - 0.3, k + 0.3, k + 0.3, k - 0.3], [q1, q1, q3, q3]), fillcolor = color, fillalpha = 0.25,
              linecolor = color, linewidth = 1.5, label = "")
        plot!(p, [k - 0.3, k + 0.3], [m, m], color = color, linewidth = 3, label = "")
        plot!(p, [k, k], [q3, alto], color = color, label = ""); plot!(p, [k, k], [bajo, q1], color = color, label = "")
        plot!(p, [k - 0.12, k + 0.12], [alto, alto], color = color, label = "")
        plot!(p, [k - 0.12, k + 0.12], [bajo, bajo], color = color, label = "")
        atipicos = [a for a in v if a < bajo || a > alto]
        isempty(atipicos) || scatter!(p, fill(k, length(atipicos)), atipicos, markershape = :circle,
                                      markercolor = :white, markerstrokecolor = color, label = "")
        puntos && scatter!(p, k .+ 0.18 .* (rand(rng, length(v)) .- 0.5), v, markersize = 2.5, markercolor = color,
                           markerstrokewidth = 0, alpha = 0.6, label = "")
    end
    return p
end

"""
    dibujar_emparejados(a, b; nombres = ("A", "B"), titulo = "", ylabel = "")

Resultados EMPAREJADOS de dos algoritmos (en las mismas instancias, semillas o
particiones): un punto por resultado y una línea que une los de cada pareja. Si
casi todas las líneas bajan (o suben), uno gana casi siempre, aunque las nubes de
puntos de los dos se solapen: es lo que aprovechan las pruebas emparejadas.
"""
function dibujar_emparejados(a, b; nombres = ("A", "B"), titulo = "", ylabel = "")
    p = plot(legend = false, title = titulo, ylabel = ylabel, grid = :y, titlefontsize = 10,
             xticks = ([1, 2], collect(nombres)), xlims = (0.6, 2.4))
    for (x, y) in zip(a, b)
        color = x > y ? :royalblue : x < y ? :darkorange : :gray60
        plot!(p, [1, 2], [x, y], color = color, alpha = 0.6, linewidth = 1.2, label = "")
    end
    scatter!(p, fill(1, length(a)), a, markercolor = :royalblue, markerstrokewidth = 0, label = "")
    scatter!(p, fill(2, length(b)), b, markercolor = :darkorange, markerstrokewidth = 0, label = "")
    return p
end

"""
    dibujar_bandas(["A" => M, "B" => N, ...]; x = nothing, titulo = "", xlabel = "Iteración",
                   ylabel = "", cuantiles = (0.1, 0.9), escala_log = false)

Curvas de convergencia de varias ejecuciones: cada `M` es una matriz con una FILA
por ejecución (semilla) y una columna por iteración. Se dibuja la mediana de cada
iteración y una banda entre los cuantiles `cuantiles` (por defecto, del 10 % al
90 %): cuánto varía el algoritmo de una ejecución a otra, y no solo su media.
"""
function dibujar_bandas(series; x = nothing, titulo = "", xlabel = "Iteración", ylabel = "",
                        cuantiles = (0.1, 0.9), escala_log = false)
    p = plot(title = titulo, xlabel = xlabel, ylabel = ylabel, legend = :topright, titlefontsize = 10,
             yscale = escala_log ? :log10 : :identity)
    for (k, (nombre, M)) in enumerate(series)
        xs = x === nothing ? (1:size(M, 2)) : x
        mediana = [median(M[:, j]) for j in axes(M, 2)]
        bajo = [quantile(M[:, j], cuantiles[1]) for j in axes(M, 2)]
        alto = [quantile(M[:, j], cuantiles[2]) for j in axes(M, 2)]
        color = PALETA[mod1(k, length(PALETA))]
        plot!(p, xs, bajo, fillrange = alto, fillalpha = 0.2, linealpha = 0, color = color, label = "")
        plot!(p, xs, mediana, color = color, linewidth = 2, label = string(nombre))
    end
    return p
end

"""
    dibujar_matriz_confusion(cm; titulo = "Matriz de confusión")
    dibujar_matriz_confusion(M, clases; titulo = "Matriz de confusión")

Dibuja una matriz de confusión como un tablero: filas = clase real, columnas =
clase predicha. La diagonal (aciertos) en verde, los errores en rojo y las
casillas a 0 en blanco. En el título, el porcentaje de aciertos.

`cm` es lo que devuelve `matriz_confusion(y_real, y_pred)` (ML_Utils.jl); también
se puede dar directamente la matriz de recuentos `M` y la lista de `clases`.
"""
dibujar_matriz_confusion(cm; titulo = "Matriz de confusión") =
    dibujar_matriz_confusion(cm.matriz, cm.clases; titulo = titulo)

function dibujar_matriz_confusion(M::AbstractMatrix, clases; titulo = "Matriz de confusión")
    nombres = [string(c) for c in clases]
    k = length(nombres)

    # Tablero (k+1)×(k+1): la primera fila y la primera columna son los nombres
    T = Matrix{Any}(undef, k + 1, k + 1)
    colores = Matrix{Any}(undef, k + 1, k + 1)
    T[1, 1] = "real ↓  pred →"
    colores[1, 1] = :gray85
    for i in 1:k
        T[1, i+1] = nombres[i];  colores[1, i+1] = :gray92
        T[i+1, 1] = nombres[i];  colores[i+1, 1] = :gray92
    end
    for i in 1:k, j in 1:k
        T[i+1, j+1] = M[i, j]
        if M[i, j] == 0
            colores[i+1, j+1] = :white
        elseif i == j
            colores[i+1, j+1] = :palegreen        # acierto
        else
            colores[i+1, j+1] = :lightsalmon      # error
        end
    end

    # Tamaño de letra para que quepa el nombre de clase más largo
    ancho = clamp(110 * (k + 1), 350, 1000)
    largo = maximum(length, vcat(nombres, [T[1, 1]]))
    tam = clamp(round(Int, 1.15 * ancho / (k + 1) / largo), 6, 14)
    acierto = round(100 * sum(M[i, i] for i in 1:k) / sum(M), digits = 1)
    return dibujar_tablero(T; color = colores, titulo = "$titulo · acierto $acierto %",
                           tam_texto = tam, ancho = ancho)
end

"""
    dibujar_gaussianas(X, grupos, medias, covarianzas; titulo = "Mezcla de gaussianas")

Dibuja los puntos de `X` (uno por fila, 2 columnas) con el color de su grupo y,
encima, cada gaussiana de una mezcla (2 dimensiones): su media (una cruz) y las
elipses en las que la densidad está a 1 y 2 desviaciones típicas de la media.
La forma de la elipse es la de la matriz de covarianza: redonda, alargada o
inclinada. `medias` y `covarianzas` son vectores, uno por componente (los de
`em_gaussianas` de Clust.jl).
"""
function dibujar_gaussianas(X::AbstractMatrix, grupos, medias, covarianzas; titulo = "Mezcla de gaussianas")
    p = dibujar_puntos(X, grupos; titulo = titulo)
    t = range(0, 2π, length = 100)
    for (k, (μ, Σ)) in enumerate(zip(medias, covarianzas))
        # La elipse es la imagen del círculo unidad por L, con L·Lᵀ = Σ (Cholesky de una matriz 2×2)
        a, b, c = Σ[1, 1], Σ[1, 2], Σ[2, 2]
        l11 = sqrt(a); l21 = b / l11; l22 = sqrt(max(c - l21^2, 0.0))
        for r in (1, 2)        # (en negro: en el color del grupo, los puntos las taparían)
            plot!(p, μ[1] .+ r .* l11 .* cos.(t), μ[2] .+ r .* (l21 .* cos.(t) .+ l22 .* sin.(t));
                  color = :black, linewidth = r == 1 ? 2.5 : 1.5, linestyle = r == 1 ? :solid : :dash, label = "")
        end
        scatter!(p, [μ[1]], [μ[2]]; markershape = :xcross, markersize = 9, markerstrokewidth = 3,
                 color = :black, label = "")
    end
    return p
end

"""
    dibujar_atencion(A, fichas; titulo = "Pesos de atención")

Dibuja una matriz de pesos de ATENCIÓN como un mapa de calor: la fila i es la
posición que mira y la columna j, la posición mirada; cuanto más oscura la
casilla, más peso pone i en j (cada fila suma 1). `fichas` son los textos de
las posiciones (p. ej. los caracteres de la secuencia; un espacio se ve como
«␣»). Con atención causal, todo lo que queda por encima de la diagonal es 0:
ninguna posición mira al futuro.

    for (bloque, cabeza, A) in pesos_atencion(red, X)          # (NN.jl)
        display(dibujar_atencion(A, collect("hola mundo")))
    end
"""
function dibujar_atencion(A::AbstractMatrix, fichas; titulo = "Pesos de atención")
    n = size(A, 1)
    nombres = [c == ' ' ? "␣" : string(c) for c in fichas]
    length(nombres) == n || error("hacen falta $n fichas (una por posición) y hay $(length(nombres))")
    lado = clamp(28 * n + 120, 300, 900)
    return heatmap(1:n, 1:n, A; yflip = true, color = :Blues, clims = (0, 1), aspect_ratio = 1,
                   xticks = (1:n, nombres), yticks = (1:n, nombres), xlims = (0.5, n + 0.5), ylims = (0.5, n + 0.5),
                   xlabel = "posición mirada", ylabel = "posición que mira", title = titulo,
                   titlefontsize = 10, size = (lado + 60, lado), tickfontsize = n > 40 ? 5 : 8, framestyle = :box)
end

"""
    dibujar_imagenes(imagenes; columnas = 8, titulos = nothing, titulo = "",
                     tamaño = (28, 28), color = :grays)

Dibuja varias imágenes en escala de grises (o con otro mapa de `color`) en una
cuadrícula. `imagenes` puede ser:
  · un vector de matrices (cada matriz, una imagen: fila 1 arriba), o
  · una matriz con una imagen por FILA, con los píxeles por filas de la imagen
    (el formato de `cargar_mnist`): se recortan con `tamaño = (alto, ancho)`.
`titulos`: un texto por imagen (p. ej. la clase real y la predicha).

    X, y = cargar_mnist(16)
    dibujar_imagenes(X; titulos = string.(y))
"""
function dibujar_imagenes(imagenes; columnas = 8, titulos = nothing, titulo = "",
                          tamaño = (28, 28), color = :grays)
    if imagenes isa AbstractMatrix && !(eltype(imagenes) <: AbstractMatrix)
        alto, ancho = tamaño
        # Fila i → imagen alto×ancho (los píxeles vienen por filas de la imagen)
        imagenes = [permutedims(reshape(imagenes[i, :], ancho, alto)) for i in 1:size(imagenes, 1)]
    end
    n = length(imagenes)
    columnas = min(columnas, n)
    filas_rejilla = ceil(Int, n / columnas)
    graficos = [heatmap(imagenes[k], yflip = true, color = color, colorbar = false, aspect_ratio = 1,
                        axis = false, ticks = false, framestyle = :none,
                        title = titulos === nothing ? "" : string(titulos[k]), titlefontsize = 9)
                for k in 1:n]
    # Huecos en blanco para completar la última fila
    append!(graficos, [plot(framestyle = :none) for _ in n+1:filas_rejilla*columnas])
    lado = clamp(round(Int, 900 / columnas), 70, 160)
    p = plot(graficos..., layout = (filas_rejilla, columnas),
             size = (lado * columnas, lado * filas_rejilla + (titulo == "" ? 0 : 30)))
    titulo == "" || plot!(p, plot_title = titulo, plot_titlefontsize = 12)
    return p
end


#============================================================================
9. SECUENCIAS DE ESTADOS
============================================================================#

"""
    dibujar_secuencia(estados, dibujar; columnas = 4, pasos = true)

Dibuja varios estados en una cuadrícula de figuras, usando para cada uno la
función `dibujar` (cualquiera de esta librería, o una propia). Útil para ver
el camino solución completo de una búsqueda en una sola imagen.

    dibujar_secuencia(sol.path, dibujar_puzzle)
    dibujar_secuencia(sol.path, s -> dibujar_puzzle(s; objetivo = OBJETIVO); columnas = 5)
"""
function dibujar_secuencia(estados, dibujar; columnas = 4, pasos = true)
    n = length(estados)
    n <= 40 || error("Demasiados estados ($n) para una sola figura: usa `animar`.")
    figuras = [dibujar(s) for s in estados]
    if pasos
        for (k, fig) in enumerate(figuras)
            _anteponer_titulo!(fig, "Paso $(k - 1)")
        end
    end
    columnas = min(columnas, n)
    filas = cld(n, columnas)
    # Rellenamos con figuras vacías hasta completar la cuadrícula
    while length(figuras) < filas * columnas
        push!(figuras, plot(axis = false, grid = false, ticks = false, legend = false))
    end
    return plot(figuras..., layout = (filas, columnas), size = (260 * columnas, 270 * filas),
                titlefontsize = 9)
end

"""
    animar(estados, dibujar; fps = 2, archivo = "animacion.gif", pasos = true, pausa_final = 3)

Crea un GIF animado con una secuencia de estados: cada fotograma es
`dibujar(estado)`. Sirve para cualquier secuencia: el camino de una búsqueda,
las soluciones sucesivas del enfriamiento simulado, una partida de MCTS...

- `fps`: fotogramas por segundo.
- `pasos = true`: añade "Paso k de n" al título de cada fotograma.
- `pausa_final`: cuántas veces se repite el último fotograma (para que se vea
  el resultado antes de que el GIF vuelva a empezar).

    animar(sol.path, dibujar_puzzle)
    animar(1:length(explorados), k -> dibujar_rejilla(lab; explorados = explorados[1:k]); fps = 10)
"""
function animar(estados, dibujar; fps = 2, archivo = "animacion.gif", pasos = true,
                pausa_final = 3)
    animacion = Animation()
    n = length(estados)
    ultimo = nothing

    # Detalle técnico: mientras se generan los fotogramas le pedimos al motor
    # gráfico (GR) que no busque una ventana en la que dibujar. En algunos
    # equipos Windows esa búsqueda añade ~2.5 s a CADA fotograma con texto.
    # Al terminar se deja como estaba.
    previo = get(ENV, "GKSwstype", nothing)
    ENV["GKSwstype"] = "nul"
    try
        for (k, s) in enumerate(estados)
            ultimo = dibujar(s)
            if pasos
                _anteponer_titulo!(ultimo, "Paso $(k - 1) de $(n - 1)")
            end
            frame(animacion, ultimo)
        end
        for _ in 1:pausa_final
            frame(animacion, ultimo)
        end
    finally
        if previo === nothing
            delete!(ENV, "GKSwstype")
        else
            ENV["GKSwstype"] = previo
        end
    end
    return gif(animacion, archivo; fps)
end
