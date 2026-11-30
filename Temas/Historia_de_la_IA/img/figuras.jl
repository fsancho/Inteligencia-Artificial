#=
FIGURAS DEL TEMA "HISTORIA DE LA IA"
====================================

Genera las figuras propias del tema (Temas/Historia_de_la_IA/index.html). Son
esquemas sencillos dibujados con Plots y una animación hecha con las librerías
del libro (NN.jl para la red, Vis.jl para la frontera y la animación). Todo lo
aleatorio lleva semilla fija: el resultado es siempre el mismo.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda menos de un minuto):

    julia --project=. Temas/Historia_de_la_IA/img/figuras.jl

Escribe en esta misma carpeta (img/):

    test_turing.png            el juego de imitación: A (ordenador) y B (humano),
                               en salas separadas, y C (evaluador) que solo ve texto
    minimax_tres_en_raya.png   árbol minimax de un final de tres en raya: valor de
                               cada posición (+1 gana X, −1 gana O, 0 tablas)
    aprendizaje_frontera.gif   una red pequeña aprende a separar dos clases de
                               puntos: la frontera de decisión época a época
    red_neuronal.png           esquema de una red con capa de entrada, oculta y de
                               salida (imagen → ¿perro o gato?)

Las demás imágenes del tema son fotografías y grabados de Wikimedia Commons
(autor y licencia en img/creditos.json, en la raíz del libro).
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "NN.jl"))
using .NN
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))
using Plots, Random

const CARPETA = @__DIR__
guardar(p, nombre) = (savefig(p, joinpath(CARPETA, nombre)); println("  ", nombre))

println("Generando las figuras del tema en ", CARPETA)

# Rectángulo como forma de Plots
rectangulo(x1, y1, x2, y2) = Shape([x1, x2, x2, x1], [y1, y1, y2, y2])
circulo(cx, cy, r) = Shape(cx .+ r .* cos.(range(0, 2π, length = 50)),
                           cy .+ r .* sin.(range(0, 2π, length = 50)))
lienzo(xs, ys, tam) = plot(xlims = xs, ylims = ys, axis = false, ticks = false, grid = false,
                           legend = false, size = tam, aspect_ratio = :equal)

## ─── 1. El test de Turing ────────────────────────────────────────────────
p = lienzo((0, 10), (0, 8.4), (560, 470))
# Dos salas cerradas, separadas por una pared, con un terminal de texto cada una
for (x0, letra, quien) in ((0.5, "A", "ordenador"), (5.0, "B", "humano"))
    plot!(p, rectangulo(x0, 4.4, x0 + 4.5, 8.0), color = :honeydew, linecolor = :black, lw = 2)
    annotate!(p, x0 + 2.25, 7.55, text("$letra · $quien", 12, :black, :center))
end
# A: un chip; B: una persona
plot!(p, rectangulo(2.0, 5.3, 3.5, 6.8), color = :lightgreen, linecolor = :black, lw = 1.5)
for i in 0:1, j in 0:1
    plot!(p, rectangulo(2.25 + 0.65i, 5.55 + 0.65j, 2.6 + 0.65i, 5.9 + 0.65j), color = :seagreen,
          linecolor = :seagreen)
end
plot!(p, circulo(7.25, 6.5, 0.5), color = :lightgreen, linecolor = :black, lw = 1.5)
plot!(p, Shape([6.35, 8.15, 8.15, 6.35], [5.0, 5.0, 5.6, 5.6]), color = :lightgreen,
      linecolor = :black, lw = 1.5)
# C: el evaluador, fuera, que conversa por escrito con los dos
plot!(p, circulo(5.0, 1.7, 0.6), color = :lightyellow, linecolor = :black, lw = 1.5)
annotate!(p, 5.0, 1.7, text("?", 16, :black))
annotate!(p, 5.0, 0.6, text("C · evaluador", 12, :black))
for (x, msg) in ((2.75, "texto"), (7.25, "texto"))
    plot!(p, [x, 5.0 + (x < 5 ? -0.55 : 0.55)], [4.3, 2.2], arrow = arrow(:closed, :both, 0.3, 0.3),
          color = :gray30, lw = 1.5)
    annotate!(p, (x + 5.0) / 2 + (x < 5 ? -1.0 : 1.0), 3.0, text(msg, 10, :gray30))
end
annotate!(p, 5.0, 3.6, text("¿Cuál es\nla máquina?", 10, :black))
guardar(p, "test_turing.png")

## ─── 2. Árbol minimax de un final de tres en raya ────────────────────────
# Tablero = matriz 3×3 de caracteres (' ' = casilla libre). Juega X (MAX).
function ganador(t)
    lineas = [[(i, 1), (i, 2), (i, 3)] for i in 1:3]
    append!(lineas, [[(1, j), (2, j), (3, j)] for j in 1:3])
    push!(lineas, [(1, 1), (2, 2), (3, 3)], [(1, 3), (2, 2), (3, 1)])
    for l in lineas
        c = t[l[1]...]
        if c != ' ' && all(t[k...] == c for k in l)
            return c
        end
    end
    return ' '
end
terminal(t) = ganador(t) != ' ' || all(!=(' '), t)
utilidad(t) = ganador(t) == 'X' ? 1 : ganador(t) == 'O' ? -1 : 0
turno(t) = count(==('X'), t) == count(==('O'), t) ? 'X' : 'O'
function sucesores(t)
    terminal(t) && return Matrix{Char}[]
    hijos = Matrix{Char}[]
    for j in 1:3, i in 1:3                 # por columnas, como se leen en la figura
        if t[i, j] == ' '
            h = copy(t); h[i, j] = turno(t); push!(hijos, h)
        end
    end
    return hijos
end
# Minimax: MAX (X) se queda con el mayor valor de sus hijos, MIN (O) con el menor
minimax(t) = terminal(t) ? utilidad(t) :
             (turno(t) == 'X' ? maximum : minimum)(minimax.(sucesores(t)))

inicial = ['O' 'O' 'X';
           ' ' 'X' ' ';
           'O' 'X' ' ']

# Colocamos los nodos: las hojas, de izquierda a derecha; cada padre, centrado
nodos = []                                   # (tablero, x, nivel, índice del padre)
siguiente_x = Ref(0.0)
function colocar(t, nivel, padre)
    push!(nodos, (t, 0.0, nivel, padre))
    yo = length(nodos)
    hijos = sucesores(t)
    if isempty(hijos)
        x = siguiente_x[]; siguiente_x[] += 1.25
    else
        xs = [colocar(h, nivel + 1, yo) for h in hijos]
        x = (first(xs) + last(xs)) / 2
    end
    nodos[yo] = (t, x, nivel, padre)
    return x
end
colocar(inicial, 0, 0)

lado = 0.8                                   # lado de cada tablero
y_de(nivel) = -1.45 * nivel
p = plot(axis = false, ticks = false, grid = false, legend = false, aspect_ratio = :equal,
         size = (760, 640), xlims = (-0.8, siguiente_x[] - 0.3), ylims = (y_de(3) - 0.75, 0.75))
for (t, x, nivel, padre) in nodos             # aristas
    padre == 0 && continue
    (_, xp, np, _) = nodos[padre]
    plot!(p, [xp, x], [y_de(np) - lado / 2, y_de(nivel) + lado / 2], color = :gray40)
end
for (t, x, nivel, padre) in nodos             # tableros y valores
    y = y_de(nivel)
    x0, y0 = x - lado / 2, y + lado / 2      # esquina superior izquierda
    plot!(p, rectangulo(x0, y0 - lado, x0 + lado, y0), color = :white, linecolor = :white)
    for k in 1:2                              # las cuatro líneas del tablero
        plot!(p, [x0 + k * lado / 3, x0 + k * lado / 3], [y0, y0 - lado], color = :black)
        plot!(p, [x0, x0 + lado], [y0 - k * lado / 3, y0 - k * lado / 3], color = :black)
    end
    for i in 1:3, j in 1:3
        t[i, j] == ' ' && continue
        annotate!(p, x0 + (j - 0.5) * lado / 3, y0 - (i - 0.5) * lado / 3,
                  text(string(t[i, j]), 11, t[i, j] == 'X' ? :firebrick : :royalblue))
    end
    v = minimax(t)
    color = terminal(t) ? :darkorange : :black
    annotate!(p, x0 - 0.08, y0 + 0.06, text(v > 0 ? "+$v" : "$v", 11, color, :right))
end
(_, xr, _, _) = nodos[1]
annotate!(p, xr + 0.6, 0.25, text("Juega X (MAX)", 11, :black, :left))
annotate!(p, xr + 0.6, -0.05, text("en naranja, valor de las posiciones finales", 9, :darkorange, :left))
for (nivel, quien) in ((1, "juega O (MIN)"), (2, "juega X (MAX)"))
    annotate!(p, siguiente_x[] - 0.35, y_de(nivel) + 0.62, text(quien, 9, :gray30, :right))
end
guardar(p, "minimax_tres_en_raya.png")

## ─── 3. Una red aprende una frontera de decisión ─────────────────────────
# Dos clases de puntos en el plano, en forma de dos medias lunas entrelazadas,
# y una red 2 → 12 → 1. Cada fotograma: unas cuantas épocas más de entrenamiento.
Random.seed!(7)
n = 200
θ = π .* rand(n)
X = vcat(hcat(cos.(θ), sin.(θ)), hcat(1 .- cos.(θ), 0.5 .- sin.(θ)))
X .+= 0.15 .* randn(size(X))
y = vcat(fill(1, n), fill(0, n))

Random.seed!(3)
red = Network([Dense(2, 12, tanh_act), Dense(12, 1, sigmoid)]; cost = cross_entropy)
copias = [deepcopy(red)]
epocas = [0]
for bloque in 1:24
    fit!(red, X, y; epochs = 5, batch_size = 16, optimizer = Adam(eta = 0.01), verbose = false)
    push!(copias, deepcopy(red)); push!(epocas, 5 * bloque)
end

function dibujar_red_en(k)
    r = copias[k]
    p = dibujar_frontera(Xm -> predecir(r, Xm), X, y; resolucion = 70,
                         titulo = "Época $(epocas[k])", xlabel = "", ylabel = "")
    plot!(p, legend = false, size = (380, 340), markersize = 3)
    return p
end
animar(1:length(copias), dibujar_red_en; fps = 4, pasos = false,
       archivo = joinpath(CARPETA, "aprendizaje_frontera.gif"))
println("  aprendizaje_frontera.gif")

## ─── 4. Esquema de una red neuronal ──────────────────────────────────────
capas = [(1.5, 3, "capa de entrada"), (3.5, 4, "capa oculta"), (5.5, 2, "capa de salida")]
posiciones(x, k) = [(x, 2.0 + (k - 1) / 2 - (m - 1)) for m in 1:k]
p = lienzo((-0.3, 7.6), (0.0, 4.4), (640, 370))
for c in 1:length(capas)-1                    # conexiones entre capas consecutivas
    for (x1, y1) in posiciones(capas[c][1], capas[c][2]),
        (x2, y2) in posiciones(capas[c+1][1], capas[c+1][2])
        plot!(p, [x1, x2], [y1, y2], color = :mediumpurple, alpha = 0.6)
    end
end
for (x, k, nombre) in capas                   # neuronas y nombre de cada capa
    for (xn, yn) in posiciones(x, k)
        plot!(p, circulo(xn, yn, 0.32), color = :slateblue, linecolor = :black)
    end
    annotate!(p, x, 2.0 + (k - 1) / 2 + 0.75, text(nombre, 11, :black))
end
# Una imagen (de píxeles al azar) entra en la red; la salida dice "perro" o "gato"
Random.seed!(1)
pixeles = rand(6, 6)
for i in 1:6, j in 1:6
    g = 0.25 + 0.6 * pixeles[i, j]
    plot!(p, rectangulo(-0.2 + (j - 1) * 0.15, 2.45 - i * 0.15, -0.2 + j * 0.15, 2.45 - (i - 1) * 0.15),
          color = RGB(g, g, g), linecolor = RGB(g, g, g))
end
annotate!(p, 0.25, 1.35, text("imagen", 10, :black))
plot!(p, [0.75, 1.05], [2.0, 2.0], arrow = arrow(:closed, :head, 0.3, 0.3), color = :black)
for ((xn, yn), etiqueta) in zip(posiciones(5.5, 2), ["perro", "gato"])
    plot!(p, [5.85, 6.35], [yn, yn], arrow = arrow(:closed, :head, 0.3, 0.3), color = :black)
    annotate!(p, 6.45, yn, text(etiqueta, 11, :black, :left))
end
guardar(p, "red_neuronal.png")

println("Hecho.")
