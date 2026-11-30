#=
FIGURAS DE LOS TEMAS DE REDES NEURONALES
========================================

Genera las figuras y animaciones propias de las tres páginas de Redes Neuronales
(Temas/Redes_Feed_Forward/index.html, Temas/Redes_Convolucionales/index.html y Temas/Redes_Generativas/index.html) con las librerías
del libro: NN.jl (módulo NN, que incluye NN_Conv.jl y NN_Generativas.jl), Opt.jl
(descenso de gradiente y SGD), ML_Utils.jl (`cargar_mnist`) y Vis.jl
(`dibujar_imagenes`, `dibujar_puntos`, `dibujar_superficie`, `dibujar_curvas_nivel`,
`registrar_llamadas`, `animar`). Los esquemas (neuronas, capas, flechas) se dibujan
con Plots directamente. Todo lo aleatorio lleva semilla fija: el resultado es
siempre el mismo.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; todo junto tarda unos minutos,
casi todo en entrenar el autoencoder, el VAE y la GAN):

    julia --project=. Temas/Redes_Feed_Forward/img/figuras.jl

Para generar solo algunas secciones, se pasan sus nombres (los de la lista de
abajo, entre corchetes):

    julia --project=. Temas/Redes_Feed_Forward/img/figuras.jl esquemas convolucion

Escribe cada figura en la carpeta img/ de su capítulo (Redes_Feed_Forward, Redes_Convolucionales o
Redes_Generativas):

  [esquemas]  (index.html)
    red_capas.png             red con capa de entrada, tres ocultas y de salida
    neurona_pesos.gif         una neurona: al cambiar pesos y sesgo cambian z y a = σ(z)
    capa_matricial.png        una capa 4 → 3 como z = W x + b, a = σ(z)
    capa_matricial_lote.png   lo mismo con un lote de 4 ejemplos (uno por columna)
    red_composicion.png       red 3 → 4 → 4 → 1: matrices W⁽¹⁾, W⁽²⁾, W⁽³⁾ y su composición
  [activaciones]  (index.html)
    activaciones.png          funciones de activación habituales y sus derivadas
  [aproximacion]  (index.html, teorema de aproximación universal)
    escalones_coseno.png      dos funciones escalonadas que aproximan cosenos
    barras_3d.png             función constante a trozos sobre rectángulos (en 3D)
  [descenso]  (index.html)
    descenso_superficie.gif   bolas que bajan por el gradiente desde varios puntos
    gd_lote_minilote_sgd.gif  GD por lotes, por mini-lotes y estocástico (regresión lineal)
  [mnist]  (index.html)
    mnist_digitos.png         un dígito de MNIST de cada clase
    red_mnist.gif             red 784 → 16 → 16 → 10 entrenada, con sus activaciones
  [cnn]  (Temas/Redes_Convolucionales/index.html)
    cnn_esquema.png           arquitectura de una CNN: extracción de características + clasificación
    cnn_mnist_capas.png       la CNN de MNIST del tema, capa a capa, con sus tamaños
    bordes_sobel.png          Sobel Gx, Gy y magnitud del gradiente en una imagen
    filtro_bordes.png         un dígito antes y después de un filtro de bordes 3×3
    filtros_cnn_mnist.png     los 16 filtros de la primera capa, antes y después de entrenar
  [convolucion]  (Temas/Redes_Convolucionales/index.html)
    correlacion_1d.gif        un kernel 1D que se desliza sobre una señal
    correlacion_2d.gif        correlación cruzada 5×5 ⋆ 3×3 → 3×3, paso a paso
    relleno.gif               convolución con relleno (padding) de ceros
    paso1.gif, paso2.gif      la ventana 3×3 con paso (stride) 1 y 2
    paso1_relleno.gif         paso 1 con relleno 1: la salida conserva el tamaño
    varios_filtros.gif        tres filtros sobre la misma imagen → tres mapas apilados
    convolucion_rgb.gif       un filtro sobre una imagen RGB: un kernel por canal + sesgo
    max_pooling.png           max pooling 2×2 con paso 2
  [autoencoder]  (Temas/Redes_Generativas/index.html)
    autoencoder_esquema.png   encoder → código z (cuello de botella) → decoder
  [generativas]  (Temas/Redes_Generativas/index.html)
    espacio_latente.png      espacio de datos, variedad, codificador/decodificador y latente
    ae_frente_vae.png         autoencoder clásico frente a VAE (con dígitos reales)
    ae_latente_mnist.png      espacio latente 2D de un autoencoder entrenado con MNIST
    ae_latente_huecos.png     interpolar en línea recta en ese espacio: los huecos
    vae_latente_mnist.png     espacio latente 2D de un VAE y los dígitos que genera
    vae_interpolacion.gif     un dígito que se transforma en otro (interpolación en el VAE)
    gan_esquema.png           generador, discriminador, pérdidas y retropropagación
    gan_anillo.gif            una GAN aprende a dibujar un anillo
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const IALIB = joinpath(RAIZ_LIBRO, "Julia", "IALib")
include(joinpath(IALIB, "ML_Utils.jl"))     # cargar_mnist
include(joinpath(IALIB, "Vis.jl"))          # dibujar_*, registrar_llamadas, animar
include(joinpath(IALIB, "Opt.jl"))          # gradient_descent, sgd
include(joinpath(IALIB, "NN.jl"))           # redes neuronales (densas, convolucionales, generativas)
using .NN
using Random, Printf, Statistics, LinearAlgebra

# Cada capítulo de redes tiene su carpeta (desde el 20-11-2026): este fichero genera las figuras de los TRES y
# escribe cada una en la carpeta img/ de su capítulo (la de esta, Feed-Forward, salvo las de las listas de abajo)
const CARPETA = @__DIR__
const CARPETA_CNN = joinpath(RAIZ_LIBRO, "Temas", "Redes_Convolucionales", "img")
const CARPETA_GEN = joinpath(RAIZ_LIBRO, "Temas", "Redes_Generativas", "img")
const FIGURAS_CNN = ["cnn_esquema.png", "cnn_mnist_capas.png", "bordes_sobel.png", "filtro_bordes.png", "filtros_cnn_mnist.png",
                     "correlacion_1d.gif", "correlacion_2d.gif", "relleno.gif", "paso1.gif", "paso2.gif", "paso1_relleno.gif",
                     "varios_filtros.gif", "convolucion_rgb.gif", "max_pooling.png"]
const FIGURAS_GEN = ["autoencoder_esquema.png", "espacio_latente.png", "ae_frente_vae.png", "ae_latente_mnist.png",
                     "ae_latente_huecos.png", "vae_latente_mnist.png", "vae_interpolacion.gif", "gan_esquema.png",
                     "gan_anillo.gif", "difusion_mnist.png"]
carpeta_de(nombre) = nombre in FIGURAS_CNN ? CARPETA_CNN : nombre in FIGURAS_GEN ? CARPETA_GEN : CARPETA
const MODELOS = joinpath(RAIZ_LIBRO, "Julia", "Practicas", "modelos")

# Secciones pedidas en la línea de órdenes (ninguna = todas)
hacer(seccion) = isempty(ARGS) || seccion in ARGS

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre; dpi = 150)
    plot!(p, dpi = dpi)
    ruta = joinpath(carpeta_de(nombre), nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta, " (", round(filesize(ruta) / 1024, digits = 1), " KB)")
end

# Guarda una animación (los GIF, con la resolución de pantalla, para que pesen poco)
function guardar_gif(estados, dibujar, nombre; fps = 4, pausa_final = 4)
    ruta = joinpath(carpeta_de(nombre), nombre)
    animar(estados, dibujar; fps = fps, archivo = ruta, pasos = false, pausa_final = pausa_final)
    println("Escrita: ", ruta, " (", round(filesize(ruta) / 1024, digits = 1), " KB)")
end

# Ejecuta algo sin sus mensajes por pantalla ("Época 10...")
callado(f) = redirect_stdout(f, devnull)

# Número con coma decimal
coma(x; d = 2) = replace(@sprintf("%.*f", d, x), "." => ",")

# Números como subíndices y superíndices (x₁, a⁽²⁾)
subindice(n) = join('₀' + d for d in reverse(digits(n)))
superindice(n) = join(("⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹")[d+1] for d in reverse(digits(n)))

# Un dígito de MNIST (fila de X) como matriz 28×28 (fila 1 arriba)
como_imagen(fila) = permutedims(reshape(fila, 28, 28))


#============================================================================
PIEZAS PARA DIBUJAR ESQUEMAS
Un "lienzo" es un plot sin ejes en el que se dibuja con coordenadas propias.
============================================================================#

lienzo(xlims, ylims; size = (800, 500)) =
    plot(xlims = xlims, ylims = ylims, framestyle = :none, legend = false, grid = false,
         aspect_ratio = :equal, size = size, background_color = :white)

function circulo!(p, x, y, r; relleno = :white, borde = :black, ancho = 1.5, alfa = 1.0)
    t = range(0, 2π, length = 50)
    plot!(p, Shape(x .+ r .* cos.(t), y .+ r .* sin.(t)), fillcolor = relleno, fillalpha = alfa,
          linecolor = borde, linewidth = ancho, label = "")
end

function rectangulo!(p, x, y, w, h; relleno = :white, borde = :black, ancho = 1.5, alfa = 1.0,
                     estilo = :solid)
    plot!(p, Shape([x, x + w, x + w, x], [y, y, y + h, y + h]), fillcolor = relleno, fillalpha = alfa,
          linecolor = borde, linewidth = ancho, linestyle = estilo, label = "")
end

# Rectángulo con las esquinas redondeadas (cajas de los esquemas)
function caja!(p, x, y, w, h; relleno = :white, borde = :black, ancho = 1.5, r = 0.15 * min(w, h),
               texto = "", tam = 11, color_texto = :black)
    t = range(0, π / 2, length = 8)
    xs = vcat(x + w - r .+ r .* cos.(t), x + r .+ r .* cos.(t .+ π / 2),
              x + r .+ r .* cos.(t .+ π), x + w - r .+ r .* cos.(t .+ 3π / 2))
    ys = vcat(y + h - r .+ r .* sin.(t), y + h - r .+ r .* sin.(t .+ π / 2),
              y + r .+ r .* sin.(t .+ π), y + r .+ r .* sin.(t .+ 3π / 2))
    plot!(p, Shape(xs, ys), fillcolor = relleno, linecolor = borde, linewidth = ancho, label = "")
    texto == "" || texto!(p, x + w / 2, y + h / 2, texto; tam = tam, color = color_texto)
end

texto!(p, x, y, s; tam = 11, color = :black, alineacion = :center, giro = 0) =
    annotate!(p, x, y, text(s, tam, color, alineacion, rotation = giro))

# Flecha de (x1, y1) a (x2, y2)
flecha!(p, x1, y1, x2, y2; color = :black, ancho = 1.5, estilo = :solid) =
    plot!(p, [x1, x2], [y1, y2], arrow = arrow(:closed, :head, 0.6, 0.35), color = color,
          linewidth = ancho, linestyle = estilo, label = "")

linea!(p, xs, ys; color = :black, ancho = 1.5, estilo = :solid, alfa = 1.0) =
    plot!(p, xs, ys, color = color, linewidth = ancho, linestyle = estilo, alpha = alfa, label = "")

# Segmento entre dos círculos de radio r (sin entrar en ellos), con o sin punta
function conectar!(p, x1, y1, x2, y2, r; punta = false, color = :black, ancho = 1.0, alfa = 1.0)
    d = hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / d, (y2 - y1) / d
    xa, ya, xb, yb = x1 + r * ux, y1 + r * uy, x2 - r * ux, y2 - r * uy
    if punta
        plot!(p, [xa, xb], [ya, yb], arrow = arrow(:closed, :head, 0.4, 0.25), color = color,
              linewidth = ancho, alpha = alfa, label = "")
    else
        linea!(p, [xa, xb], [ya, yb]; color = color, ancho = ancho, alfa = alfa)
    end
end

# Corchetes de una matriz que ocupa [x1, x2] × [y1, y2]
function corchetes!(p, x1, x2, y1, y2; s = 0.12, color = :black, ancho = 1.5)
    linea!(p, [x1 + s, x1, x1, x1 + s], [y1, y1, y2, y2]; color = color, ancho = ancho)
    linea!(p, [x2 - s, x2, x2, x2 - s], [y1, y1, y2, y2]; color = color, ancho = ancho)
end

# Matriz de textos (filas de arriba abajo) con corchetes; devuelve el x del borde derecho
function matriz_texto!(p, M, x0, yc; dx = 0.75, dy = 0.55, tam = 12, colores = nothing)
    f, c = size(M)
    alto = f * dy
    for i in 1:f, j in 1:c
        col = colores === nothing ? :black : colores[i, j]
        texto!(p, x0 + (j - 0.5) * dx, yc + alto / 2 - (i - 0.5) * dy, M[i, j]; tam = tam, color = col)
    end
    corchetes!(p, x0, x0 + c * dx, yc - alto / 2 - 0.05, yc + alto / 2 + 0.05)
    return x0 + c * dx
end

# Rejilla de casillas con números (convoluciones): esquina superior izquierda en (x0, y0),
# casilla i, j en la fila i (de arriba abajo) y columna j. `colores[i, j]` = relleno.
function rejilla!(p, x0, y0, valores, colores; lado = 1.0, tam = 10, borde = :black,
                  ancho = 1.0, mostrar = trues(size(colores)), estilo = :solid, color_texto = :black)
    f, c = size(colores)
    for i in 1:f, j in 1:c
        x, y = x0 + (j - 1) * lado, y0 - i * lado
        rectangulo!(p, x, y, lado, lado; relleno = colores[i, j], borde = borde, ancho = ancho,
                    estilo = estilo)
        if valores !== nothing && mostrar[i, j]
            v = valores[i, j]
            s = v isa AbstractString ? v : (isinteger(v) ? string(Int(v)) : coma(v; d = 1))
            texto!(p, x + lado / 2, y + lado / 2, s; tam = tam, color = color_texto)
        end
    end
end


#============================================================================
1. ESQUEMAS DE REDES (index.html)
============================================================================#

const AZUL_NODO = RGB(0.30, 0.36, 0.70)
const ROJO_NODO = RGB(0.90, 0.30, 0.30)
const COLORES_FILAS = [RGB(0.45, 0.60, 0.85), RGB(0.45, 0.72, 0.40), RGB(0.93, 0.55, 0.30)]

if hacer("esquemas")

    ## 1.1 Red en capas -------------------------------------------------------
    # Entre la entrada y la salida (nodos azules) hay tres capas ocultas (rojos);
    # solo se dibujan algunas conexiones, como en el texto.
    tamaños = [5, 13, 9, 5, 3]
    xs_capa = [0.0, 3.0, 6.0, 9.0, 12.0]
    paso = 0.9
    alturas_capa(n) = [(n + 1) / 2 - k for k in 1:n] .* paso
    p = lienzo((-1.5, 13.5), (-7.0, 7.6); size = (700, 720))
    for (l, n) in enumerate(tamaños)
        y = alturas_capa(n)
        rectangulo!(p, xs_capa[l] - 0.75, minimum(y) - 0.7, 1.5, maximum(y) - minimum(y) + 1.4;
                    relleno = :gray88, borde = :gray80, ancho = 1)
        texto!(p, xs_capa[l], minimum(y) - 1.2, "vector"; tam = 10, color = :gray30)
    end
    r = 0.22
    for l in 1:4
        y1, y2 = alturas_capa(tamaños[l]), alturas_capa(tamaños[l+1])
        origenes = l < 4 ? [cld(tamaños[l], 2)] : 1:tamaños[l]          # el nodo central (o todos)
        for i in origenes, j in eachindex(y2)
            conectar!(p, xs_capa[l], y1[i], xs_capa[l+1], y2[j], r; punta = l < 4, ancho = 0.8)
        end
    end
    for (l, n) in enumerate(tamaños)
        color = l in (1, length(tamaños)) ? AZUL_NODO : ROJO_NODO
        for y in alturas_capa(n)
            circulo!(p, xs_capa[l], y, r; relleno = color, borde = color)
        end
    end
    rotulos = ["Capa de\nentrada", "Capa\noculta 1", "Capa\noculta 2", "Capa\noculta 3", "Capa de\nsalida"]
    for l in eachindex(tamaños)
        texto!(p, xs_capa[l], 7.0, rotulos[l]; tam = 11)
    end
    guardar(p, "red_capas.png")

    ## 1.2 Una neurona: entradas, pesos, suma, sesgo y activación (animada) ----
    # Las entradas son fijas; los pesos y el sesgo cambian poco a poco y se ve
    # cómo cambian la preactivación z = Σ wᵢxᵢ + b y la activación a = σ(z).
    entradas = [1.0, 0.5, -1.0]
    σ(t) = 1 / (1 + exp(-t))
    function dibujar_neurona(t)
        w = [1.2 * sin(t), 0.8 + 0.9 * cos(1.3t), -0.6 + 0.8 * sin(0.7t + 1)]
        b = 0.8 * cos(0.9t)
        z = sum(w .* entradas) + b
        a = σ(z)
        p = lienzo((-0.6, 12.6), (-3.6, 4.2); size = (760, 470))
        ye = [2.4, 0.4, -1.6]
        xs_sum, ys_sum = 5.5, 0.4
        for k in 1:3
            col = w[k] ≥ 0 ? :royalblue : :crimson
            linea!(p, [0.5, xs_sum - 0.75], [ye[k], ys_sum + 0.25 * (2 - k)]; color = col,
                   ancho = 0.5 + 3 * abs(w[k]))
            circulo!(p, 0, ye[k], 0.5; relleno = :gray92)
            texto!(p, 0, ye[k], coma(entradas[k]; d = 1); tam = 10)
            texto!(p, -0.05, ye[k] + 0.85, "x" * ('₀' + k); tam = 11)
            xm, ym = 2.4, ye[k] + (ys_sum - ye[k]) * (1.9 / (xs_sum - 0.5)) + 0.35
            texto!(p, xm, ym, "w" * ('₀' + k) * " = " * coma(w[k]); tam = 10, color = col)
        end
        # Sesgo
        linea!(p, [xs_sum, xs_sum], [-2.4, ys_sum - 0.75]; color = :gray30, ancho = 1.5)
        circulo!(p, xs_sum, -2.7, 0.45; relleno = :gray92)
        texto!(p, xs_sum, -2.7, "1"; tam = 10)
        texto!(p, xs_sum + 0.65, -1.75, "b = " * coma(b); tam = 10, color = :gray20, alineacion = :left)
        # Suma ponderada
        circulo!(p, xs_sum, ys_sum, 0.75; relleno = :lightyellow)
        texto!(p, xs_sum, ys_sum + 0.05, "Σ"; tam = 18)
        texto!(p, xs_sum, 2.1, "z = Σ wᵢxᵢ + b"; tam = 11)
        texto!(p, xs_sum, 1.55, "z = " * coma(z); tam = 11, color = :darkorange3)
        # Activación: una sigmoide pequeña con el punto (z, σ(z))
        cx, cy, rad = 8.6, ys_sum, 1.1
        flecha!(p, xs_sum + 0.75, ys_sum, cx - rad, cy)
        circulo!(p, cx, cy, rad; relleno = :white)
        zz = range(-6, 6, length = 60)
        escala(zv, av) = (cx + zv / 6 * 0.85rad, cy - 0.7rad + av * 1.4 * 0.7rad)
        pts = escala.(zz, σ.(zz))
        linea!(p, [cx - 0.85rad, cx + 0.85rad], [cy, cy]; color = :gray60, ancho = 0.8)
        linea!(p, first.(pts), last.(pts); color = :black, ancho = 2)
        zc = clamp(z, -6, 6)
        xp, yp = escala(zc, σ(zc))
        scatter!(p, [xp], [yp], color = :darkorange, markersize = 7, markerstrokecolor = :black, label = "")
        texto!(p, cx, 2.1, "a = σ(z)"; tam = 11)
        # Salida
        flecha!(p, cx + rad, cy, 11.4, cy)
        texto!(p, 11.6, cy + 0.6, "a = " * coma(a); tam = 11, color = :darkorange3)
        texto!(p, 0, 3.75, "entradas"; tam = 11, color = :gray30)
        texto!(p, 2.6, 3.75, "pesos"; tam = 11, color = :gray30)
        texto!(p, 11.6, cy - 0.6, "salida"; tam = 11, color = :gray30)
        return p
    end
    guardar_gif(range(0, 2π * 1.0, length = 49)[1:48] .* 2, dibujar_neurona, "neurona_pesos.gif";
                fps = 6, pausa_final = 0)

    ## 1.3 Una capa como producto de matrices ---------------------------------
    # Red 4 → 3 con las aristas de cada neurona de salida de un color, y la misma
    # cuenta escrita como z = W x + b, a = σ(z): la fila i de W son los pesos que
    # llegan a la neurona i (del color de sus aristas).
    function red_4_3!(p, x0)
        yx = [3.0, 1.0, -1.0, -3.0]
        ya = [2.2, 0.0, -2.2]
        for i in 1:3, j in 1:4
            conectar!(p, x0, yx[j], x0 + 3.5, ya[i], 0.6; color = COLORES_FILAS[i], ancho = 1.5)
        end
        for j in 1:4
            circulo!(p, x0, yx[j], 0.6; relleno = :gray65, borde = :gray65)
            texto!(p, x0, yx[j], "x" * ('₀' + j); tam = 13, color = :white)
        end
        for i in 1:3
            circulo!(p, x0 + 3.5, ya[i], 0.6; relleno = COLORES_FILAS[i], borde = COLORES_FILAS[i])
            texto!(p, x0 + 3.5, ya[i], "a" * ('₀' + i); tam = 13, color = :white)
        end
    end
    function capa_matricial(; lote = false)
        p = lienzo((-1, lote ? 31.5 : 23.5), (-4.2, 4.6); size = (lote ? 1420 : 1080, 400))
        red_4_3!(p, 0.0)
        sub = ['₁', '₂', '₃', '₄']
        W = ["w" * sub[i] * sub[j] for i in 1:3, j in 1:4]
        CW = [COLORES_FILAS[i] for i in 1:3, j in 1:4]
        x = 5.3
        x = matriz_texto!(p, W, x, 0.0; dx = 0.95, colores = CW)
        if lote
            X = ["x" * sub[j] * "[" * string(e) * "]" for j in 1:4, e in 1:4]
            for e in 1:4
                texto!(p, x + 0.15 + (e - 0.5) * 1.45, 1.75, "ej. $e"; tam = 9, color = :gray35)
            end
            x = matriz_texto!(p, X, x + 0.15, 0.0; dx = 1.45)
        else
            x = matriz_texto!(p, reshape(["x" * sub[j] for j in 1:4], 4, 1), x + 0.15, 0.0)
        end
        texto!(p, x + 0.35, 0.0, "+"; tam = 16)
        x = matriz_texto!(p, reshape(["b" * sub[i] for i in 1:3], 3, 1), x + 0.7, 0.0;
                          colores = reshape(COLORES_FILAS, 3, 1))
        texto!(p, x + 0.35, 0.0, "="; tam = 16)
        n = lote ? 4 : 1
        Z = [lote ? "z" * sub[i] * "[" * string(e) * "]" : "z" * sub[i] for i in 1:3, e in 1:n]
        x = matriz_texto!(p, Z, x + 0.7, 0.0; dx = lote ? 1.45 : 0.75,
                          colores = [COLORES_FILAS[i] for i in 1:3, e in 1:n])
        flecha!(p, x + 0.25, 0.0, x + 1.55, 0.0)
        texto!(p, x + 0.9, 0.45, "σ"; tam = 14)
        A = [lote ? "a" * sub[i] * "[" * string(e) * "]" : "a" * sub[i] for i in 1:3, e in 1:n]
        x = matriz_texto!(p, A, x + 1.8, 0.0; dx = lote ? 1.45 : 0.75,
                          colores = [COLORES_FILAS[i] for i in 1:3, e in 1:n])
        if lote
            texto!(p, 16.5, -3.0, "Z = W X + b,   A = σ(Z):   cada columna de X es un ejemplo y la misma columna de A, su salida";
                   tam = 11, color = :gray25)
        else
            texto!(p, 14.0, -2.5, "z₁ = w₁₁x₁ + w₁₂x₂ + w₁₃x₃ + w₁₄x₄ + b₁"; tam = 12, color = COLORES_FILAS[1])
            texto!(p, 14.0, -3.5, "z = W x + b,    a = σ(z)"; tam = 12, color = :gray25)
        end
        return p
    end
    guardar(capa_matricial(), "capa_matricial.png")
    guardar(capa_matricial(lote = true), "capa_matricial_lote.png")

    ## 1.4 Varias capas: composición -----------------------------------------
    tamaños = [3, 4, 4, 1]
    xs_capa = [0.0, 3.0, 6.0, 9.0]
    colores_W = [:royalblue, :crimson, :green4]
    p = lienzo((-1.8, 11.0), (-6.4, 5.0); size = (640, 620))
    yy(n) = [(n + 1) / 2 - k for k in 1:n] .* 1.6
    for l in 1:3, i in yy(tamaños[l]), j in yy(tamaños[l+1])
        conectar!(p, xs_capa[l], i, xs_capa[l+1], j, 0.55; color = colores_W[l], ancho = 1.2, alfa = 0.8)
    end
    for (l, n) in enumerate(tamaños)
        color = l == 1 ? :deepskyblue : (l == 4 ? :orangered : :gray60)
        for y in yy(n)
            circulo!(p, xs_capa[l], y, 0.55; relleno = color, borde = color)
        end
    end
    rot = ["entrada\nx", "oculta 1\na⁽¹⁾", "oculta 2\na⁽²⁾", "salida\nŷ = a⁽³⁾"]
    for l in 1:4
        texto!(p, xs_capa[l], 4.2, rot[l]; tam = 11)
    end
    dims = ["W⁽¹⁾  (4×3)", "W⁽²⁾  (4×4)", "W⁽³⁾  (1×4)"]
    for l in 1:3
        texto!(p, (xs_capa[l] + xs_capa[l+1]) / 2, -3.9, dims[l]; tam = 13, color = colores_W[l])
    end
    texto!(p, 4.5, -5.6, "ŷ = σ( W⁽³⁾ σ( W⁽²⁾ σ( W⁽¹⁾ x + b⁽¹⁾ ) + b⁽²⁾ ) + b⁽³⁾ )"; tam = 13)
    guardar(p, "red_composicion.png")
end


#============================================================================
2. FUNCIONES DE ACTIVACIÓN (index.html)
============================================================================#

if hacer("activaciones")
    σf(x) = 1 / (1 + exp(-x))
    activaciones = [
        ("Identidad: x", x -> x, x -> 1.0),
        ("Escalón: 0 si x < 0, 1 si x ≥ 0", x -> x ≥ 0 ? 1.0 : 0.0, x -> 0.0),
        ("Sigmoide: 1 / (1 + e⁻ˣ)", σf, x -> σf(x) * (1 - σf(x))),
        ("Tangente hiperbólica: tanh x", tanh, x -> 1 - tanh(x)^2),
        ("ReLU: max(0, x)", x -> max(0.0, x), x -> x > 0 ? 1.0 : 0.0),
        ("Leaky ReLU: x si x ≥ 0, αx si x < 0", x -> x ≥ 0 ? x : 0.1x, x -> x ≥ 0 ? 1.0 : 0.1),
        ("ELU: x si x > 0, α(eˣ - 1) si no", x -> x > 0 ? x : exp(x) - 1, x -> x > 0 ? 1.0 : exp(x)),
        ("Softplus: ln(1 + eˣ)", x -> log1p(exp(x)), σf),
        ("SiLU (swish): x·σ(x)", x -> x * σf(x), x -> σf(x) + x * σf(x) * (1 - σf(x))),
    ]
    xs = range(-4, 4, length = 401)
    paneles = []
    for (k, (nombre, f, df)) in enumerate(activaciones)
        q = plot(xs, f.(xs), color = :royalblue, linewidth = 2.5, label = k == 1 ? "f(x)" : "",
                 title = nombre, titlefontsize = 10, ylims = (-1.6, 4.2), xlims = (-4, 4),
                 framestyle = :zerolines, grid = true, gridalpha = 0.2, tickfontsize = 7,
                 legend = k == 1 ? :topleft : false)
        # Las discontinuidades (escalón) se dibujan sin la línea vertical
        dfs = df.(xs)
        plot!(q, xs, dfs, color = :darkorange, linewidth = 2, linestyle = :dash,
              label = k == 1 ? "derivada f′(x)" : "")
        push!(paneles, q)
    end
    p = plot(paneles..., layout = (3, 3), size = (950, 800), left_margin = 2Plots.mm)
    guardar(p, "activaciones.png")
end


#============================================================================
3. APROXIMACIÓN UNIVERSAL: FUNCIONES ESCALONADAS (index.html)
============================================================================#

if hacer("aproximacion")
    ## 3.1 Dos funciones escalonadas que aproximan cosenos
    n = 50
    xs = 1:n
    f1(x) = 0.5 * cos(2π * (x - 26) / 24)
    f2(x) = 2.0 * cos(2π * (x - 26) / 24)
    xx = range(1, n, length = 400)
    p = plot(xx, f2.(xx), color = :darkorange, alpha = 0.35, linewidth = 1.5, label = "",
             size = (620, 440), framestyle = :box, xlabel = "x", legend = false,
             grid = true, gridalpha = 0.2)
    plot!(p, xx, f1.(xx), color = :royalblue, alpha = 0.35, linewidth = 1.5, label = "")
    plot!(p, vcat(xs, n + 1), vcat(f2.(xs), f2(n)), seriestype = :steppost, color = :darkorange,
          linewidth = 2, label = "")
    plot!(p, vcat(xs, n + 1), vcat(f1.(xs), f1(n)), seriestype = :steppost, color = :royalblue,
          linewidth = 2, label = "")
    plot!(p, xlims = (0, 51), ylims = (-2.2, 2.2))
    guardar(p, "escalones_coseno.png")

    ## 3.2 Función constante a trozos sobre rectángulos (barras en 3D)
    # Se aproxima f(x₁, x₂) = 30·exp(-(x₁² + x₂²)/2) por su valor en el centro de cada
    # rectángulo de una rejilla 9×9. Para que las paredes de las barras salgan
    # verticales, cada borde de la rejilla aparece dos veces (a ambos lados).
    f(x, y) = 30 * exp(-(x^2 + y^2) / 2)
    bordes = range(-3, 3, length = 10)
    ε = 1e-3
    coords = sort(vcat(bordes .- ε, bordes .+ ε))[2:end-1]
    centro(t) = begin
        k = clamp(searchsortedlast(bordes, t), 1, length(bordes) - 1)
        (bordes[k] + bordes[k+1]) / 2
    end
    Z = [f(centro(x), centro(y)) for y in coords, x in coords]
    p = surface(coords, coords, Z, color = :Blues, colorbar = false, linewidth = 0.3,
                camera = (35, 30), size = (560, 440), xlabel = "x₁", ylabel = "x₂", zlabel = "",
                framestyle = :box, fillalpha = 0.95)
    guardar(p, "barras_3d.png")
end



#============================================================================
4. DESCENSO POR GRADIENTE (index.html)
============================================================================#

# Gradiente numérico (diferencias centradas): basta para estas funciones de dos variables
function gradiente_numerico(f)
    h = 1e-5
    return θ -> [(f(θ .+ h .* e) - f(θ .- h .* e)) / (2h) for e in ([1.0, 0.0], [0.0, 1.0])]
end

if hacer("descenso")
    ## 4.1 Varias bolas que bajan por el gradiente ---------------------------
    # Un paisaje con un mínimo profundo y otro menos profundo: según dónde empiece,
    # el descenso por gradiente acaba en uno u otro.
    paisaje(x, y) = -1.6 * exp(-((x + 1.0)^2 + (y + 0.3)^2) / 0.6) -
                    0.9 * exp(-((x - 1.1)^2 + (y - 0.6)^2) / 0.5) + 0.12 * (x^2 + y^2)
    paisaje(θ) = paisaje(θ[1], θ[2])
    ∇paisaje = gradiente_numerico(paisaje)
    inicios = [[-2.2, 1.8], [0.2, 2.2], [2.3, 1.9], [2.2, -1.6], [-0.4, -2.1]]
    trayectorias = []
    for θ0 in inicios
        grad_espia, visitados = registrar_llamadas(∇paisaje)
        callado(() -> gradient_descent(paisaje, grad_espia, θ0; η = 0.12, max_iter = 40, tol = 1e-4))
        push!(trayectorias, [copy(θ) for θ in visitados])
    end
    n_pasos = maximum(length, trayectorias)
    function dibujar_bolas(k)
        tr = ["desde (" * coma(t[1][1]; d = 1) * "; " * coma(t[1][2]; d = 1) * ")" => t[1:min(k, length(t))]
              for t in trayectorias]
        p = dibujar_superficie(paisaje, -2.5:0.1:2.5, -2.5:0.1:2.5; trayectorias = tr,
                               titulo = "Descenso por gradiente (η = 0,12): paso $(k - 1)",
                               xlabel = "p₁", ylabel = "p₂", zlabel = "C", camara = (35, 40))
        plot!(p, legend = false, size = (620, 480))
        return p
    end
    guardar_gif(1:n_pasos, dibujar_bolas, "descenso_superficie.gif"; fps = 5)

    ## 4.2 Por lotes, por mini-lotes y estocástico --------------------------
    # Regresión lineal y ≈ w x + b con 60 datos. La pérdida (error cuadrático medio)
    # es un "cuenco" en el plano (w, b). Los tres métodos dan el mismo número de
    # pasos; en cada paso, el gradiente se calcula con 60, con 10 o con 1 ejemplo.
    Random.seed!(7)
    n = 60
    xs = 3 .* rand(n) .- 1
    ys = 2 .* xs .+ 1 .+ 0.4 .* randn(n)
    perdida_lote(θ, idx) = sum((θ[1] * xs[i] + θ[2] - ys[i])^2 for i in idx) / (2length(idx))
    grad_lote(θ, idx) = [sum((θ[1] * xs[i] + θ[2] - ys[i]) * xs[i] for i in idx),
                         sum((θ[1] * xs[i] + θ[2] - ys[i]) for i in idx)] ./ length(idx)
    perdida_total(w, b) = perdida_lote([w, b], 1:n)
    θ0 = [-1.0, 3.5]
    n_pasos = 40
    metodos = [("Por lotes: 60 ejemplos por paso", n), ("Por mini-lotes: 10 ejemplos por paso", 10),
               ("Estocástico: 1 ejemplo por paso", 1)]
    caminos = []
    for (_, tam) in metodos
        Random.seed!(1)
        pasos = Vector{Vector{Float64}}()
        # Se guarda θ en cada actualización (no en la evaluación de fin de época con todos los datos)
        function grad_registrado(θ, idx)
            if tam == n ? (isempty(pasos) || θ != pasos[end]) : length(idx) != n
                push!(pasos, copy(θ))
            end
            return grad_lote(θ, idx)
        end
        epocas = cld(n_pasos * tam, n) + 1
        callado(() -> sgd(perdida_lote, grad_registrado, θ0, (xs, ys); η = 0.3, batch_size = tam,
                          epochs = epocas, tol = 0.0, verbose = false))
        push!(caminos, pasos[1:n_pasos+1])
    end
    function dibujar_tres(k)
        paneles = [dibujar_curvas_nivel(perdida_total, -1.5:0.05:4.0, -1.0:0.05:4.0;
                                        trayectorias = [nombre => caminos[m][1:k]], niveles = 25,
                                        titulo = nombre, xlabel = "w", ylabel = "b")
                   for (m, (nombre, _)) in enumerate(metodos)]
        for q in paneles
            plot!(q, legend = false, titlefontsize = 10)
        end
        return plot!(juntar(paneles...; titulo = "Paso $(k - 1) de $n_pasos"), size = (1200, 430),
                     left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
    end
    guardar_gif(1:n_pasos+1, dibujar_tres, "gd_lote_minilote_sgd.gif"; fps = 4)
end


#============================================================================
5. MNIST (index.html)
============================================================================#

# Dibuja una imagen (matriz, fila 1 arriba) en el rectángulo [x0, x0 + ancho] × [y0, y0 + alto]
function imagen_en!(p, M, x0, y0, ancho, alto; color = cgrad(:grays, rev = true), limites = (0, 1))
    f, c = size(M)
    xr = range(x0 + ancho / (2c), x0 + ancho - ancho / (2c), length = c)
    yr = range(y0 + alto / (2f), y0 + alto - alto / (2f), length = f)
    heatmap!(p, xr, yr, M[end:-1:1, :], color = color, colorbar = false, clims = limites)
    rectangulo!(p, x0, y0, ancho, alto; relleno = nothing, borde = :gray40, ancho = 1, alfa = 0)
end

if hacer("mnist")
    X_mnist, y_mnist = cargar_mnist()
    ## 5.1 Un dígito de cada clase
    primeros = [findfirst(==(d), y_mnist) for d in 0:9]
    p = dibujar_imagenes([como_imagen(X_mnist[i, :]) for i in primeros]; columnas = 5,
                         color = cgrad(:Blues))
    plot!(p, size = (750, 320))
    guardar(p, "mnist_digitos.png")

    ## 5.2 Una red 784 → 16 → 16 → 10 entrenada, con sus activaciones
    Random.seed!(3)
    X_tr, y_tr = X_mnist[1:8000, :], y_mnist[1:8000]
    red = Network([784, 16, 16, 10], [sigmoid, sigmoid, softmax_act])
    callado(() -> fit!(red, X_tr, onehot(y_tr, 0:9); epochs = 15, batch_size = 32,
                       optimizer = Adam(eta = 0.003)))
    X_te, y_te = X_mnist[9001:end, :], y_mnist[9001:end]
    println("Acierto de la red 784-16-16-10 en test: ",
            round(mean(clasificar(red, X_te; clases = 0:9) .== y_te), digits = 3))
    activaciones_capa(x, l) = vec(forward!(red, NN.a_columnas(reshape(x, 1, :)), 1:l))
    # La entrada se representa con 16 nodos (de 784) y unos puntos suspensivos
    relleno_activacion(v) = RGB(1 - 0.85v, 1 - 0.75v, 1 - 0.35v)
    function dibujar_red_mnist(i)
        x = X_te[i, :]
        a1, a2, a3 = activaciones_capa(x, 1), activaciones_capa(x, 2), activaciones_capa(x, 3)
        p = lienzo((-4.6, 13.2), (-0.8, 10.6); size = (760, 460))
        imagen_en!(p, como_imagen(x), -4.4, 6.6, 3.2, 3.2)
        texto!(p, -2.8, 6.1, "entrada"; tam = 10, color = :gray30)
        xs_capa = [1.6, 5.0, 8.4, 11.2]
        ys_ent = vcat(range(10.0, 5.6, length = 8), range(4.0, -0.4, length = 8))
        ys_oc = range(9.6, 0.0, length = 16)
        ys_sal = range(8.6, 1.0, length = 10)
        r = 0.22
        for (l, ya, yb, alfa) in ((1, ys_ent, ys_oc, 0.15), (2, ys_oc, ys_oc, 0.2), (3, ys_oc, ys_sal, 0.25))
            for y1 in ya, y2 in yb
                linea!(p, [xs_capa[l] + r, xs_capa[l+1] - r], [y1, y2]; color = :gray50, ancho = 0.4, alfa = alfa)
            end
        end
        # Entrada: 16 de los 784 píxeles del dígito (de dos filas centrales), como muestra
        muestra = vcat(x[[28 * 13 + c for c in 6:2:20]], x[[28 * 19 + c for c in 6:2:20]])
        for (k, y) in enumerate(ys_ent)
            circulo!(p, xs_capa[1], y, r; relleno = relleno_activacion(muestra[k]), borde = :gray30, ancho = 1)
        end
        texto!(p, xs_capa[1], 4.8, "⋮"; tam = 14)
        texto!(p, xs_capa[1] - 0.6, 4.8, "784"; tam = 11, alineacion = :right)
        for (l, a) in ((2, a1), (3, a2))
            for (k, y) in enumerate(ys_oc)
                circulo!(p, xs_capa[l], y, r; relleno = relleno_activacion(a[k]), borde = :gray30, ancho = 1)
            end
        end
        pred = argmax(a3) - 1
        for (k, y) in enumerate(ys_sal)
            circulo!(p, xs_capa[4], y, r; relleno = relleno_activacion(a3[k]),
                     borde = k - 1 == pred ? :darkorange : :gray30, ancho = k - 1 == pred ? 2.5 : 1)
            texto!(p, xs_capa[4] + 0.5, y, string(k - 1); tam = 10, alineacion = :left,
                   color = k - 1 == pred ? :darkorange3 : :black)
        end
        texto!(p, xs_capa[1], 10.5, "entrada (784)"; tam = 10, color = :gray30)
        texto!(p, xs_capa[2], 10.3, "oculta (16)"; tam = 10, color = :gray30)
        texto!(p, xs_capa[3], 10.3, "oculta (16)"; tam = 10, color = :gray30)
        texto!(p, xs_capa[4] + 0.2, 10.3, "salida (10)"; tam = 10, color = :gray30)
        texto!(p, -2.8, 2.2, "la red dice: $pred"; tam = 11, color = :darkorange3)
        texto!(p, -2.8, 1.4, "(es un $(y_te[i]))"; tam = 10, color = :gray30)
        return p
    end
    elegidos = [findfirst(==(d), y_te) for d in (2, 7, 0, 4, 9, 1, 8, 3)]
    guardar_gif(elegidos, dibujar_red_mnist, "red_mnist.gif"; fps = 1, pausa_final = 0)
end



#============================================================================
6. REDES CONVOLUCIONALES: ARQUITECTURA, FILTROS DE BORDES Y FILTROS APRENDIDOS (Temas/Redes_Convolucionales/index.html)
============================================================================#

# La CNN de MNIST del tema (Temas/Redes_Convolucionales/index.html), con los pesos ya entrenados de
# Julia/Practicas/modelos/cnn_mnist.bin (los genera entrenar_cnn_mnist.jl)
function cnn_del_tema()
    Random.seed!(1)
    return Network([Imagen(28, 28, 1),
                    Conv(1, 16, 3; padding = 1),
                    MaxPool(2),
                    Conv(16, 32, 3; padding = 1),
                    MaxPool(2),
                    Aplanar(),
                    Dense(7 * 7 * 32, 10, softmax_act)])
end

# Pila de mapas de características vista en perspectiva: n rectángulos desplazados.
# El de delante (abajo a la izquierda) puede llevar una imagen.
function pila!(p, x, y, w, h, n; d = 0.18, imagen = nothing, color = :steelblue, relleno = :white)
    for k in n-1:-1:0
        rectangulo!(p, x + k * d, y + k * d, w, h; relleno = relleno, borde = color, ancho = 1)
    end
    if imagen !== nothing
        m = maximum(abs, imagen)
        imagen_en!(p, imagen ./ (m == 0 ? 1 : m), x, y, w, h; color = cgrad(:grays, rev = true), limites = (0, 1))
        rectangulo!(p, x, y, w, h; relleno = nothing, borde = color, ancho = 1.5, alfa = 0)
    end
end

# Llave horizontal bajo [x1, x2] a la altura y, con un rótulo debajo
function llave!(p, x1, x2, y, rotulo; tam = 11, color = :gray25)
    xm = (x1 + x2) / 2
    linea!(p, [x1, x1, x2, x2], [y + 0.25, y, y, y + 0.25]; color = color, ancho = 1.5)
    linea!(p, [xm, xm], [y, y - 0.25]; color = color, ancho = 1.5)
    texto!(p, xm, y - 0.75, rotulo; tam = tam, color = color)
end

# Ortoedro (bloque de una capa) en perspectiva: frente w×h, profundidad `prof`
function bloque!(p, x, y, w, h, prof; color = :steelblue, texto = "", tam = 9)
    d = prof * 0.6
    claro = RGB(min(1, red(color) * 0.6 + 0.4), min(1, green(color) * 0.6 + 0.4), min(1, blue(color) * 0.6 + 0.4))
    oscuro = RGB(red(color) * 0.75, green(color) * 0.75, blue(color) * 0.75)
    plot!(p, Shape([x, x + w, x + w + d, x + d], [y + h, y + h, y + h + d, y + h + d]),
          fillcolor = claro, linecolor = :black, linewidth = 0.8, label = "")
    plot!(p, Shape([x + w, x + w + d, x + w + d, x + w], [y, y + d, y + h + d, y + h]),
          fillcolor = oscuro, linecolor = :black, linewidth = 0.8, label = "")
    rectangulo!(p, x, y, w, h; relleno = color, borde = :black, ancho = 0.8)
end

if hacer("cnn")
    X_mnist, y_mnist = cargar_mnist(200)
    cnn = cnn_del_tema()
    predecir(cnn, X_mnist[1:1, :])
    load_weights!(cnn, joinpath(MODELOS, "cnn_mnist.bin"))
    x = X_mnist[1, :]                                                  # un 7

    ## 6.1 Arquitectura de una CNN (con los mapas reales de la red del tema)
    mapas = Dict(l => mapas_caracteristicas(cnn, x, l) for l in 2:5)
    probs = vec(predecir(cnn, X_mnist[1:1, :]))
    p = lienzo((-0.5, 25.8), (-2.2, 6.4); size = (1150, 400))
    imagen_en!(p, como_imagen(x), 0.0, 1.0, 4.0, 4.0)
    texto!(p, 2.0, 0.4, "entrada"; tam = 10)
    texto!(p, 2.0, -0.15, "28×28"; tam = 9, color = :gray35)
    # (x, y, lado, nº de mapas dibujados, capa, rótulo, tamaño)
    piezas = [(5.4, 1.0, 4.0, 6, 2, "conv. + ReLU", "16 × 28×28"),
              (10.3, 1.6, 2.6, 6, 3, "pooling", "16 × 14×14"),
              (14.0, 1.6, 2.6, 8, 4, "conv. + ReLU", "32 × 14×14"),
              (17.9, 2.0, 1.6, 8, 5, "pooling", "32 × 7×7")]
    for (k, (px, py, lado, n, l, rot, tam)) in enumerate(piezas)
        pila!(p, px, py, lado, lado, n; imagen = mapas[l][1], d = 0.16)
        texto!(p, px + lado / 2 + 0.4, 0.4, rot; tam = 10)
        texto!(p, px + lado / 2 + 0.4, -0.15, tam; tam = 9, color = :gray35)
    end
    # Ventana 3×3 de la entrada que "ve" una neurona del primer mapa
    rectangulo!(p, 1.6, 3.0, 0.43, 0.43; relleno = nothing, borde = :darkorange, ancho = 2, alfa = 0)
    linea!(p, [2.03, 6.6], [3.43, 3.2]; color = :darkorange, ancho = 1)
    linea!(p, [2.03, 6.6], [3.0, 3.2]; color = :darkorange, ancho = 1)
    # Clasificación: aplanar, capa densa y softmax
    for (cx, n, rot, tam) in ((21.0, 12, "aplanar", "1568"), (23.8, 10, "densa + softmax", "10"))
        ys_c = range(5.6, 1.0, length = n)
        for (k, y) in enumerate(ys_c)
            v = cx > 22 ? probs[k] : 0.0
            rectangulo!(p, cx - 0.17, y - 0.17, 0.34, 0.34; relleno = RGB(1 - 0.8v, 1 - 0.6v, 1 - 0.2v),
                        borde = :steelblue, ancho = 1)
        end
        texto!(p, cx, 0.4, rot; tam = 10)
        texto!(p, cx, -0.15, tam; tam = 9, color = :gray35)
    end
    for (k, y) in enumerate(range(5.6, 1.0, length = 10))
        texto!(p, 24.3, y, string(k - 1); tam = 9, alineacion = :left,
               color = k == argmax(probs) ? :darkorange3 : :gray30)
    end
    for y1 in range(5.6, 1.0, length = 12), y2 in range(5.6, 1.0, length = 10)
        linea!(p, [21.17, 23.63], [y1, y2]; color = :gray60, ancho = 0.4, alfa = 0.35)
    end
    flecha!(p, 19.9, 3.3, 20.6, 3.3; ancho = 1)
    llave!(p, 5.3, 19.9, -0.9, "capas ocultas: extracción de características")
    llave!(p, 20.5, 25.0, -0.9, "clasificación")
    guardar(p, "cnn_esquema.png")

    ## 6.2 La CNN de MNIST del tema, capa a capa
    AZUL_C, AMARILLO_P, NARANJA_A, VERDE_D = RGB(0.30, 0.50, 0.80), RGB(0.95, 0.80, 0.30),
                                             RGB(0.93, 0.55, 0.30), RGB(0.45, 0.72, 0.40)
    p = lienzo((-0.5, 22.5), (-3.6, 6.6); size = (1100, 500))
    imagen_en!(p, como_imagen(x), 0.0, 0.6, 2.8, 2.8)
    texto!(p, 1.4, -0.1, "imagen"; tam = 9)
    texto!(p, 1.4, -0.6, "1×28×28"; tam = 9, color = :gray35)
    capas_dib = [(4.0, 0.4, 3.2, 1.6, AZUL_C, "Conv 3×3\n+ ReLU", "16×28×28"),
                 (7.6, 0.9, 2.0, 1.6, AMARILLO_P, "MaxPool 2×2", "16×14×14"),
                 (10.6, 0.9, 2.0, 3.0, AZUL_C, "Conv 3×3\n+ ReLU", "32×14×14"),
                 (14.5, 1.3, 1.1, 3.0, AMARILLO_P, "MaxPool 2×2", "32×7×7")]
    for (bx, by, lado, prof, col, rot, tam) in capas_dib
        bloque!(p, bx, by, prof * 0.35, lado, lado * 0.9; color = col)
        texto!(p, bx + 0.6, -0.1 - (occursin('\n', rot) ? 0.25 : 0), rot; tam = 9)
        texto!(p, bx + 0.6, -0.95, tam; tam = 9, color = :gray35)
    end
    for (k, y) in enumerate(range(4.6, 0.4, length = 14))
        rectangulo!(p, 18.0, y - 0.12, 0.24, 0.24; relleno = NARANJA_A, borde = :black, ancho = 0.5)
    end
    texto!(p, 18.1, -0.1, "Aplanar"; tam = 9)
    texto!(p, 18.1, -0.6, "1568"; tam = 9, color = :gray35)
    for y1 in range(4.6, 0.4, length = 14), y2 in range(4.2, 0.8, length = 10)
        linea!(p, [18.24, 20.4], [y1, y2]; color = :gray50, ancho = 0.4, alfa = 0.35)
    end
    for (k, y) in enumerate(range(4.2, 0.8, length = 10))
        rectangulo!(p, 20.4, y - 0.12, 0.24, 0.24; relleno = VERDE_D, borde = :black, ancho = 0.5)
        texto!(p, 20.9, y, string(k - 1); tam = 8, alineacion = :left)
    end
    texto!(p, 20.6, -0.1, "Densa + softmax"; tam = 9)
    texto!(p, 20.6, -0.6, "10"; tam = 9, color = :gray35)
    for (x1, x2) in ((3.0, 3.8), (6.9, 7.4), (9.9, 10.4), (14.0, 14.3), (16.9, 17.7))
        flecha!(p, x1, 2.0, x2, 2.0; color = :gray40, ancho = 1.2)
    end
    llave!(p, 3.9, 17.0, -1.6, "características: de bajo nivel (bordes) a alto nivel (formas)"; tam = 10)
    llave!(p, 17.7, 21.6, -1.6, "clasificación"; tam = 10)
    # Leyenda
    for (k, (col, nombre)) in enumerate(((AZUL_C, "convolución + ReLU"), (AMARILLO_P, "pooling"),
                                         (NARANJA_A, "aplanado"), (VERDE_D, "densa")))
        rectangulo!(p, 2.0 + 4.6 * (k - 1), 5.9, 0.4, 0.4; relleno = col, borde = :black, ancho = 0.5)
        texto!(p, 2.6 + 4.6 * (k - 1), 6.1, nombre; tam = 9, alineacion = :left)
    end
    guardar(p, "cnn_mnist_capas.png")

    ## 6.3 Filtros de Sobel sobre una imagen sencilla
    # Una "escena" sintética de 120×120 (fondo en degradado, un disco, un cuadrado y
    # un triángulo, con un poco de ruido): los filtros de Sobel responden donde la
    # intensidad cambia en horizontal (Gx) o en vertical (Gy); la magnitud
    # √(Gx² + Gy²) marca todos los bordes.
    Random.seed!(5)
    n = 120
    escena = [0.25 + 0.25 * j / n for i in 1:n, j in 1:n]
    for i in 1:n, j in 1:n
        (i - 45)^2 + (j - 40)^2 < 22^2 && (escena[i, j] = 0.9)
        (70 ≤ i ≤ 105 && 60 ≤ j ≤ 100) && (escena[i, j] = 0.05)
        (15 ≤ i ≤ 55 && abs(j - 88) ≤ (i - 15) / 2) && (escena[i, j] = 0.65)
    end
    escena .+= 0.03 .* randn(n, n)
    sobel_x = [-1.0 0.0 1.0; -2.0 0.0 2.0; -1.0 0.0 1.0]
    Gx = convolucion2d(escena, sobel_x)                   # sin relleno: 118×118
    Gy = convolucion2d(escena, permutedims(sobel_x))
    magnitud = sqrt.(Gx .^ 2 .+ Gy .^ 2)
    p = dibujar_imagenes([escena, Gx, Gy, magnitud]; columnas = 4,
                         titulos = ["original", "Sobel Gx (bordes verticales)", "Sobel Gy (bordes horizontales)",
                                    "magnitud √(Gx² + Gy²)"])
    plot!(p, size = (1100, 310))
    guardar(p, "bordes_sobel.png")

    ## 6.4 Un filtro de bordes 3×3 sobre un dígito: antes y después
    W_bordes = [-1.0 -1.0 -1.0; -1.0 8.0 -1.0; -1.0 -1.0 -1.0]
    digito = como_imagen(X_mnist[4, :])
    filtrada = convolucion2d(digito, W_bordes; padding = 1)
    m = maximum(abs, filtrada)
    p = lienzo((-0.3, 15.3), (-0.6, 5.4); size = (820, 290))
    imagen_en!(p, digito, 0.0, 0.2, 4.8, 4.8)
    # Todas las imágenes de un mismo dibujo comparten la escala de grises (0 a 1): el
    # resultado se lleva a [0, 1] con el 0 en gris medio (claro = positivo, oscuro = negativo)
    imagen_en!(p, (m .- filtrada) ./ (2m), 10.2, 0.2, 4.8, 4.8)
    matriz_texto!(p, string.(Int.(W_bordes)), 6.0, 3.7; dx = 0.8, dy = 0.5, tam = 11)
    flecha!(p, 5.4, 1.9, 9.6, 1.9; ancho = 2.5)
    texto!(p, 7.5, 1.35, "filtro (kernel)"; tam = 11)
    guardar(p, "filtro_bordes.png")

    ## 6.5 Los 16 filtros aprendidos por la primera capa y lo que detecta cada uno
    # Fila de arriba: los filtros 3×3 (claro = peso positivo, oscuro = negativo).
    # Fila de abajo: el mapa de características de cada filtro sobre un 3 (claro = activo).
    Ws = filtros(cnn.capas[2])
    tres = X_mnist[findfirst(==(3), y_mnist), :]
    mapas_tres = mapas_caracteristicas(cnn, tres, 2)
    paneles = [heatmap(W, yflip = true, color = :grays, clims = (-maximum(abs, W), maximum(abs, W)),
                       colorbar = false, aspect_ratio = 1, framestyle = :none, ticks = false,
                       title = "filtro $k", titlefontsize = 8)
               for (k, W) in enumerate(Ws)]
    append!(paneles, [heatmap(M, yflip = true, color = :grays, colorbar = false, aspect_ratio = 1,
                              framestyle = :none, ticks = false) for M in mapas_tres])
    p = plot(paneles..., layout = (2, 16), size = (1200, 190))
    guardar(p, "filtros_cnn_mnist.png")
end


#============================================================================
7. CONVOLUCIÓN PASO A PASO (Temas/Redes_Convolucionales/index.html)
============================================================================#

const AZUL_CELDA = RGB(0.75, 0.87, 0.96)
const VERDE_CELDA = RGB(0.78, 0.90, 0.68)
const ROSA_CELDA = RGB(0.98, 0.72, 0.68)
const GRIS_CELDA = RGB(0.82, 0.82, 0.82)
const NARANJA_CELDA = RGB(0.99, 0.85, 0.65)

if hacer("convolucion")
    ## 7.1 Correlación en 1D: un kernel que se desliza sobre una señal ------
    señal = [0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0]
    kernel1 = [0.5, 1.0, 0.4]
    n_sal = length(señal) - 2
    resultado = [sum(señal[i+q-1] * kernel1[q] for q in 1:3) for i in 1:n_sal]   # (a ⋆ W)ᵢ
    function tallos!(p, xs, vs, y0; color = :black, escala = 1.0)
        linea!(p, [minimum(xs) - 0.6, maximum(xs) + 0.6], [y0, y0]; color = color, ancho = 1.2)
        for (x, v) in zip(xs, vs)
            linea!(p, [x, x], [y0, y0 + escala * v]; color = color, ancho = 1.2)
        end
        scatter!(p, xs, y0 .+ escala .* vs, color = color, markersize = 5, markerstrokewidth = 0, label = "")
    end
    function dibujar_1d(i)
        p = lienzo((-1, 20.5), (-7.3, 2.6); size = (760, 380))
        posiciones = (i:i+2) .- 1
        tallos!(p, posiciones, kernel1, 1.0; color = :navy)
        tallos!(p, 0:length(señal)-1, señal, -1.5; color = :darkred)
        for (q, x) in enumerate(posiciones)
            linea!(p, [x, x], [0.9, -5.0]; color = :gray70, ancho = 0.8, estilo = :dot)
            texto!(p, x, -2.9, "×"; tam = 9, color = :gray50)
        end
        tallos!(p, posiciones, señal[posiciones .+ 1] .* kernel1, -3.9; color = :purple)
        texto!(p, i, -5.2, "+"; tam = 11, color = :gray50)
        tallos!(p, 0:i-1, resultado[1:i], -6.6; color = :black)
        for (y, rot) in ((1.4, "kernel W"), (-1.0, "señal a"), (-3.4, "productos"), (-6.1, "resultado a ⋆ W"))
            texto!(p, 19.6, y, rot; tam = 10, alineacion = :right, color = :gray25)
        end
        return p
    end
    guardar_gif(1:n_sal, dibujar_1d, "correlacion_1d.gif"; fps = 2, pausa_final = 3)

    ## 7.2 Correlación cruzada 2D: imagen 5×5, kernel 3×3, salida 3×3 -------
    imagen5 = [1 1 1 0 0; 0 1 1 1 0; 0 0 1 1 1; 0 0 1 1 0; 0 1 1 0 0]
    kernel3 = [1 0 1; 0 1 0; 1 0 1]
    salida3 = convolucion2d(Float64.(imagen5), Float64.(kernel3))
    function dibujar_2d(k)
        i, j = divrem(k - 1, 3) .+ 1
        p = lienzo((-0.5, 16.0), (-6.6, 1.0); size = (760, 340))
        colores = fill(AZUL_CELDA, 5, 5)
        colores[i:i+2, j:j+2] .= NARANJA_CELDA
        rejilla!(p, 0, 0, imagen5, colores; tam = 12)
        for a in 1:3, b in 1:3      # el peso del kernel que multiplica a cada píxel de la ventana
            texto!(p, j + b - 1.2, -(i + a - 1) + 0.22, "×" * string(kernel3[a, b]); tam = 7, color = :darkorange3)
        end
        texto!(p, 2.5, -5.6, "imagen a"; tam = 11)
        texto!(p, 5.9, -2.5, "⋆"; tam = 34)
        rejilla!(p, 6.6, -1.0, kernel3, fill(NARANJA_CELDA, 3, 3); tam = 12)
        texto!(p, 8.1, -4.6, "kernel W"; tam = 11)
        texto!(p, 10.3, -2.5, "="; tam = 18)
        mostrar = [3(a - 1) + b ≤ k for a in 1:3, b in 1:3]
        col_sal = [mostrar[a, b] ? VERDE_CELDA : RGB(1, 1, 1) for a in 1:3, b in 1:3]
        col_sal[i, j] = RGB(0.45, 0.75, 0.40)
        rejilla!(p, 11.2, -1.0, salida3, col_sal; tam = 12, mostrar = mostrar)
        texto!(p, 12.7, -4.6, "salida a ⋆ W"; tam = 11)
        cuenta = join(["$(imagen5[i+a-1, j+b-1])·$(kernel3[a, b])" for a in 1:3 for b in 1:3], " + ")
        texto!(p, 7.6, -6.2, cuenta * " = " * string(Int(salida3[i, j])); tam = 9, color = :gray25)
        return p
    end
    guardar_gif(1:9, dibujar_2d, "correlacion_2d.gif"; fps = 1, pausa_final = 2)

    ## 7.3 Relleno (padding) de ceros -----------------------------------------
    imagen_p = [60 113 56 139 85; 73 121 54 84 128; 131 99 70 129 127; 80 57 115 69 134; 104 126 123 95 130]
    kernel_p = [0 -1 0; -1 5 -1; 0 -1 0]
    salida_p = convolucion2d(Float64.(imagen_p), Float64.(kernel_p); padding = 1)
    rellena = zeros(Int, 7, 7)
    rellena[2:6, 2:6] .= imagen_p
    function dibujar_relleno(k)
        i, j = divrem(k - 1, 5) .+ 1
        p = lienzo((-0.3, 18.5), (-7.8, 1.2); size = (800, 400))
        colores = [(2 ≤ a ≤ 6 && 2 ≤ b ≤ 6) ? AZUL_CELDA : GRIS_CELDA for a in 1:7, b in 1:7]
        colores[i:i+2, j:j+2] .= NARANJA_CELDA
        rejilla!(p, 0, 0, rellena, colores; tam = 9)
        texto!(p, 3.5, -7.5, "imagen 5×5 con relleno p = 1"; tam = 10)
        rejilla!(p, 7.8, -2.0, kernel_p, fill(NARANJA_CELDA, 3, 3); tam = 10)
        texto!(p, 9.3, 0.4 - 2.0 + 1.0, "kernel"; tam = 10)
        mostrar = [5(a - 1) + b ≤ k for a in 1:5, b in 1:5]
        col_sal = [mostrar[a, b] ? VERDE_CELDA : RGB(1, 1, 1) for a in 1:5, b in 1:5]
        col_sal[i, j] = RGB(0.45, 0.75, 0.40)
        rejilla!(p, 12.6, -1.0, salida_p, col_sal; tam = 9, mostrar = mostrar)
        texto!(p, 15.1, -7.0, "salida 5×5"; tam = 10)
        return p
    end
    guardar_gif(1:25, dibujar_relleno, "relleno.gif"; fps = 3, pausa_final = 4)

    ## 7.4 Paso (stride) 1 y 2, y paso 1 con relleno 1 -------------------------
    function dibujar_paso(estado; s, relleno)
        k_pos = estado
        n = 5 + 2relleno
        lado_sal = div(5 + 2relleno - 3, s) + 1
        i, j = divrem(k_pos - 1, lado_sal) .+ 1
        fi, fj = (i - 1) * s + 1, (j - 1) * s + 1
        p = lienzo((-0.3, n + lado_sal + 2.6), (-n - 1.6, 0.4); size = (760, 470))
        colores = [(relleno < a ≤ n - relleno && relleno < b ≤ n - relleno) ? AZUL_CELDA : GRIS_CELDA
                   for a in 1:n, b in 1:n]
        colores[fi:fi+2, fj:fj+2] .= VERDE_CELDA
        rejilla!(p, 0, 0, nothing, colores)
        if relleno > 0          # el borde de relleno, con línea discontinua
            for a in 1:n, b in 1:n
                (relleno < a ≤ n - relleno && relleno < b ≤ n - relleno) && continue
                rectangulo!(p, b - 1, -a, 1, 1; relleno = GRIS_CELDA, borde = :black, ancho = 0.8,
                            estilo = :dash)
            end
            rectangulo!(p, fj - 1, -fi - 2, 3, 3; relleno = VERDE_CELDA, borde = :black, ancho = 1, alfa = 0.85)
        end
        rectangulo!(p, fj - 1, -fi - 2, 3, 3; relleno = nothing, borde = :darkgreen, ancho = 3, alfa = 0)
        x0 = n + 2.0
        y0 = -(n - lado_sal) / 2
        col_sal = [lado_sal * (a - 1) + b ≤ k_pos ? ROSA_CELDA : RGB(1, 1, 1) for a in 1:lado_sal, b in 1:lado_sal]
        rejilla!(p, x0, y0, nothing, col_sal)
        texto!(p, n / 2, -n - 0.9, relleno > 0 ? "paso $s con relleno $relleno" : "paso $s"; tam = 13)
        texto!(p, x0 + lado_sal / 2, -n - 0.9, "mapa de características"; tam = 13)
        texto!(p, x0 + lado_sal / 2, y0 + 0.6, "$(lado_sal)×$(lado_sal)"; tam = 11, color = :gray30)
        return p
    end
    guardar_gif(1:9, k -> dibujar_paso(k; s = 1, relleno = 0), "paso1.gif"; fps = 2, pausa_final = 2)
    guardar_gif(1:4, k -> dibujar_paso(k; s = 2, relleno = 0), "paso2.gif"; fps = 1, pausa_final = 1)
    guardar_gif(1:25, k -> dibujar_paso(k; s = 1, relleno = 1), "paso1_relleno.gif"; fps = 3, pausa_final = 4)

    ## 7.5 Varios filtros: tres mapas de características -------------------
    imagen6 = [0 0 1 1 0 0; 0 0 1 1 0 0; 1 1 1 1 1 1; 1 1 1 1 1 1; 0 0 1 1 0 0; 0 0 1 1 0 0]
    filtros3 = [[-1 0 1; -1 0 1; -1 0 1], [-1 -1 -1; 0 0 0; 1 1 1], [0 1 0; 1 1 1; 0 1 0]]
    colores_f = [:crimson, :green4, :royalblue]
    salidas3 = [convolucion2d(Float64.(imagen6), Float64.(W)) for W in filtros3]
    function dibujar_filtros(estado)
        c, k = estado
        i, j = divrem(k - 1, 4) .+ 1
        p = lienzo((-0.3, 16.5), (-15.4, 1.6); size = (640, 630))
        colores = fill(AZUL_CELDA, 6, 6)
        colores[i:i+2, j:j+2] .= NARANJA_CELDA
        rejilla!(p, 0, -4.5, imagen6, colores; tam = 11)
        rectangulo!(p, j - 1, -4.5 - i - 2, 3, 3; relleno = nothing, borde = colores_f[c], ancho = 3, alfa = 0)
        texto!(p, 3.0, -11.3, "imagen (1 canal)"; tam = 11)
        for f in 1:3
            y0 = -0.2 - (f - 1) * 5.3
            rejilla!(p, 7.4, y0 - 0.5, filtros3[f], fill(f == c ? NARANJA_CELDA : RGB(1, 1, 1), 3, 3);
                     tam = 10, borde = colores_f[f], ancho = f == c ? 2.5 : 1)
            texto!(p, 8.9, y0 + 0.1, "filtro $f"; tam = 10, color = colores_f[f])
            hecho = [(f < c) || (f == c && 4(a - 1) + b ≤ k) for a in 1:4, b in 1:4]
            col = [hecho[a, b] ? RGB(0.93, 0.93, 0.93) : RGB(1, 1, 1) for a in 1:4, b in 1:4]
            f == c && (col[i, j] = RGB(0.45, 0.75, 0.40))
            rejilla!(p, 11.6, y0, salidas3[f], col; tam = 10, mostrar = hecho, borde = colores_f[f],
                     ancho = f == c ? 2 : 1)
            texto!(p, 13.6, y0 + 0.6 - 0.1, "mapa $f"; tam = 10, color = colores_f[f])
        end
        texto!(p, 13.6, -15.0, "salida: 3 mapas de 4×4"; tam = 10)
        return p
    end
    estados = [(c, k) for c in 1:3 for k in 1:16]
    guardar_gif(estados, dibujar_filtros, "varios_filtros.gif"; fps = 4, pausa_final = 6)

    ## 7.6 Un filtro sobre una imagen RGB: un kernel por canal y un sesgo ---
    Random.seed!(11)
    canales = [rand(0:9, 5, 5) for _ in 1:3]
    kernels_rgb = [rand(-1:1, 3, 3) for _ in 1:3]
    sesgo = 1
    parciales = [convolucion2d(Float64.(canales[c]), Float64.(kernels_rgb[c])) for c in 1:3]
    total = parciales[1] .+ parciales[2] .+ parciales[3] .+ sesgo
    tonos = [RGB(0.98, 0.75, 0.75), RGB(0.78, 0.92, 0.72), RGB(0.72, 0.84, 0.98)]
    nombres = ["canal R", "canal G", "canal B"]
    function dibujar_rgb(k)
        i, j = divrem(k - 1, 3) .+ 1
        p = lienzo((-0.3, 25.0), (-12.4, 1.0); size = (900, 470))
        for c in 1:3
            x0 = (c - 1) * 6.3
            col = fill(RGB(1, 1, 1), 5, 5)
            col[i:i+2, j:j+2] .= tonos[c]
            rejilla!(p, x0, 0, canales[c], col; tam = 9)
            texto!(p, x0 + 2.5, -5.5, nombres[c]; tam = 10)
            rejilla!(p, x0 + 1.0, -6.3, kernels_rgb[c], fill(tonos[c], 3, 3); tam = 9)
            texto!(p, x0 + 2.5, -9.8, "kernel " * nombres[c][end:end]; tam = 10)
            texto!(p, x0 + 2.5, -11.1, string(Int(parciales[c][i, j])); tam = 14)
            c < 3 && texto!(p, x0 + 5.6, -11.1, "+"; tam = 14)
        end
        texto!(p, 18.9, -11.1, "+ $sesgo (sesgo) = $(Int(total[i, j]))"; tam = 13)
        mostrar = [3(a - 1) + b ≤ k for a in 1:3, b in 1:3]
        col_sal = [mostrar[a, b] ? VERDE_CELDA : RGB(1, 1, 1) for a in 1:3, b in 1:3]
        col_sal[i, j] = RGB(0.45, 0.75, 0.40)
        rejilla!(p, 20.0, -1.0, total, col_sal; tam = 10, mostrar = mostrar)
        texto!(p, 21.5, -4.6, "salida (1 mapa)"; tam = 10)
        return p
    end
    guardar_gif(1:9, dibujar_rgb, "convolucion_rgb.gif"; fps = 1, pausa_final = 2)

    ## 7.7 Max pooling 2×2 con paso 2 ------------------------------------------
    Random.seed!(4)
    mapa = rand(0:20, 4, 4)
    colores_v = [RGB(0.75, 0.84, 0.95), RGB(0.78, 0.90, 0.68), RGB(0.97, 0.78, 0.66), RGB(0.99, 0.89, 0.55)]
    col = [colores_v[2 * ((a - 1) ÷ 2) + (b - 1) ÷ 2 + 1] for a in 1:4, b in 1:4]
    agrupado = [maximum(mapa[2a-1:2a, 2b-1:2b]) for a in 1:2, b in 1:2]
    col2 = [colores_v[2(a - 1) + b] for a in 1:2, b in 1:2]
    p = lienzo((-0.3, 11.8), (-5.4, 0.4); size = (640, 320))
    rejilla!(p, 0, 0, mapa, col; tam = 12)
    for a in 1:2, b in 1:2       # resaltar el máximo de cada ventana
        idx = argmax(mapa[2a-1:2a, 2b-1:2b])
        rectangulo!(p, 2b - 2 + idx[2] - 1, -(2a - 2 + idx[1]), 1, 1; relleno = nothing, borde = :black,
                    ancho = 3, alfa = 0)
    end
    flecha!(p, 4.4, -2.0, 7.4, -2.0; ancho = 2)
    texto!(p, 5.9, -1.3, "max pooling"; tam = 11)
    texto!(p, 5.9, -2.7, "ventana 2×2, paso 2"; tam = 10, color = :gray30)
    rejilla!(p, 8.0, -1.0, agrupado, col2; tam = 12)
    texto!(p, 2.0, -4.8, "mapa de características"; tam = 11)
    texto!(p, 9.0, -4.0, "mapa reducido"; tam = 11)
    guardar(p, "max_pooling.png")
end



#============================================================================
8. MODELOS GENERATIVOS: AUTOENCODER, VAE Y GAN (Temas/Redes_Generativas/index.html)
============================================================================#

# Curva con flecha al final, dada por puntos (para los esquemas)
function curva_flecha!(p, xs, ys; color = :black, ancho = 2)
    linea!(p, xs[1:end-1], ys[1:end-1]; color = color, ancho = ancho)
    flecha!(p, xs[end-1], ys[end-1], xs[end], ys[end]; color = color, ancho = ancho)
end

# Curva de Bézier cuadrática de a a b con punto de control c
bezier(a, c, b; n = 40) = ([(1 - t)^2 * a[1] + 2t * (1 - t) * c[1] + t^2 * b[1] for t in range(0, 1, length = n)],
                          [(1 - t)^2 * a[2] + 2t * (1 - t) * c[2] + t^2 * b[2] for t in range(0, 1, length = n)])

# Varias imágenes 28×28 en un mosaico (filas × columnas) como una sola matriz
function mosaico(imagenes, filas, columnas; hueco = 2)
    M = ones(filas * (28 + hueco) - hueco, columnas * (28 + hueco) - hueco) .* NaN
    for (k, img) in enumerate(imagenes)
        a, b = divrem(k - 1, columnas)
        M[a*(28+hueco)+1:a*(28+hueco)+28, b*(28+hueco)+1:b*(28+hueco)+28] .= img
    end
    return M
end

if hacer("autoencoder")
    ## 8.0 Esquema de un autoencoder: encoder → código → decoder ---------------
    # Capas densas 8 → 5 → 2 → 5 → 8: la entrada x se comprime en el código z
    # (el cuello de botella) y el decoder la reconstruye en x̂, del mismo tamaño que x.
    tamaños = [8, 5, 2, 5, 8]
    xs_capa = [0.0, 2.6, 5.2, 7.8, 10.4]
    colores = [AZUL_NODO, :seagreen, :darkorange, :seagreen, AZUL_NODO]
    paso = 0.8
    alturas_capa(n) = [(n + 1) / 2 - k for k in 1:n] .* paso
    r = 0.24
    p = lienzo((-1.3, 11.7), (-5.0, 4.3); size = (780, 520))
    # Fondo de cada mitad: encoder (capas 1-3) y decoder (capas 3-5)
    rectangulo!(p, -0.75, -3.6, 6.55, 7.0; relleno = RGB(0.92, 0.95, 1.0), borde = RGB(0.92, 0.95, 1.0))
    rectangulo!(p, 4.6, -3.6, 6.55, 7.0; relleno = RGB(0.93, 0.98, 0.93), borde = RGB(0.93, 0.98, 0.93),
                alfa = 0.7)
    # Todas las conexiones entre capas consecutivas (red densa)
    for l in 1:4
        y1, y2 = alturas_capa(tamaños[l]), alturas_capa(tamaños[l+1])
        for i in eachindex(y1), j in eachindex(y2)
            conectar!(p, xs_capa[l], y1[i], xs_capa[l+1], y2[j], r; ancho = 0.6, color = :gray55)
        end
    end
    for (l, n) in enumerate(tamaños)
        for y in alturas_capa(n)
            circulo!(p, xs_capa[l], y, r; relleno = colores[l], borde = :gray25, ancho = 1)
        end
    end
    texto!(p, xs_capa[1], 3.9, "entrada x"; tam = 12)
    texto!(p, xs_capa[3], 1.4, "código z"; tam = 12, color = :darkorange3)
    texto!(p, xs_capa[5], 3.9, "salida x̂ ≈ x"; tam = 12)
    llave!(p, -0.3, 5.0, -4.0, "Encoder (codificador)"; tam = 12)
    llave!(p, 5.4, 10.7, -4.0, "Decoder (decodificador)"; tam = 12)
    guardar(p, "autoencoder_esquema.png")
end

if hacer("generativas")
    ## 8.1 Esquema: espacio de datos, variedad y espacio latente -------------
    Random.seed!(3)
    p = lienzo((-0.5, 16.5), (-1.2, 8.7); size = (900, 480))
    rectangulo!(p, 0, 0, 7, 7; relleno = RGB(0.95, 0.95, 0.95), borde = :gray60)
    texto!(p, 3.5, 7.5, "espacio de datos ℝᵈ"; tam = 13)
    # La variedad: una curva en forma de S por la que se reparten los datos
    t = range(0, 1, length = 200)
    var_x, var_y = 0.9 .+ 5.2 .* t, 3.5 .+ 2.0 .* sin.(2π .* t .- 0.4)
    plot!(p, var_x, var_y, color = RGB(0.55, 0.55, 0.85), linewidth = 16, alpha = 0.35, label = "")
    plot!(p, var_x, var_y, color = :navy, linewidth = 1.5, label = "")
    tm = rand(60)
    scatter!(p, 0.9 .+ 5.2 .* tm .+ 0.12 .* randn(60), 3.5 .+ 2.0 .* sin.(2π .* tm .- 0.4) .+ 0.15 .* randn(60),
             color = :gray45, markersize = 3, markerstrokewidth = 0, label = "")
    texto!(p, 4.6, 0.7, "variedad de los datos"; tam = 11, color = :navy)
    # Un dato x y su reconstrucción x̂ = h(g(x)) sobre la variedad
    tx = 0.33
    xv = (0.9 + 5.2tx, 3.5 + 2.0 * sin(2π * tx - 0.4))
    scatter!(p, [xv[1]], [xv[2] + 0.75], color = :black, markersize = 6, label = "")
    scatter!(p, [xv[1]], [xv[2]], color = :darkorange, markersize = 6, label = "")
    linea!(p, [xv[1], xv[1]], [xv[2], xv[2] + 0.75]; estilo = :dash, ancho = 1)
    texto!(p, xv[1] + 0.3, xv[2] + 0.95, "x"; tam = 12, alineacion = :left)
    texto!(p, xv[1] - 0.3, xv[2] - 0.1, "x̂ = h(g(x))"; tam = 11, alineacion = :right, color = :darkorange3)
    # Espacio latente: unos ejes y una nube elíptica
    linea!(p, [10.0, 16.0], [0.5, 0.5]; color = :gray30)
    linea!(p, [10.0, 10.0], [0.5, 6.5]; color = :gray30)
    texto!(p, 13.0, 7.5, "espacio latente ℝᵏ  (k ≪ d)"; tam = 13)
    θe = range(0, 2π, length = 80)
    plot!(p, Shape(13.0 .+ 2.0 .* cos.(θe), 3.5 .+ 1.6 .* sin.(θe)), fillcolor = RGB(0.55, 0.55, 0.85),
          fillalpha = 0.35, linecolor = :navy, linewidth = 1.5, label = "")
    scatter!(p, 13.0 .+ 1.3 .* randn(60) ./ 1.5, 3.5 .+ 1.0 .* randn(60) ./ 1.5, color = :gray45,
             markersize = 3, markerstrokewidth = 0, label = "")
    zv = (13.6, 4.1)
    scatter!(p, [zv[1]], [zv[2]], color = :darkorange, markersize = 6, label = "")
    texto!(p, zv[1] + 0.3, zv[2] + 0.35, "z = g(x)"; tam = 11, alineacion = :left, color = :darkorange3)
    # Codificador (arriba) y decodificador (abajo)
    cx, cy = bezier((xv[1] + 0.2, xv[2] + 0.9), (9.0, 7.6), (zv[1] - 0.25, zv[2] + 0.15))
    curva_flecha!(p, cx, cy; color = :black)
    texto!(p, 8.6, 8.0, "codificador g"; tam = 12)
    cx, cy = bezier((zv[1] - 0.2, zv[2] - 0.25), (9.0, 1.2), (xv[1] + 0.25, xv[2] - 0.15))
    curva_flecha!(p, cx, cy; color = :darkorange3)
    texto!(p, 8.6, 1.1, "decodificador h"; tam = 12, color = :darkorange3)
    texto!(p, 8.5, -0.6, "h ∘ g ≈ identidad sobre la variedad"; tam = 11, color = :gray30)
    guardar(p, "espacio_latente.png")

    ## Datos y modelos: un autoencoder y un VAE con espacio latente 2D -------
    X, y = cargar_mnist()                                 # 10 000 imágenes
    Xtrain, Xtest, ytest = X[1:9000, :], X[9001:end, :], y[9001:end]
    Random.seed!(2026)
    AE_2d = Autoencoder([784, 128, 64, 2, 64, 128, 784])
    callado(() -> entrenar_autoencoder!(AE_2d, Xtrain; epochs = 30, batch_size = 64,
                                        optimizer = Adam(eta = 0.002), cada = 10))
    Z_ae = codificar(AE_2d, Xtest)
    Random.seed!(2026)
    vae = VAE(784, [256], 2)
    callado(() -> entrenar_vae!(vae, Xtrain; epochs = 30, batch_size = 64, optimizer = Adam(eta = 0.002),
                                cada = 10))
    Z_vae = codificar(vae, Xtest)                         # la media μ de cada imagen

    ## 8.2 Autoencoder clásico frente a VAE -----------------------------------
    x_ej = Xtest[findfirst(==(4), ytest), :]
    rec_ae = como_imagen(vec(reconstruir(AE_2d, permutedims(x_ej))))
    rec_vae = como_imagen(vec(reconstruir(vae, permutedims(x_ej))))
    p = lienzo((-0.3, 21.0), (-0.6, 11.4); size = (1000, 540))
    AMARILLO, MELOCOTON, VERDE_C = RGB(1.0, 0.93, 0.35), RGB(0.99, 0.88, 0.76), RGB(0.85, 0.93, 0.82)
    for (fila, y0, rotulo) in ((1, 6.4, "A. Autoencoder clásico"), (2, 0.6, "B. Autoencoder variacional (VAE)"))
        texto!(p, 10.3, y0 + 4.5, rotulo; tam = 13)
        imagen_en!(p, como_imagen(x_ej), 0.0, y0 + 0.4, 2.6, 2.6)
        flecha!(p, 2.8, y0 + 1.7, 3.6, y0 + 1.7)
        caja!(p, 3.7, y0 + 1.0, 3.0, 1.4; relleno = MELOCOTON, texto = "Codificador", tam = 11)
        rectangulo!(p, 7.6, y0 - 0.3, 5.4, 4.2; relleno = nothing, borde = :gray45, estilo = :dash, alfa = 0)
        texto!(p, 8.6, y0 + 3.5, "espacio latente"; tam = 9, color = :gray30)
        caja!(p, 14.0, y0 + 1.0, 3.0, 1.4; relleno = VERDE_C, texto = "Decodificador", tam = 11)
        flecha!(p, 17.2, y0 + 1.7, 18.0, y0 + 1.7)
        imagen_en!(p, fila == 1 ? rec_ae : rec_vae, 18.2, y0 + 0.4, 2.6, 2.6)
        if fila == 1
            flecha!(p, 6.8, y0 + 1.7, 8.9, y0 + 1.7)
            caja!(p, 9.0, y0 + 1.1, 2.6, 1.2; relleno = AMARILLO, texto = "z = (z₁, z₂)", tam = 11)
            flecha!(p, 11.7, y0 + 1.7, 13.9, y0 + 1.7)
        else
            flecha!(p, 6.8, y0 + 2.4, 7.9, y0 + 2.6)
            flecha!(p, 6.8, y0 + 1.0, 7.9, y0 + 0.8)
            caja!(p, 8.0, y0 + 2.2, 1.0, 0.8; relleno = AMARILLO, texto = "μ", tam = 12)
            caja!(p, 8.0, y0 + 0.4, 1.0, 0.8; relleno = AMARILLO, texto = "σ", tam = 12)
            # La gaussiana N(μ, σ²) de la que se toma z
            gx = range(-2.5, 2.5, length = 60)
            linea!(p, 9.5 .+ 0.45 .* (gx .+ 2.5), y0 + 0.9 .+ 1.6 .* exp.(-gx .^ 2 ./ 1.2); color = :steelblue, ancho = 2)
            linea!(p, [9.5, 11.75], [y0 + 0.9, y0 + 0.9]; color = :gray50, ancho = 1)
            scatter!(p, [10.6 + 0.45 * 0.6], [y0 + 0.9], color = :darkorange, markersize = 6, label = "")
            texto!(p, 10.6, y0 + 0.35, "z = μ + σ ⊙ ε"; tam = 9)
            texto!(p, 10.6, y0 - 0.05, "ε ~ N(0, I)"; tam = 9, color = :gray30)
            flecha!(p, 11.9, y0 + 1.5, 13.9, y0 + 1.7)
        end
    end
    guardar(p, "ae_frente_vae.png")

    ## 8.3 Espacio latente 2D del autoencoder ---------------------------------
    p = dibujar_puntos(Z_ae, string.(ytest); titulo = "Espacio latente 2D de un autoencoder (MNIST)",
                       xlabel = "z₁", ylabel = "z₂")
    plot!(p, markersize = 3, size = (650, 480))
    guardar(p, "ae_latente_mnist.png")

    ## 8.4 Interpolar en línea recta en el espacio latente del autoencoder ----
    # Entre el código de un 1 y el de un 0: los puntos intermedios caen en zonas sin
    # datos y el decodificador produce imágenes que no son una transición natural.
    ia, ib = findfirst(==(1), ytest), findfirst(==(0), ytest)
    za, zb = Z_ae[ia, :], Z_ae[ib, :]
    Zlin = reduce(vcat, [permutedims((1 - s) .* za .+ s .* zb) for s in range(0, 1, length = 8)])
    decod = decodificar(AE_2d, Zlin)
    q1 = dibujar_puntos(Z_ae, string.(ytest); titulo = "Una línea recta entre un 1 y un 0", xlabel = "z₁",
                        ylabel = "z₂")
    plot!(q1, markersize = 2, markeralpha = 0.6)
    plot!(q1, Zlin[:, 1], Zlin[:, 2], color = :black, linewidth = 2, marker = :circle, markersize = 5,
          markercolor = :white, label = "")
    q2 = heatmap(mosaico([como_imagen(decod[k, :]) for k in 1:8], 1, 8), yflip = true,
                 color = cgrad(:grays, rev = true), colorbar = false, aspect_ratio = 1, framestyle = :none,
                 ticks = false, title = "Lo que decodifica en esos 8 puntos", titlefontsize = 10)
    p = plot(q1, q2, layout = grid(2, 1, heights = [0.78, 0.22]), size = (620, 640))
    guardar(p, "ae_latente_huecos.png")

    ## 8.5 Espacio latente 2D del VAE y lo que genera -------------------------
    q1 = dibujar_puntos(Z_vae, string.(ytest); titulo = "Espacio latente del VAE (μ de cada imagen)",
                        xlabel = "z₁", ylabel = "z₂")
    plot!(q1, markersize = 3)
    rejilla_z = range(-2.2, 2.2, length = 12)
    Zg = reduce(vcat, [[a b] for b in reverse(rejilla_z) for a in rejilla_z])
    gen = decodificar(vae, Zg)
    q2 = heatmap(mosaico([como_imagen(gen[k, :]) for k in 1:size(gen, 1)], 12, 12; hueco = 0), yflip = true,
                 color = cgrad(:grays, rev = true), colorbar = false, aspect_ratio = 1, framestyle = :none,
                 ticks = false, title = "Decodificar una rejilla de z en [-2,2; 2,2]²", titlefontsize = 10)
    p = plot(q1, q2, layout = (1, 2), size = (1150, 500))
    guardar(p, "vae_latente_mnist.png")

    ## 8.6 Interpolar en el VAE: un dígito que se transforma en otro ----------
    secuencia = [findfirst(==(d), ytest) for d in (1, 7, 9, 4, 6, 0, 3, 1)]
    pasos_int = 10
    cuadros = []
    for k in 1:length(secuencia)-1
        za_v, zb_v = Z_vae[secuencia[k], :], Z_vae[secuencia[k+1], :]
        for s in range(0, 1, length = pasos_int + 1)[1:end-1]
            push!(cuadros, (1 - s) .* za_v .+ s .* zb_v)
        end
    end
    fondo = dibujar_puntos(Z_vae, string.(ytest); xlabel = "z₁", ylabel = "z₂")
    function dibujar_interp(z)
        img = como_imagen(vec(decodificar(vae, permutedims(z))))
        q1 = heatmap(img, yflip = true, color = cgrad(:grays, rev = true), clims = (0, 1), colorbar = false,
                     aspect_ratio = 1, framestyle = :none, ticks = false, title = "decodificador(z)",
                     titlefontsize = 10)
        q2 = deepcopy(fondo)
        plot!(q2, markersize = 2, markeralpha = 0.35, legend = false, title = "z en el espacio latente",
              titlefontsize = 10)
        scatter!(q2, [z[1]], [z[2]], color = :black, markersize = 9, markershape = :star5, label = "")
        return plot(q1, q2, layout = (1, 2), size = (760, 360))
    end
    guardar_gif(cuadros, dibujar_interp, "vae_interpolacion.gif"; fps = 8, pausa_final = 0)

    ## 8.7 Esquema de una GAN --------------------------------------------------
    p = lienzo((-0.3, 21.0), (-1.4, 9.4); size = (950, 470))
    ROJO_G, AZUL_D, VERDE_R = RGB(0.99, 0.86, 0.86), RGB(0.86, 0.92, 0.98), RGB(0.88, 0.95, 0.84)
    NARANJA = RGB(0.93, 0.50, 0.15)
    caja!(p, 0.0, 1.0, 2.6, 1.6; relleno = :white, texto = "ruido\nz ~ N(0, I)", tam = 10)
    flecha!(p, 2.7, 1.8, 3.4, 1.8)
    caja!(p, 3.5, 0.6, 3.6, 2.4; relleno = ROJO_G, borde = :crimson, texto = "Generador G\n(red neuronal)", tam = 11)
    caja!(p, 3.5, 5.6, 3.6, 2.0; relleno = VERDE_R, borde = :green4, texto = "datos de\nentrenamiento", tam = 11)
    flecha!(p, 7.2, 1.8, 8.0, 1.8)
    flecha!(p, 7.2, 6.6, 8.0, 6.6)
    # Montones de muestras (generadas y reales)
    for (y0, col, rot) in ((0.9, :crimson, "muestras generadas G(z)"), (5.9, :green4, "muestras reales x"))
        for k in 4:-1:0
            rectangulo!(p, 8.2 + 0.18k, y0 + 0.18k, 1.2, 1.2; relleno = :white, borde = col, ancho = 1)
        end
        texto!(p, 9.3, y0 - 0.45, rot; tam = 9)
    end
    linea!(p, [10.4, 11.0, 11.0], [6.6, 6.6, 4.4]; ancho = 1.5)
    linea!(p, [10.4, 11.0, 11.0], [1.8, 1.8, 3.4]; ancho = 1.5)
    flecha!(p, 11.0, 3.9, 11.9, 3.9)
    caja!(p, 12.0, 2.7, 3.8, 2.4; relleno = AZUL_D, borde = :steelblue, texto = "Discriminador D\nP(real)", tam = 11)
    flecha!(p, 15.9, 4.5, 17.3, 6.2)
    flecha!(p, 15.9, 3.3, 17.3, 1.6)
    caja!(p, 17.4, 5.8, 3.2, 1.3; relleno = :white, texto = "pérdida de D", tam = 10)
    caja!(p, 17.4, 0.7, 3.2, 1.3; relleno = :white, texto = "pérdida de G", tam = 10)
    # Retropropagación (naranja): la pérdida de D actualiza D; la de G atraviesa D y llega a G
    linea!(p, [19.0, 19.0, 14.6], [7.1, 8.3, 8.3]; color = NARANJA, ancho = 2)
    flecha!(p, 14.6, 8.3, 14.6, 5.2; color = NARANJA, ancho = 2)
    texto!(p, 16.8, 8.75, "retropropagación (actualiza D)"; tam = 9, color = NARANJA)
    linea!(p, [19.0, 19.0, 13.2, 13.2], [0.7, -0.6, -0.6, 2.6]; color = NARANJA, ancho = 2)
    linea!(p, [13.2, 5.3], [-0.6, -0.6]; color = NARANJA, ancho = 2, estilo = :dash)
    flecha!(p, 5.3, -0.6, 5.3, 0.5; color = NARANJA, ancho = 2)
    texto!(p, 9.3, -1.05, "retropropagación a través de D (actualiza G)"; tam = 9, color = NARANJA)
    guardar(p, "gan_esquema.png")

    ## 8.8 Una GAN aprende a dibujar un anillo (animación) ---------------------
    # El mismo experimento que el bloque del tema, entrenado a trozos de 100
    # iteraciones (con los mismos optimizadores) para ver cómo evoluciona.
    Random.seed!(2026)
    angulos = 2π .* rand(2000)
    radios = 1 .+ 0.05 .* randn(2000)
    X_anillo = hcat(radios .* cos.(angulos), radios .* sin.(angulos))
    G = Network([Dense(2, 32, relu; init = "he"), Dense(32, 32, relu; init = "he"), Dense(32, 2, lineal)])
    D = Network([Dense(2, 32, relu; init = "he"), Dense(32, 32, relu; init = "he"),
                 Dense(32, 1, sigmoid)]; cost = cross_entropy)
    gan = GAN(G, D, 2)
    opt_G, opt_D = Adam(eta = 0.001, beta1 = 0.5), Adam(eta = 0.001, beta1 = 0.5)
    instantaneas = [(0, generar(gan, 500), Float32[], Float32[])]
    D_real, D_falso = Float32[], Float32[]
    for bloque in 1:40
        h = entrenar_gan!(gan, X_anillo; iteraciones = 100, batch_size = 64, opt_G = opt_G, opt_D = opt_D,
                          verbose = false)
        append!(D_real, h["D_real"]); append!(D_falso, h["D_falso"])
        push!(instantaneas, (100bloque, generar(gan, 500), copy(D_real), copy(D_falso)))
    end
    function dibujar_gan((it, muestras, dr, df))
        q1 = scatter(X_anillo[1:500, 1], X_anillo[1:500, 2], color = :royalblue, alpha = 0.35, markersize = 3,
                     markerstrokewidth = 0, label = "reales", aspect_ratio = 1, xlims = (-2, 2), ylims = (-2, 2),
                     title = "Iteración $it", titlefontsize = 11, legend = :topright)
        scatter!(q1, muestras[:, 1], muestras[:, 2], color = :darkorange, markersize = 3, markerstrokewidth = 0,
                 label = "generadas por G")
        q2 = plot(xlims = (0, 4000), ylims = (0, 1), xlabel = "Iteración", title = "Salida media de D",
                  titlefontsize = 11, legend = :topright)
        hline!(q2, [0.5], color = :gray, linestyle = :dash, label = "")
        if length(dr) ≥ 50
            idx = 1:50:length(dr)-49
            plot!(q2, idx, [mean(dr[i:i+49]) for i in idx], color = :royalblue, linewidth = 2, label = "D(real)")
            plot!(q2, idx, [mean(df[i:i+49]) for i in idx], color = :darkorange, linewidth = 2, label = "D(generado)")
        end
        return plot(q1, q2, layout = (1, 2), size = (860, 400), bottom_margin = 5Plots.mm)
    end
    guardar_gif(instantaneas, dibujar_gan, "gan_anillo.gif"; fps = 4, pausa_final = 6)
end
