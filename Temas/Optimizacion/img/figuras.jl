#=
FIGURAS DEL TEMA "OPTIMIZACIÓN"
===============================

Genera las figuras y animaciones propias del tema (Temas/Optimizacion/index.html)
con las librerías del libro: Opt.jl (ascenso de colinas, templado simulado,
descenso de gradiente, momento, Nesterov, AdaGrad, RMSprop, Adam) y Vis.jl
(curvas de nivel, superficies, `registrar_llamadas`, `animar`, `juntar`).
Todo lo aleatorio lleva semilla fija: el resultado es siempre el mismo.

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda alrededor de un minuto):

    julia --project=. Temas/Optimizacion/img/figuras.jl

Escribe en esta misma carpeta (img/):

    colinas_superficie.png    paisaje con un máximo local y el global; el ascenso
                              de colinas se queda en el local
    colinas_tres_cimas.png    paisaje 1D con tres cimas (A, B, C): la cima a la
                              que se llega depende del punto de partida
    templado_saltos.png       un templado simulado que salta de colina en colina
                              hasta la más alta (curvas de nivel)
    templado_paisaje.png      esquema 1D: solución inicial, mínimos locales y global,
                              y los empeoramientos que acepta el templado
    gd_derivada_signo.png     el signo de la derivada dice hacia dónde moverse
    gd_gradiente_2d.gif       descenso de gradiente en 2D (curvas de nivel + superficie)
    gd_tasa_aprendizaje.png   tasa de aprendizaje pequeña, adecuada y demasiado grande
    momento_1d.gif            GD frente a GD con momento (función convexa y no convexa)
    nesterov_1d.gif           momento frente a Nesterov (las mismas funciones)
    metodos_1d.gif            GD, momento, AdaGrad, RMSprop y Adam en la función no convexa
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Opt.jl"))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))
using Random, Printf

const CARPETA = @__DIR__

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end

# Guarda una animación (los GIF, con la resolución de pantalla, para que pesen poco)
function guardar_gif(estados, dibujar, nombre; fps = 4)
    ruta = joinpath(CARPETA, nombre)
    animar(estados, dibujar; fps = fps, archivo = ruta, pasos = false, pausa_final = 4)
    println("Escrita: ", ruta, " (", round(filesize(ruta) / 1024, digits = 1), " KB)")
end

# Ejecuta un método de Opt.jl sin sus mensajes ("Convergencia en iteración...")
callado(f) = redirect_stdout(f, devnull)

# Número con coma decimal, para los títulos
coma(x; d = 2) = replace(@sprintf("%.*f", d, x), "." => ",")


##
#= 1. ASCENSO DE COLINAS EN UN PAISAJE CON DOS CIMAS ==========================
Dos colinas gaussianas: una pequeña (máximo local) y una alta (máximo global).
El ascenso de colinas de máxima pendiente (Opt.jl minimiza: Energía = -altura)
sale de una esquina, sube la colina pequeña y se queda en su cima.
=============================================================================#
altura(x, y) = 0.6 * exp(-((x + 1.2)^2 + (y + 0.9)^2) / 0.7) +
               1.0 * exp(-((x - 1.1)^2 + (y - 0.8)^2) / 0.9)
altura(θ) = altura(θ[1], θ[2])

paso_rejilla = 0.15
vecinos_rejilla(s) = [s .+ paso_rejilla .* [dx, dy] for dx in -1:1, dy in -1:1 if (dx, dy) != (0, 0)]
vecinos_espia, visitados = registrar_llamadas(vecinos_rejilla)
cima, _, _ = ascenso_colinas(s -> -altura(s), [-2.8, -2.6], vecinos_espia)
camino = [visitados; [cima]]

fig = dibujar_superficie(altura, -3:0.1:3, -3:0.1:3; trayectorias = ["ascenso de colinas" => camino],
                         titulo = "El ascenso de colinas se queda en la cima pequeña",
                         zlabel = "altura", camara = (25, 35))
scatter!(fig, [1.1], [0.8], [altura(1.1, 0.8) + 0.03], markershape = :star5, markersize = 9,
         color = :crimson, label = "máximo global")
plot!(fig, size = (620, 470))
guardar(fig, "colinas_superficie.png")


##
#= 2. TRES CIMAS (A, B, C): EL RESULTADO DEPENDE DEL PUNTO DE PARTIDA ==========#
perfil(x) = 0.55 * exp(-(x - 1.5)^2 / 0.5) + 1.0 * exp(-(x - 4.0)^2 / 0.6) +
            0.65 * exp(-(x - 6.8)^2 / 0.8) + 0.08
xs = range(0, 8.5, length = 400)

vecinos_1d(x) = [x - 0.15, x + 0.15]
vecinos_espia, visitados = registrar_llamadas(vecinos_1d)
cima_1d, _, _ = ascenso_colinas(x -> -perfil(x), 2.75, vecinos_espia)
camino_1d = [visitados; cima_1d]

fig = plot(xs, perfil.(xs), fillrange = 0, fillcolor = :gray88, color = :gray30, linewidth = 2,
           legend = false, grid = false, axis = false, ticks = false, size = (520, 300),
           ylims = (0, 1.22), title = "¿A qué cima se llega?", titlefontsize = 11)
# Flechitas grises: hacia dónde sube el terreno en cada punto de la ladera
for x in 0.3:0.45:8.2
    dx = 0.2 * sign(perfil(x + 0.01) - perfil(x - 0.01))
    plot!(fig, [x, x + dx], [perfil(x), perfil(x + dx)] .+ 0.03, arrow = true, color = :gray45, linewidth = 1)
end
plot!(fig, camino_1d, perfil.(camino_1d) .+ 0.03, color = :crimson, linewidth = 2.5, arrow = true)
scatter!(fig, [camino_1d[1]], [perfil(camino_1d[1]) + 0.03], color = :salmon, markersize = 8)
for (x, nombre) in [(1.5, "A"), (4.0, "B"), (6.8, "C")]
    annotate!(fig, x, perfil(x) + 0.12, text(nombre, 13))
end
guardar(fig, "colinas_tres_cimas.png")


##
#= 3. EL TEMPLADO SIMULADO SALTA DE COLINA EN COLINA ===========================
Cuatro colinas; la más alta, abajo a la derecha. El templado simulado parte de la
pequeña de abajo a la izquierda. Espiamos `vecino`, que recibe el estado actual en
cada llamada, y nos quedamos con los cambios de estado (los movimientos aceptados).
=============================================================================#
colinas(x, y) = 0.55 * exp(-((x + 2.0)^2 + (y + 1.6)^2) / 0.8) +
                0.70 * exp(-((x - 0.3)^2 + (y - 1.8)^2) / 0.9) +
                0.45 * exp(-((x + 2.0)^2 + (y - 1.9)^2) / 0.6) +
                1.00 * exp(-((x - 2.1)^2 + (y + 1.2)^2) / 0.8)
colinas(θ) = colinas(θ[1], θ[2])

limitar(s) = clamp.(s, -3.5, 3.5)
Random.seed!(1)
vecino_sa(s) = limitar(s .+ 0.35 .* randn(2))
vecino_espia, actuales = registrar_llamadas(vecino_sa)
mejor, _ = SA(s -> -colinas(s), [-2.6, -2.4], 30, vecino_espia, 1e-3, 3.0, false; T0 = 0.15)
# Solo los cambios de estado (el estado actual se repite mientras se rechazan vecinos)
recorrido = [actuales[1]]
for s in actuales
    s != recorrido[end] && push!(recorrido, s)
end
println("Templado: ", length(recorrido), " movimientos aceptados; mejor estado ", round.(mejor, digits = 2))
cada = max(1, length(recorrido) ÷ 80)
recorrido = [recorrido[1:cada:end]; [mejor]]

fig = dibujar_curvas_nivel(colinas, -3.5:0.05:3.5, -3.5:0.05:3.5; relleno = true, niveles = 15,
                           trayectorias = ["templado simulado" => recorrido],
                           titulo = "Templado simulado: baja de una colina para subir a otra")
plot!(fig, size = (560, 470))
guardar(fig, "templado_saltos.png")


##
#= 4. ESQUEMA 1D DEL TEMPLADO SIMULADO =========================================
Una energía con varios mínimos locales. Se marcan la solución inicial, los
mínimos locales, el global y dos empeoramientos (subidas) que el templado puede
aceptar con cierta probabilidad para salir de un mínimo local.
=============================================================================#
energia(x) = 2.6 - 0.9 * exp(-(x - 0.9)^2 / 0.25) - 1.0 * exp(-(x - 3.1)^2 / 0.35) -
             1.5 * exp(-(x - 5.6)^2 / 0.4) - 2.2 * exp(-(x - 8.1)^2 / 0.3) +
             0.45 * exp(-(x - 7.0)^2 / 0.12)
xs = range(0, 9.5, length = 800)
es = energia.(xs)
minimos = [xs[i] for i in 2:length(xs)-1 if es[i] < es[i-1] && es[i] < es[i+1]]
global_x = minimos[argmin(energia.(minimos))]
locales = filter(!=(global_x), minimos)

fig = plot(xs, es, color = :purple, linewidth = 2.5, label = "", grid = false,
           xlabel = "soluciones", ylabel = "energía (coste)", xticks = false, yticks = false,
           size = (620, 360), legend = :bottomleft, ylims = (0, 3.3), left_margin = 5Plots.mm,
           title = "Templado simulado: aceptar empeoramientos para salir de un mínimo local",
           titlefontsize = 10)
for (desde, hasta) in [(locales[2], 4.25), (locales[3], 6.85)]
    plot!(fig, [desde, hasta - 0.05], [energia(desde) + 0.1, energia(hasta) - 0.05], arrow = true,
          color = :crimson, linewidth = 2, label = desde == locales[2] ? "empeoramientos aceptados" : "")
end
scatter!(fig, [1.6], [energia(1.6)], color = :royalblue, markersize = 8, label = "solución inicial")
scatter!(fig, locales, energia.(locales), color = :darkorange, markersize = 7, label = "mínimos locales")
scatter!(fig, [global_x], [energia(global_x)], color = :green3, markersize = 8, label = "mínimo global")
guardar(fig, "templado_paisaje.png")


##
#= 5. EL SIGNO DE LA DERIVADA DICE HACIA DÓNDE MOVERSE ==========================#
J1(θ) = (θ - 2)^2 + 1
dJ1(θ) = 2(θ - 2)
θs = range(-0.6, 4.6, length = 200)
paneles = []
for (θ0, texto) in [(0.6, "J′(θ) < 0: θ debe aumentar"), (3.4, "J′(θ) > 0: θ debe disminuir")]
    p = plot(θs, J1.(θs), color = :royalblue, linewidth = 2.5, legend = false, grid = false,
             xlabel = "θ", ylabel = "J(θ)", ylims = (0, 8.5), title = texto, titlefontsize = 10)
    tangente = [θ0 - 0.6, θ0 + 0.6]
    plot!(p, tangente, J1(θ0) .+ dJ1(θ0) .* (tangente .- θ0), color = :crimson, linewidth = 2.5)
    scatter!(p, [θ0], [J1(θ0)], color = :black, markersize = 5)
    # La flecha: el paso -η·J′(θ) sobre el eje horizontal, y el punto al que lleva
    θ1 = θ0 - 0.35 * dJ1(θ0)
    plot!(p, [θ0, θ1], [0.4, 0.4], arrow = true, color = :darkorange, linewidth = 2.5)
    plot!(p, [θ0, θ0], [0.4, J1(θ0)], color = :gray60, linestyle = :dot)
    scatter!(p, [θ1], [J1(θ1)], color = :darkorange, markersize = 5)
    push!(paneles, p)
end
fig = juntar(paneles...)
plot!(fig, size = (760, 330), left_margin = 3Plots.mm, bottom_margin = 4Plots.mm)
guardar(fig, "gd_derivada_signo.png")


##
#= 6. DESCENSO DE GRADIENTE EN 2D (ANIMACIÓN) ==================================
La función del ejemplo del tema, J(x, y) = x² + 2y² + 2x + 4y + 5, desde (3, 2)
con η = 0,05. En cada fotograma: el punto actual, la flecha −∇J (escalada) y el
camino recorrido, sobre las curvas de nivel y sobre la superficie.
=============================================================================#
J2(θ) = θ[1]^2 + 2θ[2]^2 + 2θ[1] + 4θ[2] + 5
∇J2(θ) = [2θ[1] + 2, 4θ[2] + 4]
∇_espia, puntos = registrar_llamadas(∇J2)
callado(() -> gradient_descent(J2, ∇_espia, [3.0, 2.0]; η = 0.05, max_iter = 24))

function fotograma_gd2d(k)
    camino = puntos[1:k]
    θ = camino[end]
    g = ∇J2(θ)
    izq = dibujar_curvas_nivel(J2, -2.5:0.05:4, -2.5:0.05:3; niveles = 20,
                               trayectorias = ["GD" => camino], titulo = "Paso $(k - 1): J = $(coma(J2(θ)))")
    plot!(izq, [θ[1], θ[1] - 0.12 * g[1]], [θ[2], θ[2] - 0.12 * g[2]], arrow = true,
          color = :black, linewidth = 2, label = "−∇J (escalado)")
    plot!(izq, aspect_ratio = :equal, legend = :topleft)
    der = dibujar_superficie(J2, -2.5:0.15:4, -2.5:0.15:3; trayectorias = ["GD" => camino],
                             titulo = "La misma bajada sobre la superficie", zlabel = "J", camara = (35, 30))
    plot!(der, legend = false)
    return plot(izq, der, layout = (1, 2), size = (820, 360))
end
guardar_gif(1:length(puntos), fotograma_gd2d, "gd_gradiente_2d.gif"; fps = 3)


##
#= 7. LA TASA DE APRENDIZAJE ===================================================
J(θ) = θ² desde θ = 4 con tres tasas de aprendizaje: cada paso se dibuja como
una flecha entre dos puntos de la parábola.
=============================================================================#
J3(θ) = θ[1]^2
∇J3(θ) = [2θ[1]]
paneles = []
for (η, texto) in [(0.05, "η = 0,05: demasiado pequeña"), (0.3, "η = 0,3: adecuada"),
                   (1.05, "η = 1,05: demasiado grande")]
    ∇J3_espia, pts = registrar_llamadas(∇J3)
    callado(() -> gradient_descent(J3, ∇J3_espia, [4.0]; η = η, max_iter = 9))
    θs_gd = first.(pts)
    lim = 1.1 * max(maximum(abs, θs_gd), 4)
    malla = range(-lim, lim, length = 200)
    p = plot(malla, malla .^ 2, color = :royalblue, linewidth = 2, legend = false, grid = false,
             xlabel = "θ", ylabel = "J(θ)", title = texto, titlefontsize = 10,
             xticks = round(Int, lim) > 6 ? (-8:4:8) : (-4:2:4))
    for k in 1:length(θs_gd)-1
        plot!(p, θs_gd[k:k+1], θs_gd[k:k+1] .^ 2, arrow = true, color = :darkorange, linewidth = 1.8)
    end
    scatter!(p, θs_gd, θs_gd .^ 2, color = :darkorange, markersize = 4, markerstrokewidth = 0)
    scatter!(p, [θs_gd[1]], [θs_gd[1]^2], color = :crimson, markersize = 6)
    push!(paneles, p)
end
fig = juntar(paneles...)
plot!(fig, size = (900, 300), left_margin = 4Plots.mm, bottom_margin = 5Plots.mm)
guardar(fig, "gd_tasa_aprendizaje.png")


##
#= 8. MOMENTO, NESTEROV Y MÉTODOS ADAPTATIVOS EN 1D (ANIMACIONES) ===============
Dos funciones de una variable:
  - convexa: f(x) = x², desde x = -8;
  - no convexa: su derivada es 0,1·(x + 2,3)·x·(x - 5,1): un mínimo local en
    x = -2,3, un máximo local en x = 0 y el mínimo global en x = 5,1.
    Se parte de x = -5.
Las trayectorias se obtienen espiando el gradiente (en Nesterov, la función: su
gradiente se evalúa en el punto adelantado).
=============================================================================#
convexa(x) = x^2
d_convexa(x) = 2x
const RAICES = (-2.3, 0.0, 5.1)
d_no_convexa(x) = 0.1 * (x - RAICES[1]) * (x - RAICES[2]) * (x - RAICES[3])
function no_convexa(x)
    a, m, b = RAICES
    s1, s2, s3 = a + m + b, a * m + a * b + m * b, a * m * b
    return 0.1 * (x^4 / 4 - s1 * x^3 / 3 + s2 * x^2 / 2 - s3 * x)
end

# Trayectoria (vector de x) de un método de Opt.jl sobre una función de una variable
function trayectoria(metodo, f, df, x0; kw...)
    F(θ) = f(θ[1])
    dF(θ) = [df(θ[1])]
    if metodo === nesterov
        F_espia, pts = registrar_llamadas(F)
        callado(() -> metodo(F_espia, dF, [x0]; kw..., max_iter = 400, tol = 1e-4))
    else
        dF_espia, pts = registrar_llamadas(dF)
        callado(() -> metodo(F, dF_espia, [x0]; kw..., max_iter = 400, tol = 1e-4))
    end
    return [p[1] for p in pts]
end

# Un panel: la curva y, para cada método, los puntos visitados hasta el paso k
function panel_1d(f, rango, trays, k; titulo = "", leyenda = :top)
    xs = range(rango..., length = 300)
    p = plot(xs, f.(xs), color = :gray50, linewidth = 2, label = "", grid = false,
             xlabel = "x", ylabel = "f(x)", title = titulo, titlefontsize = 10, legend = leyenda)
    for (j, (nombre, t)) in enumerate(trays)
        c = PALETA[j]
        hasta = t[1:min(k, length(t))]
        plot!(p, hasta, f.(hasta), color = c, linewidth = 1.2, alpha = 0.6, label = "",
              marker = :circle, markersize = 2.5, markerstrokewidth = 0)
        scatter!(p, [hasta[end]], [f(hasta[end])], color = c, markersize = 8,
                 label = "$nombre: x = $(coma(hasta[end]))")
    end
    return p
end

# Animación de varios paneles: cada uno (f, rango, trayectorias, título)
function animar_paneles(paneles, nombre; fotogramas = 45, size = (820, 360), leyenda = :top)
    largo = maximum(length(t) for (_, _, trays, _) in paneles for (_, t) in trays)
    salto = max(1, cld(largo, fotogramas))
    ks = [collect(1:salto:largo); largo]
    dibujar(k) = plot([panel_1d(f, r, trays, k; titulo = "$tit (paso $(min(k, largo) - 1))", leyenda = leyenda)
                       for (f, r, trays, tit) in paneles]..., layout = (1, length(paneles)), size = size,
                      left_margin = 3Plots.mm, bottom_margin = 4Plots.mm)
    guardar_gif(ks, dibujar, nombre; fps = 6)
end

tray_conv = Dict(
    "GD" => trayectoria(gradient_descent, convexa, d_convexa, -8.0; η = 0.05),
    "momento" => trayectoria(gd_momentum, convexa, d_convexa, -8.0; η = 0.05, β = 0.9),
    "Nesterov" => trayectoria(nesterov, convexa, d_convexa, -8.0; η = 0.05, β = 0.9))
tray_noconv = Dict(
    "GD" => trayectoria(gradient_descent, no_convexa, d_no_convexa, -5.0; η = 0.05),
    "momento" => trayectoria(gd_momentum, no_convexa, d_no_convexa, -5.0; η = 0.05, β = 0.9),
    "Nesterov" => trayectoria(nesterov, no_convexa, d_no_convexa, -5.0; η = 0.05, β = 0.9),
    "AdaGrad" => trayectoria(adagrad, no_convexa, d_no_convexa, -5.0; η = 1.0),
    "RMSprop" => trayectoria(rmsprop, no_convexa, d_no_convexa, -5.0; η = 0.2),
    "Adam" => trayectoria(adam, no_convexa, d_no_convexa, -5.0; η = 0.8))
for (n, t) in tray_noconv
    println(rpad(n, 9), "→ x = ", round(t[end], digits = 3), " en ", length(t), " pasos")
end

elegir(d, nombres) = [n => d[n] for n in nombres]
animar_paneles([(convexa, (-9, 9), elegir(tray_conv, ["GD", "momento"]), "f(x) = x²"),
                (no_convexa, (-5.5, 7), elegir(tray_noconv, ["GD", "momento"]), "No convexa")],
               "momento_1d.gif")
animar_paneles([(convexa, (-9, 9), elegir(tray_conv, ["momento", "Nesterov"]), "f(x) = x²"),
                (no_convexa, (-5.5, 7), elegir(tray_noconv, ["momento", "Nesterov"]), "No convexa")],
               "nesterov_1d.gif")
animar_paneles([(no_convexa, (-5.5, 7),
                 elegir(tray_noconv, ["GD", "momento", "AdaGrad", "RMSprop", "Adam"]), "Cinco métodos desde x = -5")],
               "metodos_1d.gif"; size = (560, 400), leyenda = :topright)
