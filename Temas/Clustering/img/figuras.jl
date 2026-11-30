#=
FIGURAS DEL TEMA "ALGORITMOS DE CLUSTERING"
===========================================

Genera las figuras propias del tema (Temas/Clustering/index.html) con las
librerías del libro: ML_Basicos.jl (k-medias), Clust.jl (DBSCAN y AGNES) y
Vis.jl (dibujar_puntos, dibujar_dendrograma, animar). Los datos se generan aquí
mismo con semilla fija, así que el resultado es siempre el mismo. Algunas
figuras se usan también en el tema de Modelos Básicos (que las enlaza con
../Clustering/img/...).

CÓMO EJECUTARLO (desde la carpeta raíz del libro; tarda menos de un minuto):

    julia --project=. Temas/Clustering/img/figuras.jl

Escribe en esta misma carpeta (img/):

    densidad_nucleos.gif     densidad estimada con núcleos gaussianos para varios
                             anchos de banda (también en Modelos Básicos)
    ambiguedad_k2_k4.png     los mismos datos, agrupados con K = 2 y con K = 4
                             (también en Modelos Básicos)
    axioma_escala.png        invarianza por escala: los datos y los datos ×2
    axioma_consistencia.png  consistencia: grupos más compactos y más separados
    axioma_riqueza.png       riqueza: varias particiones de los mismos 6 puntos
    imposibilidad.png        esquema de por qué no se pueden cumplir los tres axiomas
    parada_k.png             AGNES parando en k = 2 (viola la riqueza)
    parada_r.png             AGNES parando a distancia r (viola la invarianza por escala)
    parada_escala.png        AGNES parando a distancia αΔ (viola la consistencia)
    kmedias_pasos.gif        las iteraciones de k-medias (también en Modelos Básicos)
    dbscan_pasos.gif         DBSCAN recorriendo una "cara sonriente"
    agnes_pasos.gif          las fusiones de AGNES sobre 12 puntos
    dendrograma_7puntos.png  7 puntos y su dendrograma
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Clust.jl"))     # incluye ML_Basicos.jl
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

# Guarda un GIF con `animar` (Vis.jl) en esta carpeta
function guardar_gif(estados, dibujar, nombre; fps = 2, pasos = true, pausa_final = 3)
    ruta = joinpath(CARPETA, nombre)
    animar(estados, dibujar; fps, archivo = ruta, pasos, pausa_final)
    println("Escrita: ", ruta, " (", round(filesize(ruta) / 1024, digits = 1), " KB)")
end

# Nube de n puntos alrededor de un centro, con desviación s
nube(centro, n, s) = [centro .+ s .* randn(2) for _ in 1:n]

# Mejor de varias ejecuciones de k-medias (la de menor potencial final)
function mejor_k_medias(D, K; repeticiones = 20)
    mejor = nothing
    for _ in 1:repeticiones
        C, Cls, pots = k_medias(D, K)
        if mejor === nothing || pots[end] < mejor[3][end]
            mejor = (C, Cls, pots)
        end
    end
    return mejor
end

# Panel sin ejes (para los esquemas), con los mismos límites en los dos ejes
function panel(titulo, limites)
    return plot(title = titulo, titlefontsize = 10, legend = false, aspect_ratio = :equal,
                xlims = limites, ylims = limites, ticks = false, framestyle = :box,
                background_color_inside = :gray95)
end

# Dibuja los puntos de D (vector de puntos) con un color por grupo
function puntos!(p, D, grupos; tam = 6)
    for (k, g) in enumerate(sort(unique(grupos)))
        idx = findall(==(g), grupos)
        scatter!(p, [D[i][1] for i in idx], [D[i][2] for i in idx],
                 color = PALETA[mod1(k, length(PALETA))], markerstrokecolor = :white,
                 markersize = tam, label = "")
    end
    return p
end

# Flecha de doble punta con un texto en el medio
function flecha_doble!(p, a, b, texto; color = :black, desplaza = (0.0, 0.0), tam = 11)
    plot!(p, [a[1], b[1]], [a[2], b[2]], arrow = arrow(:closed, :both), color = color,
          linewidth = 1.5, label = "")
    if texto != ""
        m = (a .+ b) ./ 2 .+ desplaza
        annotate!(p, m[1], m[2], text(texto, tam, color))
    end
    return p
end

# Etiquetas (1, 2, ...) de los grupos que forma AGNES si solo aplica las fusiones
# a distancia ≤ r (= detenerlo cuando los clusters más cercanos están a más de r;
# con la conexión simple las distancias de fusión nunca bajan)
function agnes_hasta_distancia(D, r)
    _, fusiones = agnes(D, 1; conexion = conexion_simple)
    etiqueta = collect(eachindex(D))
    for (c1, c2, c12, d) in fusiones
        d <= r || break
        etiqueta[c12] .= minimum(c12)
    end
    distintas = sort(unique(etiqueta))
    return [findfirst(==(e), distintas) for e in etiqueta]
end

# Etiquetas de los K grupos de AGNES (conexión simple)
grupos_agnes(D, K) = asignaciones(Dict(enumerate(first(agnes(D, K; conexion = conexion_simple)))), length(D))

distancia_maxima(D) = maximum(eucl(p, q) for p in D for q in D)


##
#= 1. DENSIDAD CON NÚCLEOS PARA VARIOS ANCHOS DE BANDA ========================
Mean-shift y otros métodos de densidad imaginan los datos como "montañas": la
densidad en un punto es la media de campanas de Gauss centradas en los datos,
de anchura h. Con h pequeño cada punto es casi su propia montaña; con h grande,
todo se funde en una sola.
=============================================================================#
Random.seed!(3)
D_dens = vcat(nube([-4.0, 5.5], 40, 1.4), nube([5.0, 3.0], 55, 1.3), nube([9.0, 10.0], 45, 1.2))
densidad(x, y, h) = sum(exp(-((x - p[1])^2 + (y - p[2])^2) / (2h^2)) for p in D_dens) / (length(D_dens) * 2π * h^2)
rx, ry = -9:0.25:15, -3:0.25:15
function dibujar_densidad(h)
    p = dibujar_curvas_nivel((x, y) -> densidad(x, y, h), rx, ry; niveles = 8,
                             titulo = "Densidad estimada, ancho de banda h = $h")
    scatter!(p, first.(D_dens), last.(D_dens), color = :crimson, markersize = 3,
             markerstrokecolor = :white, label = "")
    plot!(p, size = (480, 380), xlabel = "", ylabel = "", legend = false)
    return p
end
guardar_gif([0.4, 0.6, 0.9, 1.3, 1.8, 2.5, 3.5, 5.0], dibujar_densidad, "densidad_nucleos.gif";
            fps = 1, pasos = false, pausa_final = 1)


##
#= 2. ¿DOS GRUPOS O CUATRO? ==================================================#
Random.seed!(11)
D_amb = vcat(nube([0.0, 2.2], 4, 0.45), nube([0.4, 0.0], 4, 0.45),
             nube([4.6, 2.4], 4, 0.4), nube([4.2, 0.2], 4, 0.45))
X_amb = como_matriz(D_amb)
figs = Any[dibujar_puntos(X_amb; titulo = "16 puntos: ¿dos grupos o cuatro?")]
for K in (2, 4)
    C, Cls, pots = mejor_k_medias(D_amb, K)
    push!(figs, dibujar_puntos(X_amb, asignaciones(Cls, length(D_amb)); centros = C,
                               titulo = "K-medias con K = $K"))
end
fig = juntar(figs...)
plot!(fig, legend = false, size = (960, 330), xlabel = "", ylabel = "", left_margin = 2Plots.mm, bottom_margin = 2Plots.mm)
guardar(fig, "ambiguedad_k2_k4.png")


##
#= 3. LOS TRES AXIOMAS DE KLEINBERG ==========================================
El agrupamiento que se dibuja es el de AGNES parando en 3 clusters (que es
invariante por escala y consistente), así que lo que muestran las figuras se
calcula, no se pinta a mano.
=============================================================================#
Random.seed!(5)
centros_ax = [[-1.3, 1.0], [1.4, 1.0], [0.0, -1.3]]
D_ax = vcat([nube(c, 6, 0.45) for c in centros_ax]...)
g_ax = grupos_agnes(D_ax, 3)

# 3a. Invarianza por escala: los datos multiplicados por 2 (mismos ejes)
D_x2 = [2 .* p for p in D_ax]
@assert grupos_agnes(D_x2, 3) == g_ax
lim = (-5, 5)
f1 = puntos!(panel("Datos y su agrupamiento", lim), D_ax, g_ax)
f2 = puntos!(panel("Distancias ×2: el mismo agrupamiento", lim), D_x2, grupos_agnes(D_x2, 3))
fig = plot(f1, f2, layout = (1, 2), size = (640, 320))
guardar(fig, "axioma_escala.png")

# 3b. Consistencia: cada grupo se encoge hacia su centro (×0,5) y los centros se
#     alejan del centro común (×1,8): las distancias dentro de los grupos bajan y
#     las distancias entre grupos suben (lo comprobamos)
D_cons = similar(D_ax)
for g in unique(g_ax)
    idx = findall(==(g), g_ax)
    c = centroide(D_ax[idx])
    for i in idx
        D_cons[i] = 1.8 .* c .+ 0.5 .* (D_ax[i] .- c)
    end
end
for i in eachindex(D_ax), j in eachindex(D_ax)
    if g_ax[i] == g_ax[j]
        @assert eucl(D_cons[i], D_cons[j]) <= eucl(D_ax[i], D_ax[j]) + 1e-12
    else
        @assert eucl(D_cons[i], D_cons[j]) >= eucl(D_ax[i], D_ax[j]) - 1e-12
    end
end
@assert grupos_agnes(D_cons, 3) == g_ax
lim = (-4, 4)
f1 = puntos!(panel("Datos y su agrupamiento", lim), D_ax, g_ax)
f2 = puntos!(panel("Grupos más compactos y más separados:\nel mismo agrupamiento", lim), D_cons, grupos_agnes(D_cons, 3))
fig = plot(f1, f2, layout = (1, 2), size = (640, 350), top_margin = 3Plots.mm)
guardar(fig, "axioma_consistencia.png")

# 3c. Riqueza: seis puntos y algunas de sus particiones (cada fila, una)
particiones = [[1, 1, 1, 1, 1, 1], [1, 1, 1, 2, 2, 2], [1, 1, 2, 2, 3, 3],
               [1, 2, 2, 2, 2, 1], [1, 2, 3, 3, 2, 1], [1, 2, 3, 4, 5, 6]]
fig = plot(legend = false, ticks = false, framestyle = :none, size = (560, 300),
           xlims = (-3.4, 6.6), ylims = (0.3, length(particiones) + 0.9),
           title = "Riqueza: todas estas particiones deben ser posibles", titlefontsize = 10)
for (fila, part) in enumerate(particiones)
    yf = length(particiones) + 1 - fila
    k = length(unique(part))
    annotate!(fig, -0.6, yf, text(k == 1 ? "1 grupo" : "$k grupos", 9, :right))
    for (x, g) in enumerate(part)
        scatter!(fig, [x], [yf], color = PALETA[g], markersize = 9, markerstrokecolor = :white)
    end
end
guardar(fig, "axioma_riqueza.png")


##
#= 4. POR QUÉ NO SE PUEDEN CUMPLIR LOS TRES (esquema) ========================
Los mismos 6 puntos con tres funciones de distancia (d₁, d₂ y λ·d₂, que aparece en dos
recuadros), dibujadas a escala: con λ = 1,9, todas las distancias de λ·d₂ superan a las de d₁
  d₁ ......... f(d₁) = cada punto en su grupo
  d₂ ......... f(d₂) = dos grupos (existe por la RIQUEZA)
  λ·d₂ ....... f(λ·d₂) = los mismos dos grupos (INVARIANZA POR ESCALA)
  λ·d₂ ....... con λ grande, todas las distancias de λ·d₂ son mayores que las
               de d₁, así que λ·d₂ es una variante f(d₁)-consistente de d₁
               (solo crecen distancias entre grupos distintos) y, por la
               CONSISTENCIA, f(λ·d₂) = cada punto en su grupo. ¡Contradicción!
=============================================================================#
seis_d1 = [[0.3 * cos(t), 0.3 * sin(t)] for t in range(π / 2, 5π / 2, length = 7)[1:6]]
seis_d2 = [[-0.3, 0.9], [0.3, 0.95], [0.0, 0.55], [0.35, 0.45], [-0.25, -0.75], [0.25, -0.85]]
dos_grupos = [1, 1, 1, 1, 2, 2]
cada_uno = collect(1:6)
desplazar(D, c; escala = 1.0) = [c .+ escala .* p for p in D]
λ_esc = 1.9
# (a escala: la mayor distancia de d₁ es menor que la menor de λ·d₂)
@assert maximum(eucl(p, q) for p in seis_d1, q in seis_d1) <
        minimum(λ_esc * eucl(p, q) for p in seis_d2, q in seis_d2 if p != q)

fig = plot(legend = false, ticks = false, framestyle = :none, size = (800, 640),
           xlims = (-0.6, 14.6), ylims = (-1.2, 11.6), aspect_ratio = :equal)
cajas = Dict(:d1 => (2.3, 7.8), :ld2b => (10.0, 7.8), :d2 => (2.3, 2.1), :ld2 => (10.0, 2.1))
for (_, (cx, cy)) in cajas
    plot!(fig, Shape(cx .+ [-2, 2, 2, -2], cy .+ [-2, -2, 2, 2]), color = :gray93, linecolor = :gray70)
end
puntos!(fig, desplazar(seis_d1, cajas[:d1]), cada_uno; tam = 7)
puntos!(fig, desplazar(seis_d2, cajas[:d2]), dos_grupos; tam = 7)
puntos!(fig, desplazar(seis_d2, cajas[:ld2]; escala = λ_esc), dos_grupos; tam = 7)
puntos!(fig, desplazar(seis_d2, cajas[:ld2b]; escala = λ_esc), cada_uno; tam = 7)
annotate!(fig, 2.3, 10.4, text("con d₁: cada punto, un grupo", 10))
annotate!(fig, 10.0, 10.4, text("con λ·d₂: cada punto, un grupo", 10))
annotate!(fig, 2.3, -0.45, text("con d₂: dos grupos", 10))
annotate!(fig, 10.0, -0.45, text("con λ·d₂: dos grupos", 10))
flecha_doble!(fig, (4.6, 7.8), (7.7, 7.8), "consistencia"; desplaza = (0.0, 0.45), tam = 10)
flecha_doble!(fig, (2.3, 5.5), (2.3, 4.4), ""; tam = 10)
annotate!(fig, 2.3 + 0.25, 4.95, text("riqueza", 10, :left))
flecha_doble!(fig, (4.6, 2.1), (7.7, 2.1), "invarianza\npor escala"; desplaza = (0.0, 0.6), tam = 10)
flecha_doble!(fig, (10.0, 5.5), (10.0, 4.4), ""; color = :crimson)
plot!(fig, [9.6, 10.4], [4.6, 5.3], color = :crimson, linewidth = 3)
plot!(fig, [9.6, 10.4], [5.3, 4.6], color = :crimson, linewidth = 3)
annotate!(fig, 10.7, 4.95, text("¡dos agrupamientos\ndistintos para la\nmisma distancia λ·d₂!", 10, :crimson, :left))
guardar(fig, "imposibilidad.png")


##
#= 5. TRES FORMAS DE PARAR AGNES, Y EL AXIOMA QUE VIOLA CADA UNA ==============#

# 5a. Parar cuando hay k = 2 clusters: con tres grupos claros, une dos (viola la riqueza)
Random.seed!(8)
D_dos = vcat(nube([0.0, 0.0], 6, 0.35), nube([2.6, 1.6], 6, 0.35))
D_tres = vcat(nube([0.0, 0.0], 5, 0.3), nube([1.0, 3.3], 4, 0.3), nube([3.4, 2.2], 4, 0.3))
lim = (-1.5, 4.8)
f1 = puntos!(panel("Dos grupos: AGNES hasta k = 2 acierta", lim), D_dos, grupos_agnes(D_dos, 2))
f2 = puntos!(panel("Tres grupos: con k = 2 no puede encontrarlos", lim), D_tres, grupos_agnes(D_tres, 2))
guardar(plot(f1, f2, layout = (1, 2), size = (680, 340)), "parada_k.png")

# 5b. Parar cuando los clusters más cercanos están a más de r: al escalar los datos
#     cambia el resultado (viola la invarianza por escala)
Random.seed!(11)
D_r = vcat(nube([-0.55, 0.35], 7, 0.15), nube([0.55, 0.35], 7, 0.15), nube([0.0, -0.6], 6, 0.15))
r = 0.7
g_r1 = agnes_hasta_distancia(D_r, r)
D_r2 = [2.5 .* p for p in D_r]
g_r2 = agnes_hasta_distancia(D_r2, r)
println("Parada a distancia r: ", maximum(g_r1), " grupo(s) y, ×2,5, ", maximum(g_r2), " grupos")
@assert maximum(g_r1) == 1 && maximum(g_r2) == 3
lim = (-2.8, 2.8)
f1 = puntos!(panel("Unir si están a menos de r: 1 grupo", lim), D_r, g_r1)
f2 = puntos!(panel("Los mismos datos ×2,5: 3 grupos", lim), D_r2, g_r2)
for f in (f1, f2)
    flecha_doble!(f, (-2.4, -2.3), (-2.4 + r, -2.3), "r"; desplaza = (0.0, 0.25))
end
guardar(plot(f1, f2, layout = (1, 2), size = (680, 340)), "parada_r.png")

# 5c. Parar cuando los clusters más cercanos están a más de r = α·Δ (Δ = distancia
#     máxima entre puntos): alejar un grupo (cambio consistente) hace crecer Δ y r,
#     y se unen los otros dos (viola la consistencia)
Random.seed!(2)
D_e = vcat(nube([-0.6, 0.9], 6, 0.2), nube([2.0, 1.2], 6, 0.2), nube([-0.2, -0.6], 6, 0.2))
g_e = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3]
α = 0.22
D_e2 = [g == 2 ? p .+ [2.6, 1.9] : p for (p, g) in zip(D_e, g_e)]
for i in eachindex(D_e), j in eachindex(D_e)       # ¿variante consistente?
    if g_e[i] == g_e[j]
        @assert eucl(D_e2[i], D_e2[j]) ≈ eucl(D_e[i], D_e[j])
    else
        @assert eucl(D_e2[i], D_e2[j]) >= eucl(D_e[i], D_e[j]) - 1e-12
    end
end
Δ1, Δ2 = distancia_maxima(D_e), distancia_maxima(D_e2)
ge1 = agnes_hasta_distancia(D_e, α * Δ1)
ge2 = agnes_hasta_distancia(D_e2, α * Δ2)
println("Parada a α·Δ: r = ", round(α * Δ1, digits = 2), " → ", maximum(ge1), " grupos; ",
        "tras alejar un grupo, r = ", round(α * Δ2, digits = 2), " → ", maximum(ge2), " grupos")
@assert maximum(ge1) == 3 && maximum(ge2) == 2
lim = (-1.6, 5.4)
f1 = puntos!(panel("Unir si están a menos de r = αΔ: 3 grupos", lim), D_e, ge1)
f2 = puntos!(panel("Un grupo más lejos: Δ y r crecen, 2 grupos", lim), D_e2, ge2)
for (f, D, Δ) in ((f1, D_e, Δ1), (f2, D_e2, Δ2))
    # Δ: el par de puntos más alejados
    i, j = Tuple(argmax([eucl(p, q) for p in D, q in D]))
    flecha_doble!(f, D[i], D[j], "Δ"; color = :gray30, desplaza = (0.0, 0.3))
    flecha_doble!(f, (-1.3, -1.3), (-1.3 + α * Δ, -1.3), "r"; desplaza = (0.0, 0.3))
end
guardar(plot(f1, f2, layout = (1, 2), size = (680, 340)), "parada_escala.png")


##
#= 6. K-MEDIAS PASO A PASO ====================================================
k-medias llama a `dist(punto, centroide)` para cada punto y cada centroide en
cada iteración: espiando `dist` con `registrar_llamadas` recuperamos los
centroides de cada iteración, sin tocar el algoritmo.
=============================================================================#
Random.seed!(21)
D_km = vcat(nube([0.0, 0.0], 60, 0.7), nube([4.0, 0.5], 60, 0.7), nube([2.0, 3.5], 60, 0.7))
N_km, K_km = length(D_km), 3
dist_reg, llamadas = registrar_llamadas(eucl2)
Random.seed!(4)            # (unos centroides iniciales que necesitan varias iteraciones)
C_fin, Cls_fin, pots_km = k_medias(D_km, K_km; dist = dist_reg)
iteraciones = length(llamadas) ÷ (N_km * K_km)
centroides = [[llamadas[(t - 1) * N_km * K_km + k][2] for k in 1:K_km] for t in 1:iteraciones]
println("k-medias: ", iteraciones, " iteraciones, potencial ", round(pots_km[end], digits = 1))
asignar(C) = [argmin([eucl2(p, c) for c in C]) for p in D_km]
X_km = como_matriz(D_km)
# Fotogramas: centroides iniciales; y en cada iteración, asignar y mover los centroides
fotogramas = Any[(nothing, centroides[1], "Centroides iniciales (al azar)")]
for t in 1:iteraciones
    grupos = asignar(centroides[t])
    push!(fotogramas, (grupos, centroides[t], "Iteración $t: asignar al centroide más cercano"))
    nuevos = [centroide(D_km[findall(==(k), grupos)]) for k in 1:K_km]
    push!(fotogramas, (grupos, nuevos, "Iteración $t: mover cada centroide a la media"))
end
function dibujar_km((grupos, C, titulo))
    if grupos === nothing
        p = dibujar_puntos(X_km; titulo = titulo)
        for k in 1:K_km
            scatter!(p, [C[k][1]], [C[k][2]], color = PALETA[k], markershape = :star5,
                     markersize = 13, markerstrokecolor = :black, label = "")
        end
    else
        p = dibujar_puntos(X_km, grupos; centros = C, titulo = titulo)
    end
    plot!(p, size = (460, 400), legend = false, aspect_ratio = :equal,
          xlims = (-2.5, 6.5), ylims = (-2.5, 6))
    return p
end
guardar_gif(fotogramas, dibujar_km, "kmedias_pasos.gif"; fps = 1, pasos = false)


##
#= 7. DBSCAN SOBRE UNA "CARA SONRIENTE" =======================================
DBSCAN mira el entorno de cada punto una sola vez, y lo hace llamando a
`dist(D[i], D[j])` para todos los j: espiando `dist` (una llamada de cada N)
sabemos en qué orden visita los puntos. Cada fotograma muestra los puntos ya
visitados con su etiqueta final (en gris pequeño, el ruido), y el entorno ε del
último visitado.
=============================================================================#
Random.seed!(7)
cara = [4.0 .* [cos(t), sin(t)] .+ 0.12 .* randn(2) for t in range(0, 2π, length = 140)[1:end-1]]
ojos = vcat(nube([-1.5, 1.4], 25, 0.28), nube([1.5, 1.4], 25, 0.28))
boca = [2.3 .* [cos(t), sin(t)] .+ 0.12 .* randn(2) for t in range(1.15π, 1.85π, length = 50)]
ruido = [[rand() * 10 - 5, rand() * 10 - 5] for _ in 1:14]
D_cara = shuffle(vcat(cara, ojos, boca, ruido))
N_cara = length(D_cara)
ϵ_cara, minpts_cara = 0.55, 4
dist_db, consultas = registrar_llamadas(eucl; cada = N_cara)
etiquetas_cara = dbscan(D_cara, ϵ_cara, minpts_cara; dist = dist_db)
indice = Dict(p => i for (i, p) in enumerate(D_cara))
orden_visita = [indice[c[1]] for c in consultas]
@assert length(orden_visita) == N_cara
println("DBSCAN: ", maximum(etiquetas_cara), " clusters y ", count(==(RUIDO), etiquetas_cara), " puntos de ruido")
X_cara = como_matriz(D_cara)
function dibujar_db(m)
    vistos = orden_visita[1:m]
    resto = orden_visita[m+1:end]
    p = plot(title = "DBSCAN (ε = $ϵ_cara, MinPts = $minpts_cara): $m de $N_cara puntos visitados",
             titlefontsize = 9, legend = false, aspect_ratio = :equal, size = (420, 420),
             xlims = (-5.3, 5.3), ylims = (-5.3, 5.3), ticks = false, framestyle = :box)
    scatter!(p, X_cara[resto, 1], X_cara[resto, 2], color = :gray80, markersize = 3, markerstrokewidth = 0)
    for c in 1:maximum(etiquetas_cara)
        idx = [i for i in vistos if etiquetas_cara[i] == c]
        scatter!(p, X_cara[idx, 1], X_cara[idx, 2], color = PALETA[c], markersize = 4.5, markerstrokecolor = :white)
    end
    idx = [i for i in vistos if etiquetas_cara[i] == RUIDO]
    scatter!(p, X_cara[idx, 1], X_cara[idx, 2], color = :black, markershape = :xcross, markersize = 4)
    if m < N_cara       # entorno del último punto visitado
        q = D_cara[orden_visita[m]]
        t = range(0, 2π, length = 60)
        plot!(p, q[1] .+ ϵ_cara .* cos.(t), q[2] .+ ϵ_cara .* sin.(t), color = :black, linewidth = 1.5)
    end
    return p
end
guardar_gif(unique(round.(Int, range(1, N_cara, length = 30))), dibujar_db, "dbscan_pasos.gif";
            fps = 3, pasos = false, pausa_final = 4)


##
#= 8. AGNES PASO A PASO ========================================================
En cada fotograma, los clusters con más de un punto aparecen rodeados por un
círculo; el que se acaba de formar, en rojo.
=============================================================================#
Random.seed!(12)
D_ag = vcat(nube([0.25, 0.3], 4, 0.07), nube([0.68, 0.75], 5, 0.08), nube([0.75, 0.25], 3, 0.06))
_, fusiones_ag = agnes(D_ag, 1; conexion = conexion_simple)
function dibujar_ag(k)
    # grupos tras las k primeras fusiones
    grupos = [[i] for i in eachindex(D_ag)]
    for (c1, c2, c12, d) in fusiones_ag[1:k]
        filter!(g -> g != c1 && g != c2, grupos)
        push!(grupos, c12)
    end
    titulo = k == 0 ? "Al principio, cada punto es un cluster" :
             "Fusión $k: d = $(round(fusiones_ag[k][4], digits = 2)), quedan $(length(grupos))"
    p = plot(title = titulo, titlefontsize = 10, legend = false, aspect_ratio = :equal,
             size = (400, 400), xlims = (-0.15, 1.15), ylims = (-0.15, 1.15))
    t = range(0, 2π, length = 80)
    for g in grupos
        pts = D_ag[g]
        scatter!(p, first.(pts), last.(pts), color = :royalblue, markersize = 6, markerstrokecolor = :white)
        if length(g) > 1        # rodeamos el cluster con un círculo
            nuevo = k > 0 && g == fusiones_ag[k][3]
            c = centroide(pts)
            radio = maximum(eucl(q, c) for q in pts) + 0.05
            plot!(p, c[1] .+ radio .* cos.(t), c[2] .+ radio .* sin.(t),
                  color = nuevo ? :crimson : :darkorange, linewidth = nuevo ? 2.5 : 1.5)
        end
    end
    return p
end
guardar_gif(0:length(fusiones_ag), dibujar_ag, "agnes_pasos.gif"; fps = 1, pasos = false)


##
#= 9. SIETE PUNTOS Y SU DENDROGRAMA ===========================================
Con `corte`, dibujar_dendrograma colorea los grupos que hay a esa distancia,
en el orden de las hojas (de arriba abajo): calculamos ese mismo orden para
pintar los puntos del mismo color.
=============================================================================#
D_7 = [[1.0, 1.0], [3.0, 2.5], [1.3, 3.9], [7.0, 2.0], [5.0, 6.0], [6.5, 5.5], [6.0, 6.3]]
nombres_7 = ["p$i" for i in 1:7]
_, fusiones_7 = agnes(D_7, 1; conexion = conexion_media)
corte_7 = 3.0
# Orden de las hojas (el mismo recorrido que dibujar_dendrograma)
hijos_7 = Dict(c12 => (c1, c2) for (c1, c2, c12, d) in fusiones_7)
orden_7 = Int[]
recorrer(c) = haskey(hijos_7, c) ? (recorrer(hijos_7[c][1]); recorrer(hijos_7[c][2])) : push!(orden_7, c[1])
recorrer(fusiones_7[end][3])
# Grupos a la distancia del corte, numerados según la primera hoja de cada uno
g_7 = let etiqueta = collect(1:7)
    for (c1, c2, c12, d) in fusiones_7
        d <= corte_7 || break
        etiqueta[c12] .= minimum(c12)
    end
    primeras = unique([etiqueta[i] for i in orden_7])
    [findfirst(==(e), primeras) for e in etiqueta]
end
f1 = plot(title = "7 puntos", titlefontsize = 11, legend = false, aspect_ratio = :equal,
          xlims = (0, 8), ylims = (0, 7.5), size = (420, 380))
for i in 1:7
    scatter!(f1, [D_7[i][1]], [D_7[i][2]], color = PALETA[g_7[i]], markersize = 9, markerstrokecolor = :white)
    annotate!(f1, D_7[i][1] + 0.45, D_7[i][2] + 0.35, text(nombres_7[i], 10))
end
f2 = dibujar_dendrograma(fusiones_7; etiquetas = nombres_7, corte = corte_7,
                         titulo = "Dendrograma (AGNES, conexión media)",
                         xlabel = "distancia entre los clusters que se unen")
fig = plot(f1, f2, layout = (1, 2), size = (860, 360), left_margin = 3Plots.mm, bottom_margin = 4Plots.mm)
guardar(fig, "dendrograma_7puntos.png")
