#=
FIGURAS DEL TEMA "ÁRBOLES DE DECISIÓN"
=====================================

Genera las figuras propias del tema (Temas/Arboles_de_Decision/index.html) con las
librerías del libro: ID3.jl (entrenar los árboles), Vis.jl (dibujarlos) y
ML_Basicos.jl (k-medias). Todas usan los datos del curso (Golf.csv, Presion.csv) o
datos generados aquí mismo con semilla fija, así que el resultado es siempre el mismo.

CÓMO EJECUTARLO (desde la carpeta raíz del libro):

    julia --project=. Temas/Arboles_de_Decision/img/figuras.jl

Escribe en esta misma carpeta (img/):

    entropia_binaria.png   curva de la entropía binaria E(p)
    golf_arbol.png         el árbol ID3 completo del ejemplo del Golf
    golf_paso1.png         el Golf tras elegir la raíz (Outlook): ramas pendientes
    golf_paso2.png         el Golf tras expandir también la rama Sunny
    presion_paso1.png      el ejemplo de los pacientes tras elegir la raíz
    presion_arbol.png      el árbol completo de los pacientes
    nubes_atributo.png     un atributo de dos dimensiones agrupado con k-medias
    riesgo_arbol.png       un árbol con atributos numéricos y categóricos (C4.5)

Las tablas del tema (los datos del Golf, las tablas de contingencia y las ganancias)
están escritas como tablas de texto en la página; sus números salen de las mismas
funciones (`entropia`, `GI`) que se usan aquí.
=#

ENV["GKSwstype"] = "nul"          # GR sin ventana (y mucho más rápido al guardar)

const RAIZ_LIBRO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "ID3.jl"))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "ML_Basicos.jl"))
include(joinpath(RAIZ_LIBRO, "Julia", "IALib", "Vis.jl"))

const CARPETA = @__DIR__

# Guarda una figura con más resolución que la de pantalla (dpi = 150)
function guardar(p, nombre)
    plot!(p, dpi = 150)
    ruta = joinpath(CARPETA, nombre)
    savefig(p, ruta)
    println("Escrita: ", ruta)
end


##
#= ÁRBOLES A MEDIO CONSTRUIR =================================================
Para enseñar ID3 paso a paso dibujamos el árbol final "cortado": solo se
expanden los nodos de decisión cuyo atributo está en `expandidos`; el resto de
ramas aparecen como nodos PENDIENTES (en blanco, con "?" y el reparto de clases
de los ejemplos que llegan a ellos). Se dibuja con `dibujar_arbol` de Vis.jl,
con los mismos colores y rótulos que `dibujar_id3`.
=============================================================================#

# Un nodo del dibujo: su texto, su color y sus ramas (valor => subnodo)
struct NodoDibujo
    texto::String
    color::Symbol
    ramas::Vector{Pair{String, NodoDibujo}}
end

# Reparto de clases de un vector, p. ej. "2 Yes, 3 No" (clases en orden inverso,
# para que salga primero la positiva: "Yes"/"Sí")
reparto(y) = join(["$(count(==(c), y)) $c" for c in sort(unique(y), rev = true)], ", ")

function arbol_parcial(nodo::Treenode, datos, objetivo, expandidos, color_clase)
    if es_hoja(nodo)
        return NodoDibujo("$(nodo.hoja)\n($(nodo.n_ejemplos))", color_clase[nodo.hoja], [])
    end
    if !(nodo.atributo in expandidos)
        return NodoDibujo("?\n($(reparto(datos[:, objetivo])))", :white, [])
    end
    ramas_dibujo = Pair{String, NodoDibujo}[]
    for (valor, hijo) in ramas(nodo)
        subdatos = datos[datos[:, nodo.atributo] .== valor, :]
        push!(ramas_dibujo, string(valor) => arbol_parcial(hijo, subdatos, objetivo, expandidos, color_clase))
    end
    return NodoDibujo("$(nodo.atributo)\n($(nodo.n_ejemplos))", :aliceblue, ramas_dibujo)
end

function dibujar_parcial(arbol, datos, objetivo, expandidos; titulo = "")
    # Mismos colores por clase que dibujar_id3 (clases ordenadas por su texto)
    clases = sort(unique(datos[:, objetivo]), by = string)
    color_clase = Dict(c => COLORES_CLASE[k] for (k, c) in enumerate(clases))
    raiz = arbol_parcial(arbol, datos, objetivo, expandidos, color_clase)
    hijos(n) = [h for (v, h) in n.ramas]
    function etiqueta_arista(padre, hijo)
        for (v, h) in padre.ramas
            h === hijo && return v
        end
        return ""
    end
    return dibujar_arbol(raiz, hijos; etiqueta = n -> n.texto, color = n -> n.color,
                         etiqueta_arista, max_profundidad = 8, tam_texto = 10,
                         titulo)
end


##
#= 1. ENTROPÍA BINARIA ======================================================#
ps = range(0, 1, length = 201)
H(p) = (p == 0 || p == 1) ? 0.0 : -p * log2(p) - (1 - p) * log2(1 - p)
# (figura pequeña y letra grande: se ve en la columna de notas al margen)
fig = dibujar_curvas(["E(p)" => (ps, H.(ps))]; xlabel = "p", ylabel = "E(p)", titulo = "")
plot!(fig, legend = false, size = (280, 200), xticks = 0:0.5:1, yticks = 0:0.5:1,
      tickfontsize = 10, guidefontsize = 11, left_margin = 1Plots.mm, bottom_margin = 1Plots.mm)
guardar(fig, "entropia_binaria.png")


##
#= 2. EL GOLF: ÁRBOL COMPLETO Y PASOS INTERMEDIOS ============================#
golf = leer_dataset("Golf")
atributos_golf = [:Outlook, :Temp, :Humidity, :Wind]
arbol_golf = id3_train(golf, atributos_golf, :Play)

guardar(dibujar_id3(arbol_golf; tam_texto = 9, titulo = "Golf: árbol de decisión (ID3)"),
        "golf_arbol.png")
guardar(dibujar_parcial(arbol_golf, golf, :Play, [:Outlook];
                        titulo = "Paso 1: la raíz pregunta por Outlook"),
        "golf_paso1.png")
guardar(dibujar_parcial(arbol_golf, golf, :Play, [:Outlook, :Humidity];
                        titulo = "Paso 2: la rama Sunny pregunta por Humidity" ),
        "golf_paso2.png")


##
#= 3. LOS PACIENTES (Presion.csv) ============================================#
presion = leer_dataset("Presion"; delim = ' ')
atributos_presion = propertynames(presion)[1:4]
objetivo_presion = propertynames(presion)[end]
arbol_presion = id3_train(presion, atributos_presion, objetivo_presion)

guardar(dibujar_parcial(arbol_presion, presion, objetivo_presion, [Symbol("Presión Arterial")];
                        titulo = "Primer paso: la raíz pregunta por la presión arterial"),
        "presion_paso1.png")
guardar(dibujar_id3(arbol_presion; tam_texto = 9, titulo = "Administrar tratamiento: árbol completo"),
        "presion_arbol.png")


##
#= 4. UN ATRIBUTO DE DOS DIMENSIONES, AGRUPADO CON K-MEDIAS ==================
Tres nubes de puntos (p. ej. la posición de un cliente en un plano): k-medias
las agrupa y la pregunta del árbol pasa a ser "¿a qué grupo pertenece?".
=============================================================================#
Random.seed!(7)
centros_reales = [(70.0, -4.0), (100.0, 0.0), (125.0, 4.0)]
dispersion = [(9.0, 1.2), (5.0, 1.0), (6.0, 0.6)]
puntos = Vector{Vector{Float64}}()
for ((cx, cy), (sx, sy)) in zip(centros_reales, dispersion), _ in 1:150
    push!(puntos, [cx + sx * randn(), cy + sy * randn()])
end
# k-medias con las dos coordenadas en la misma escala (si no, manda la x)
media_x, desv_x = mean(first.(puntos)), std(first.(puntos))
media_y, desv_y = mean(last.(puntos)), std(last.(puntos))
escalados = [[(p[1] - media_x) / desv_x, (p[2] - media_y) / desv_y] for p in puntos]
C, Cls, _ = k_medias(escalados, 3)
grupo = asignaciones(Cls, length(puntos))
etiqueta_grupo = ["grupo $g" for g in grupo]
X = permutedims(hcat(puntos...))
centros = [[c[1] * desv_x + media_x, c[2] * desv_y + media_y] for c in C]
# (dibujar_puntos pone el centro k del color del k-ésimo grupo en orden: "grupo 1", "grupo 2"...)
fig = dibujar_puntos(X, etiqueta_grupo; centros = permutedims(hcat(centros...)),
                     titulo = "Un atributo de dos dimensiones, en 3 grupos",
                     xlabel = "x", ylabel = "y")
plot!(fig, size = (520, 380))
guardar(fig, "nubes_atributo.png")


##
#= 5. ATRIBUTOS NUMÉRICOS Y CATEGÓRICOS (C4.5) ===============================
Un ejemplo inventado de riesgo de salud: la edad y el peso son numéricos y
"fumador" es categórico. La regla con la que se generan los datos es:
  - menores de 18: riesgo alto si pesan más de 60 kg;
  - de 18 a 30 años: riesgo bajo;
  - mayores de 30: riesgo alto si fuman.
ID3.jl encuentra los cortes numéricos (preguntas "≤ c") por sí solo.
=============================================================================#
Random.seed!(1)
n = 200
edad = rand(10:70, n)
peso = rand(40:100, n)
fumador = rand(["sí", "no"], n)
riesgo = [e < 18 ? (p > 60 ? "alto" : "bajo") :
          e <= 30 ? "bajo" :
          (f == "sí" ? "alto" : "bajo") for (e, p, f) in zip(edad, peso, fumador)]
personas = DataFrame(edad = edad, peso = peso, fumador = fumador, riesgo = riesgo)
arbol_riesgo = id3_train(personas, [:edad, :peso, :fumador], :riesgo)
guardar(dibujar_id3(arbol_riesgo; tam_texto = 9, titulo = "Riesgo (200 personas inventadas)"),
        "riesgo_arbol.png")
