#============================================================================

Explicabilidad.jl — Explicar modelos de aprendizaje y medir su equidad

Las herramientas son AGNÓSTICAS del modelo: reciben una función de
predicción, `f(X)`, que toma una matriz con un ejemplo por FILA y devuelve
un vector (clases o números, según la herramienta), así que sirven igual para
una regresión logística, un kNN, un bosque o una red neuronal.

    include("../../IALib/Explicabilidad.jl")

    f(X) = probabilidad(X, W)                       # (de ML.jl)
    importancia_permutacion(X -> f(X) .>= 0.5, X, y)

CONTENIDO
  1. Explicaciones globales ... importancia_permutacion, dependencia_parcial
  2. Explicaciones locales .... explicacion_local (estilo LIME),
                                shapley_prediccion (valores de Shapley)
  3. Equidad .................. metricas_equidad, mostrar_equidad,
                                umbrales_igualdad_oportunidad
  4. Datos de ejemplo ......... prestamos_sinteticos

Convenio de datos (el de ML): X matriz con un ejemplo por FILA, y vector.
Sin paquetes externos: Random, Statistics y LinearAlgebra.

============================================================================#

using Random, Statistics, LinearAlgebra


#============================================================================
1. EXPLICACIONES GLOBALES
   ¿Qué características usa el modelo, en conjunto, y cómo influyen?
============================================================================#

"""
    importancia_permutacion(f, X, y; metrica = acierto, repeticiones = 10, semilla = 1)

IMPORTANCIA POR PERMUTACIÓN de cada característica (columna de `X`): cuánto empeora
la `metrica(y, f(X))` del modelo al BARAJAR esa columna (con lo que se rompe su
relación con `y`, sin cambiar su distribución). Se repite `repeticiones` veces. Devuelve
`(base, media, desviacion)`: la métrica sin barajar y, para cada columna, la caída
media y su desviación típica. Una caída cercana a 0 indica que el modelo apenas
usa esa característica (o que otra correlacionada la sustituye).
"""
function importancia_permutacion(f, X::AbstractMatrix, y::AbstractVector;
                                 metrica = (y, ŷ) -> mean(y .== ŷ), repeticiones::Int = 10, semilla = 1)
    rng = MersenneTwister(semilla)
    base = metrica(y, f(X))
    d = size(X, 2)
    caidas = zeros(repeticiones, d)
    for j in 1:d, r in 1:repeticiones
        Xp = copy(X)
        Xp[:, j] = X[shuffle(rng, 1:size(X, 1)), j]
        caidas[r, j] = base - metrica(y, f(Xp))
    end
    return (base = base, media = vec(mean(caidas, dims = 1)), desviacion = vec(std(caidas, dims = 1)))
end

"""
    dependencia_parcial(f, X, j; valores = nothing, puntos = 20)

DEPENDENCIA PARCIAL de la predicción (numérica: una probabilidad, un valor) respecto
a la característica `j`: para cada valor v de una rejilla (por defecto, `puntos`
valores entre los percentiles 5 y 95 de la columna), se pone v en la columna `j` de
TODOS los ejemplos y se promedia `f`. Devuelve `(valores, media, curvas)`: `curvas[i, k]`
es la predicción del ejemplo i con el valor k (las curvas ICE, una por ejemplo; su
media es la dependencia parcial).
"""
function dependencia_parcial(f, X::AbstractMatrix, j::Int; valores = nothing, puntos::Int = 20)
    col = sort(X[:, j])
    q(p) = col[clamp(round(Int, p * length(col)), 1, length(col))]
    valores = valores === nothing ? collect(range(q(0.05), q(0.95), length = puntos)) : collect(valores)
    curvas = zeros(size(X, 1), length(valores))
    for (k, v) in enumerate(valores)
        Xv = copy(X)
        Xv[:, j] .= v
        curvas[:, k] = f(Xv)
    end
    return (valores = valores, media = vec(mean(curvas, dims = 1)), curvas = curvas)
end


#============================================================================
2. EXPLICACIONES LOCALES
   ¿Por qué el modelo ha dado ESTA predicción a ESTE ejemplo?
============================================================================#

"""
    explicacion_local(f, X, x; n = 1000, ancho = 1.0, λ = 1e-3, semilla = 1)

Explicación LOCAL al estilo de LIME: un modelo LINEAL que imita a `f` (predicción
numérica) CERCA del ejemplo `x`. Se generan `n` puntos alrededor de `x` (ruido
gaussiano con la desviación típica de cada columna de `X`), se calcula `f` en ellos y se
ajusta una regresión lineal ponderada, con más peso cuanto más cerca de `x` (núcleo
gaussiano de `ancho` desviaciones típicas). Devuelve `(intercepto, coeficientes, r2)`:
`coeficientes[j]` es cuánto cambia la predicción, cerca de `x`, al subir la
característica j UNA DESVIACIÓN TÍPICA; `r2`, lo bien que el modelo lineal imita a `f`
en esa zona (cerca de 1: la explicación es fiel).
"""
function explicacion_local(f, X::AbstractMatrix, x::AbstractVector; n::Int = 1000, ancho::Real = 1.0,
                           λ::Real = 1e-3, semilla = 1)
    rng = MersenneTwister(semilla)
    σ = vec(std(X, dims = 1))
    σ[σ .== 0] .= 1
    Z = randn(rng, n, length(x))                     # desplazamientos, en desviaciones típicas
    P = x' .+ Z .* σ'                                # los puntos alrededor de x
    yv = f(P)
    w = exp.(-sum(abs2, Z, dims = 2)[:] ./ (2 * ancho^2 * length(x)))
    A = hcat(ones(n), Z)
    W = Diagonal(w)
    β = (A' * W * A + λ * I) \ (A' * W * yv)
    ajuste = A * β
    media = sum(w .* yv) / sum(w)
    r2 = 1 - sum(w .* (yv .- ajuste) .^ 2) / max(sum(w .* (yv .- media) .^ 2), eps())
    return (intercepto = β[1], coeficientes = β[2:end], r2 = r2)
end

"""
    shapley_prediccion(f, X, x; muestras = 200, semilla = 1)

VALORES DE SHAPLEY de la predicción numérica `f(x)`: cuánto aporta cada característica
a la diferencia entre `f(x)` y la predicción media. Es el reparto "justo" de la teoría
de juegos cooperativos: la aportación media de cada característica cuando se van
"revelando" en un orden al azar. Se estima por muestreo: en cada muestra se elige un
orden al azar y un ejemplo de fondo `z` (una fila de `X`), se parte de `z` y se van
poniendo las características de `x` en ese orden, apuntando cuánto cambia `f` con cada
una. Devuelve `(base, φ)`: `base` es la predicción media con los ejemplos de fondo
usados y `φ[j]` la aportación de la característica j; se cumple (en media)
`base + sum(φ) ≈ f(x)`.
"""
function shapley_prediccion(f, X::AbstractMatrix, x::AbstractVector; muestras::Int = 200, semilla = 1)
    rng = MersenneTwister(semilla)
    d = length(x)
    φ = zeros(d)
    base = 0.0
    for _ in 1:muestras
        z = X[rand(rng, 1:size(X, 1)), :]
        orden = randperm(rng, d)
        # Las d + 1 mezclas: con 0, 1, ..., d características ya tomadas de x
        M = repeat(z', d + 1)
        for (k, j) in enumerate(orden)
            M[k+1:end, j] .= x[j]
        end
        v = f(M)
        base += v[1]
        for (k, j) in enumerate(orden)
            φ[j] += v[k+1] - v[k]
        end
    end
    return (base = base / muestras, φ = φ ./ muestras)
end


#============================================================================
3. EQUIDAD
   ¿Trata el modelo igual a los distintos grupos (por sexo, por edad...)?
   Cada criterio compara una tasa entre los grupos:
     - paridad demográfica:        P(ŷ = 1 | grupo) igual para todos
     - igualdad de oportunidades:  P(ŷ = 1 | y = 1, grupo) (la TPR) igual
     - igualdad de probabilidades: además, P(ŷ = 1 | y = 0, grupo) (la FPR) igual
     - paridad predictiva:         P(y = 1 | ŷ = 1, grupo) (la precisión) igual
   En general NO se pueden cumplir todos a la vez.
============================================================================#

"""
    metricas_equidad(y, ŷ, grupo; positivo = 1)

Para cada valor de `grupo`, el número de ejemplos y las tasas que comparan los
criterios de equidad: `positivos` (P(ŷ = positivo), paridad demográfica), `tpr`
(P(ŷ = positivo | y = positivo), igualdad de oportunidades), `fpr` (P(ŷ = positivo |
y ≠ positivo)), `precision` (P(y = positivo | ŷ = positivo), paridad predictiva),
`base` (P(y = positivo): la tasa real de positivos del grupo) y `acierto`.
Devuelve un diccionario grupo => NamedTuple.
"""
function metricas_equidad(y::AbstractVector, ŷ::AbstractVector, grupo::AbstractVector; positivo = 1)
    resultado = Dict{Any, Any}()
    tasa(num, den) = den == 0 ? NaN : num / den
    for g in sort(unique(grupo); by = string)
        i = findall(==(g), grupo)
        yp, yr = ŷ[i] .== positivo, y[i] .== positivo
        resultado[g] = (n = length(i), base = mean(yr), positivos = mean(yp),
                        tpr = tasa(sum(yp .& yr), sum(yr)), fpr = tasa(sum(yp .& .!yr), sum(.!yr)),
                        precision = tasa(sum(yp .& yr), sum(yp)), acierto = mean(yp .== yr))
    end
    return resultado
end

"""
    mostrar_equidad(metricas)

Escribe las métricas de `metricas_equidad` como una tabla, un grupo por fila.
"""
function mostrar_equidad(m::AbstractDict)
    println(rpad("grupo", 10), rpad("n", 7), rpad("base", 8), rpad("positivos", 11), rpad("TPR", 8),
            rpad("FPR", 8), rpad("precisión", 11), "acierto")
    r(x) = isnan(x) ? "—" : string(round(x, digits = 3))
    for g in sort(collect(keys(m)); by = string)
        v = m[g]
        println(rpad(string(g), 10), rpad(v.n, 7), rpad(r(v.base), 8), rpad(r(v.positivos), 11), rpad(r(v.tpr), 8),
                rpad(r(v.fpr), 8), rpad(r(v.precision), 11), r(v.acierto))
    end
end

"""
    umbrales_igualdad_oportunidad(puntuaciones, y, grupo; tpr = 0.8, positivo = 1)

Un UMBRAL por grupo para que la tasa de verdaderos positivos (TPR) sea la misma en
todos, `tpr`: el mayor umbral con el que se aprueba al menos esa fracción de los
positivos reales del grupo. Es la corrección por posprocesamiento de la igualdad de
oportunidades: el modelo no cambia, solo dónde se corta su puntuación.
Devuelve un diccionario grupo => umbral (se clasifica como positivo si
puntuación ≥ umbral).
"""
function umbrales_igualdad_oportunidad(puntuaciones::AbstractVector, y::AbstractVector, grupo::AbstractVector;
                                       tpr::Real = 0.8, positivo = 1)
    umbrales = Dict{Any, Float64}()
    for g in unique(grupo)
        s = sort(puntuaciones[(grupo .== g) .& (y .== positivo)]; rev = true)
        isempty(s) && error("el grupo $g no tiene positivos reales")
        k = clamp(ceil(Int, tpr * length(s)), 1, length(s))
        umbrales[g] = s[k]
    end
    return umbrales
end


#============================================================================
4. DATOS DE EJEMPLO
============================================================================#

"""
    X, y, grupo, nombres = prestamos_sinteticos(n; sesgo_historico = 0.0, semilla = 1)

Un conjunto de datos INVENTADO de solicitudes de préstamo, para estudiar la equidad.
Hay dos grupos, `"A"` y `"B"` (un atributo protegido), y cuatro características:
`ingresos` (en miles; el grupo B, de media, algo menores), `deuda`, `antiguedad`
(años en el empleo) y `zona` (1 o 0; muy relacionada con el grupo, pero sin
relación directa con la devolución: un VARIABLE PROXY). Que se devuelva el préstamo
(`y = 1`) depende solo de ingresos, deuda y antigüedad. Con `sesgo_historico > 0`,
una fracción de los préstamos del grupo B que se devolvieron aparecen como no
devueltos: etiquetas sesgadas, como las de decisiones humanas pasadas.
"""
function prestamos_sinteticos(n::Int; sesgo_historico::Real = 0.0, semilla = 1)
    rng = MersenneTwister(semilla)
    grupo = [rand(rng) < 0.6 ? "A" : "B" for _ in 1:n]
    ingresos = [max(5.0, (g == "A" ? 32.0 : 27.0) + 8 * randn(rng)) for g in grupo]
    deuda = [max(0.0, 10 + 5 * randn(rng)) for _ in 1:n]
    antiguedad = [max(0.0, 6 + 4 * randn(rng)) for _ in 1:n]
    zona = [Float64((g == "B") == (rand(rng) < 0.85)) for g in grupo]   # 85 % de B en la zona 1
    puntuacion = 0.15 .* (ingresos .- 30) .- 0.2 .* (deuda .- 10) .+ 0.15 .* (antiguedad .- 6) .+ 0.8
    y = [rand(rng) < 1 / (1 + exp(-s)) ? 1 : 0 for s in puntuacion]
    for i in 1:n
        if grupo[i] == "B" && y[i] == 1 && rand(rng) < sesgo_historico
            y[i] = 0
        end
    end
    X = hcat(ingresos, deuda, antiguedad, zona)
    return X, y, grupo, ["ingresos", "deuda", "antiguedad", "zona"]
end
