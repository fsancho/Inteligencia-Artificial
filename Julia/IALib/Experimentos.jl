#============================================================================

Experimentos.jl — Metodología experimental: repetir, describir, estimar y comparar

Un resultado experimental (el acierto de un clasificador, la longitud de la ruta
que encuentra un algoritmo aleatorio, el tiempo de una búsqueda) es una VARIABLE
ALEATORIA: depende de la semilla, de la partición de los datos y del problema
concreto. Esta librería reúne lo necesario para tratarlo como tal, sin paquetes de
estadística: todo se calcula con Random y Statistics, y las distribuciones que
hacen falta (normal y t de Student) se integran numéricamente.

ÍNDICE
  1. Repetir y describir ..... repetir, estadisticos, mostrar_estadisticos,
                               medir_tiempo
  2. Distribuciones .......... cdf_normal, cuantil_normal, cdf_t, cuantil_t
  3. Intervalos .............. error_estandar, intervalo_media, intervalo_bootstrap,
                               intervalo_proporcion, repeticiones_necesarias
  4. Comparar dos ............ prueba_signos, prueba_permutacion, prueba_mcnemar,
                               tamano_efecto, prob_superioridad
  5. Comparar varios ......... correccion_holm, rangos, rangos_medios,
                               prueba_friedman
  6. Validación .............. pliegues, validacion_repetida, validacion_anidada

En Vis.jl: dibujar_cajas, dibujar_emparejados, dibujar_bandas.

CÓMO CARGARLA (desde la carpeta de cualquier práctica):

    include("../../IALib/Experimentos.jl")

============================================================================#

using Random, Statistics
include("Vis.jl")


#============================================================================
1. REPETIR Y DESCRIBIR
============================================================================#

"""
    repetir(f, semillas) -> Vector

Ejecuta `f(semilla)` con cada semilla y devuelve los resultados. Fijar la semilla
de cada repetición hace el experimento REPRODUCIBLE, y usar las mismas semillas con
dos algoritmos permite compararlos por parejas.
"""
repetir(f, semillas) = [f(s) for s in semillas]

"""
    estadisticos(x) -> NamedTuple

Resumen de una muestra: n, media, desviación típica, mínimo, cuartiles (q1, mediana,
q3) y máximo. La media y la desviación describen bien muestras simétricas; con
valores extremos o muestras sesgadas, la mediana y los cuartiles son más fiables.
"""
function estadisticos(x)
    v = collect(Float64, x)
    q1, mediana, q3 = quantile(v, [0.25, 0.5, 0.75])
    return (n = length(v), media = mean(v), desviacion = length(v) > 1 ? std(v) : 0.0,
            minimo = minimum(v), q1 = q1, mediana = mediana, q3 = q3, maximo = maximum(v))
end

"""
    mostrar_estadisticos(["A" => x, "B" => y, ...]; digitos = 3)

Una tabla con los estadísticos de cada muestra, una fila por muestra.
"""
function mostrar_estadisticos(muestras; digitos = 3)
    r(v) = rpad(string(round(v; digits = digitos)), 9)
    ancho = maximum(length(string(n)) for (n, _) in muestras) + 2
    println(rpad("", ancho), "    n  ", rpad("media", 9), rpad("desv.", 9), rpad("mín.", 9), rpad("q1", 9),
            rpad("mediana", 9), rpad("q3", 9), "máx.")
    for (nombre, x) in muestras
        e = estadisticos(x)
        println(rpad(string(nombre), ancho), lpad(e.n, 5), "  ", r(e.media), r(e.desviacion), r(e.minimo),
                r(e.q1), r(e.mediana), r(e.q3), round(e.maximo; digits = digitos))
    end
end

"""
    medir_tiempo(f; repeticiones = 5) -> segundos

El tiempo de `f()` medido bien: una primera llamada que NO se cuenta (en Julia,
la primera vez se compila el código) y la MEDIANA de varias repeticiones (el
tiempo de un ordenador varía de una vez a otra por causas que no controlamos).
"""
function medir_tiempo(f; repeticiones = 5)
    f()                                          # compilar
    return median([@elapsed(f()) for _ in 1:repeticiones])
end


#============================================================================
2. DISTRIBUCIONES (normal y t de Student, sin paquetes de estadística)
============================================================================#

# Integral de f entre a y b por la regla de Simpson (n intervalos, par)
function _integrar(f, a, b; n = 2000)
    h = (b - a) / n
    s = f(a) + f(b)
    for i in 1:n-1
        s += (isodd(i) ? 4 : 2) * f(a + i * h)
    end
    return s * h / 3
end

"P(Z ≤ x) para Z normal estándar, integrando su densidad."
cdf_normal(x) = x < 0 ? 1 - cdf_normal(-x) : 0.5 + _integrar(t -> exp(-t^2 / 2) / sqrt(2π), 0.0, float(x))

# Inversa de una función de distribución creciente, por bisección
function _cuantil(cdf, p; bajo = -50.0, alto = 50.0)
    for _ in 1:100
        medio = (bajo + alto) / 2
        cdf(medio) < p ? (bajo = medio) : (alto = medio)
    end
    return (bajo + alto) / 2
end

"El valor z con P(Z ≤ z) = p (z = 1,96 para p = 0,975)."
cuantil_normal(p) = _cuantil(cdf_normal, p; bajo = -10.0, alto = 10.0)

"""
    cdf_t(x, ν)

P(T ≤ x) para la t de Student con ν grados de libertad. Su densidad es proporcional
a (1 + t²/ν)^(-(ν+1)/2). Con el cambio de variable t = √ν·tan θ, la integral entre
0 y x pasa a ser proporcional a la de cos(θ)^(ν-1) entre 0 y atan(x/√ν), que se
integra numéricamente sin problemas; la constante es la misma integral hasta π/2.
"""
function cdf_t(x, ν)
    x < 0 && return 1 - cdf_t(-x, ν)
    f(θ) = cos(θ)^(ν - 1)
    return 0.5 + 0.5 * _integrar(f, 0.0, atan(x / sqrt(ν))) / _integrar(f, 0.0, π / 2)
end

"El valor t con P(T ≤ t) = p para ν grados de libertad (2,26 para p = 0,975 y ν = 9)."
cuantil_t(p, ν) = _cuantil(x -> cdf_t(x, ν), p; bajo = -100.0, alto = 100.0)


#============================================================================
3. INTERVALOS DE CONFIANZA
============================================================================#

"Error estándar de la media: s/√n. Mide cuánto variaría la media si se repitiera el experimento."
error_estandar(x) = std(x) / sqrt(length(x))

"""
    intervalo_media(x; nivel = 0.95) -> (bajo, alto)

Intervalo de confianza para la media con la t de Student: media ± t·s/√n, con
t el cuantil de la t con n - 1 grados de libertad. Supone que la media es
aproximadamente normal (cierto con muestras no muy pequeñas o datos sin colas largas).
"""
function intervalo_media(x; nivel = 0.95)
    n = length(x)
    t = cuantil_t(1 - (1 - nivel) / 2, n - 1)
    m, e = mean(x), error_estandar(x)
    return (m - t * e, m + t * e)
end

"""
    intervalo_bootstrap(x; estadistico = mean, nivel = 0.95, B = 10_000, semilla = 1) -> (bajo, alto)

Intervalo de confianza BOOTSTRAP (de percentiles) para cualquier estadístico: se
remuestrea x con reemplazamiento B veces, se calcula el estadístico en cada
remuestra y se toman los percentiles (1-nivel)/2 y 1-(1-nivel)/2. No supone
ninguna distribución: la muestra hace de población.
"""
function intervalo_bootstrap(x; estadistico = mean, nivel = 0.95, B = 10_000, semilla = 1)
    rng = MersenneTwister(semilla)
    n = length(x)
    valores = [estadistico(x[rand(rng, 1:n, n)]) for _ in 1:B]
    α = (1 - nivel) / 2
    return (quantile(valores, α), quantile(valores, 1 - α))
end

"""
    intervalo_proporcion(aciertos, n; nivel = 0.95) -> (bajo, alto)

Intervalo de WILSON para una proporción (por ejemplo, el acierto de un clasificador
en n ejemplos de prueba). Funciona bien también con pocas observaciones o con
proporciones cerca de 0 o de 1, donde p ± z·√(p(1-p)/n) falla.
"""
function intervalo_proporcion(aciertos, n; nivel = 0.95)
    z = cuantil_normal(1 - (1 - nivel) / 2)
    p = aciertos / n
    centro = (p + z^2 / (2n)) / (1 + z^2 / n)
    radio = z * sqrt(p * (1 - p) / n + z^2 / (4n^2)) / (1 + z^2 / n)
    return (centro - radio, centro + radio)
end

"""
    repeticiones_necesarias(desviacion, margen; nivel = 0.95) -> n

Cuántas repeticiones hacen falta para que el intervalo de la media tenga un radio
de `margen`, si la desviación típica de una repetición es `desviacion`:
n ≈ (z·σ/margen)². Reducir el margen a la mitad cuesta cuatro veces más.
"""
repeticiones_necesarias(desviacion, margen; nivel = 0.95) =
    ceil(Int, (cuantil_normal(1 - (1 - nivel) / 2) * desviacion / margen)^2)


#============================================================================
4. COMPARAR DOS ALGORITMOS
============================================================================#

# P(X ≥ k) para X binomial(n, 1/2), exacta
_cola_binomial(k, n) = sum(binomial(BigInt(n), j) for j in k:n; init = BigInt(0)) / big(2)^n

"""
    prueba_signos(a, b) -> (gana_a, gana_b, empates, p)

Prueba de los SIGNOS para datos EMPAREJADOS (a[i] y b[i] medidos en la misma
instancia, semilla o partición): cuenta en cuántas parejas gana cada uno (sin los
empates) y calcula la probabilidad de un reparto al menos tan desigual si los dos
fueran igual de buenos (p-valor bilateral, con la binomial exacta). No usa el
tamaño de las diferencias, solo su signo.
"""
function prueba_signos(a, b)
    gana_a, gana_b = count(a .> b), count(a .< b)
    empates = length(a) - gana_a - gana_b
    n = gana_a + gana_b
    p = n == 0 ? 1.0 : min(1.0, Float64(2 * _cola_binomial(max(gana_a, gana_b), n)))
    return (gana_a = gana_a, gana_b = gana_b, empates = empates, p = p)
end

"""
    prueba_permutacion(a, b; emparejada = true, B = 10_000, semilla = 1) -> (diferencia, p)

Prueba de PERMUTACIÓN (o de aleatorización) para la diferencia de medias. Si los
dos algoritmos fueran igual de buenos, las etiquetas «a» y «b» serían
intercambiables: se intercambian al azar B veces y se cuenta en qué proporción
de veces la diferencia es al menos tan grande (en valor absoluto) como la
observada. Esa proporción es el p-valor.
  · emparejada = true: dentro de cada pareja se intercambian a[i] y b[i] (se
    cambia el signo de la diferencia al azar).
  · emparejada = false: se mezclan todos los valores y se reparten al azar.
"""
function prueba_permutacion(a, b; emparejada = true, B = 10_000, semilla = 1)
    rng = MersenneTwister(semilla)
    observada = mean(a) - mean(b)
    extremas = 0
    if emparejada
        d = collect(Float64, a) .- b
        for _ in 1:B
            extremas += abs(mean(d .* rand(rng, (-1, 1), length(d)))) >= abs(observada) - 1e-12
        end
    else
        todos = vcat(collect(Float64, a), b)
        na = length(a)
        for _ in 1:B
            mezcla = shuffle(rng, todos)
            extremas += abs(mean(mezcla[1:na]) - mean(mezcla[na+1:end])) >= abs(observada) - 1e-12
        end
    end
    return (diferencia = observada, p = (extremas + 1) / (B + 1))
end

"""
    prueba_mcnemar(y, pred_a, pred_b) -> (solo_a, solo_b, p)

Prueba de McNEMAR para dos clasificadores en el MISMO conjunto de prueba: solo
importan los ejemplos en que discrepan, los que acierta uno y falla el otro. Si
fueran igual de buenos, esos ejemplos se repartirían a medias: es una prueba de
los signos sobre ellos (binomial exacta).
"""
function prueba_mcnemar(y, pred_a, pred_b)
    acierta_a, acierta_b = pred_a .== y, pred_b .== y
    solo_a, solo_b = count(acierta_a .& .!acierta_b), count(acierta_b .& .!acierta_a)
    n = solo_a + solo_b
    p = n == 0 ? 1.0 : min(1.0, Float64(2 * _cola_binomial(max(solo_a, solo_b), n)))
    return (solo_a = solo_a, solo_b = solo_b, p = p)
end

"""
    tamano_efecto(a, b) -> d

Tamaño del efecto de datos emparejados: la diferencia media dividida por la
desviación típica de las diferencias (d de Cohen para parejas). Dice CUÁNTO
mejor es uno que otro, en unidades de lo que varía de una pareja a otra, algo que
el p-valor no dice: con muchas repeticiones, una diferencia diminuta da un p
pequeñísimo.
"""
function tamano_efecto(a, b)
    d = collect(Float64, a) .- b
    return mean(d) / std(d)
end

"""
    prob_superioridad(a, b) -> probabilidad

La probabilidad de que, en una pareja al azar, a sea mayor que b (los empates
cuentan medio). Es una forma muy directa de expresar un tamaño del efecto.
"""
prob_superioridad(a, b) = (count(a .> b) + count(a .== b) / 2) / length(a)


#============================================================================
5. COMPARAR VARIOS ALGORITMOS
============================================================================#

"""
    correccion_holm(pvalores) -> pvalores ajustados

Corrección de HOLM para comparaciones múltiples. Con muchas comparaciones, alguna
saldrá «significativa» por azar: con 20 pruebas al 5 %, cabe esperar una aunque no
haya ninguna diferencia real. Holm ordena los p-valores de menor a mayor y
multiplica el i-ésimo por (m - i + 1), manteniendo el orden: así, la probabilidad
de declarar alguna diferencia falsa sigue siendo como mucho el nivel elegido.
"""
function correccion_holm(pvalores)
    m = length(pvalores)
    orden = sortperm(pvalores)
    ajustados = zeros(m)
    maximo = 0.0
    for (i, k) in enumerate(orden)
        maximo = max(maximo, min(1.0, (m - i + 1) * pvalores[k]))
        ajustados[k] = maximo
    end
    return ajustados
end

"""
    rangos(fila; mayor_es_mejor = true) -> Vector

Los rangos de los valores de una fila (1 = el mejor), con los empates repartidos
(dos empatados en el segundo puesto reciben 2,5 cada uno).
"""
function rangos(fila; mayor_es_mejor = true)
    v = collect(Float64, fila)
    clave = mayor_es_mejor ? -v : v
    orden = sortperm(clave)
    r = zeros(length(v))
    i = 1
    while i <= length(v)
        j = i
        while j < length(v) && clave[orden[j+1]] == clave[orden[i]]
            j += 1
        end
        r[orden[i:j]] .= (i + j) / 2
        i = j + 1
    end
    return r
end

"""
    rangos_medios(tabla; mayor_es_mejor = true) -> Vector

Con una `tabla` de resultados (una fila por problema o conjunto de datos, una
columna por algoritmo), el rango medio de cada algoritmo: en cada problema se
ordenan los algoritmos y se promedian los puestos. Los rangos no dependen de la
escala de cada problema (un 2 % en un problema fácil y en uno difícil no valen lo mismo).
"""
rangos_medios(tabla; mayor_es_mejor = true) =
    vec(mean(reduce(vcat, [rangos(tabla[i, :]; mayor_es_mejor)' for i in axes(tabla, 1)]); dims = 1))

"""
    prueba_friedman(tabla; mayor_es_mejor = true, B = 10_000, semilla = 1) -> (rangos, estadistico, p)

¿Hay ALGUNA diferencia entre los algoritmos? La prueba de Friedman compara los
rangos medios con los que cabría esperar si todos fueran iguales; su estadístico
crece con la dispersión de los rangos medios. Aquí el p-valor se calcula por
permutación: si los algoritmos fueran iguales, en cada fila cualquier orden de los
rangos sería igual de probable, así que se barajan dentro de cada fila.
"""
function prueba_friedman(tabla; mayor_es_mejor = true, B = 10_000, semilla = 1)
    rng = MersenneTwister(semilla)
    R = reduce(vcat, [rangos(tabla[i, :]; mayor_es_mejor)' for i in axes(tabla, 1)])
    N, k = size(R)
    estad(M) = 12N / (k * (k + 1)) * sum((vec(mean(M; dims = 1)) .- (k + 1) / 2) .^ 2)
    observado = estad(R)
    extremas = 0
    for _ in 1:B
        Rp = reduce(vcat, [shuffle(rng, R[i, :])' for i in 1:N])
        extremas += estad(Rp) >= observado - 1e-12
    end
    return (rangos = vec(mean(R; dims = 1)), estadistico = observado, p = (extremas + 1) / (B + 1))
end


#============================================================================
6. VALIDACIÓN
============================================================================#

"""
    pliegues(n, k; semilla = nothing) -> Vector de vectores de índices

Reparte 1:n al azar en k pliegues de tamaño parecido (para una validación cruzada).
"""
function pliegues(n, k; semilla = nothing)
    rng = semilla === nothing ? Random.default_rng() : MersenneTwister(semilla)
    idx = shuffle(rng, 1:n)
    return [idx[i:k:n] for i in 1:k]
end

"""
    validacion_repetida(evaluar, n; k = 5, repeticiones = 10, semilla = 1) -> Matrix

Validación cruzada de k pliegues REPETIDA con particiones distintas.
`evaluar(entrenamiento, prueba)` recibe los índices de cada parte y devuelve la
métrica. Devuelve una matriz con una fila por repetición y una columna por
pliegue. Con la MISMA semilla, dos modelos se evalúan en las mismas particiones:
sus resultados se pueden comparar por parejas.
"""
function validacion_repetida(evaluar, n; k = 5, repeticiones = 10, semilla = 1)
    resultados = zeros(repeticiones, k)
    for r in 1:repeticiones
        ps = pliegues(n, k; semilla = semilla + r - 1)
        for (j, prueba) in enumerate(ps)
            entrenamiento = setdiff(1:n, prueba)
            resultados[r, j] = evaluar(entrenamiento, prueba)
        end
    end
    return resultados
end

"""
    validacion_anidada(evaluar, n, candidatos; k_externo = 5, k_interno = 5, semilla = 1)
        -> (resultados, elegidos)

Validación cruzada ANIDADA, para estimar el acierto de un modelo cuyos
hiperparámetros también se eligen con los datos. `evaluar(entrenamiento, prueba,
h)` entrena con el hiperparámetro h. En cada pliegue externo, el hiperparámetro se
elige con una validación cruzada INTERNA usando solo los datos de entrenamiento de
ese pliegue, y el pliegue externo, que no ha intervenido en la elección, da una
estimación honesta. Devuelve el resultado de cada pliegue externo y el
hiperparámetro elegido en cada uno.
"""
function validacion_anidada(evaluar, n, candidatos; k_externo = 5, k_interno = 5, semilla = 1)
    resultados, elegidos = Float64[], Any[]
    for (j, prueba) in enumerate(pliegues(n, k_externo; semilla))
        entrenamiento = setdiff(1:n, prueba)
        # Elegir h solo con el entrenamiento de este pliegue
        internos = pliegues(length(entrenamiento), k_interno; semilla = semilla + 1000j)
        media(h) = mean(evaluar(entrenamiento[setdiff(1:length(entrenamiento), p)], entrenamiento[p], h) for p in internos)
        mejor = candidatos[argmax([media(h) for h in candidatos])]
        push!(elegidos, mejor)
        push!(resultados, evaluar(entrenamiento, prueba, mejor))
    end
    return (resultados = resultados, elegidos = elegidos)
end
