#============================================================================

ID3.jl — Árboles de decisión (ID3 con cortes numéricos, al estilo C4.5)

Librería del tema "Árboles de Decisión". Contiene:

  1. Entropía y ganancia de información ... entropia, GI, encontrar_mejor_corte,
                                            encontrar_mejor_atributo
     Otros criterios ...................... gini, ganancia_gini, info_division,
                                            ratio_ganancia (C4.5)
  2. El árbol (estructura Treenode) ....... Treenode, es_hoja, ramas, tamano_arbol
  3. Entrenamiento y predicción ........... id3_train, ID3_predict, camino_prediccion
  4. Poda por error reducido .............. podar
  5. Representación en texto .............. show_arbol
  6. Dibujos (requieren Vis.jl) ........... dibujar_id3
  7. Ensembles: bosques aleatorios ........ bosque_train, bosque_predict
  8. Boosting ............................. adaboost_train, adaboost_predict,
                                            arbol_regresion, gradient_boosting_train,
                                            gradient_boosting_predict

`id3_train` admite dos opciones para cambiar el criterio de selección:
`impureza = gini` (en lugar de la entropía, como CART) y `normalizar = true`
(ratio de ganancia de C4.5), y tres criterios para PARAR ANTES de que el árbol
aprenda el ruido (prepoda): `min_muestras`, `max_profundidad` y `min_ganancia`.
La otra forma de evitarlo, PODAR DESPUÉS el árbol completo con un conjunto de
validación, es `podar` (sección 4).

Lo que no es propio de los árboles se toma de la caja de herramientas común
de ML (`ML_Utils.jl`, que esta librería carga): leer los datos
(`leer_dataset`), dividirlos en entrenamiento y test
(`train_test_split(df, 0.8; semilla)`) y evaluar el modelo
(`matriz_confusion`, `metricas_por_clase`, `accuracy`). La matriz de
confusión se dibuja con `dibujar_matriz_confusion(cm)` de `Vis.jl`.

CÓMO CARGARLA (desde la carpeta ID3):

    include("ID3.jl")
    include("../../IALib/Vis.jl")   # solo si se quieren los dibujos de la sección 6

Los dibujos usan la librería de visualización del libro (`Vis.jl`), que
dibuja cualquier árbol a partir de su raíz y de una función `hijos` (no hace
falta Graphviz).

============================================================================#

# Herramientas comunes de ML: datos, división entrenamiento/test y métricas
include("ML_Utils.jl")

using DataFrames
using StatsBase      # proportionmap (entropía) y mode (clase mayoritaria)


#============================================================================
1. ENTROPÍA Y GANANCIA DE INFORMACIÓN
============================================================================#

# Logaritmo en base 2 "seguro": por convenio, 0 · log2(0) = 0
"Logaritmo en base 2 \"seguro\": devuelve 0 si `x` ≤ 0 (así, en la entropía, 0 · log₂ 0 = 0)."
log2a(x) = (x > 0) ? log2(x) : 0.0

"""
    entropia(y)

Entropía de Shannon de un vector de etiquetas (clases):

    E(S) = ∑_c  -p_c · log2(p_c)

donde p_c es la proporción de ejemplos de la clase c. Vale 0 si todos los
ejemplos son de la misma clase, y 1 si hay dos clases al 50 %.
"""
function entropia(y)
    if length(y) == 0
        return 0.0
    end
    p = collect(values(StatsBase.proportionmap(y)))   # proporción de cada clase
    # (0.0 - ... en vez de -...: con una sola clase la suma es 0.0 y "-0.0" se vería como "-0.0")
    return 0.0 - sum(p .* log2a.(p))
end

"""
    gini(y)

Índice de Gini de un vector de etiquetas (es la medida de impureza de CART):

    Gini(S) = 1 - ∑_c p_c²

Es la probabilidad de equivocarse al etiquetar un ejemplo al azar con una
clase elegida al azar según las proporciones de S. Vale 0 si todos los
ejemplos son de la misma clase, y 0.5 si hay dos clases al 50 %.
"""
function gini(y)
    if length(y) == 0
        return 0.0
    end
    p = collect(values(StatsBase.proportionmap(y)))
    return 1 - sum(p .^ 2)
end

"""
    info_division(valores)

Información de la división (*split information* de C4.5): la entropía de la
distribución de los VALORES del atributo (no de las clases). Es grande si el
atributo divide los datos en muchas partes pequeñas: con un atributo que toma
un valor distinto en cada uno de los n ejemplos, vale log2(n).
"""
info_division(valores) = entropia(valores)

"""
    encontrar_mejor_corte(data, atributo, obj; impureza = entropia, normalizar = false)
        -> (corte, ganancia)

Para un atributo NUMÉRICO, prueba las preguntas `atributo ≤ c`, con `c` el punto
medio entre cada dos valores consecutivos (ordenados) del atributo, y devuelve
el corte con mayor ganancia de información. Si el atributo no permite partir
los datos (un solo valor), devuelve `(nothing, -Inf)`.
Opciones (ver `GI`): `impureza = gini` y `normalizar = true` (ratio de ganancia).
"""
function encontrar_mejor_corte(data, atributo, obj; impureza = entropia, normalizar = false)
    if nrow(data) <= 1
        return nothing, -Inf
    end

    # Valores distintos del atributo, ordenados
    valores_ordenados = sort(unique(data[:, atributo]))
    if length(valores_ordenados) <= 1
        return nothing, -Inf
    end

    # Posibles puntos de corte: puntos medios entre valores consecutivos
    # (redondeados a 2 decimales para que el árbol sea legible)
    puntos_corte = [round((valores_ordenados[i] + valores_ordenados[i+1]) / 2, digits = 2)
                    for i in 1:length(valores_ordenados)-1]

    entropia_total = impureza(data[:, obj])
    mejor_ganancia = -Inf
    mejor_corte    = nothing

    for c in unique(puntos_corte)
        # Dividir los datos en dos grupos: ≤ c y > c
        mascara   = data[:, atributo] .<= c
        data_izq  = data[mascara, :]
        data_dcha = data[.!mascara, :]

        # Por el redondeo, un corte podría dejar vacío uno de los lados (p. ej.,
        # valores 1.621 y 1.624 → corte 1.62). Esa "pregunta" no divide nada y,
        # si se eligiera, la recursión no terminaría: la descartamos.
        if nrow(data_izq) == 0 || nrow(data_dcha) == 0
            continue
        end

        # Entropía ponderada de las dos partes
        prob_izq  = nrow(data_izq) / nrow(data)
        prob_dcha = nrow(data_dcha) / nrow(data)
        entropia_ponderada = prob_izq * impureza(data_izq[:, obj]) +
                             prob_dcha * impureza(data_dcha[:, obj])

        # Ganancia de información de la pregunta "atributo ≤ c"
        ganancia = entropia_total - entropia_ponderada
        if normalizar        # ratio de ganancia: dividir por la información de la división
            ganancia = ganancia / info_division(mascara)
        end

        if ganancia > mejor_ganancia
            mejor_ganancia = ganancia
            mejor_corte = c
        end
    end

    return mejor_corte, mejor_ganancia
end

# Un atributo es continuo si su columna es numérica
"¿Es continuo el `atributo` de la tabla `data`? Lo es si su columna es numérica (entonces ID3 busca un punto de corte)."
es_continuo(data, atributo) = eltype(data[:, atributo]) <: Number

"""
    GI(data, atributo, obj; impureza = entropia, normalizar = false)

Ganancia de información de un atributo respecto al objetivo:

    GI(T, X) = E(T, D) - ∑_v p(v) · E(T, D_v)

Para un atributo numérico, es la ganancia de su mejor corte. Si el atributo
no permite dividir los datos (toma un único valor), devuelve `-Inf`.

Opciones:
- `impureza`: la medida de impureza que se usa en lugar de la entropía `E`
  (por ejemplo, `gini`, como en CART).
- `normalizar = true`: divide la ganancia por la información de la división,
  `info_division`, del atributo (ratio de ganancia de C4.5), que penaliza los
  atributos con muchos valores.
"""
function GI(data, atributo, obj; impureza = entropia, normalizar = false)
    if es_continuo(data, atributo)
        mejor_corte, mejor_ganancia = encontrar_mejor_corte(data, atributo, obj;
                                                            impureza, normalizar)
        return mejor_ganancia
    end

    valores_atributo = unique(data[:, atributo])
    if length(valores_atributo) <= 1
        return -Inf             # pregunta inútil: todos los ejemplos responden lo mismo
    end

    entropia_total     = impureza(data[:, obj])
    entropia_ponderada = 0.0
    for v in valores_atributo
        subdata = data[data[:, atributo] .== v, :]
        prob    = nrow(subdata) / nrow(data)
        entropia_ponderada += prob * impureza(subdata[:, obj])
    end
    ganancia = entropia_total - entropia_ponderada
    if normalizar
        ganancia = ganancia / info_division(data[:, atributo])
    end
    return ganancia
end

"Ratio de ganancia de C4.5: GI(T, X) / info_division(X)."
ratio_ganancia(data, atributo, obj) = GI(data, atributo, obj; normalizar = true)

"Reducción del índice de Gini (el criterio de CART)."
ganancia_gini(data, atributo, obj) = GI(data, atributo, obj; impureza = gini)

"""
    encontrar_mejor_atributo(data, atributos, obj; impureza = entropia, normalizar = false)
        -> (atributo, corte)

SELECCION_ATRIBUTO del tema: devuelve el atributo de mayor ganancia de
información y, si es numérico, su punto de corte (si es categórico, `nothing`).
Si ningún atributo permite dividir los datos, devuelve `(nothing, nothing)`.
Las opciones `impureza` y `normalizar` cambian el criterio (ver `GI`).
"""
function encontrar_mejor_atributo(data, atributos, obj; impureza = entropia, normalizar = false)
    mejor_ganancia = -Inf
    mejor_atr      = nothing
    mejor_corte    = nothing

    for atr in atributos
        if es_continuo(data, atr)
            punto_corte, ganancia = encontrar_mejor_corte(data, atr, obj; impureza, normalizar)
        else
            punto_corte, ganancia = nothing, GI(data, atr, obj; impureza, normalizar)
        end
        if ganancia > mejor_ganancia
            mejor_ganancia = ganancia
            mejor_atr      = atr
            mejor_corte    = punto_corte
        end
    end

    return mejor_atr, mejor_corte
end


#============================================================================
2. EL ÁRBOL (estructura Treenode)

Cada nodo es, o bien un nodo de DECISIÓN (pregunta por un atributo), o bien
una HOJA (nodo respuesta, con una clase):

  - atributo     : atributo por el que se pregunta (`nothing` en las hojas).
  - punto_corte  : si el atributo es numérico, la pregunta es "atributo ≤ corte";
                   si es categórico, `nothing`.
  - hijos        : diccionario  valor de la rama => subárbol. En un atributo
                   categórico, los valores son los del atributo ("Sunny", ...);
                   en uno numérico, las dos ramas "≤ corte" y "> corte".
  - hoja         : la clase que se responde (`nothing` si no es hoja).
  - mayoritaria  : clase más frecuente entre los ejemplos que llegan al nodo.
                   Se usa al predecir si aparece un valor no visto al entrenar.
  - n_ejemplos   : número de ejemplos de entrenamiento que llegan al nodo.

Ejemplo (árbol del Golf, empezando por la raíz):

    Treenode(:Outlook, nothing,
             Dict("Overcast" => Treenode(nothing, nothing, Dict(), "Yes", "Yes", 4),
                  "Sunny"    => ..., "Rain" => ...),
             nothing, "Yes", 14)
============================================================================#

"""
    Treenode()

Nodo de un árbol de decisión de ID3 (el árbol es su nodo raíz). Es un nodo de
DECISIÓN o una HOJA. Campos:
- `atributo`: el atributo por el que pregunta (`nothing` en las hojas);
- `punto_corte`: en un atributo numérico, la pregunta es "atributo ≤ corte";
  en uno categórico, `nothing`;
- `hijos`: diccionario valor de la rama => subárbol (en un corte numérico, las
  ramas "≤ corte" y "> corte"); se recorren en orden con `ramas`;
- `hoja`: la clase que responde (`nothing` si no es hoja);
- `mayoritaria`: la clase más frecuente de los ejemplos que llegan al nodo
  (se responde si aparece un valor no visto al entrenar);
- `n_ejemplos`: cuántos ejemplos de entrenamiento llegan al nodo.

`Treenode()` crea un nodo vacío, que `ID3_train` va rellenando.
"""
mutable struct Treenode
    atributo::Union{Symbol, Nothing}
    punto_corte::Union{Float64, Nothing}
    hijos::Dict{Any, Treenode}
    hoja::Any
    mayoritaria::Any
    n_ejemplos::Int

    Treenode() = new(nothing, nothing, Dict{Any, Treenode}(), nothing, nothing, 0)
end

# Un nodo es hoja si tiene clase de respuesta
"¿Es `nodo` una hoja? Lo es si tiene una clase de respuesta (`nodo.hoja`)."
es_hoja(nodo::Treenode) = !isnothing(nodo.hoja)

# Nombres de las dos ramas de un corte numérico
"Nombre de la rama \"≤ corte\" de un corte numérico (la clave de ese hijo en `hijos`)."
rama_menor(corte) = "≤ $(corte)"
"Nombre de la rama \"> corte\" de un corte numérico (la clave de ese hijo en `hijos`)."
rama_mayor(corte) = "> $(corte)"

"""
    ramas(nodo) -> vector de pares  valor => hijo

Las ramas de un nodo en un orden fijo: en un corte numérico, primero "≤" y
luego ">"; en un atributo categórico, por orden alfabético del valor.
(El diccionario `hijos` no guarda ningún orden.)
"""
function ramas(nodo::Treenode)
    if !isnothing(nodo.punto_corte)
        claves = [rama_menor(nodo.punto_corte), rama_mayor(nodo.punto_corte)]
    else
        claves = sort(collect(keys(nodo.hijos)), by = string)
    end
    return [v => nodo.hijos[v] for v in claves if haskey(nodo.hijos, v)]
end

"""
    tamano_arbol(arbol) -> (nodos, hojas, profundidad)

El tamaño del árbol: cuántos nodos tiene en total, cuántos de ellos son hojas y
su profundidad (el número de preguntas del camino más largo; 0 si el árbol es
una sola hoja). Sirve para comparar un árbol con su versión podada.
"""
function tamano_arbol(nodo::Treenode)
    if es_hoja(nodo)
        return (nodos = 1, hojas = 1, profundidad = 0)
    end
    nodos, hojas, profundidad = 1, 0, 0
    for hijo in values(nodo.hijos)
        t = tamano_arbol(hijo)
        nodos += t.nodos
        hojas += t.hojas
        profundidad = max(profundidad, t.profundidad)
    end
    return (nodos = nodos, hojas = hojas, profundidad = profundidad + 1)
end


#============================================================================
3. ENTRENAMIENTO Y PREDICCIÓN
============================================================================#

"""
    id3_train(data, atributos, objetivo, min_muestras = 2;
              impureza = entropia, normalizar = false, atributos_por_nodo = 0,
              max_profundidad = nothing, min_ganancia = 0.0) -> Treenode

Construye el árbol ID3 (pseudocódigo del tema):

    ID3(D, T)
       Si D expandible:                  (nodo decisión)
          X = SELECCION_ATRIBUTO(D, T)
          Para cada valor v de X:  Conectar Nodo_X --v--> ID3(D_v, T)
       si no:                            (nodo respuesta)
          clase mayoritaria de D

`D` NO es expandible si todos sus ejemplos son de la misma clase (entropía 0),
si no quedan preguntas útiles o si se cumple uno de los criterios de PARADA
TEMPRANA (prepoda), que evitan que el árbol crezca hasta aprender el ruido:
- `min_muestras`: no se divide un nodo con menos ejemplos que este número;
- `max_profundidad = k`: ningún camino hace más de k preguntas (`nothing`: sin límite);
- `min_ganancia = g > 0`: no se divide si la mejor pregunta gana menos que g
  (con el criterio que se esté usando: entropía, Gini o ratio de ganancia).

Atributos categóricos: tras preguntar por ellos se eliminan (ya no dividen más).
Atributos numéricos: se mantienen, porque más abajo puede convenir volver a
preguntar por ellos con otro corte (p. ej. "edad ≤ 30" y luego "edad ≤ 18").

Opciones:
- `impureza = gini`, `normalizar = true`: cambian el criterio de selección
  (índice de Gini de CART, ratio de ganancia de C4.5); ver `GI`.
- `atributos_por_nodo = k > 0`: en cada nodo solo se consideran k atributos
  elegidos AL AZAR (es lo que hace cada árbol de un bosque aleatorio).
"""
function id3_train(data::DataFrame, atributos::Vector{Symbol}, objetivo::Symbol,
                   min_muestras::Int = 2;
                   impureza = entropia, normalizar = false, atributos_por_nodo::Int = 0,
                   max_profundidad::Union{Int, Nothing} = nothing, min_ganancia::Real = 0.0)
    nodo = Treenode()
    nodo.n_ejemplos  = nrow(data)
    nodo.mayoritaria = mode(data[:, objetivo])

    # Casos base (nodo respuesta)
    if length(unique(data[:, objetivo])) == 1          # muestra homogénea: E = 0
        nodo.hoja = first(data[:, objetivo])
        return nodo
    end
    if isempty(atributos) || nrow(data) < min_muestras
        nodo.hoja = nodo.mayoritaria
        return nodo
    end
    if !isnothing(max_profundidad) && max_profundidad <= 0   # ya no se puede preguntar más
        nodo.hoja = nodo.mayoritaria
        return nodo
    end

    # Candidatos: todos los atributos o, en un bosque aleatorio, unos pocos al azar
    candidatos = atributos
    if 0 < atributos_por_nodo < length(atributos)
        candidatos = atributos[randperm(length(atributos))[1:atributos_por_nodo]]
    end

    # Mejor atributo (y punto de corte, si es numérico)
    mejor_at, punto_corte = encontrar_mejor_atributo(data, candidatos, objetivo;
                                                     impureza, normalizar)
    if isnothing(mejor_at)                             # ninguna pregunta divide los datos
        nodo.hoja = nodo.mayoritaria
        return nodo
    end
    if min_ganancia > 0 && GI(data, mejor_at, objetivo; impureza, normalizar) < min_ganancia
        nodo.hoja = nodo.mayoritaria                   # la mejor pregunta aporta demasiado poco
        return nodo
    end
    nodo.atributo    = mejor_at
    nodo.punto_corte = punto_corte

    if !isnothing(punto_corte)
        # Atributo numérico: división binaria por el punto de corte
        mascara = data[:, mejor_at] .<= punto_corte
        subdatas = Dict(rama_menor(punto_corte) => data[mascara, :],
                        rama_mayor(punto_corte) => data[.!mascara, :])
        atributos_hijos = atributos                    # se puede volver a preguntar
    else
        # Atributo categórico: una rama por cada valor
        subdatas = Dict(v => data[data[:, mejor_at] .== v, :]
                        for v in unique(data[:, mejor_at]))
        atributos_hijos = filter(a -> a != mejor_at, atributos)
    end

    # Subárboles (recursión); a los hijos les queda una pregunta menos de profundidad
    profundidad_hijos = isnothing(max_profundidad) ? nothing : max_profundidad - 1
    for (v, subdata) in subdatas
        if nrow(subdata) == 0
            hijo = Treenode()
            hijo.hoja = nodo.mayoritaria
            hijo.mayoritaria = nodo.mayoritaria
        else
            hijo = id3_train(subdata, atributos_hijos, objetivo, min_muestras;
                             impureza, normalizar, atributos_por_nodo,
                             max_profundidad = profundidad_hijos, min_ganancia)
        end
        nodo.hijos[v] = hijo
    end

    return nodo
end

# Rama que sigue una muestra en un nodo de decisión
"""
    rama_de(nodo::Treenode, muestra) -> valor de la rama

La rama que sigue `muestra` (una fila) en el nodo de decisión `nodo`: el valor
de su atributo si es categórico, o "≤ corte" / "> corte" si es numérico.
"""
function rama_de(nodo::Treenode, muestra)
    valor = muestra[nodo.atributo]
    if !isnothing(nodo.punto_corte)
        return valor <= nodo.punto_corte ? rama_menor(nodo.punto_corte) : rama_mayor(nodo.punto_corte)
    end
    return valor
end

"""
    ID3_predict(arbol, muestra::DataFrameRow)
    ID3_predict(arbol, data::DataFrame)

Predice la clase bajando por el árbol desde la raíz hasta una hoja. Si la
muestra tiene un valor que no apareció al entrenar (no hay rama para él), se
responde la clase mayoritaria de los ejemplos que llegaron a ese nodo.
"""
function ID3_predict(nodo::Treenode, muestra::DataFrameRow)
    if es_hoja(nodo)
        return nodo.hoja
    end
    v = rama_de(nodo, muestra)
    if !haskey(nodo.hijos, v)               # valor no visto al entrenar
        return nodo.mayoritaria
    end
    return ID3_predict(nodo.hijos[v], muestra)
end

function ID3_predict(nodo::Treenode, data::DataFrame)
    return [ID3_predict(nodo, data[i, :]) for i in 1:nrow(data)]
end

"""
    camino_prediccion(arbol, muestra) -> vector de nodos

Nodos por los que pasa una muestra al ser clasificada (de la raíz a la hoja).
Es la EXPLICACIÓN de la predicción, y sirve para resaltarla en el dibujo:

    dibujar_id3(arbol; camino = camino_prediccion(arbol, data[1, :]))
"""
function camino_prediccion(nodo::Treenode, muestra)
    camino = [nodo]
    while !es_hoja(nodo)
        v = rama_de(nodo, muestra)
        if !haskey(nodo.hijos, v)
            break
        end
        nodo = nodo.hijos[v]
        push!(camino, nodo)
    end
    return camino
end


#============================================================================
4. PODA POR ERROR REDUCIDO (Reduced Error Pruning, Quinlan 1987)

El árbol que crece hasta que todas sus hojas son homogéneas aprende también el
ruido de los datos. La PODA lo recorta DESPUÉS de construirlo, con un conjunto
de VALIDACIÓN (ejemplos que no se han usado para entrenar, y que tampoco son los
de test, que se reservan para la evaluación final):

    PODAR(nodo, V)                       [V: los ejemplos de validación que llegan a nodo]
       Si nodo es hoja: devolver sus errores en V
       Para cada rama v:  e_v = PODAR(hijo_v, V_v)
       e_subárbol = ∑ e_v                (errores en V si se conserva la pregunta)
       e_hoja     = errores en V respondiendo la clase mayoritaria de nodo
       Si e_hoja ≤ e_subárbol:  convertir nodo en hoja (se poda);  devolver e_hoja
       si no:                   devolver e_subárbol

Se recorre DE ABAJO ARRIBA (primero se podan los hijos, después se decide el
padre), y en caso de empate se poda: a igual error, se prefiere el árbol más
pequeño. La clase de la hoja nueva es la mayoritaria de los ejemplos de
ENTRENAMIENTO que llegaban al nodo (la que ya guarda `nodo.mayoritaria`).
Un nodo al que no llega ningún ejemplo de validación no tiene ningún error que
defender, así que se poda (por eso el conjunto de validación no debe ser
demasiado pequeño).
============================================================================#

"""
    errores_como_hoja(data, objetivo, clase) -> número

Cuántos ejemplos de `data` clasifica mal una hoja que responde siempre `clase`
(los que tienen otro valor en la columna `objetivo`). Es lo que compara la poda
por error reducido: los errores de un nodo como hoja frente a los de su subárbol.
"""
errores_como_hoja(data, objetivo, clase) = count(!=(clase), data[:, objetivo])

"""
    podar!(nodo, validacion, objetivo; traza = false) -> número de errores en `validacion`

Poda por error reducido, EN EL SITIO (modifica el árbol): recorre el árbol de
abajo arriba y convierte en hoja (con su clase mayoritaria) cada nodo de
decisión que, como hoja, no cometería más errores en `validacion` que su
subárbol. Devuelve los errores del árbol podado en `validacion`. Con
`traza = true` escribe cada poda. Ver `podar`, que no modifica el original.
"""
function podar!(nodo::Treenode, validacion::DataFrame, objetivo::Symbol; traza = false)
    if es_hoja(nodo)
        return errores_como_hoja(validacion, objetivo, nodo.hoja)
    end

    # 1. Se podan antes los hijos, cada uno con los ejemplos de validación que bajan por su rama
    ramas_validacion = [rama_de(nodo, validacion[i, :]) for i in 1:nrow(validacion)]
    errores_subarbol = 0
    for (valor, hijo) in ramas(nodo)
        errores_subarbol += podar!(hijo, validacion[ramas_validacion .== Ref(valor), :], objetivo; traza)
    end
    # (los ejemplos con un valor no visto al entrenar no bajan por ninguna rama: el
    #  nodo les responde su clase mayoritaria, como en ID3_predict)
    sin_rama = [!haskey(nodo.hijos, v) for v in ramas_validacion]
    errores_subarbol += errores_como_hoja(validacion[sin_rama, :], objetivo, nodo.mayoritaria)

    # 2. ¿Y si este nodo fuera una hoja?
    errores_hoja = errores_como_hoja(validacion, objetivo, nodo.mayoritaria)
    if errores_hoja <= errores_subarbol
        if traza
            println("Se poda la pregunta por $(nodo.atributo)",
                    isnothing(nodo.punto_corte) ? "" : " ≤ $(nodo.punto_corte)",
                    " ($(nrow(validacion)) ejemplos de validación): errores como subárbol $errores_subarbol, ",
                    "como hoja «$(nodo.mayoritaria)» $errores_hoja")
        end
        nodo.hoja        = nodo.mayoritaria      # el nodo pasa a ser una hoja...
        nodo.atributo    = nothing
        nodo.punto_corte = nothing
        nodo.hijos       = Dict{Any, Treenode}() # ...y su subárbol desaparece
        return errores_hoja
    end
    return errores_subarbol
end

"""
    podar(arbol, validacion, objetivo; traza = false) -> árbol podado

Poda por error reducido (Reduced Error Pruning): devuelve una COPIA del árbol en
la que se ha sustituido por una hoja cada subárbol que no mejora el acierto en el
conjunto de `validacion` (ver `podar!` y la cabecera de esta sección). El árbol
original no cambia, así que se pueden comparar los dos:

    entrenamiento, resto = train_test_split(datos, 0.6; semilla = 1)
    validacion, test     = train_test_split(resto, 0.5; semilla = 1)
    arbol  = id3_train(entrenamiento, atributos, :clase)
    podado = podar(arbol, validacion, :clase)
    tamano_arbol(arbol), tamano_arbol(podado)
"""
function podar(arbol::Treenode, validacion::DataFrame, objetivo::Symbol; traza = false)
    copia = deepcopy(arbol)
    podar!(copia, validacion, objetivo; traza)
    return copia
end


#============================================================================
5. REPRESENTACIÓN EN TEXTO
============================================================================#

"""
    show_arbol(arbol) -> String

Representación en texto del árbol (con número de nodos, hojas y profundidad).
Úsala con `println(show_arbol(arbol))`.
"""
function show_arbol(nodo::Treenode, depth::Int = 0, prefix::String = "")
    function tree_to_string(nodo::Treenode, prof::Int)
        if es_hoja(nodo)
            return "$(prefix * "   "^prof)     ✅ $(nodo.hoja)"
        end

        # Mostrar punto de corte para atributos continuos
        split_info = isnothing(nodo.punto_corte) ? "" : " (corte en $(round(nodo.punto_corte, digits=2)))"
        nodo_str = "$(prefix * "  "^prof)   ❓: $(nodo.atributo)$(split_info)?\n"

        for (valor, hijo) in ramas(nodo)
            hijo_str = tree_to_string(hijo, prof + 1)
            nodo_str *= "$(prefix * "  "^(prof+1)) └─ $(nodo.atributo) $(valor):\n"
            nodo_str *= "$(hijo_str)\n"
        end

        return nodo_str
    end

    info = tamano_arbol(nodo)
    return """
    Representación del Árbol de Decisión

    Información del árbol:
        $(info.nodos) nodos ($(info.hojas) hojas), Profundidad $(info.profundidad)

    Estructura del árbol:
    $(tree_to_string(nodo, 0))
    """
end


#============================================================================
6. DIBUJOS (requieren haber cargado Vis.jl)

El árbol se dibuja con `dibujar_arbol(raiz, hijos; ...)` de Vis.jl. Solo hay
que decirle cuáles son los hijos de un nodo y qué escribir en cada nodo y en
cada arista. Las funciones `hijos_id3`, `etiqueta_id3` y `etiqueta_rama_id3`
son exactamente eso; `dibujar_id3` las junta en una sola llamada.
============================================================================#

# (@__MODULE__: el módulo donde se ha cargado ID3.jl, que no tiene por qué ser Main;
#  p. ej. la sesión de una página en el servidor del libro)
function _requiere_vis()
    if !isdefined(@__MODULE__, :dibujar_arbol)
        error("Para dibujar hay que cargar antes la librería de visualización: include(\"../../IALib/Vis.jl\")")
    end
end

# Hijos de un nodo, en orden (las hojas no tienen)
"""
    hijos_id3(nodo::Treenode) -> Vector{Treenode}

Los hijos de `nodo` en el orden de `ramas` (vacío si es una hoja). Junto con
`etiqueta_id3` y `etiqueta_rama_id3`, permite dibujar el árbol con
`dibujar_arbol` de Vis.jl (es lo que hace `dibujar_id3`).
"""
hijos_id3(nodo::Treenode) = [hijo for (valor, hijo) in ramas(nodo)]

# Texto del nodo: el atributo por el que pregunta, o la clase si es hoja,
# y debajo cuántos ejemplos de entrenamiento llegan a él
"""
    etiqueta_id3(nodo::Treenode) -> String

Texto del nodo al dibujar el árbol: el atributo por el que pregunta (o la
clase, si es una hoja) y debajo, entre paréntesis, cuántos ejemplos de
entrenamiento llegan a él.
"""
function etiqueta_id3(nodo::Treenode)
    # (en un árbol de regresión, la hoja es un número: se redondea para que se lea)
    hoja = nodo.hoja isa AbstractFloat ? round(nodo.hoja, digits = 3) : nodo.hoja
    texto = es_hoja(nodo) ? string(hoja) : string(nodo.atributo)
    return "$texto\n($(nodo.n_ejemplos))"
end

# Texto de la arista padre → hijo: el valor (o el corte) de esa rama
"""
    etiqueta_rama_id3(padre::Treenode, hijo::Treenode) -> String

Texto de la arista padre → hijo al dibujar el árbol: el valor de esa rama
(o el corte, "≤ 2.45"); cadena vacía si `hijo` no cuelga de `padre`.
"""
function etiqueta_rama_id3(padre::Treenode, hijo::Treenode)
    for (valor, h) in padre.hijos
        if h === hijo
            return string(valor)
        end
    end
    return ""
end

# Clases que aparecen en las hojas del árbol (ordenadas)
"Las clases que aparecen en las hojas del árbol que cuelga de `nodo`, sin repetir y ordenadas (por su texto)."
function clases_id3(nodo::Treenode)
    if es_hoja(nodo)
        return [nodo.hoja]
    end
    return sort(unique(vcat([clases_id3(h) for h in values(nodo.hijos)]...)), by = string)
end

"""
    dibujar_id3(arbol; camino = nothing, max_profundidad = 8, tam_texto = 8, titulo)

Dibuja el árbol de decisión: los nodos de decisión muestran el atributo y las
hojas la clase (con un color por clase); en las aristas aparece el valor de la
rama o el corte numérico ("≤ 2.45", "> 2.45"). Entre paréntesis, el número de
ejemplos de entrenamiento que llegan a cada nodo.

- `camino`: nodos a resaltar (ver `camino_prediccion`).
- `max_profundidad`: corta los árboles grandes (los nodos cortados se ven blancos).

Requiere `include("../../IALib/Vis.jl")`.
"""
function dibujar_id3(arbol::Treenode; camino = nothing, max_profundidad = 8, tam_texto = 8,
                     titulo = "Árbol de decisión (ID3)")
    _requiere_vis()
    # Un color (claro, para que se lea el texto) por clase en las hojas; los
    # nodos de decisión, en azul muy claro. Son los mismos tonos, en orden, que
    # usa `dibujar_frontera`, así que una clase tiene el mismo color en los dos dibujos.
    clases = clases_id3(arbol)
    color_clase = Dict(c => COLORES_CLASE[mod1(k, length(COLORES_CLASE))] for (k, c) in enumerate(clases))
    color_nodo(nodo) = es_hoja(nodo) ? color_clase[nodo.hoja] : :aliceblue

    p = dibujar_arbol(arbol, hijos_id3;
                      etiqueta = etiqueta_id3,
                      etiqueta_arista = etiqueta_rama_id3,
                      color = color_nodo,
                      camino = camino,
                      max_profundidad = max_profundidad,
                      tam_texto = tam_texto,
                      titulo = titulo)

    # Detalle técnico: agrandamos la figura para que las cajas (que tienen un
    # tamaño fijo en píxeles) no se monten unas sobre otras.
    hojas, niveles = _hojas_y_niveles(arbol, max_profundidad)
    caja = clamp(6 + 0.45 * tam_texto * _letras_max(arbol, max_profundidad), 12, 60)
    plot!(p, size = (clamp(hojas * (2caja + 30) + 60, 450, 2400),
                     clamp(niveles * (2caja + 70) + 40, 300, 1400)))
    return p
end

# Versiones claras de los colores de PALETA (Vis.jl), en el mismo orden
const COLORES_CLASE = [:lightskyblue, :navajowhite, :palegreen, :lightpink, :plum,
                       :tan, :pink, :lightgray, :khaki, :lightcyan]

# Nº de hojas y de niveles que se ven al dibujar hasta `max_prof`
function _hojas_y_niveles(nodo, max_prof, prof = 0)
    if es_hoja(nodo) || prof == max_prof
        return 1, 1
    end
    hojas, niveles = 0, 0
    for h in values(nodo.hijos)
        hh, nh = _hojas_y_niveles(h, max_prof, prof + 1)
        hojas += hh
        niveles = max(niveles, nh)
    end
    return hojas, niveles + 1
end

# Longitud de la línea de texto más larga entre los nodos que se ven
function _letras_max(nodo, max_prof, prof = 0)
    largo = maximum(length, split(etiqueta_id3(nodo), '\n'))
    if es_hoja(nodo) || prof == max_prof
        return largo
    end
    return max(largo, maximum(_letras_max(h, max_prof, prof + 1) for h in values(nodo.hijos)))
end


#============================================================================
7. ENSEMBLES: BOSQUES ALEATORIOS (Random Forest)

Un ENSEMBLE combina las predicciones de muchos modelos. Un BOSQUE ALEATORIO
entrena muchos árboles distintos y decide por VOTACIÓN. Cada árbol se
diferencia de los demás por dos fuentes de azar:
  - BAGGING (bootstrap aggregating): cada árbol se entrena con una muestra
    de n ejemplos tomada CON REEMPLAZAMIENTO de los n originales (algunos se
    repiten y otros, en torno a un tercio, se quedan fuera);
  - en cada nodo, solo se consideran unos pocos atributos elegidos al azar
    (por defecto, la raíz cuadrada del número de atributos).
Los árboles sueltos tienen mucha varianza (cambian mucho con los datos); al
promediar muchos árboles distintos, esos errores se compensan.
============================================================================#

"""
    bosque_train(data, atributos, objetivo; n_arboles = 25, atributos_por_nodo = 0,
                 min_muestras = 2, semilla = nothing) -> vector de árboles

Entrena un bosque aleatorio de `n_arboles` árboles ID3. Si `atributos_por_nodo`
es 0, se usa la raíz cuadrada (redondeada) del número de atributos.
"""
function bosque_train(data::DataFrame, atributos::Vector{Symbol}, objetivo::Symbol;
                      n_arboles::Int = 25, atributos_por_nodo::Int = 0,
                      min_muestras::Int = 2, semilla = nothing)
    if !isnothing(semilla)
        Random.seed!(semilla)
    end
    if atributos_por_nodo == 0
        atributos_por_nodo = max(1, round(Int, sqrt(length(atributos))))
    end
    n = nrow(data)
    bosque = Treenode[]
    for _ in 1:n_arboles
        muestra = data[rand(1:n, n), :]          # bootstrap: n ejemplos con reemplazamiento
        arbol = id3_train(muestra, atributos, objetivo, min_muestras; atributos_por_nodo)
        push!(bosque, arbol)
    end
    return bosque
end

"""
    bosque_predict(bosque, data::DataFrame)

Cada árbol vota una clase para cada ejemplo; gana la clase más votada.
"""
function bosque_predict(bosque::Vector{Treenode}, data::DataFrame)
    votos = [ID3_predict(arbol, data) for arbol in bosque]   # un vector por árbol
    return [mode([v[i] for v in votos]) for i in 1:nrow(data)]
end


#============================================================================
8. BOOSTING

Un bosque entrena sus árboles por separado y los hace VOTAR por igual. El
BOOSTING los entrena UNO TRAS OTRO, y cada árbol nuevo se fija en lo que los
anteriores hacen mal. Los árboles son pequeños (aprendices DÉBILES: a veces,
de una sola pregunta) y la predicción es una suma PONDERADA de todos ellos.

  · AdaBoost (Freund y Schapire, 1997), para clasificar: cada ejemplo tiene un
    PESO; los que el último árbol clasifica mal ganan peso y el siguiente árbol
    se entrena con una muestra en la que aparecen más a menudo. Cada árbol vota
    con una fuerza α que depende de su error. Con más de dos clases, la versión
    SAMME (Zhu y otros, 2009) solo cambia α.
  · Gradient boosting (Friedman, 2001), aquí para predecir NÚMEROS: cada árbol
    nuevo aprende los RESIDUOS (lo que falta para acertar) de la suma de los
    anteriores, y se suma multiplicado por una tasa de aprendizaje η. Es un
    descenso por gradiente en el que cada paso es un árbol. Necesita ÁRBOLES DE
    REGRESIÓN, cuyas hojas dan un número (la media de sus ejemplos) y cuyas
    preguntas reducen la varianza: son un `Treenode` con hojas numéricas, así
    que ID3_predict y dibujar_id3 sirven tal cual.
============================================================================#

"""
    muestra_ponderada(pesos, n) -> vector de índices

`n` índices elegidos al azar CON reemplazamiento, cada uno con probabilidad
proporcional a su peso (los pesos deben ser ≥ 0). Con pesos iguales, es la
muestra bootstrap de un bosque.
"""
function muestra_ponderada(pesos::AbstractVector, n::Int)
    acumulada = cumsum(pesos) ./ sum(pesos)
    acumulada[end] = 1.0                       # (por si el redondeo deja la última en 0.9999…)
    return [searchsortedfirst(acumulada, rand()) for _ in 1:n]
end

"""
    AdaBoost

Un modelo de AdaBoost: sus árboles, la fuerza α del voto de cada uno, las
clases y, para estudiar el entrenamiento, el error PONDERADO de cada árbol y
los pesos de los ejemplos tras cada ronda.
"""
struct AdaBoost
    arboles::Vector{Treenode}
    alfas::Vector{Float64}
    clases::Vector{Any}
    errores::Vector{Float64}          # error ponderado de cada árbol, en su ronda
    pesos::Vector{Vector{Float64}}    # pesos de los ejemplos DESPUÉS de cada ronda
end

"""
    adaboost_train(data, atributos, objetivo; n_arboles = 50, profundidad = 1,
                   semilla = nothing) -> AdaBoost

AdaBoost (versión SAMME, que vale para cualquier número de clases K):

    pesos wᵢ = 1/n
    para t = 1, …, T:
        árbol hₜ ← id3_train con una muestra de n ejemplos tomados según los pesos
                   (y como mucho `profundidad` preguntas: un aprendiz débil)
        εₜ = Σ wᵢ de los ejemplos que hₜ clasifica mal          (error ponderado)
        αₜ = log((1 - εₜ)/εₜ) + log(K - 1)                     (fuerza de su voto)
        wᵢ ← wᵢ · e^αₜ si hₜ se equivoca con el ejemplo i; después, normalizar
    predicción: la clase c con mayor Σ αₜ de los árboles que votan c

Un árbol que acierta poco más que el azar (εₜ cerca de 1 - 1/K) vota con
fuerza casi 0; uno que no mejora al azar se descarta y se prueba otra muestra.
"""
function adaboost_train(data::DataFrame, atributos::Vector{Symbol}, objetivo::Symbol;
                        n_arboles::Int = 50, profundidad::Int = 1, semilla = nothing)
    semilla === nothing || Random.seed!(semilla)
    n = nrow(data)
    y = data[:, objetivo]
    clases = sort(unique(y), by = string)
    K = length(clases)
    w = fill(1.0 / n, n)
    arboles, alfas, errores, historia = Treenode[], Float64[], Float64[], Vector{Float64}[]
    intentos = 0
    while length(arboles) < n_arboles && intentos < 10n_arboles
        intentos += 1
        muestra = data[muestra_ponderada(w, n), :]
        arbol = id3_train(muestra, atributos, objetivo; max_profundidad = profundidad)
        fallos = ID3_predict(arbol, data) .!= y
        ε = sum(w[fallos])
        ε >= 1 - 1 / K && continue                     # no mejora al azar: otra muestra
        ε = max(ε, 1e-10)                              # (un árbol perfecto: α grande, pero finita)
        α = log((1 - ε) / ε) + log(K - 1)
        w[fallos] .*= exp(α)                           # los fallos ganan peso...
        w ./= sum(w)                                   # ...y los pesos vuelven a sumar 1
        push!(arboles, arbol); push!(alfas, α); push!(errores, ε); push!(historia, copy(w))
    end
    return AdaBoost(arboles, alfas, clases, errores, historia)
end

"""
    adaboost_predict(modelo, data; n = todos) -> vector de clases

Votación PONDERADA: cada árbol suma su α a la clase que predice y gana la
clase con más votos. Con `n`, solo votan los n primeros árboles (para ver
cómo mejora el modelo al añadirlos).
"""
function adaboost_predict(modelo::AdaBoost, data::DataFrame; n::Int = length(modelo.arboles))
    votos = Dict(c => zeros(nrow(data)) for c in modelo.clases)
    for t in 1:min(n, length(modelo.arboles))
        pred = ID3_predict(modelo.arboles[t], data)
        for i in 1:nrow(data)
            votos[pred[i]][i] += modelo.alfas[t]
        end
    end
    return [modelo.clases[argmax([votos[c][i] for c in modelo.clases])] for i in 1:nrow(data)]
end

"""
    mejor_corte_varianza(data, atributo, objetivo) -> (corte, reducción)

Para un atributo numérico, la pregunta `atributo ≤ c` (con c en el punto medio
entre valores consecutivos) que más reduce la SUMA DE CUADRADOS de los errores
cuando cada parte predice su media: el criterio de los árboles de regresión,
que hace el papel de la ganancia de información. `(nothing, 0.0)` si no hay corte.
"""
function mejor_corte_varianza(data, atributo, objetivo)
    x, y = data[:, atributo], Float64.(data[:, objetivo])
    sse(v) = isempty(v) ? 0.0 : sum((v .- sum(v) / length(v)) .^ 2)
    total = sse(y)
    valores = sort(unique(x))
    mejor_corte, mejor_reduccion = nothing, 0.0
    for i in 1:length(valores)-1
        c = (valores[i] + valores[i+1]) / 2
        izq = x .<= c
        reduccion = total - sse(y[izq]) - sse(y[.!izq])
        if reduccion > mejor_reduccion
            mejor_corte, mejor_reduccion = c, reduccion
        end
    end
    return mejor_corte, mejor_reduccion
end

"""
    arbol_regresion(data, atributos, objetivo; max_profundidad = 3, min_muestras = 2) -> Treenode

Un ÁRBOL DE REGRESIÓN (como los de CART): el `objetivo` es un número, cada
hoja predice la MEDIA de sus ejemplos y cada pregunta `x ≤ c` es la que más
reduce la suma de cuadrados de los errores (`mejor_corte_varianza`). Solo con
atributos numéricos. Es un `Treenode` con hojas numéricas: se predice con
`ID3_predict` y se dibuja con `dibujar_id3`.
"""
function arbol_regresion(data::DataFrame, atributos::Vector{Symbol}, objetivo::Symbol;
                         max_profundidad::Int = 3, min_muestras::Int = 2)
    all(a -> es_continuo(data, a), atributos) || error("arbol_regresion solo admite atributos numéricos")
    nodo = Treenode()
    nodo.n_ejemplos = nrow(data)
    media = sum(data[:, objetivo]) / nrow(data)
    nodo.mayoritaria = media                           # (en regresión, lo que se responde por defecto)
    if max_profundidad <= 0 || nrow(data) < min_muestras
        nodo.hoja = media
        return nodo
    end
    mejor_atr, mejor_corte, mejor_reduccion = nothing, nothing, 0.0
    for a in atributos
        c, r = mejor_corte_varianza(data, a, objetivo)
        if c !== nothing && r > mejor_reduccion
            mejor_atr, mejor_corte, mejor_reduccion = a, c, r
        end
    end
    if mejor_atr === nothing                           # ninguna pregunta reduce el error
        nodo.hoja = media
        return nodo
    end
    nodo.atributo, nodo.punto_corte = mejor_atr, mejor_corte
    izq = data[:, mejor_atr] .<= mejor_corte
    nodo.hijos[rama_menor(mejor_corte)] = arbol_regresion(data[izq, :], atributos, objetivo;
                                                          max_profundidad = max_profundidad - 1, min_muestras)
    nodo.hijos[rama_mayor(mejor_corte)] = arbol_regresion(data[.!izq, :], atributos, objetivo;
                                                          max_profundidad = max_profundidad - 1, min_muestras)
    return nodo
end

"""
    GradientBoosting

Un modelo de gradient boosting para regresión: el valor inicial (la media del
objetivo), los árboles, la tasa de aprendizaje η y el error cuadrático medio
de entrenamiento tras cada árbol.
"""
struct GradientBoosting
    inicial::Float64
    arboles::Vector{Treenode}
    eta::Float64
    errores::Vector{Float64}
end

"""
    gradient_boosting_train(data, atributos, objetivo; n_arboles = 100, eta = 0.1,
                            profundidad = 2) -> GradientBoosting

Gradient boosting para regresión con el error cuadrático:

    F₀ = media de y
    para t = 1, …, T:
        rᵢ = yᵢ - F(xᵢ)                 residuos (el gradiente negativo de ½(y - F)²)
        hₜ ← arbol_regresion que predice r a partir de x (con `profundidad` preguntas)
        F ← F + η · hₜ                  un paso pequeño en la dirección de hₜ

Cada árbol corrige lo que les falta a los anteriores. Una η pequeña necesita
más árboles, pero suele generalizar mejor.
"""
function gradient_boosting_train(data::DataFrame, atributos::Vector{Symbol}, objetivo::Symbol;
                                 n_arboles::Int = 100, eta::Real = 0.1, profundidad::Int = 2)
    y = Float64.(data[:, objetivo])
    inicial = sum(y) / length(y)
    F = fill(inicial, length(y))
    arboles, errores = Treenode[], Float64[]
    datos = copy(data[:, atributos])
    for _ in 1:n_arboles
        datos.residuo = y .- F                                 # lo que falta para acertar
        arbol = arbol_regresion(datos, atributos, :residuo; max_profundidad = profundidad)
        F .+= eta .* Float64.(ID3_predict(arbol, datos))
        push!(arboles, arbol)
        push!(errores, sum((y .- F) .^ 2) / length(y))
    end
    return GradientBoosting(inicial, arboles, Float64(eta), errores)
end

"""
    gradient_boosting_predict(modelo, data; n = todos) -> vector de números

F(x) = F₀ + η · Σ hₜ(x), con los n primeros árboles (por defecto, todos).
"""
function gradient_boosting_predict(modelo::GradientBoosting, data::DataFrame; n::Int = length(modelo.arboles))
    F = fill(modelo.inicial, nrow(data))
    for t in 1:min(n, length(modelo.arboles))
        F .+= modelo.eta .* Float64.(ID3_predict(modelo.arboles[t], data))
    end
    return F
end
