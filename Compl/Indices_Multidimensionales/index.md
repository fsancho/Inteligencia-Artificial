# Algoritmos multidimensionales e iteración.

Julia facilita la escritura de algoritmos multidimensionales elegantes y eficientes. Las nuevas capacidades se basan en dos pilares: un iterador llamado `CartesianIndices` y sofisticados mecanismos de indexación de arrays.

Estos iteradores son engañosamente simples. Sin embargo, como muchos conceptos simples, las implicaciones pueden tardar un tiempo en asimilarse. También es posible confundir estas técnicas con `Base.Cartesian`, que es un enfoque completamente diferente (y más laborioso) para resolver el mismo problema. Aunque hay algunas ocasiones en las que `Base.Cartesian` resulta útil o necesario, para muchos problemas la aproximación por medio de `CartesianIndices` representa un enfoque más sencillo.

Presentaremos estos iteradores con una extensión de un ejemplo tomado del manual de Julia.

## `eachindex`, `CartesianIndex`, y `CartesianIndices`

Hay dos formas *predeterminadas* recomendadas para iterar sobre los elementos de un `AbstractArray`: 
1. Si no necesitas un índice asociado con cada elemento, puedes usar

    ```julia
    for a in A    # A es un AbstractArray
        # Código que usa a
    end
    ```

2. Si, en cambio, también necesitas el índice, puedes usar

    ```julia
    for i in eachindex(A)
        # Código que usa i y/o A[i]
    end
    ```

    En algunos casos, la primera línea de este bucle se expande a `for i = 1:length(A)`, donde `i` es solo un número entero. Sin embargo, en otros casos, la expansión más natural es:

    ```julia
    for i in CartesianIndices(A)
        # i es ahora un CartesianIndex
        # Código que usa i y/o A[i]
    end
    ```

    Puedes hacer la prueba haciendo lo siguiente:

    ```julia
    julia> A = rand(3,2)

    julia> for i in CartesianIndices(A)
            @show i
        end
    i = CartesianIndex(1, 1)
    i = CartesianIndex(2, 1)
    i = CartesianIndex(3, 1)
    i = CartesianIndex(1, 2)
    i = CartesianIndex(2, 2)
    i = CartesianIndex(3, 2)
    ```

Un `CartesianIndex{N}` representa un índice $N$-dimensional. Los `CartesianIndex` se basan en tuplas y, de hecho, se puede acceder a la tupla subyacente con `Tuple(i)`.

Un `CartesianIndices` actúa simplemente como una matriz de valores de tipo `CartesianIndex`:

```julia
julia> iter = CartesianIndices(A)
3×2 CartesianIndices{2,Tuple{Base.OneTo{Int64},Base.OneTo{Int64}}}:
 CartesianIndex(1, 1)  CartesianIndex(1, 2)
 CartesianIndex(2, 1)  CartesianIndex(2, 2)
 CartesianIndex(3, 1)  CartesianIndex(3, 2)

julia> supertype(typeof(iter))
AbstractArray{CartesianIndex{2},2}
```

Como consecuencia, tanto `iter[2,2]` como `iter[5]` devuelven `CartesianIndex(2, 2)`; de hecho, esta última es la forma recomendada de convertir de un índice lineal a un índice cartesiano multidimensional.

Sin embargo, internamente `iter` es solo una envoltura del rango `axes` para cada dimensión:

```julia
julia> iter.indices
(Base.OneTo(3), Base.OneTo(2))
```

Como consecuencia, en muchas aplicaciones la creación y el uso de estos objetos tienen poca o ninguna sobrecarga.

Puedes construirlos manualmente, por ejemplo, la siguiente instrucción devuelve a un iterador que recorrerá `-7:7` en la primera dimensión y `0:15` en la segunda:

```julia
julia> CartesianIndices((-7:7, 0:15))
15×16 CartesianIndices{2,Tuple{UnitRange{Int64},UnitRange{Int64}}}:
# el resto de la salida se ha eliminado
```

Una razón por la que se recomienda `eachindex` por delante de `for i = 1:length(A)` es que algunos `AbstractArrays` no se pueden indexar de manera eficiente con un índice lineal, pero sí se pueden indexar eficientemente con una clase mucho más amplia de objetos, un iterador multidimensional (los `SubArrays` son, en términos generales, un excelente ejemplo de esta afirmación). `eachindex` está diseñado para elegir el iterador más eficiente para el tipo de array dado. Incluso puedes usar

```
for i in eachindex(A, B)
    ...
```

para aumentar la probabilidad de que `i` sea eficiente para acceder tanto a `A` como a `B`. (Una segunda razón para usar `eachindex` es que algunas matrices no comienzan a indexarse ​​en `1`, pero ese puede ser un problema para ser tratado [en otro momento](https://julialang.org/blog/2017/04/offset-arrays)).

Como veremos a continuación, estos iteradores tienen otro propósito: independientemente de si las matrices subyacentes tienen una indexación lineal eficiente, la iteración multidimensional puede ayudar a escribir algoritmos de forma más clara. El resto de esta entrada se centrará en esta última aplicación.

## Algoritmos multidimensionales con iteradores `CartesianIndex`

### Un filtro multidimensional

Supongamos que tenemos una matriz multidimensional `A` y queremos calcular la "media móvil" sobre un bloque de 3×3 alrededor de cada elemento. Desde cualquier posición de índice determinada, querremos sumar una región desplazada `-1:1` a lo largo de cada dimensión. Por supuesto, las posiciones de los bordes deben tratarse de manera especial para evitar ir más allá de los límites de la matriz.

En muchos lenguajes, escribir una implementación general ($N$-dimensional) de este algoritmo conceptualmente simple es algo engorroso, pero no es el caso de Julia:

```Julia
function boxcar3(A::AbstractArray)
    out = similar(A)
    R = CartesianIndices(A)
    Ifirst, Ilast = first(R), last(R)
    I1 = oneunit(Ifirst)
    for I in R
        n, s = 0, zero(eltype(out))
        for J in max(Ifirst, I-I1):min(Ilast, I+I1)
            s += A[J]
            n += 1
        end
        out[I] = s/n
    end
    out
end
```

Repasemos este código línea por línea:

1. `out = similar(A)` prepara la salida con el mismo formato (como array) que la entrada.

2. `R = CartesianIndices(A)` crea el iterador para la matriz. Suponiendo que `A` comienza a indexar en `1`, este iterador se mueve entre `CartesianIndex(1, 1, 1, ...)` y `CartesianIndex(size(A,1), size(A,2), size(A,3), ...)`. No usamos `eachindex`, porque no podemos estar seguros de si devolvería un iterador `CartesianIndices`, y aquí necesitamos uno explícitamente.

3. `Ifirst = first(R)` y `Ilast = last(R)` devuelven los límites inferior (` CartesianIndex(1, 1, 1, ...)`) y superior (`CartesianIndex(size(A,1), size(A,2), size(A,3), ...)`) del rango de iteración, respectivamente. Los usaremos para asegurar que nunca accedamos a elementos fuera de los límites de `A`.

4. `I1 = oneunit(Ifirst)` crea un `CartesianIndex` rellenos de 1s con la misma dimensionalidad que `Ifirst`. Se usará en operaciones aritméticas para definir una región de interés.

5. `for I in R` recorre cada entrada de `R`, que vale tanto para `A` como para `out` (que tiene la misma *forma*).

6. `n = 0` y `s = zero(eltype(out))` inicializan los acumuladores. `s` contendrá la suma de los valores vecinos. `n` contendrá el número de vecinos utilizados (en la mayoría de los casos, `n == 3^N`, pero para los puntos de los bordes el número de vecinos válidos será menor).

7. `for J in max(Ifirst, I-I1):min(Ilast, I+I1)` es probablemente la línea más *interesante* del algoritmo. `I-I1` es un valor `CartesianIndex` que es 1 menos que `I` en cada dimensión, y `I+I1` es 1 más en cada dimensión. Sin embargo, cuando `I` representa un punto del borde, `I-I1` o `I+I1` (o ambos) pueden estar fuera de los límites. Por ello, `max(Ifirst, I-I1)` asegura que cada coordenada de `J` sea ≥ 1, mientras `min(Ilast, I+I1)` asegura que `J[d] ≤ size(A,d)`. Al juntar estos dos valore con `:`, `Ilower:Iupper` se crea un objeto `CartesianIndices` que sirve como iterador de esta región.

8. El bucle interno acumula la suma en `s` y el número de vecinos visitados en `n`.

9. Finalmente, almacenamos el valor promedio en `out[I]`.

Esta implementación no solo es simple, sino que también es sorprendentemente robusta: para los puntos del borde calcula el promedio de los vecinos más cercanos que tiene disponibles. Incluso funciona si `size(A, d) < 3` para alguna dimensión `d`. No necesitamos verificar ningún error en el tamaño de `A`.

### Calcular una reducción

Como segundo ejemplo, vamos a considerar la implementación de *reducciones* multidimensionales. Una reducción toma una matriz de entrada y devuelve una matriz (o escalar) de menor tamaño. Un ejemplo clásico sería sumar dimensiones particulares de una matriz: dada una matriz tridimensional, por ejemplo, calcular la suma a lo largo de la dimensión 2, dejando intactas las dimensiones 1 y 3.

#### El algoritmo central

Una forma eficiente de escribir este algoritmo requiere que la matriz de salida, `B`, sea preasignada por la función que la llama (más adelante veremos cómo se puede realizar la asignación de `B` mediante programación). Por ejemplo, si la entrada `A` es de tamaño `(l,m,n)`, entonces, al sumar solo la dimensión 2, la salida `B` tendría tamaño `(l,1,n)`.

Dada esta configuración, la implementación es sorprendentemente simple:

```Julia
function sumalongdims!(B, A)
    # Se asume que B tiene tamaño 1 en cada dimensión que se está sumando,
    # y que, en otro caso, coincide con A
    fill!(B, 0)
    Bmax = last(CartesianIndices(B))
    for I in CartesianIndices(A)
        B[min(Bmax,I)] += A[I]
    end
    B
end
```

La idea clave detrás de este algoritmo se resume en una sola declaración `B[min(Bmax,I)]`. Para el ejemplo tridimensional donde `A` es de tamaño `(l,m,n)` y `B` es de tamaño `(l,1,n)`, el bucle interno es esencialmente equivalente a

```Julia
B[i,1,k] += A[i,j,k]
```

porque `min(1,j) = 1`.

#### El contenedor y el manejo de la inestabilidad de tipos mediante barreras funcionales

Como usuario, es posible que prefieras una interfaz más del tipo `sumalongdims(A, dims)` donde `dims` especifica las dimensiones que se desea sumar. `dims` podría ser un único número entero, como 2 en nuestro ejemplo anterior, o (si se desea sumar varias dimensiones a la vez) una tupla o `Vector{Int}`. De hecho, esta es la interfaz utilizada en `sum(A; dims=dims)`. Vamos a escribir nuestra propia implementación (algo más simple).

Una posible implementación básica del contenedor podría ser:

```Julia
function sumalongdims(A, dims)
    sz = [size(A)...]
    sz[[dims...]] .= 1
    B = Array{eltype(A)}(undef, sz...)
    sumalongdims!(B, A)
end
```

Obviamente, esta implementación simple omite todas las comprobaciones de errores relevantes. Sin embargo, aquí el punto principal es que la asignación de `B` resulta *no inferible*: `sz` es un `Vector{Int}`, la longitud (número de elementos) de un `Vector{Int}` específico no está codificada por el tipo en sí y, por lo tanto, la dimensionalidad de `B` no puede inferirse.

Podríamos solucionarlo de varias maneras, por ejemplo anotando el resultado:

```Julia
B = Array{eltype(A)}(undef, sz...)::Array{eltype(A),ndims(A)}
```

o mediante el uso de una implementación que sea inferible:

```Julia
function sumalongdims(A, dims)
    sz = ntuple(i->i ∈ dims ? 1 : size(A, i), Val(ndims(A)))
    B = Array{eltype(A)}(undef, sz...)
    sumalongdims!(B, A)
end
```

Sin embargo, debe efatizarse que este diseño (que tiene un elemento separado `sumalongdims!` de `sumalongdims`) a menudo mitiga los peores aspectos de los problemas de inferencia. Este truco, que utiliza una llamada a una función para separar un paso crítico para el rendimiento de un precursor potencialmente inestable, a veces se denomina introducción de una *función de barrera*. Permite que el compilador de Julia genere una versión optimizada de `sumalongdims!` incluso si no conoce el tipo intermedio de `B`.

Como regla general, al escribir código multidimensional es buena idea asegurar que la iteración principal esté en una función separada de los precursores de tipo inestable.

Por supuesto, en este ejemplo hay una segunda motivación para hacer de esto una función independiente: si este cálculo se va a repetir muchas veces, reutilizar la misma matriz de salida puede reducir la cantidad de asignación de memoria en el código.

### Filtrar a lo largo de una dimensión específica (explotar múltiples índices)

Un último ejemplo ilustra un punto nuevo e importante: cuando se indexa una matriz, se pueden mezclar libremente `CartesianIndex` y números enteros. Para ilustrarlo, daremos un filtro de suavizado exponencial. Una forma eficaz de implementar estos filtros es hacer que el valor de salida suavizado `s[i]` dependa de una combinación de la entrada actual `x[i]` y el valor filtrado anterior `s[i-1]`. En una dimensión, se puede escribir como:

```Julia
function expfilt1!(s, x, α)
    0 < α <= 1 || error("α must be between 0 and 1")
    s[1] = x[1]
    for i = 2:length(x)
        s[i] = α*x[i] + (1-α)*s[i-1]
    end
    s
end
```

Lo que daría como resultado una caída aproximadamente exponencial en la escala de tiempo `1/α`.

Vamos a implementar este algoritmo para que pueda usarse para filtrar exponencialmente una matriz a lo largo de cualquier dimensión elegida. Una vez más, la implementación es sorprendentemente sencilla gracias a los índices cartesianos:

```Julia
function expfiltdim(x, dim::Integer, α)
    s = similar(x)
    Rpre = CartesianIndices(size(x)[1:dim-1])
    Rpost = CartesianIndices(size(x)[dim+1:end])
    _expfilt!(s, x, α, Rpre, size(x, dim), Rpost)
end

function _expfilt!(s, x, α, Rpre, n, Rpost)
    for Ipost in Rpost
        # Inicializa el primer valor a lo largo de la dimension filtrada
        for Ipre in Rpre
            s[Ipre, 1, Ipost] = x[Ipre, 1, Ipost]
        end
        # Maneja las otras dimensiones
        for i = 2:n
            for Ipre in Rpre
                s[Ipre, i, Ipost] = α*x[Ipre, i, Ipost] + (1-α)*s[Ipre, i-1, Ipost]
            end
        end
    end
    s
end
```

Nótese una vez más el uso de la técnica de función de barrera. En el algoritmo central (`_expfilt!`), la estrategia es utilizar dos iteradores `CartesianIndex`, `Ipre` y `Ipost`, donde el primero cubre las dimensiones `1:dim-1` y el segundo las dimensiones `dim+1:ndims(x)`. La dimensión de filtrado `dim` se maneja por separado mediante un índice entero `i`. Debido a que la dimensión de filtrado se especifica mediante una entrada de número entero, no hay forma de inferir cuántas entradas habrá dentro de cada tupla de índice `Ipre` y `Ipost`. Por lo tanto, calculamos los `CartesianIndices` en la parte de tipo inestable del algoritmo y luego los pasamos como argumentos a la rutina central `_expfilt!`.

Lo que hace posible esta implementación es el hecho de que podemos indexar `x` como `x[Ipre, i, Ipost]`. Debe tenerse en cuenta que el número total de índices proporcionados es `(dim-1) + 1 + (ndims(x)-dim)`, que es solo `ndims(x)`. En general, puede proporcionar cualquier combinación de números enteros e índices `CartesianIndex` al indexar un `AbstractArray` en Julia.

El paquete [`AxisAlgorithms`](https://github.com/timholy/AxisAlgorithms.jl) hace un uso intensivo de trucos como estos y, a su vez, proporciona soporte central para paquetes de alto rendimiento como [`Interpolations`](https://github.com/JuliaMath/Interpolations.jl) que requieren cálculo multidimensional.

## Problemas adicionales

### Eficiencia de caché

Vale la pena señalar un punto que hasta ahora no se ha mencionado: todos los ejemplos mostrados son relativamente eficientes en caché. Esta es una propiedad clave que se debe observar al escribir código eficiente. En particular, los arrays de Julia se almacenan en orden de primera a última dimensión (para matrices, se usa el orden de *columna principal*) y, por lo tanto, debe anidar iteraciones desde la última a la primera dimensión. Por ejemplo, en el ejemplo de filtrado anterior tuvimos cuidado de iterar en el orden

```Julia
for Ipost ...
    for i ...
        for Ipre ...
            x[Ipre, i, Ipost] ...
```

de forma que `x` sería recorrido en orden de memoria.

### Broadcasting

Los `CartesianIndex` no admiten Broadcasting:

```Julia
julia> I = CartesianIndex(2, 7)
CartesianIndex(2, 7)

julia> I .+ 1
ERROR: iteration is deliberately unsupported for CartesianIndex. Use `I` rather than `I...`, or use `Tuple(I)...`
Stacktrace:
 [1] error(::String) at ./error.jl:33
 [2] iterate(::CartesianIndex{2}) at ./multidimensional.jl:154
...
```

Cuando haya que realizar aritmética de difusión, la mejor solución es extraer la tupla subyacente:

```Julia
julia> Tuple(I) .+ 1
(3, 8)
```

Tras ello, se puede empaquetar esta copia de seguridad en un `CartesianIndex`, o simplemente usarlo directamente (con *splatting*) para indexar. El compilador optimiza todas estas operaciones, por lo que no hay un *coste* real al construir objetos de esta manera.

¿Por qué no se permite la iteración? Una de las razones es:

```Julia
julia> R = CartesianIndices((1:3, 1:3))
3×3 CartesianIndices{2,Tuple{UnitRange{Int64},UnitRange{Int64}}}:
 CartesianIndex(1, 1)  CartesianIndex(1, 2)  CartesianIndex(1, 3)
 CartesianIndex(2, 1)  CartesianIndex(2, 2)  CartesianIndex(2, 3)
 CartesianIndex(3, 1)  CartesianIndex(3, 2)  CartesianIndex(3, 3)

julia> R .+ CartesianIndex(2, 17)
3×3 CartesianIndices{2,Tuple{UnitRange{Int64},UnitRange{Int64}}}:
 CartesianIndex(3, 18)  CartesianIndex(3, 19)  CartesianIndex(3, 20)
 CartesianIndex(4, 18)  CartesianIndex(4, 19)  CartesianIndex(4, 20)
 CartesianIndex(5, 18)  CartesianIndex(5, 19)  CartesianIndex(5, 20)
```

La idea subyacente es que `CartesianIndex(2, 17)` tiene que actuar, en todas partes, como un par de índices escalares; en consecuencia, un `CartesianIndex` tiene que ser visto como una entidad única (escalar), en lugar de como un contenedor por derecho propio.