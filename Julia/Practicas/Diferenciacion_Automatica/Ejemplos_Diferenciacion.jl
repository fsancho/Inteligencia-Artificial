#============================================================================

Ejemplos_Diferenciacion.jl — Diferenciación Automática

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `Diferenciacion.jl`:
  * `derivada_numerica(f, x)`, `gradiente_numerico(f, x)` → diferencias finitas
  * `Dual(valor, derivada)`, `derivada(f, x)`,
    `gradiente_directo(f, x)`                  → MODO DIRECTO (números duales)
  * `entrada(x, nombre)`, `retropropagar!(salida)`,
    `gradiente(f, x)`, `mostrar_cinta(salida)`,
    `numero_nodos(salida)`                     → MODO INVERSO (la cinta)
  * `sigmoide`, `raiz_newton`                  → funciones de ejemplo
Y en `Vis.jl`: `dibujar_grafo_computacion(salida)`.

Cualquier función escrita con +, -, *, /, ^, exp, log, sqrt, sin, cos, tanh,
abs, max, min y comparaciones se puede derivar SIN cambiar su código.

ÍNDICE
  0. Preparación
  1. El mejor h depende de la función
  2. Una variable que se usa varias veces
  3. Descenso del gradiente con la cinta: Rosenbrock en muchas dimensiones
  4. Derivar un bucle que para cuando converge
  5. Un problema inverso: ¿cuánto rozamiento hay?
  6. Una red neuronal escrita a mano: el XOR
  7. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN ═══════════════════════════════════════════════════════

include("../../IALib/Diferenciacion.jl")     # incluye Vis.jl
using Random, Printf


## ═══ 1. EL MEJOR h DEPENDE DE LA FUNCIÓN ═══════════════════════════════════

#=
Con diferencias finitas, el h que da menos error equilibra el truncamiento
(que depende de las derivadas de orden superior de f) y el redondeo (que
depende del tamaño de f). Con una función que crece deprisa, como exp(10x),
el error mínimo empeora en unos tres órdenes de magnitud. La diferenciación
automática no tiene h: su error es el del redondeo de cada operación.
=#
funciones = [("x·sin(x) en 1", x -> x * sin(x), sin(1.0) + cos(1.0), 1.0),
             ("exp(10x) en 2", x -> exp(10x), 10 * exp(20.0), 2.0)]
hs = [10.0^(-k) for k in 1:14]
for (nombre, f, exacta, x0) in funciones
    errores = [abs(derivada_numerica(f, x0; h) - exacta) / abs(exacta) for h in hs]
    k = argmin(errores)
    @printf("%-16s mejor h = %.0e, error relativo %.1e; con duales: %.1e\n",
            nombre, hs[k], errores[k], abs(derivada(f, x0) - exacta) / abs(exacta))
end


## ═══ 2. UNA VARIABLE QUE SE USA VARIAS VECES ═══════════════════════════════

#=
En f(x) = x·sin(x) + x², la entrada x llega a la salida por TRES caminos.
El paso hacia atrás suma las tres contribuciones. Compara la cinta con la
derivada a mano: f'(x) = sin x + x cos x + 2x.
=#
x = entrada(1.0, "x")
fx = x * sin(x) + x^2
retropropagar!(fx)
mostrar_cinta(fx)
println("A mano: ", sin(1) + cos(1) + 2)
dibujar_grafo_computacion(fx; titulo = "f(x) = x·sin(x) + x²")


## ═══ 3. DESCENSO DEL GRADIENTE CON LA CINTA: ROSENBROCK EN n DIMENSIONES ══

#=
La función de Rosenbrock generalizada,
    f(x) = Σᵢ [100 (xᵢ₊₁ - xᵢ²)² + (1 - xᵢ)²],
tiene su mínimo en (1, 1, ..., 1). Con n = 50 variables, cada gradiente de la
cinta cuesta una pasada de ida y otra de vuelta; con duales serían 50 pasadas.
Usamos el descenso del gradiente con momento, programado aquí mismo.
=#
rosenbrock(x) = sum(100 * (x[i+1] - x[i]^2)^2 + (1 - x[i])^2 for i in 1:length(x)-1)

n = 50
θ = fill(-0.5, n)
velocidad = zeros(n)
historial = Float64[]
for paso in 1:3000
    valor, g = gradiente(rosenbrock, θ)
    push!(historial, valor)
    velocidad .= 0.9 .* velocidad .- 0.0005 .* g
    θ .+= velocidad
end
println("f final = ", historial[end], "; distancia al mínimo = ", sqrt(sum((θ .- 1) .^ 2)))
punto = randn(MersenneTwister(1), n)              # un punto cualquiera (cerca del mínimo el gradiente es casi 0)
_, g_cinta = gradiente(rosenbrock, punto)
println("¿Coincide con las diferencias finitas? ", isapprox(g_cinta, gradiente_numerico(rosenbrock, punto); rtol = 1e-6))
dibujar_curvas(historial; escala_log = true, ylabel = "f(θ)", titulo = "Rosenbrock con n = $n")


## ═══ 4. DERIVAR UN BUCLE QUE PARA CUANDO CONVERGE ═════════════════════════

#=
Calculamos eˣ con su serie de Taylor, sumando términos hasta que son
despreciables. El número de vueltas depende de x, pero en cada ejecución el
programa hace una secuencia concreta de operaciones, y esa se deriva. La
derivada de eˣ es eˣ: ¿lo sabe el bucle?
=#
function exp_serie(x)
    termino = 1.0 + 0 * x          # 1, del mismo tipo que x (dual o valor de la cinta)
    suma = termino
    k = 0
    while abs(termino) > 1e-16 * abs(suma)
        k += 1
        termino = termino * x / k
        suma = suma + termino
    end
    return suma
end

for x0 in (0.5, 1.0, 3.0)
    @printf("x = %.1f   exp = %.15f   derivada (cinta) = %.15f   derivada (duales) = %.15f\n",
            x0, exp(x0), gradiente(v -> exp_serie(v[1]), [x0])[2][1], derivada(exp_serie, x0))
end


## ═══ 5. UN PROBLEMA INVERSO: ¿CUÁNTO ROZAMIENTO HAY? ══════════════════════

#=
La simulación del proyectil del capítulo, ahora con el coeficiente de
rozamiento k como parámetro. Un proyectil lanzado a 45° y 30 m/s ha caído a
50 m. ¿Qué k lo explica? Minimizamos (alcance(k) - 50)² con el método de
Newton para ecuaciones: k ← k - (alcance(k) - 50) / alcance'(k).
La derivada respecto de k la da la cinta, atravesando toda la simulación.
=#
function alcance(θ, k; v0 = 30.0, dt = 0.01, g = 9.8)
    x, y = 0.0, 0.0
    vx, vy = v0 * cos(θ), v0 * sin(θ)
    while true
        v = sqrt(vx^2 + vy^2)
        x_nuevo, y_nuevo = x + vx * dt, y + vy * dt
        vx = vx - k * v * vx * dt
        vy = vy - (g + k * v * vy) * dt
        if y_nuevo < 0
            return x + (x_nuevo - x) * y / (y - y_nuevo)
        end
        x, y = x_nuevo, y_nuevo
    end
end

observado = 50.0
k = 0.001
for iteracion in 1:8
    valor, g = gradiente(v -> alcance(π / 4, v[1]), [k])
    @printf("iteración %d: k = %.6f, alcance = %.4f m\n", iteracion, k, valor)
    global k -= (valor - observado) / g[1]
end


## ═══ 6. UNA RED NEURONAL ESCRITA A MANO: EL XOR ════════════════════════════

#=
Un anticipo del capítulo de Redes Neuronales Feed-Forward. El XOR no se puede
separar con una recta (una regresión logística falla), pero sí con dos
neuronas ocultas. Escribimos la red con operaciones normales, número a número:
cada neurona oculta hace tanh(w₁x₁ + w₂x₂ + b), y la de salida, una sigmoide de
la suma ponderada de las ocultas. La cinta calcula el gradiente del error
respecto de los 9 parámetros: es la retropropagación.
=#
X_xor = [0 0; 0 1; 1 0; 1 1]
y_xor = [0, 1, 1, 0]

function red_xor(p, x1, x2)
    h1 = tanh(p[1] * x1 + p[2] * x2 + p[3])
    h2 = tanh(p[4] * x1 + p[5] * x2 + p[6])
    return sigmoide(p[7] * h1 + p[8] * h2 + p[9])
end

function error_xor(p)
    total = 0.0
    for i in 1:4
        ŷ = red_xor(p, X_xor[i, 1], X_xor[i, 2])
        total = total - (y_xor[i] * log(ŷ) + (1 - y_xor[i]) * log(1 - ŷ))
    end
    return total / 4
end

p = randn(MersenneTwister(2), 9)
errores = Float64[]
for paso in 1:2000
    e, g = gradiente(error_xor, p)
    push!(errores, e)
    p .-= 0.5 .* g
end
for i in 1:4
    println(X_xor[i, :], " → ", round(red_xor(p, X_xor[i, 1], X_xor[i, 2]); digits = 3), "  (deseado ", y_xor[i], ")")
end
dibujar_curvas(errores; escala_log = true, ylabel = "entropía cruzada", titulo = "Una red para el XOR")


## ═══ 7. PROPUESTAS ════════════════════════════════════════════════════════

#=
1. En la sección 3, mide cuánto tarda un gradiente con `gradiente` y con
   `gradiente_directo` para n = 10, 50 y 200. ¿Desde qué n gana la cinta?
2. En la sección 4, cambia la condición de parada por un número fijo de
   términos (5, 10, 20). ¿Qué pasa con la derivada en x = 3?
3. En la sección 5, el método de Newton puede no converger si se empieza lejos.
   Prueba con k = 0.1 y con un alcance observado de 20 m.
4. En la sección 6, prueba con otras semillas. ¿Aprende siempre? Si no, mira los
   pesos: ¿qué les pasa a las neuronas ocultas que no aprenden? (Pista: la
   derivada de tanh en un valor grande.)
5. Escribe una red con una capa oculta de 4 neuronas usando bucles en lugar de
   escribir cada neurona, y compara su gradiente con `gradiente_numerico`.
=#
