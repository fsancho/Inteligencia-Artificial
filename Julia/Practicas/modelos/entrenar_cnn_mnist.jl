#=
entrenar_cnn_mnist.jl — entrena la CNN del tema "Redes Neuronales Convolucionales"
(Temas/Redes_Convolucionales/index.html) y guarda sus pesos, para que la página pueda analizarla sin esperar
el entrenamiento (unos 20 s, por encima de lo que conviene que tarde un bloque ejecutable).

    julia --project=. Julia/Practicas/modelos/entrenar_cnn_mnist.jl      (desde la raíz del libro)

Escribe, en esta carpeta:
  · cnn_mnist.bin            los parámetros (save_weights de NN.jl; se cargan con load_weights!)
  · cnn_mnist_historial.jls  el historial de fit! (pérdida y acierto por época), con Serialization

Es exactamente el código de la sección "Ejemplo: MNIST" del tema: los mismos datos,
la misma semilla, la misma arquitectura y el mismo entrenamiento.
=#

include(joinpath(@__DIR__, "..", "..", "IALib", "NN.jl"))
using .NN
include(joinpath(@__DIR__, "..", "..", "IALib", "ML_Utils.jl"))
using Random, Serialization

X, y = cargar_mnist(6000)
X_tr, y_tr, X_te, y_te = train_test_split(X, y, 5000 / 6000; semilla = 1)
Y_tr = onehot(y_tr, 0:9)

Random.seed!(1)
cnn = Network([Imagen(28, 28, 1),
               Conv(1, 16, 3; padding = 1),
               MaxPool(2),
               Conv(16, 32, 3; padding = 1),
               MaxPool(2),
               Aplanar(),
               Dense(7 * 7 * 32, 10, softmax_act)])

tiempo = @elapsed historial = fit!(cnn, X_tr, Y_tr; epochs = 3, batch_size = 32,
                                   optimizer = Adam(eta = 0.001), validation_split = 0.1)
println("Tiempo de entrenamiento: ", round(tiempo, digits = 1), " s")
println("Acierto en test: ", accuracy(y_te, clasificar(cnn, X_te; clases = 0:9)))

save_weights(cnn, joinpath(@__DIR__, "cnn_mnist.bin"))
open(io -> serialize(io, historial), joinpath(@__DIR__, "cnn_mnist_historial.jls"), "w")
println("Guardado en ", @__DIR__)
