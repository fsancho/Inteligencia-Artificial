#=
entrenar_nca.jl — entrena el autómata celular neuronal del tema "Sistemas Complejos y
Emergencia" y guarda sus pesos, para que la página pueda hacerlo crecer sin esperar
el entrenamiento (varios minutos, muy por encima del límite de un bloque ejecutable).

    julia --project=. Julia/Practicas/modelos/entrenar_nca.jl      (desde la raíz del libro)

Escribe, en esta carpeta:
  · nca_corazon.bin           el autómata entrenado (guardar_nca de NCA.jl; se carga con cargar_nca)
  · nca_corazon_historia.jls  el error de cada iteración, con Serialization

REPETIR si cambia NCA.jl (el formato del autómata o su paso).
=#

include(joinpath(@__DIR__, "..", "..", "IALib", "NCA.jl"))
using Serialization

objetivo = figura_nca(:corazon)
t0 = time()
r = entrenar_nca(objetivo; iteraciones = 8000, semilla = 1, cada = 500)
println("tiempo: ", round(Int, time() - t0), " s")

guardar_nca(joinpath(@__DIR__, "nca_corazon.bin"), r.nca)
serialize(joinpath(@__DIR__, "nca_corazon_historia.jls"), r.historia)

# Comprobación: el error del canal visible tras 50, 100 y 300 pasos desde una célula
for t in (50, 100, 300)
    S = crecer(r.nca, semilla_nca(r.nca), t)[end]
    println("error tras ", t, " pasos: ", round(sum((S[:, :, 1] .- objetivo) .^ 2) / length(objetivo), digits = 4))
end
