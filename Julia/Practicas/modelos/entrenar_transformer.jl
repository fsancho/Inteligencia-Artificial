#=
entrenar_transformer.jl — entrena el Transformer del capítulo "Transformers" (Temas/Transformers/index.html) como
modelo de lenguaje de CARACTERES con el texto de este mismo libro, y guarda sus pesos, para que la página pueda
generar texto y mirar su atención sin esperar el entrenamiento (unos minutos, por encima del límite de un bloque
ejecutable).

    julia --project=. Julia/Practicas/modelos/entrenar_transformer.jl      (desde la raíz del libro)

1. EL CORPUS: si está el texto de los capítulos (Mapa/secciones.json, en la copia completa del libro), lo limpia
   (sin código, fórmulas, enlaces ni marcas; en minúsculas) y lo escribe en Julia/Practicas/datasets/texto_libro.txt.
   En el paquete de prácticas no está Mapa/: se usa el texto_libro.txt que ya trae.
2. EL MODELO: transformer(V; d = 64, cabezas = 4, bloques = 3, T_max = 64), entrenado con el 90 % del texto y
   validado con el 10 % final.

Escribe, en esta carpeta:
  · transformer_libro.bin            los parámetros (save_weights de NN.jl; se cargan con load_weights!)
  · transformer_libro_historial.jls  el historial de entrenar_lenguaje! (pérdida y validación), con Serialization
REPETIR si cambia NN_Transformer.jl o NN.jl (o si se quiere entrenar con el texto nuevo del libro).
=#

include(joinpath(@__DIR__, "..", "..", "IALib", "NN.jl"))
using .NN
using Random, Serialization, Printf

const CORPUS = joinpath(@__DIR__, "..", "datasets", "texto_libro.txt")
const SECCIONES = joinpath(@__DIR__, "..", "..", "..", "Mapa", "secciones.json")

"El texto de una sección sin marcado: sin código, fórmulas, enlaces, etiquetas ni símbolos de markdeep, en minúsculas."
function limpiar(t)
    t = replace(t, r"~~~~.*?~~~~"s => " ", r"```.*?```"s => " ")          # bloques de código
    t = replace(t, r"(?m)^(    |\t).*$" => " ")                            # código sangrado
    t = replace(t, r"\$\$.*?\$\$"s => " ", r"\$[^$\n]*\$" => " ", r"\\\(.*?\\\)"s => " ")   # fórmulas
    t = replace(t, r"`[^`]*`" => " ")                                      # código en línea
    t = replace(t, r"!\[[^\]]*\]\([^)]*\)" => " ")                         # imágenes
    t = replace(t, r"\[([^\]]*)\]\([^)]*\)" => s"\1")                      # enlaces: se queda su texto
    t = replace(t, r"<[^>]*>" => " ", r"\[\[[^\]]*\]\]" => " ", r"\[@[^\]]*\]" => " ", r"\{@[^}]*\}" => " ")
    t = replace(t, r"(?m)^!!!.*$" => " ", r"\^\[" => " ")
    t = lowercase(t)
    permitidos = Set(collect("abcdefghijklmnopqrstuvwxyzáéíóúüñ0123456789 .,;:¿?¡!()-«»\""))
    t = String([c in permitidos ? c : ' ' for c in t])
    return replace(t, r"\s+" => " ")
end

if isfile(SECCIONES)
    import JSON
    secciones = JSON.parsefile(SECCIONES)
    texto = join([limpiar(s["cuerpo"]) for pagina in sort(collect(keys(secciones))) for s in secciones[pagina]], " ")
    texto = strip(replace(texto, r"\s+" => " "))
    write(CORPUS, texto)
    println("Corpus: ", length(texto), " caracteres → ", CORPUS)
end
texto = read(CORPUS, String)
v = vocabulario(texto)
ids = a_indices(v, texto)
corte = round(Int, 0.9 * length(ids))
entrenamiento, validacion = ids[1:corte], ids[corte+1:end]
println("Vocabulario: ", length(v), " caracteres; entrenamiento ", length(entrenamiento), ", validación ", length(validacion))

red = transformer(length(v); d = 64, cabezas = 4, bloques = 3, T_max = 64, semilla = 1)
tiempo = @elapsed historial = entrenar_lenguaje!(red, entrenamiento; T = 64, pasos = 10000, lote = 16, eta = 0.002,
                                                 semilla = 1, cada = 250, validacion)
@printf("Tiempo de entrenamiento: %.0f s\n", tiempo)
println(generar_texto(red, v, "un agente ", 300; temperatura = 0.6, semilla = 1))

save_weights(red, joinpath(@__DIR__, "transformer_libro.bin"))
open(io -> serialize(io, historial), joinpath(@__DIR__, "transformer_libro_historial.jls"), "w")
println("Guardado en ", @__DIR__)
