#=
guardar_resultados.jl — precalcula la salida de los bloques ejecutables de una página

    julia --project=. Julia/Servidor/guardar_resultados.jl Temas/<Capítulo>/index.html [otra.html …]

(desde la raíz del libro, con su entorno: hace falta Plots, no el servidor.)

Ejecuta, en orden y en una sesión nueva, todos los bloques `~~~~Julia live`
de cada página, y escribe junto a ella sus resultados (texto y figuras):
index.html → index.salidas.js. Publícalo con la página: un alumno que no tenga el
servidor arrancado verá esas salidas bajo cada bloque (md/ejecutable.js las carga).

Vuelve a ejecutarlo cuando cambies los bloques de la página: un bloque cuyo código
ya no coincide con el guardado no muestra resultado (para no enseñar uno falso).
=#

include(joinpath(@__DIR__, "src", "ejecutor.jl"))
using .Ejecutor

const RAIZ = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(@__DIR__, "src", "configuracion.jl"))   # libro.toml: la carpeta de las librerías

"""
Los bloques ejecutables de una página (el texto fuente de markdeep), sin la sangría de su valla:
una lista de (código, consola, interactivo): consola = true en los bloques `~~~~ Julia live repl`,
interactivo = true en los `~~~~ Julia live interactivo`.
"""
function bloques_ejecutables(texto)
    lineas = split(replace(texto, "\r\n" => "\n"), '\n')
    bloques = Tuple{String, Bool, Bool}[]
    i = 1
    while i <= length(lineas)
        # "Julia live", pero también "Julia linenumbers live" (como en markdeep, `live` es una
        # clase más del bloque y puede ir acompañada de otras)
        m = match(r"^([ \t]*)(~{3,}|`{3,})[ \t]*julia(?:[ \t]+\w+)*[ \t]+live(?:[ \t]+\w+)*[ \t]*$"i, lineas[i])
        if m === nothing
            i += 1
            continue
        end
        sangria = length(m.captures[1])
        consola = occursin(r"\brepl\b"i, lineas[i])
        interactivo = occursin(r"\binteractivo\b"i, lineas[i])
        cuerpo = String[]
        i += 1
        while i <= length(lineas) && !occursin(r"^[ \t]*(~{3,}|`{3,})[ \t]*$", lineas[i])
            l = lineas[i]
            # quitar la sangría de la valla (si la línea la tiene)
            push!(cuerpo, length(l) >= sangria && all(isspace, l[1:sangria]) ? l[sangria+1:end] : lstrip(l))
            i += 1
        end
        push!(bloques, (join(rstrip.(cuerpo), '\n'), consola, interactivo))
        i += 1
    end
    return bloques
end

"""La carpeta de prácticas de la página (opción libroLive = {folder: '…'}), o la de las librerías (libro.toml)."""
function carpeta_de(texto)
    m = match(r"libroLive\s*=\s*\{[^}]*folder\s*:\s*['\"]([^'\"]+)['\"]", texto)
    return m === nothing ? carpeta_codigo(RAIZ, "librerias") : normpath(joinpath(RAIZ, m.captures[1]))
end

# ── Un JSON mínimo (el entorno del libro no tiene JSON.jl) ──
function json(io, x)
    if x === nothing
        print(io, "null")
    elseif x isa Bool || x isa Number
        print(io, x)
    elseif x isa AbstractString
        print(io, '"')
        for c in x
            c == '"'  ? print(io, "\\\"") : c == '\\' ? print(io, "\\\\") :
            c == '\n' ? print(io, "\\n")  : c == '\r' ? print(io, "\\r")  :
            c == '\t' ? print(io, "\\t")  : c == '<'  ? print(io, "\\u003c") :   # (que no cierre el <script>)
            c < ' '   ? print(io, "\\u", string(UInt16(c), base = 16, pad = 4)) : print(io, c)
        end
        print(io, '"')
    elseif x isa AbstractDict
        print(io, '{')
        for (k, (clave, valor)) in enumerate(x)
            k > 1 && print(io, ',')
            json(io, string(clave)); print(io, ':'); json(io, valor)
        end
        print(io, '}')
    else                                   # vectores
        print(io, '[')
        for (k, v) in enumerate(x)
            k > 1 && print(io, ',')
            json(io, v)
        end
        print(io, ']')
    end
end

function guardar(pagina)
    texto = read(pagina, String)
    codigos = bloques_ejecutables(texto)
    if isempty(codigos)
        println(pagina, ": no tiene bloques ejecutables")
        return
    end
    carpeta = carpeta_de(texto)
    id = "guardar:" * abspath(pagina)
    Ejecutor.reiniciar(id)
    resultados = Dict{String, Any}[]
    for (k, (codigo, consola, interactivo)) in enumerate(codigos)
        r = Ejecutor.ejecutar(id, codigo, carpeta; consola, interactivo)
        delete!(r, "sesion")
        push!(resultados, Dict{String, Any}("codigo" => codigo, "resultado" => r))
        estado = r["error"] === nothing ? "bien" : "ERROR: " * first(split(r["error"], '\n'))
        if consola          # en modo consola, los errores van en cada expresión
            errores = [first(split(e["error"], '\n')) for e in r["consola"] if e["error"] !== nothing]
            estado = "consola, $(length(r["consola"])) expresiones" *
                     (isempty(errores) ? "" : "; con error: " * join(errores, " | "))
        end
        println("  bloque $k ($(r["segundos"]) s): $estado")
    end
    salida = replace(pagina, r"\.html?$"i => "") * ".salidas.js"
    open(salida, "w") do io
        println(io, "// Resultados guardados de los bloques ejecutables de ", basename(pagina),
                " (Julia/Servidor/guardar_resultados.jl). No editar a mano.")
        print(io, "window.LIBRO_SALIDAS = ")
        json(io, Dict("bloques" => resultados))
        println(io, ";")
    end
    println(pagina, " → ", salida, " (", length(codigos), " bloques, ",
            round(filesize(salida) / 1024, digits = 1), " KB)")
end

isempty(ARGS) && println("Uso: julia --project=. Julia/Servidor/guardar_resultados.jl pagina.html …")

# De paso, la ayuda emergente de las librerías (md/ayuda_julia.js), si alguna ha cambiado
# (en otro proceso: carga todas las librerías)
try
    run(`$(Base.julia_cmd()) --project=$RAIZ $(joinpath(RAIZ, "herramientas", "ayuda", "generar_ayuda.jl")) --si-hace-falta`)
catch e
    println("(No se ha podido actualizar la ayuda de las librerías: ", sprint(showerror, e), ")")
end

Ejecutor.preparar()
foreach(guardar, ARGS)
