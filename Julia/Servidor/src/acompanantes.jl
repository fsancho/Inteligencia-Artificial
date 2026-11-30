#=
acompanantes.jl — los SERVIDORES ACOMPAÑANTES del libro: otros programas que arrancar.jl lanza junto al servidor del
libro y cierra al salir (p. ej., la aplicación de otro proyecto cuyos widgets usan las páginas). Así el lector arranca
UNA sola cosa. Se declaran en libro.toml, una tabla por acompañante (nada de ningún proyecto concreto en el sistema):

    [[servidores]]
    nombre = "Widgets"                                 # para los mensajes
    descripcion = "los widgets de las páginas"          # (opcional) para los mensajes y el LEEME del paquete
    carpeta = "Widgets"                                 # su carpeta, desde la raíz del libro (en el paquete, la misma)
    orden = ["julia", "web/start.jl"]                   # se ejecuta EN esa carpeta; "julia" = el Julia del libro
    entorno = { WIDGETS_SIN_NAVEGADOR = "1", WIDGETS_ORIGENES = "{web}" }   # (opcional) {web} = el origen de [web] url
    salud = "http://127.0.0.1:8000/api/health"          # responde 200 cuando está listo
    espera = 900                                        # (opcional) segundos máximos hasta que responda (600)
    # (opcional) qué lleva el paquete de prácticas (empaquetar.jl); sin esto, el acompañante no va en el paquete:
    paquete = { orden = ["julia", "distribucion/crear_zip.jl", "--destino", "{destino}"] }   # lo prepara él, o
    # paquete = { copiar = ["web", "src"] }                                                  # se copian esas rutas

Reglas: si `salud` ya responde al arrancar (el lector lo lanzó a mano), se usa ese y no se cierra al salir; si la
carpeta no existe (una copia del libro sin él), se avisa y se sigue; el libro NUNCA espera al acompañante ni se para si
este falla: se lanza en segundo plano, un vigilante avisa cuando está listo (o de que se ha parado, con su registro) y,
mientras tanto, las páginas hacen lo que hagan sin él. Su salida va a un registro en la carpeta temporal.
IAJ_SIN_ACOMPANANTES=1 arranca el libro sin ellos.
=#
import HTTP

"Un acompañante, ya leído y comprobado."
struct Acompanante
    nombre::String
    descripcion::String
    carpeta::String
    orden::Vector{String}
    entorno::Dict{String, String}
    salud::String
    espera::Float64
end

"El origen (esquema://servidor[:puerto]) de una URL; \"\" si no lo tiene."
function origen_url(url)
    m = match(r"^(https?://[^/]+)", String(url))
    return m === nothing ? "" : m.captures[1]
end

"""
    acompanantes(raiz, configuracion; io) -> Vector{Acompanante}

Los `[[servidores]]` de libro.toml, comprobados. Uno mal escrito se avisa en `io` y se salta (el libro arranca igual).
"""
function acompanantes(raiz, configuracion; io = stdout)
    lista = get(configuracion, "servidores", Any[])
    lista isa AbstractVector || (println(io, "      (libro.toml: «servidores» debe ser una lista de tablas [[servidores]]: no se lanza ninguno)"); return Acompanante[])
    web = origen_url(dato(configuracion, "web", "url"))
    out = Acompanante[]
    for (k, s) in enumerate(lista)
        nombre = string(get(s, "nombre", "servidor $k"))
        problema = !(s isa AbstractDict) ? "no es una tabla" :
                   !(get(s, "carpeta", nothing) isa AbstractString) ? "falta «carpeta»" :
                   occursin("..", s["carpeta"]) || isabspath(s["carpeta"]) ? "«carpeta» debe estar dentro del libro" :
                   !(get(s, "orden", nothing) isa AbstractVector) || isempty(s["orden"]) ? "falta «orden» (una lista: [\"julia\", \"x.jl\"])" :
                   !(get(s, "salud", nothing) isa AbstractString) || !startswith(s["salud"], "http") ? "falta «salud» (una URL)" : ""
        if !isempty(problema)
            println(io, "      (libro.toml, servidor «$nombre»: $problema; no se lanza)")
            continue
        end
        entorno = Dict{String, String}(string(c) => replace(string(v), "{web}" => web) for (c, v) in get(s, "entorno", Dict()))
        push!(out, Acompanante(nombre, string(get(s, "descripcion", "")), s["carpeta"], string.(s["orden"]), entorno,
                               s["salud"], Float64(get(s, "espera", 600))))
    end
    return out
end

"¿Responde ya `url` (con un 200)?"
function responde(url)
    try
        return HTTP.get(url; readtimeout = 3, connect_timeout = 2, retry = false, status_exception = false).status == 200
    catch
        return false
    end
end

"La orden de un acompañante, con «julia» cambiado por el Julia que está corriendo."
orden_cmd(a::Acompanante) = Cmd(vcat(a.orden[1] == "julia" ? collect(Base.julia_cmd()) : [a.orden[1]], a.orden[2:end]))

"Un acompañante lanzado: su proceso y su registro (para cerrarlo al salir)."
struct Lanzado
    acompanante::Acompanante
    proceso::Base.Process
    registro::IOStream
end

"""
    lanzar_acompanantes(raiz, configuracion; io) -> Vector{Lanzado}

Lanza en segundo plano los acompañantes que no están ya en marcha y deja a cada uno un vigilante que avisa en `io`
cuando responde (o si se para, o si tarda más de su `espera`). No espera a ninguno.
"""
function lanzar_acompanantes(raiz, configuracion; io = stdout)
    lanzados = Lanzado[]
    get(ENV, "IAJ_SIN_ACOMPANANTES", "") == "1" && return lanzados
    for a in acompanantes(raiz, configuracion; io)
        que = isempty(a.descripcion) ? a.nombre : "$(a.nombre) ($(a.descripcion))"
        dir = normpath(joinpath(raiz, a.carpeta))
        if responde(a.salud)
            println(io, "      $que ya está en marcha: se usa ese.")
            continue
        end
        if !isdir(dir)
            println(io, "      $que no se arranca: no está su carpeta ($(a.carpeta)). Las páginas funcionarán sin él.")
            continue
        end
        fichero = joinpath(tempdir(), "libro-" * replace(lowercase(a.nombre), r"[^a-z0-9]+" => "_") * ".log")
        registro = open(fichero, "w")
        proceso = try
            run(pipeline(Cmd(orden_cmd(a); dir, env = merge(Dict{String, String}(ENV), a.entorno)); stdout = registro, stderr = registro); wait = false)
        catch e
            close(registro)
            println(io, "      $que no se ha podido lanzar: ", sprint(showerror, e))
            continue
        end
        println(io, "      $que: arrancando en segundo plano (la primera vez puede tardar varios minutos; registro: $fichero)")
        push!(lanzados, Lanzado(a, proceso, registro))
        t0 = time()
        @async begin                   # el vigilante: solo avisa, nunca para el libro
            while true
                sleep(2)
                if responde(a.salud)
                    println(io, "      ✓ $(a.nombre) listo (", round(Int, time() - t0), " s).")
                    break
                elseif !process_running(proceso)
                    println(io, "      ✗ $(a.nombre) se ha parado (código $(proceso.exitcode)): mira su registro, $fichero. El libro sigue sin él.")
                    break
                elseif time() - t0 > a.espera
                    println(io, "      ✗ $(a.nombre) no responde tras $(round(Int, a.espera)) s: mira su registro, $fichero. El libro sigue sin él.")
                    break
                end
            end
        end
    end
    return lanzados
end

"Cierra los acompañantes que lanzó este arranque (los que ya estaban en marcha no se tocan)."
function cerrar_acompanantes(lanzados; io = stdout)
    # (se puede llamar dos veces: al parar y, por si el arranque falló, al salir de Julia)
    for l in lanzados
        process_running(l.proceso) && (println(io, "Parando $(l.acompanante.nombre)…"); kill(l.proceso))
        try wait(l.proceso) catch end
        close(l.registro)
    end
end
