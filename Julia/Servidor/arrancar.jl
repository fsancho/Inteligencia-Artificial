#=
arrancar.jl — arranca el servidor que ejecuta los bloques de Julia de las páginas del libro

    julia Julia/Servidor/arrancar.jl          (puerto 8100)
    julia Julia/Servidor/arrancar.jl 8200     (otro puerto)

Variables de entorno (opcionales):
    IAJ_NO_NAVEGADOR=1     no abrir el navegador al terminar de arrancar
    IAJ_LIMITE=120         segundos máximos por ejecución (60 por defecto)
    IAJ_ORIGENES=...       otras webs a las que se permite ejecutar código (separadas por comas)
    IAJ_PANEL=1            lo ha arrancado el panel de mantenimiento: se para al recibir una línea por su entrada
                           (o al cerrarse el panel)
    IAJ_SIN_ACOMPANANTES=1 no lanzar los servidores acompañantes de libro.toml

Si libro.toml declara SERVIDORES ACOMPAÑANTES ([[servidores]]: otros programas que usan las páginas, como la aplicación
de otro proyecto con sus widgets), se lanzan aquí en segundo plano y se cierran al parar este (src/acompanantes.jl).

La primera vez instala los paquetes del servidor (HTTP y JSON) en su propio entorno
(esta carpeta) y los del libro en el entorno de la raíz: necesita internet y tarda
unos minutos. Después, arrancar lleva menos de un minuto (lo más lento es cargar Plots).
=#

import Pkg
Base.exit_on_sigint(false)       # Ctrl+C llega como InterruptException: así se cierra el servidor con orden

println("Servidor del libro · arrancando (puede tardar un minuto; la primera vez, varios)")

println("[1/3] Comprobando los paquetes (la primera vez se instalan: necesita internet)…")
const RAIZ_CURSO = normpath(joinpath(@__DIR__, "..", ".."))
Pkg.activate(RAIZ_CURSO; io = devnull)      # el entorno del libro: lo usa el proceso que ejecuta el código
Pkg.instantiate()
Pkg.activate(@__DIR__; io = devnull)        # el entorno del servidor (HTTP, JSON)
Pkg.instantiate()

# La web pública del libro (libro.toml, [web] url). En el paquete de prácticas de los alumnos no están las
# páginas (solo Julia/ y el entorno): al arrancar se abre esta web, cuyos bloques usan este servidor.
include(joinpath(@__DIR__, "src", "configuracion.jl"))
const CONFIGURACION_CURSO = configuracion_libro(RAIZ_CURSO)
const WEB_CURSO = dato(CONFIGURACION_CURSO, "web", "url")

# Los servidores acompañantes (libro.toml, [[servidores]]): se lanzan YA, en segundo plano, para que arranquen a la vez que
# este; ninguno hace esperar al libro
include(joinpath(@__DIR__, "src", "acompanantes.jl"))
const ACOMPANANTES = lanzar_acompanantes(RAIZ_CURSO, CONFIGURACION_CURSO)
atexit(() -> cerrar_acompanantes(ACOMPANANTES; io = devnull))   # (también si el arranque falla)

const PUERTO = isempty(ARGS) ? 8100 : parse(Int, ARGS[1])
const LIMITE = parse(Float64, get(ENV, "IAJ_LIMITE", "60"))
const URL = "http://127.0.0.1:$PUERTO"

include(joinpath(@__DIR__, "src", "ServidorLibro.jl"))

println("[2/3] Arrancando Julia para ejecutar el código y cargando Plots…")
t0 = time()
fetch(ServidorLibro.preparar_trabajador())
println("      hecho (", round(Int, time() - t0), " s)")
# El puerto se abre cuando todo está listo: así ninguna página espera a medio arrancar
servidor = ServidorLibro.iniciar(puerto = PUERTO, limite = LIMITE)

function abrir_navegador(url)
    try
        Sys.iswindows() ? run(`cmd /c start "" $url`; wait = false) :
        Sys.isapple()   ? run(`open $url`; wait = false) :
                          run(`xdg-open $url`; wait = false)
    catch
        println("Abre $url en el navegador.")
    end
end

# Con las páginas en esta carpeta (la copia completa del libro), se abren desde este servidor;
# si no (el paquete de prácticas), se abre la web del libro
const PAGINAS_LOCALES = isfile(joinpath(RAIZ_CURSO, "index.html"))
const INICIO = PAGINAS_LOCALES ? URL * "/index.html" : WEB_CURSO
if PAGINAS_LOCALES
    println("[3/3] Listo. El libro, con los bloques ejecutables, está en $URL")
    println("      (las páginas de la web del libro también pueden usarlo mientras esta ventana esté abierta)")
else
    println("[3/3] Listo. Abre los temas en la web del libro: $WEB_CURSO")
    println("      Sus bloques de código se ejecutarán aquí mientras esta ventana esté abierta.")
end
isempty(ServidorLibro.VERSION_PAQUETE) || println("      Versión de las prácticas: ", ServidorLibro.VERSION_PAQUETE)
println("      Para pararlo: cierra esta ventana o pulsa Ctrl+C.")
isempty(get(ENV, "IAJ_NO_NAVEGADOR", "")) && abrir_navegador(INICIO)
# Arrancado desde el panel de mantenimiento (IAJ_PANEL=1): el panel lo para escribiendo una línea en su entrada, y si
# el panel se cierra (la entrada se acaba), se para también. Así se cierra con orden, con su proceso de trabajo.
if get(ENV, "IAJ_PANEL", "") == "1"
    @async begin
        try readline(stdin) catch end
        close(servidor)
    end
end
try
    wait(servidor)
catch e
    e isa InterruptException || rethrow()
finally
    println("Parando el servidor…")
    close(servidor)
    ServidorLibro.cerrar()        # cierra con orden el Julia que ejecuta el código
    cerrar_acompanantes(ACOMPANANTES)
    println("Servidor parado.")
end
