#=
puertos.jl — los puertos del servidor del códice y de sus acompañantes (solo Base y Sockets)

El servidor del códice abre el primer puerto LIBRE entre el 8100 y el 8119 (PUERTOS_LIBRO), no siempre el 8100: en
algunos ordenadores ese puerto está ocupado (otro programa, o un bloque de puertos que Windows reserva para Hyper-V, WSL
o Docker), y un lector puede tener abiertos los servidores de varios códices. Las páginas lo buscan en el mismo rango
(md/servidor.js) y reconocen el suyo por la clave del códice que da /api/salud. Los acompañantes que declaran un rango
(`puertos` en [[servidores]] de libro.toml) se lanzan, igual, en el primero libre del suyo. El panel usa el mismo rango.
=#
import Sockets

"Los puertos en que puede escuchar el servidor del códice, en orden (los mismos que busca md/servidor.js)."
const PUERTOS_LIBRO = 8100:8119

"¿Está libre el puerto en 127.0.0.1? (se intenta escuchar en él: es inmediato, no como intentar conectarse)"
function puerto_libre(p)
    try
        close(Sockets.listen(Sockets.ip"127.0.0.1", p))
        return true
    catch
        return false
    end
end

"El primer puerto libre de `puertos`, o `nothing` si están todos ocupados."
function primero_libre(puertos)
    for p in puertos
        puerto_libre(p) && return p
    end
    return nothing
end

"Qué hacer si no hay ningún puerto libre en `puertos` (el texto de la ayuda, para los mensajes)."
ayuda_puertos(puertos) = """
    Están ocupados todos los puertos del $(first(puertos)) al $(last(puertos)) de este ordenador: los usan otros programas, o
    Windows los reserva. Para ver los que reserva Windows:  netsh int ipv4 show excludedportrange protocol=tcp
    y qué programa usa un puerto (p. ej. el $(first(puertos))):  netstat -ano | findstr :$(first(puertos))"""
