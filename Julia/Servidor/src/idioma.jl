# idioma.jl — los textos que el SERVIDOR DEL CÓDICE da al lector, en el idioma del códice (diseno/PLAN_IDIOMAS.md, en
# el repositorio del sistema; fase 1, paso 1.6). Lo mismo que md/idioma.js en las páginas, con los MISMOS catálogos
# (md/idiomas/<código>.js) y las mismas reglas:
#
#     t("Tiempo agotado")                                   → «Time out», con el catálogo inglés
#     t("Ha superado {s} s"; s = 60)                        → los huecos {nombre}, con sus datos
#     tn(n, "{n} bloque", "{n} bloques")                    → singular o plural (la clave es el plural)
#
# El primer texto es SIEMPRE un literal (sin $(…)): así la comprobación de traducciones (herramientas/idiomas/
# traducciones.jl) los encuentra todos leyendo el código.
#
# Sin dependencias (ni JSON ni TOML de fuera de Base): lo cargan el servidor, su proceso de trabajo (Ejecutor) y
# guardar_resultados.jl, que corre en el entorno del códice. Cada uno llama a `cargar!(raiz)` al arrancar: lee el idioma
# de libro.toml ([libro] idioma) y su catálogo. En español (el idioma de origen) no hay catálogo: el texto es la clave.
module Idioma

export t, tn

const ORIGEN = "es"
const CODIGO = Ref(ORIGEN)
const CATALOGO = Dict{String, Any}()

# ── Un lector mínimo del catálogo: un objeto JSON de cadenas (o de objetos {"one": …, "other": …}) ──
function _espacios(s, i)
    while i <= ncodeunits(s) && s[i] in (' ', '\t', '\n', '\r'); i = nextind(s, i); end
    return i
end
function _cadena(s, i)                    # s[i] es la comilla; devuelve (texto, siguiente)
    io = IOBuffer()
    i = nextind(s, i)
    while true
        c = s[i]
        if c == '"'
            return String(take!(io)), nextind(s, i)
        elseif c == '\\'
            i = nextind(s, i)
            e = s[i]
            if e == 'u'
                cp = parse(UInt32, s[nextind(s, i):nextind(s, i, 4)]; base = 16)
                i = nextind(s, i, 4)
                # (un par sustituto UTF-16: 😀)
                if 0xd800 <= cp <= 0xdbff && s[nextind(s, i)] == '\\' && s[nextind(s, i, 2)] == 'u'
                    bajo = parse(UInt32, s[nextind(s, i, 3):nextind(s, i, 6)]; base = 16)
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (bajo - 0xdc00)
                    i = nextind(s, i, 6)
                end
                write(io, Char(cp))
            else
                write(io, get(Dict('n' => '\n', 't' => '\t', 'r' => '\r', 'b' => '\b', 'f' => '\f'), e, e))
            end
        else
            write(io, c)
        end
        i = nextind(s, i)
    end
end
function _objeto(s, i)                    # s[i] es «{»
    d = Dict{String, Any}()
    i = _espacios(s, nextind(s, i))
    s[i] == '}' && return d, nextind(s, i)
    while true
        k, i = _cadena(s, _espacios(s, i))
        i = _espacios(s, i)
        s[i] == ':' || error("catálogo: falta «:» tras $(repr(k))")
        i = _espacios(s, nextind(s, i))
        v, i = s[i] == '{' ? _objeto(s, i) : _cadena(s, i)
        d[k] = v
        i = _espacios(s, i)
        s[i] == '}' && return d, nextind(s, i)
        s[i] == ',' || error("catálogo: falta «,» tras $(repr(k))")
        i = nextind(s, i)
    end
end

"""
    leer_catalogo(ruta) -> Dict

Un catálogo md/idiomas/<código>.js: el objeto JSON de su asignación `(window.CODICE_TRADUCCIONES ||= {})[…] = {…};`.
"""
function leer_catalogo(ruta)
    s = read(ruta, String)
    k = findfirst("] = {", s)
    k === nothing && error("$ruta: no encuentro «] = {»")
    return first(_objeto(s, last(k)))
end

"""
El idioma de un códice: `[libro] idioma` de su libro.toml (sin él, español). Sin TOML: basta con buscar la clave. La
variable de entorno CODICE_IDIOMA lo impone (para probar el servidor en otro idioma).
"""
function idioma_del_libro(raiz)
    forzado = get(ENV, "CODICE_IDIOMA", "")
    isempty(forzado) || return lowercase(first(split(forzado, r"[-_]")))
    f = joinpath(raiz, "libro.toml")
    isfile(f) || return ORIGEN
    seccion = ""
    for l in eachline(f)
        m = match(r"^\s*\[([^\]]+)\]", l)
        m !== nothing && (seccion = strip(m[1]); continue)
        seccion == "libro" || continue
        m = match(r"^\s*idioma\s*=\s*\"([A-Za-z_-]+)\"", l)
        m !== nothing && return lowercase(first(split(m[1], r"[-_]")))
    end
    return ORIGEN
end

"""
    cargar!(raiz; codigo = idioma_del_libro(raiz)) -> String

Pone el idioma y su catálogo (si no hay catálogo, los textos salen en español). Devuelve el código del idioma.
"""
function cargar!(raiz; codigo = idioma_del_libro(raiz))
    empty!(CATALOGO)
    CODIGO[] = codigo
    ruta = joinpath(raiz, "md", "idiomas", codigo * ".js")
    if codigo != ORIGEN && isfile(ruta)
        try
            merge!(CATALOGO, leer_catalogo(ruta))
        catch e
            @warn "No se ha podido leer el catálogo del idioma «$codigo»: los textos salen en español" exception = e
        end
    end
    return codigo
end

"El código del idioma en uso («es», «en»…)."
idioma() = CODIGO[]

function _rellenar(s, datos)
    isempty(datos) && return s
    return replace(s, r"\{(\w+)\}" => m -> begin
        k = Symbol(m[2:end-1])
        haskey(datos, k) ? string(datos[k]) : m
    end)
end

"El texto en el idioma del códice, con sus huecos `{nombre}` rellenos con los datos."
function t(texto::AbstractString; datos...)
    v = get(CATALOGO, texto, nothing)
    v isa AbstractDict && (v = get(v, "other", get(v, "one", nothing)))
    return _rellenar(v isa AbstractString && !isempty(v) ? String(v) : String(texto), datos)
end

"Singular o plural según `n` (la clave del catálogo es el plural); `{n}` se rellena solo."
function tn(n, uno::AbstractString, varios::AbstractString; datos...)
    d = (; n = n, datos...)
    v = get(CATALOGO, varios, nothing)
    if v isa AbstractDict           # (inglés y la mayoría: «one» solo para 1)
        return _rellenar(String(get(v, n == 1 ? "one" : "other", get(v, "other", varios))), d)
    elseif v isa AbstractString && !isempty(v)
        return _rellenar(String(v), d)
    end
    return _rellenar(String(n == 1 ? uno : varios), d)
end

end # module Idioma
