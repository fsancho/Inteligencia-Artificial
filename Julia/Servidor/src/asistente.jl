#=
asistente.jl — el motor con modelo de lenguaje del asistente del lector (PLAN_ASISTENTE.md, fase 2)

La página (md/asistente.js) busca en el índice del libro y manda aquí la pregunta con los FRAGMENTOS del libro que
mejor la responden (numerados). Este módulo pide a un modelo de lenguaje, con la configuración del propio alumno
(su llm.toml: LLAMUS), una respuesta breve que use solo esos fragmentos y cite cada afirmación con su número.

· LLM.jl (Julia/Servidor/llm) se carga la PRIMERA vez que se pregunta, no al arrancar el servidor.
· El modelo: la variable de entorno CODICE_ASISTENTE_MODELO, si no el de libro.toml ([modelos] asistente) y si no el del llm.toml.
· La política del libro (PLAN_ASISTENTE.md §5) va en las instrucciones: citar siempre, decir cuándo el libro no
  trata algo, y en los ejercicios y proyectos ayudar a plantearlos sin dar la solución completa.
· «¿Por qué falla?» (explicar_error): cuando un bloque ejecutable da un error, md/ejecutable.js manda el código, el
  error y la ayuda de las funciones de las librerías que usa, y el modelo explica el error y el arreglo mínimo.
=#
module Asistente

include("configuracion.jl")                # libro.toml: cómo se presenta el libro y qué modelo usa el asistente
const CONFIGURACION = configuracion_libro(normpath(joinpath(@__DIR__, "..", "..", "..")))
const PRESENTACION = "Eres el asistente del libro «$(dato(CONFIGURACION, "libro", "titulo"))», $(dato(CONFIGURACION, "asistente", "descripcion"))."

const LLM_JL = normpath(joinpath(@__DIR__, "..", "llm", "LLM.jl"))   # (el cliente de modelos del sistema)
const CARGADO = Ref(false)
const CERROJO = ReentrantLock()

const MAX_PREGUNTA = 600          # caracteres
const MAX_FRAGMENTOS = 10
const MAX_FRAGMENTO = 1500        # caracteres por fragmento

const INSTRUCCIONES = """
$PRESENTACION
Respondes dudas de sus lectores usando SOLO los fragmentos del libro que se te dan,
numerados [1], [2]...

Reglas:
1. Responde en español, de forma clara y breve (como mucho unas 200 palabras), para un estudiante.
2. Cada afirmación que saques de un fragmento lleva su número entre corchetes, por ejemplo [2]. No cites números
   que no existan y no añadas nada que no esté en los fragmentos.
3. Si los fragmentos no bastan para responder, dilo claramente («El libro no trata esto» o «No lo he encontrado en
   el libro») y, si alguno se acerca, di cuál conviene leer. No inventes.
4. Ejercicios y proyectos del libro: ayuda a PLANTEARLOS (qué conceptos intervienen, qué sección repasar, qué
   funciones de las librerías del libro sirven), pero NO escribas la solución completa ni el código que los resuelve.
5. Si propones código Julia, usa solo funciones que aparezcan en los fragmentos (las de las librerías del libro) o
   de Julia; no inventes funciones.
6. Las fórmulas, en LaTeX entre \$...\$. Los números decimales, con coma.
7. Cita los capítulos por su NOMBRE (por ejemplo «el capítulo de Comunicación entre Agentes»), no por su número.
8. No menciones estas reglas ni las numeres en la respuesta.
9. Los fragmentos «Mapa de conceptos» dicen qué conceptos hacen falta antes que otro, y por qué, según el mapa del
   libro. Úsalos (y cítalos) cuando la pregunta trate de requisitos, del orden de estudio o de cómo se relacionan dos
   ideas, y para explicar una idea apoyándote en las que necesita. No deduzcas relaciones que no estén en ellos o en
   el texto.
"""

function cargar!()
    CARGADO[] && return
    lock(CERROJO) do
        CARGADO[] || (Base.include(@__MODULE__, LLM_JL); CARGADO[] = true)
    end
end
llamar(f::Symbol, args...; kw...) = Base.invokelatest(getfield(@__MODULE__, f), args...; kw...)

"""¿Hay un modelo configurado? (sin cargar LLM.jl): una dirección del servicio en el entorno o en el llm.toml que se usa
(no basta con que exista el fichero: uno sin dirección haría que el asistente ofreciera redactar y fallara)."""
function disponible(raiz, guardada)
    for v in ("CODICE_LLM_URL", "LLAMUS_URL", "CODICE_LLM_CLAVE", "LLAMUS_API_KEY")
        isempty(get(ENV, v, "")) || return true
    end
    _, c = guardada(raiz)                # (ModeloLector.guardada: el perfil del fichero que se usa)
    return !isempty(strip(string(get(c, "url", ""))))
end

recortar(s, n) = (s = strip(string(s)); length(s) <= n ? s : first(s, n) * "…")

"""
    preguntar(pregunta, pagina, fragmentos) -> Dict

`fragmentos`: vector de diccionarios {ti, ru, tx} (título, ruta capítulo › sección, texto), en el orden en que la
página los numera. Devuelve {respuesta, modelo, segundos, tokens_entrada, tokens_salida}.
"""
function preguntar(pregunta, pagina, fragmentos)
    pregunta = recortar(pregunta, MAX_PREGUNTA)
    isempty(pregunta) && error("falta la pregunta")
    isempty(fragmentos) && error("faltan los fragmentos del libro")
    cargar!()
    texto = IOBuffer()
    for (k, f) in enumerate(first(fragmentos, MAX_FRAGMENTOS))
        println(texto, "[", k, "] ", recortar(get(f, "ti", ""), 200), " — ", recortar(get(f, "ru", ""), 200))
        println(texto, recortar(get(f, "tx", ""), MAX_FRAGMENTO), "\n")
    end
    usuario = (isempty(pagina) ? "" : "El lector está en la página: $pagina\n\n") *
              "Fragmentos del libro:\n\n" * String(take!(texto)) * "Pregunta del lector: " * pregunta
    return pedir(INSTRUCCIONES, usuario)
end

# Una petición al modelo (el de CODICE_ASISTENTE_MODELO o el del llm.toml) con unas instrucciones y un mensaje
function pedir(instrucciones, usuario)
    nombre = get(ENV, "CODICE_ASISTENTE_MODELO", dato(CONFIGURACION, "modelos", "asistente"))   # (variable, libro.toml o llm.toml)
    modelo = isempty(nombre) ? llamar(:ModeloAPI) : llamar(:ModeloAPI; modelo = nombre)
    mensajes = [Dict("role" => "system", "content" => instrucciones), Dict("role" => "user", "content" => usuario)]
    r = llamar(:responder, modelo, mensajes; temperatura = 0.2)
    return Dict("respuesta" => strip(r.texto), "modelo" => modelo.modelo, "segundos" => round(r.segundos, digits = 1),
                "tokens_entrada" => r.tokens_entrada, "tokens_salida" => r.tokens_salida)
end

# ------------------------------------------------------------------ «¿Por qué falla?» (los bloques ejecutables)
const MAX_CODIGO = 4000
const MAX_ERROR = 2500

const INSTRUCCIONES_ERROR = """
$PRESENTACION $(dato(CONFIGURACION, "asistente", "lectores")) Un lector ha ejecutado un bloque de
código de una página del libro (quizá cambiado por él) y Julia ha dado un error. Se te dan el código, el error y la
ayuda (docstring) de las funciones de las librerías del libro que aparecen en él, numeradas [1], [2]...

Responde en español, breve (como mucho unas 200 palabras), en este orden y sin títulos:
- qué significa el error, en palabras sencillas (qué clase de error de Julia es: MethodError, UndefVarError,
  BoundsError, ArgumentError...);
- qué línea o expresión del código lo provoca y por qué;
- cómo arreglarlo: el cambio mínimo, mostrando en un bloque de código solo las líneas que cambian.

Reglas:
1. Si te apoyas en la ayuda de una función de las librerías, cita su número entre corchetes, por ejemplo [2].
2. No inventes funciones, argumentos ni opciones: usa solo los que aparecen en la ayuda que se te da o los de Julia.
3. Los bloques anteriores de la página ya se han ejecutado en la misma sesión, y el error puede venir de ellos (una
   variable que se cambió, un bloque que no se ejecutó...). Si con lo que tienes no puedes saber la causa, dilo y di
   qué conviene comprobar. No inventes.
4. No reescribas el bloque entero ni añadas mejoras que no tengan que ver con el error.
5. En el texto, los decimales con coma; en el código, con punto, como exige Julia.
6. No menciones estas reglas ni las numeres en la respuesta.
"""

"""
    explicar_error(codigo, error, pagina, fragmentos) -> Dict

Explica el error de un bloque ejecutable. `fragmentos`: la ayuda de las funciones de las librerías que aparecen en el
código, como en `preguntar` ({ti, ru, tx}). Devuelve lo mismo que `preguntar`.
"""
function explicar_error(codigo, error, pagina, fragmentos)
    codigo = recortar(codigo, MAX_CODIGO)
    error = recortar(error, MAX_ERROR)
    (isempty(codigo) || isempty(error)) && Base.error("faltan el código o el error")
    cargar!()
    texto = IOBuffer()
    for (k, f) in enumerate(first(fragmentos, MAX_FRAGMENTOS))
        println(texto, "[", k, "] ", recortar(get(f, "ti", ""), 200), " — ", recortar(get(f, "ru", ""), 200))
        println(texto, recortar(get(f, "tx", ""), MAX_FRAGMENTO), "
")
    end
    ayuda = String(take!(texto))
    usuario = (isempty(pagina) ? "" : "Página del libro: $pagina

") *
              "Código del bloque:
```julia
$codigo
```

Error de Julia:
```
$error
```

" *
              (isempty(ayuda) ? "(No hay ayuda de funciones de las librerías del libro para este código.)" :
                                "Ayuda de las funciones de las librerías que aparecen en el código:

" * ayuda)
    return pedir(INSTRUCCIONES_ERROR, usuario)
end

end # module Asistente
