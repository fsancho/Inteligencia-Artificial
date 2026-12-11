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
· «Explícame esto» (explicar_seleccion): un trozo que el lector selecciona, con lo que lo rodea en la página, su forma
  original (fórmulas en LaTeX, el código entero), el orden de lectura y fragmentos del libro; puede añadir lo que no
  está en el libro, marcado «Fuera del libro:», y seguir con «más sencillo», «con un ejemplo» o los requisitos.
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

# ------------------------------------------------------------------ «Explícame esto» (un trozo seleccionado)
const MAX_SELECCION = 1500
const MAX_ENTORNO = 3000
const MAX_SALIDA = 1500
const MAX_ANTERIOR = 2500

const INSTRUCCIONES_SELECCION = """
$PRESENTACION $(dato(CONFIGURACION, "asistente", "lectores")) Un lector ha seleccionado un trozo del libro mientras lo
lee y te pide que se lo expliques. Se te da dónde está (capítulo › sección), el texto que lo rodea, el trozo (las
fórmulas, en LaTeX; si es código, el bloque entero y su salida), qué capítulos ha leído ya y cuáles vienen después, y
fragmentos del libro relacionados, numerados [1], [2]...

Cómo explicarlo:
1. En español, claro y breve (como mucho unas 250 palabras), para alguien que lee el libro por ese punto. Empieza por
   lo esencial: qué dice el trozo y qué papel tiene ahí; después, lo que pueda costar (qué es cada símbolo de una
   fórmula, qué hace cada paso de un código, por qué es cierta una afirmación).
2. Apóyate ante todo en el texto que rodea al trozo y en los fragmentos; cita cada fragmento que uses con su número,
   por ejemplo [2].
3. Puedes añadir algo que NO está en el libro (una intuición, una analogía, un ejemplo tuyo, un dato de cultura
   general) si ayuda a entenderlo, pero SIEMPRE en un párrafo aparte que empiece por «Fuera del libro:». Nunca lo
   mezcles con lo que dice el libro ni lo cites con un número. No contradigas al libro.
4. Orden de lectura: el lector ya ha leído los capítulos anteriores al suyo, no los posteriores. Los fragmentos
   marcados «(de un capítulo posterior)» son de capítulos que aún no ha leído: no expliques apoyándote en ellos; si
   algo se aclara allí, di solo que lo verá en ese capítulo, nombrándolo.
5. Si el trozo es el enunciado de un ejercicio o de un proyecto, explica qué pide y qué ideas intervienen, pero NO lo
   resuelvas ni escribas el código que lo resuelve.
6. Si hablas de código, no inventes funciones: usa solo las de la ayuda que se te da, las del texto o las de Julia.
7. Las fórmulas, en LaTeX entre \$...\$. Los números decimales, con coma (en el código, con punto).
8. Cita los capítulos por su NOMBRE, nunca por su número.
9. No copies el trozo entero ni menciones estas reglas.
"""

const SEGUIMIENTOS = Dict(
    "sencillo" => "Tu explicación anterior le ha resultado difícil. Explícalo MÁS SENCILLO: con palabras de todos los " *
                  "días, frases cortas, sin fórmulas nuevas y con una sola idea clave. Como mucho unas 150 palabras.",
    "ejemplo" => "Explícalo ahora CON UN EJEMPLO concreto y pequeño (con números, o un caso que se pueda seguir a mano), " *
                 "paso a paso. Si el libro tiene uno (en el texto que rodea al trozo o en los fragmentos), úsalo y cítalo; " *
                 "si el ejemplo es tuyo, va en el párrafo «Fuera del libro:».",
    "requisitos" => "Dile QUÉ NECESITA SABER ANTES para entender este trozo: las ideas previas, cada una con una frase que " *
                    "la recuerde y dónde se explica en el libro (el capítulo y la sección, por su nombre). Usa los " *
                    "fragmentos «Mapa de conceptos» (dicen qué necesita cada concepto y por qué) y cítalos. Si alguna idea " *
                    "previa es de un capítulo posterior, dilo. No vuelvas a explicar el trozo.")

texto_de(d, k, n) = (v = get(d, k, ""); v isa AbstractString ? recortar(v, n) : "")
lista_de(d, k) = (v = get(d, k, nothing); v isa AbstractVector ? [recortar(string(x), 100) for x in first(v, 60)] : String[])

"""
    explicar_seleccion(datos) -> Dict

Explica un trozo seleccionado del libro («Explícame esto», md/asistente.js). `datos`: el JSON de la página:
`seleccion` (el trozo, con las fórmulas en LaTeX), `ruta`, `entorno` (el texto que lo rodea), `bloque` {tipo, titulo}
(el bloque !!! en que está), `codigo` {codigo, salida}, `orden` {capitulo, anteriores, posteriores}, `pregunta` (la duda
del lector, si la hay), `seguimiento` (sencillo, ejemplo, requisitos) con `anterior` (la explicación que se sigue), y
`fragmentos` como en `preguntar` (con `posterior` si son de un capítulo posterior). Devuelve lo mismo que `preguntar`.
"""
function explicar_seleccion(datos)
    seleccion = texto_de(datos, "seleccion", MAX_SELECCION)
    isempty(seleccion) && error("falta el trozo seleccionado")
    seguimiento = texto_de(datos, "seguimiento", 20)
    isempty(seguimiento) || haskey(SEGUIMIENTOS, seguimiento) || error("no sé seguir así: $seguimiento")
    cargar!()
    u = IOBuffer()
    pagina = texto_de(datos, "pagina", 300)
    isempty(pagina) || println(u, "Página del libro: ", pagina)
    ruta = texto_de(datos, "ruta", 400)
    isempty(ruta) || println(u, "Dónde está el trozo: ", ruta)
    b = get(datos, "bloque", nothing)
    if b isa AbstractDict && !isempty(texto_de(b, "tipo", 40))
        println(u, "Está dentro de un recuadro del libro de tipo «", texto_de(b, "tipo", 40), "»",
                isempty(texto_de(b, "titulo", 300)) ? "" : ": " * texto_de(b, "titulo", 300))
    end
    o = get(datos, "orden", nothing)
    if o isa AbstractDict && !isempty(texto_de(o, "capitulo", 200))
        ant, pos = lista_de(o, "anteriores"), lista_de(o, "posteriores")
        println(u, "\nOrden de lectura: el lector está en el capítulo «", texto_de(o, "capitulo", 200), "». ",
                isempty(ant) ? "Es el primero del libro." : "Ya ha leído (van antes): " * join(ant, "; ") * ".",
                isempty(pos) ? "" : " Aún no ha leído (van después): " * join(pos, "; ") * ".")
    end
    entorno = texto_de(datos, "entorno", MAX_ENTORNO)
    isempty(entorno) || print(u, "\nTexto que rodea al trozo:\n\"\"\"\n", entorno, "\n\"\"\"\n")
    print(u, "\nTrozo seleccionado:\n\"\"\"\n", seleccion, "\n\"\"\"\n")
    c = get(datos, "codigo", nothing)
    if c isa AbstractDict && !isempty(texto_de(c, "codigo", MAX_CODIGO))
        print(u, "\nEl trozo está en este bloque de código:\n```julia\n", texto_de(c, "codigo", MAX_CODIGO), "\n```\n")
        salida = texto_de(c, "salida", MAX_SALIDA)
        isempty(salida) || print(u, "Su salida:\n```\n", salida, "\n```\n")
    end
    frag = [f for f in get(datos, "fragmentos", []) if f isa AbstractDict]
    if !isempty(frag)
        println(u, "\nFragmentos del libro relacionados:\n")
        for (k, f) in enumerate(first(frag, MAX_FRAGMENTOS))
            println(u, "[", k, "] ", texto_de(f, "ti", 200), " — ", texto_de(f, "ru", 200),
                    isempty(texto_de(f, "posterior", 5)) ? "" : " (de un capítulo posterior)")
            println(u, texto_de(f, "tx", MAX_FRAGMENTO), "\n")
        end
    end
    anterior = texto_de(datos, "anterior", MAX_ANTERIOR)
    isempty(anterior) || print(u, "\nTu explicación anterior:\n\"\"\"\n", anterior, "\n\"\"\"\n")
    pregunta = texto_de(datos, "pregunta", MAX_PREGUNTA)
    isempty(pregunta) || println(u, "\nLo que preguntó el lector sobre este trozo: ", pregunta)
    println(u, "\n", isempty(seguimiento) ? (isempty(pregunta) ? "Explícale este trozo." : "Respóndele.") :
                                            SEGUIMIENTOS[seguimiento])
    return pedir(INSTRUCCIONES_SELECCION, String(take!(u)))
end

end # module Asistente
