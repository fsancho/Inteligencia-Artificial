#============================================================================

Ejemplos_LLM.jl — Agentes basados en modelos de lenguaje (LLM)

CÓMO USARLO EN VS CODE (extensión Julia):
  - Abre este fichero y el REPL de Julia (Alt+J, Alt+O).
  - Cada celda empieza con una línea que comienza por `##`.
  - Alt+Enter     → ejecuta la celda completa donde está el cursor.
  - Shift+Enter   → ejecuta la línea (o selección) y avanza.
  - Los gráficos aparecen en el panel de Plots.
  - Ejecuta las celdas EN ORDEN: muchas reutilizan variables de celdas anteriores.

Para este tema se ha preparado la librería `LLM.jl`, con:
  * cuatro modelos con la misma interfaz (`responder`, `pedir`): ModeloAPI (un
    servidor compatible con OpenAI: Llamus, Ollama...), ModeloGrabado (reproduce
    respuestas grabadas), ModeloMarkov (un LLM de juguete) y ModeloGuion
    (respuestas escritas a mano);
  * herramientas con esquema, validación y confirmación, y el bucle ReAct;
  * salida estructurada (JSON con campos, validar y reintentar);
  * memoria (ventana, resumen, hechos a largo plazo en JSON);
  * RAG: fragmentos, índices léxico y semántico, respuestas con fuentes;
  * evaluación de un agente con casos, repeticiones e intervalos de Wilson.

Este fichero COMPLEMENTA el tema (no repite sus ejemplos): cuánto "sabe" el LLM de
juguete, extraer datos de textos, herramientas propias, un ReAct sin LLM, cuánto
varían las decisiones de un modelo, memoria como herramienta, evaluar la
recuperación (con embeddings propios de Word2Vec), un problema PDDL escrito por el
modelo y un clasificador LLM frente a un Naive Bayes.

ÍNDICE
  0. Preparación: elegir el modelo
  1. El LLM de juguete: probabilidad de una frase
  2. Extraer datos de un texto
  3. Tus herramientas: una agenda
  4. Un ReAct sin LLM
  5. ¿Decide siempre lo mismo?
  6. La memoria como herramienta
  7. Evaluar la recuperación (RAG)
  8. El modelo escribe PDDL: el robot de las pinzas
  9. Un clasificador LLM frente a Naive Bayes
 10. Propuestas
============================================================================#


## ═══ 0. PREPARACIÓN: ELEGIR EL MODELO ════════════════════════════════════

#=
Hay dos formas de seguir esta práctica:
  * con un modelo de verdad: copia `llm.toml.ejemplo` (en la carpeta raíz del
    libro) a `mis_practicas/llm.toml`, escribe tu clave de Llamus y usa
    `modelo = ModeloAPI()`. Tus respuestas serán distintas de las del profesor
    (y, a veces, de una ejecución a otra): compáralas con los comentarios;
  * sin ningún modelo: `modelo = ModeloGrabado("practica_llm")` reproduce las
    respuestas que obtuvo el profesor con gemma4:26b. Si cambias el texto de una
    petición, ya no estará grabada: si tienes llm.toml, se pide en directo a tu
    modelo (sin grabarla); si no, dará un error que explica cómo configurarlo.
Las secciones 1 y 4 no usan ningún modelo de verdad.
=#

include("../../IALib/LLM.jl")
using Random, Printf

# mostrar_configuracion()                 # qué servidor y qué modelo se usarían (sin la clave)
# modelo = ModeloAPI()                    # tu modelo
modelo = ModeloGrabado("practica_llm")    # las respuestas grabadas

pedir(modelo, "Saluda en una frase a un estudiante que empieza la práctica de agentes basados en LLM."; temperatura = 0.0)


## ═══ 1. EL LLM DE JUGUETE: PROBABILIDAD DE UNA FRASE ═════════════════════

#=
Un modelo de lenguaje no solo genera: asigna una PROBABILIDAD a cada texto, con
la regla de la cadena,
    log p(x₁ … xₙ) = Σ log p(xₜ | contexto)
Esa probabilidad es la que se usa para entrenar un LLM (maximizarla sobre los
textos de entrenamiento) y para medir lo bien que "conoce" un tipo de texto. La
medida habitual es la PERPLEJIDAD: exp(-log p / n), que se interpreta como "entre
cuántas palabras, en promedio, duda el modelo en cada paso".

Entrenamos el modelo de juguete con el tema de Razonamiento Probabilístico y
calculamos la probabilidad de algunas frases.
=#

function solo_texto(pagina)
    t = read(pagina, String)
    t = replace(t, r"(?s)~~~~.*?~~~~" => " ", r"(?s)```.*?```" => " ")
    t = replace(t, r"\[([^\]]*)\]\([^)]*\)" => s"\1")
    t = replace(t, r"\^\[[^\]]*\]" => " ", r"\$[^$]*\$" => " ", r"<[^>]+>" => " ", r"!!!\S*" => " ", r"[*`#_]" => "")
    return t
end
texto_prob = solo_texto(joinpath(@__DIR__, "..", "..", "..", "Temas", "Razonamiento_Probabilistico", "index.html"))
juguete = ModeloMarkov(texto_prob; orden = 2)

"Log-probabilidad de una frase según el modelo (desde la tercera palabra), y cuántas palabras se han evaluado."
function log_probabilidad(m::ModeloMarkov, frase)
    toks = tokens_texto(frase)
    lp = 0.0
    for t in m.orden+1:length(toks)
        d = distribucion_siguiente(m, toks[1:t-1])
        lp += log(get(d, toks[t], 0.0))           # log(0) = -Inf si nunca vio esa palabra ahí
    end
    return lp, length(toks) - m.orden
end

for frase in ["una red bayesiana es un grafo dirigido acíclico",
              "la probabilidad de la evidencia",
              "una red bayesiana es un árbol dirigido acíclico",
              "la red bayesiana come pescado"]
    lp, n = log_probabilidad(juguete, frase)
    @printf("%-55s log p = %8.2f   perplejidad = %s\n", frase, lp, isfinite(lp) ? string(round(exp(-lp / n), digits = 1)) : "∞")
end

#=
Las dos primeras frases están en el tema, y el modelo les da una perplejidad muy
baja (casi no duda). Pero en cuanto aparece una palabra que nunca vio en ese
contexto ("un árbol", "la red bayesiana come"), la probabilidad es 0 y la
perplejidad, infinita: el modelo de juguete no generaliza, y no distingue una
frase casi correcta de un disparate. Un LLM nunca da probabilidad 0 (su softmax
da algo de probabilidad a todos los tokens) y, gracias a los embeddings, da mucha
más probabilidad a "es un árbol dirigido" que a "come pescado", aunque no haya
visto ninguna de las dos.
=#

# EJERCICIO: suavizado de Laplace. Escribe una versión de distribucion_siguiente
# que sume 1 a la cuenta de TODAS las palabras del vocabulario (las del texto de
# entrenamiento) en cada contexto, como en el Naive Bayes del tema de
# Razonamiento Probabilístico. ¿Qué perplejidad tienen ahora las cuatro frases?
#
# EJERCICIO: top-k. Escribe `continuar_topk(m, inicio; k, palabras)` que, en cada
# paso, solo considere las k palabras más probables (renormalizadas). Compara
# con k = 1, 3 y 20 y con la temperatura.


## ═══ 2. EXTRAER DATOS DE UN TEXTO ═════════════════════════════════════════

#=
Una de las aplicaciones más útiles (y más fiables) de un LLM: convertir texto
libre en datos estructurados. pedir_json valida cada respuesta y, si hace falta,
se la devuelve al modelo con los errores. Aquí, tres anuncios del tablón de una
Escuela, con fechas escritas de formas distintas.
=#

campos_evento = [Campo("titulo"; descripcion = "nombre corto del evento"),
                 Campo("fecha"; descripcion = "en formato AAAA-MM-DD; el año es 2026"),
                 Campo("hora"; descripcion = "en formato HH:MM, 24 horas"),
                 Campo("lugar"),
                 Campo("gratuito", :booleano)]
anuncios = [
    "¡No te pierdas la charla de robótica submarina! El jueves 3 de diciembre a las cinco y media de la tarde, en el Salón de Grados. Entrada libre hasta completar aforo.",
    "Taller de Julia para principiantes: 12/01, de 10 a 13 h, laboratorio L2. Inscripción: 5 euros (incluye café).",
    "Concurso de agentes recolectores: la final será el 20 de enero a mediodía en el aula A1.1. Participar no cuesta nada, pero hay que inscribirse antes."]
for a in anuncios
    r = pedir_json(modelo, "Extrae los datos de este anuncio:\n\n" * a, campos_evento)
    println(r.valor, "  (", r.intentos, r.intentos == 1 ? " intento)" : " intentos)")
end

#=
Comprueba cada campo con el anuncio. En la grabación, el modelo acierta en todo:
convierte "las cinco y media de la tarde" en 17:30 y "a mediodía" en 12:00, y ve
que el taller no es gratuito porque cuesta 5 euros. Pero si se hubiera equivocado
en un dato, la validación NO lo habría detectado: solo comprueba la forma.
=#

# EJERCICIO: añade una comprobación de CONTENIDO a la de forma: que la fecha sea
# una fecha válida (usa `Dates.Date(fecha)` dentro de un try) y que la hora tenga
# el formato HH:MM con una expresión regular. Si falla, devuélvele el error al
# modelo como hace pedir_json (escribe tu propio bucle con responder).


## ═══ 3. TUS HERRAMIENTAS: UNA AGENDA ══════════════════════════════════════

#=
Una agenda con dos herramientas: una de LECTURA (ver lo que hay un día) y otra de
ESCRITURA (anotar una cita). La confirmación no la da una persona, sino una
REGLA: no se permite anotar nada fuera del horario de 9:00 a 20:00. Es un ejemplo
de política de seguridad programada en el punto de control.
=#

agenda = Dict("lunes" => ["10:00 Clase de IA", "16:00 Laboratorio"],
              "martes" => ["09:00 Clase de Redes"],
              "miércoles" => String[], "jueves" => ["12:00 Tutoría de IA"], "viernes" => String[])
dias = ["lunes", "martes", "miércoles", "jueves", "viernes"]   # en orden (las claves de un Dict no lo tienen)

ver = Herramienta("ver_agenda", "Muestra las citas de un día de la semana.",
                  Parametro("dia", :texto, "Día de la semana, en minúsculas"; opciones = dias)) do dia
    isempty(agenda[dia]) ? "El $dia no hay nada anotado." : "El $dia: " * join(agenda[dia], "; ")
end
anotar = Herramienta("anotar_cita", "Anota una cita en la agenda.",
                     Parametro("dia", :texto, "Día de la semana, en minúsculas"; opciones = dias),
                     Parametro("hora", :texto, "Hora, en formato HH:MM"),
                     Parametro("asunto", :texto); escritura = true) do dia, hora, asunto
    push!(agenda[dia], "$hora $asunto")
    sort!(agenda[dia])
    "Anotado: el $dia a las $hora, $asunto."
end

"Política: solo se permite anotar entre las 09:00 y las 20:00."
function politica(h, argumentos)
    hora = get(argumentos, "hora", "")
    permitido = occursin(r"^\d\d:\d\d$", hora) && "09:00" <= hora <= "20:00"
    println("   [política: ", h.nombre, " a las ", hora, " → ", permitido ? "permitido" : "DENEGADO", "]")
    return permitido
end

r = react(modelo, "Apúntame una revisión de examen de IA el primer día de la semana que tenga la mañana libre, a las 11.";
          herramientas = [ver, anotar], confirmar = politica)
mostrar_traza(r)
println(agenda)

r = react(modelo, "Apunta para el viernes a las 23:30 una sesión de estudio nocturna.";
          herramientas = [ver, anotar], confirmar = politica)
mostrar_traza(r)

#=
En la primera tarea, el agente tiene que consultar la agenda (¿qué día tiene la
mañana libre?) antes de escribir. En la segunda, la política deniega la acción, y
el modelo recibe como observación que no se le ha permitido. Mira qué responde.
=#

# EJERCICIO: añade una herramienta `borrar_cita(dia, hora)` (de escritura) y una
# política que solo permita borrar citas que el propio agente haya anotado en
# esta sesión (guárdalas en un vector).


## ═══ 4. UN ReAct SIN LLM ═════════════════════════════════════════════════

#=
El bucle `react` no sabe qué modelo tiene detrás: solo llama a `responder`. Un
ModeloGuion acepta, como respuesta, una FUNCIÓN que mira los mensajes y decide.
Con eso podemos escribir un "modelo" de reglas (sin ninguna red neuronal) que
resuelva un tipo de tarea con el mismo bucle, las mismas herramientas y la misma
traza. Es una forma de probar un agente sin gastar llamadas, y de ver con
claridad qué parte del trabajo hace el bucle y qué parte el modelo.

Nuestro "modelo" de reglas responde a "¿cuánto es <expresión>?":
  - si todavía no ha usado la calculadora, la pide con la expresión;
  - si ya tiene el resultado (el último mensaje es de una herramienta), responde.
=#

function modelo_de_reglas(mensajes)
    ultimo = mensajes[end]
    if ultimo["role"] == "tool"
        return "El resultado es " * ultimo["content"] * "."
    end
    m = match(r"cuánto es (.+?)\?"i, ultimo["content"])
    m === nothing && return "No sé hacer eso: solo sé calcular."
    return pide("calculadora", expresion = m.captures[1])
end

calc = Herramienta("calculadora", "Evalúa una expresión aritmética.", Parametro("expresion", :texto)) do expresion
    string(evaluar_aritmetica(expresion))
end
reglas = ModeloGuion(modelo_de_reglas, modelo_de_reglas)       # dos respuestas: pedir y responder
mostrar_traza(react(reglas, "¿Cuánto es (17 + 4) * 3?"; herramientas = [calc]))

# EJERCICIO: haz que el modelo de reglas resuelva también "¿cuántos grados más hace
# en X que en Y?" con una herramienta de temperaturas (como la del tema), pidiendo
# las dos temperaturas y la resta. Necesitarás un guion con más respuestas (o una
# función que cuente cuántos mensajes "tool" hay). ¿Cuántas reglas harían falta para
# cubrir todas las preguntas que se le pueden hacer? Esa es la ventaja de un LLM.


## ═══ 5. ¿DECIDE SIEMPRE LO MISMO? ═════════════════════════════════════════

#=
En el tema, el agente LLM del mundo recolector elegía su intención con temperatura
0. ¿Qué pasa si la subimos? Le presentamos 5 veces la MISMA situación, con
temperatura 0,7, y contamos lo que elige. (Con ModeloGrabado, las repeticiones de
una petición idéntica con temperatura > 0 se graban como respuestas distintas.)
Comparamos con la utilidad del agente BDI del tema de Arquitecturas:
    u = valor - 0,4 · coste
=#

reglas_robot = "Controlas un robot que recoge recursos en una planta con muros. Moverse una casilla " *
    "gasta 1 de batería. En el cargador, la batería se llena (100). Si la batería llega a 0, el robot se " *
    "detiene para siempre. Los recursos valen 3, 10 o 30 puntos y desaparecen al cabo de un tiempo. " *
    "Tu objetivo es conseguir el máximo de puntos. Responde SOLO con un objeto JSON: " *
    "{\"opcion\": \"<una de las opciones>\", \"motivo\": \"<una frase>\"}."
situacion = """Instante 40. Batería: 60. Volver al cargador desde aquí cuesta 12.
Recursos que ves:
- R1: vale 30; llegar cuesta 25 de batería y desde allí volver al cargador cuesta 30.
- R2: vale 10; llegar cuesta 4 de batería y desde allí volver al cargador cuesta 14.
- R3: vale 3; llegar cuesta 1 de batería y desde allí volver al cargador cuesta 12.
Opciones: R1, R2, R3, cargar, explorar."""

elecciones = String[]
for _ in 1:5
    resp = responder(modelo, [sistema(reglas_robot), usuario(situacion)]; temperatura = 0.7, formato_json = true)
    obj = buscar_json(resp.texto)
    push!(elecciones, obj === nothing ? "?" : string(get(obj, "opcion", "?")))
    println(rpad(elecciones[end], 9), obj === nothing ? resp.texto : get(obj, "motivo", ""))
end
println("\nElecciones: ", Dict(e => count(==(e), elecciones) for e in unique(elecciones)))
println("Utilidad del BDI: R1 = ", 30 - 0.4 * 25, ", R2 = ", 10 - 0.4 * 4, ", R3 = ", 3 - 0.4 * 1)

#=
R1 (30 a 25 de distancia) es la de mayor utilidad para el BDI, pero ir y volver
cuesta 55 de los 60 de batería: casi sin margen. En la grabación, el modelo elige
R1 las cinco veces, con casi el mismo motivo (y hace bien la cuenta 25 + 30 = 55):
con opciones tan distintas, la temperatura apenas cambia la decisión. Con
opciones parecidas (prueba a darle a R2 un valor de 30 también) es otra historia,
y un agente que ante la misma situación unas veces hace una cosa y otras otra es
imposible de verificar con una sola prueba.
=#

# EJERCICIO: repite el experimento cambiando la batería a 90 y a 40. ¿Cambia la
# elección como cambiaría la del BDI (que solo considera R1 si le llega para volver)?


## ═══ 6. LA MEMORIA COMO HERRAMIENTA ═══════════════════════════════════════

#=
En el tema, los hechos a largo plazo los guardábamos nosotros con memorizar!.
Mejor que lo decida el agente: le damos una herramienta `recordar` que guarda un
hecho en su Memoria, y la memoria se guarda en un fichero JSON al terminar la
sesión. En la sesión siguiente, los hechos aparecen en las instrucciones de
sistema (mensajes_contexto los añade).
=#

memoria = Memoria(instrucciones = "Eres el asistente personal de un estudiante. Responde en español, con " *
                  "brevedad. Cuando el usuario te cuente algo de sí mismo que pueda ser útil más adelante, " *
                  "guárdalo con la herramienta recordar.")
recordar = Herramienta("recordar", "Guarda un dato del usuario para recordarlo en conversaciones futuras.",
                       Parametro("clave", :texto, "Nombre corto del dato, por ejemplo alergias"),
                       Parametro("valor", :texto, "El dato")) do clave, valor
    memorizar!(memoria, clave, valor)
    "Guardado: $clave = $valor."
end

# Sesión 1: el agente (con la herramienta) escucha al usuario
r = react(modelo, "Hola, me llamo Pablo, soy alérgico a los frutos secos y los martes juego al baloncesto.";
          herramientas = [recordar], instrucciones = memoria.instrucciones)
mostrar_traza(r)
fichero_memoria = guardar_memoria(memoria, joinpath(tempdir(), "memoria_pablo.json"))
println("Hechos guardados: ", memoria.hechos)

# Sesión 2: otro día, cargamos la memoria y conversamos
otro_dia = cargar_memoria(fichero_memoria)
println(conversar!(otro_dia, modelo, "¿Qué postre me recomiendas para el martes después de entrenar?"; temperatura = 0.0))

# EJERCICIO: añade una herramienta `olvidar` (de escritura, con confirmación) para
# que el usuario pueda pedir que se borre un dato. ¿Qué debería pasar si el usuario
# dice "olvida todo lo que sabes de mí"?


## ═══ 7. EVALUAR LA RECUPERACIÓN (RAG) ═════════════════════════════════════

#=
En un sistema RAG, si la recuperación no encuentra el fragmento con la respuesta,
el modelo no puede responder bien. Por eso la recuperación se evalúa por separado,
SIN el modelo de lenguaje: con preguntas cuya sección correcta conocemos, se mide
la EXHAUSTIVIDAD EN k (recall@k): la fracción de preguntas para las que algún
fragmento de la sección correcta está entre los k recuperados.

Usamos la normativa de la biblioteca ficticia del tema, con preguntas que unas
veces comparten palabras con la respuesta y otras no.
=#

normativa = read(joinpath(@__DIR__, "..", "datasets", "biblioteca.txt"), String)
secciones = [Tuple(strip.(split(s, '\n'; limit = 2))) for s in split(normativa, "\n## ")[2:end]]
println([t for (t, _) in secciones])

preguntas = ["¿A qué hora cierran los sábados?" => "Horario",
             "¿Puedo dejar mis apuntes en una mesa para guardar el sitio?" => "Normas de convivencia",
             "¿Cuánto tiempo me puedo quedar un libro si hago un máster?" => "Préstamo de libros",
             "Llevo una semana sin devolver un libro, ¿qué me pasa?" => "Sanciones por retraso",
             "¿Me dejan un ordenador portátil para llevármelo a casa?" => "Préstamo de portátiles",
             "¿Cómo leo los libros digitales desde mi casa?" => "Libros electrónicos y bases de datos",
             "Quiero un libro que no tiene ninguna biblioteca de mi universidad." => "Préstamo interbibliotecario",
             "Somos cuatro compañeros y queremos un sitio para preparar un trabajo." => "Salas de trabajo en grupo"]

function exhaustividad(indice, preguntas; k = 2)
    aciertos = count(preguntas) do (p, seccion)
        any(f.fragmento.titulo == seccion for f in recuperar(indice, p; k))
    end
    return aciertos / length(preguntas)
end

function fragmentar(palabras, solape)
    fr = Fragmento[]
    for (i, (titulo, cuerpo)) in enumerate(secciones)
        append!(fr, trocear(cuerpo; titulo, palabras, solape, prefijo = "doc$i"))
    end
    return fr
end

for (palabras, solape) in [(30, 5), (60, 15)]
    fr = fragmentar(palabras, solape)
    println("\nFragmentos de $palabras palabras ($(length(fr)) fragmentos):")
    println("   léxico:    recall@2 = ", exhaustividad(indice_lexico(fr), preguntas))
    println("   semántico: recall@2 = ", exhaustividad(indice_semantico(fr, modelo), preguntas))
end

#=
Ahora, un tercer índice con embeddings PROPIOS: entrenamos Word2Vec (de NN.jl, el
del tema de Redes Generativas) con las frases de la normativa, y el vector de un
texto es la media de los vectores de sus palabras. Con un corpus tan pequeño
(menos de 1000 palabras), Word2Vec apenas puede aprender nada: compáralo con los
otros dos (en la grabación: léxico 0,75-0,875, semántico 1,0 y Word2Vec propio
0,5, y las palabras "más parecidas" a «libro» no tienen nada que ver con libros).
Los embeddings del servidor se entrenaron con miles de millones de textos; esa
es toda la diferencia.
=#

include("../../IALib/NN.jl")
using .NN
Random.seed!(1)
frases_normativa = [tokenizar(String(f)) for f in split(join(last.(secciones), " "), r"[.:]") if length(split(f)) > 3]
w2v = Word2Vec(frases_normativa; dim = 30, ventana = 3, negativas = 5)
entrenar_skipgram!(w2v, frases_normativa; epochs = 200, eta = 0.05, cada = 100)

function vector_texto(texto)
    ps = [p for p in tokenizar(texto) if haskey(w2v.indice, p)]
    return isempty(ps) ? zeros(30) : sum(vector_palabra(w2v, p) for p in ps) / length(ps)
end
fr = fragmentar(60, 15)
propio = IndiceVectorial(fr, textos -> [vector_texto(t) for t in textos]; nombre = "Word2Vec propio")
println("Word2Vec propio: recall@2 = ", exhaustividad(propio, preguntas))
println("Palabras más parecidas a «libro»: ", mas_parecidas(w2v, "libro"; n = 5))

# EJERCICIO: calcula también recall@1 y recall@4 para los tres índices. ¿Cuántos
# fragmentos hay que pasarle al modelo para no perder casi nunca la respuesta? ¿Qué
# se paga por pasarle más?
#
# EJERCICIO: búsqueda HÍBRIDA. Combina las similitudes de los índices léxico y
# semántico (por ejemplo, 0,3 · léxica + 0,7 · semántica) y mide su recall@2. Es lo
# que hacen muchos sistemas reales: el léxico acierta con nombres propios y códigos
# que los embeddings confunden.


## ═══ 8. EL MODELO ESCRIBE PDDL: EL ROBOT DE LAS PINZAS ════════════════════

#=
Como en el tema, el LLM traduce y el planificador resuelve, ahora con el dominio
Gripper: un robot con dos pinzas lleva bolas de una habitación a otra. El problema
se describe en español, sin ninguna palabra del dominio.
=#

include("../../IALib/Planificacion.jl")
carpeta_pddl = joinpath(@__DIR__, "..", "Planificacion", "pddl")
texto_gripper = read(joinpath(carpeta_pddl, "gripper.pddl"), String)
gripper = dominio_pddl(texto_gripper)

enunciado = "Hay dos habitaciones, la cocina y el salón. El robot está en la cocina, con sus dos pinzas " *
            "(izquierda y derecha) libres. En la cocina hay tres pelotas. Hay que llevarlas todas al salón."
respuesta = pedir(modelo, "Este es un dominio PDDL:\n\n" * texto_gripper * "\n\nEscribe el problema PDDL " *
                  "(solo el problema, que empiece por (define (problem ...) y use (:domain gripper)) para esta " *
                  "situación:\n" * enunciado; temperatura = 0.0)
inicio = findfirst("(define", respuesta)
pddl = respuesta[first(inicio):findlast(')', respuesta)]
println(pddl)
problema = problema_pddl(pddl, gripper)
sol = planificar(problema, astar; heuristic = h_add)
println("\nPlan (", length(sol.plan), " acciones): ", join(sol.plan, ", "))

#=
El plan óptimo tiene 9 acciones si se aprovechan las dos pinzas (coger dos, ir,
soltar dos, volver, coger una, ir, soltar): ¿es el que ha encontrado A*? Aquí el
LLM solo ha traducido: si el problema PDDL es correcto, el plan es correcto, lo
haya entendido el modelo o no.
=#

# EJERCICIO: pide al modelo que escriba él mismo el plan (como en el tema con los
# bloques) y verifícalo con `simular`. Prueba con 5 pelotas y con 3 habitaciones.


## ═══ 9. UN CLASIFICADOR LLM FRENTE A NAIVE BAYES ══════════════════════════

#=
¿Merece la pena un LLM para clasificar textos? Comparamos, con los mismos mensajes
de prueba, un Naive Bayes de bolsa de palabras (de Prob.jl, que LLM.jl ya carga)
ENTRENADO con 24 mensajes etiquetados, y un LLM SIN ENTRENAR (solo con la lista
de categorías). Las categorías: tutoría, examen, prácticas y otro.
=#

entrenamiento = [
    ("¿Puedo pasarme por su despacho el miércoles?", "tutoría"), ("¿Tiene tutoría esta semana?", "tutoría"),
    ("Quería hablar con usted sobre mi nota, ¿cuándo puedo ir?", "tutoría"), ("¿A qué hora son las tutorías?", "tutoría"),
    ("¿Me puede atender el jueves por la tarde?", "tutoría"), ("Necesito una tutoría para dudas del tema 3.", "tutoría"),
    ("¿Cuándo salen las notas del examen?", "examen"), ("¿El examen es tipo test?", "examen"),
    ("¿Qué temas entran en el examen final?", "examen"), ("¿En qué aula es el examen de enero?", "examen"),
    ("¿Cuándo es la revisión del examen?", "examen"), ("¿Cuánto dura el examen?", "examen"),
    ("La práctica de búsqueda no compila.", "prácticas"), ("¿Hay que entregar el código de la práctica?", "prácticas"),
    ("No me funciona el servidor del curso para las prácticas.", "prácticas"), ("¿La práctica se hace en parejas?", "prácticas"),
    ("Tengo un error en la librería de redes neuronales.", "prácticas"), ("¿Cuándo es la entrega de la práctica 2?", "prácticas"),
    ("¿Hay prácticas de empresa en el departamento?", "otro"), ("Gracias por la clase de hoy.", "otro"),
    ("¿Organizan alguna charla sobre IA este mes?", "otro"), ("¿Qué asignaturas optativas me recomienda?", "otro"),
    ("¿Dónde puedo leer más sobre la historia de la IA?", "otro"), ("Feliz Navidad, profesor.", "otro")]
prueba = [
    ("Me gustaría verle mañana para repasar el ejercicio de CSP.", "tutoría"),
    ("¿Se puede repetir el parcial si no me presenté?", "examen"),
    ("Julia me dice que no encuentra el paquete Plots.", "prácticas"),
    ("¿Sabe de algún concurso de programación para estudiantes?", "otro"),
    ("¿Podríamos quedar en su despacho el viernes?", "tutoría"),
    ("¿Las preguntas del final serán de desarrollo?", "examen"),
    ("El agente BDI de la práctica no recoge nada, ¿qué hago mal?", "prácticas"),
    ("¿Hay plazas de alumno interno en su grupo de investigación?", "otro")]

nb = naive_bayes_textos(first.(entrenamiento), last.(entrenamiento))
pred_nb = naive_bayes_predecir(nb, collect(first.(prueba)))

campos_clase = [Campo("categoria"; opciones = ["tutoría", "examen", "prácticas", "otro"])]
pred_llm = map(prueba) do (t, _)
    r = pedir_json(modelo, "Clasifica este mensaje de un estudiante al profesor de la asignatura:\n\n" * t, campos_clase)
    r.valor === nothing ? "?" : r.valor["categoria"]
end

println(rpad("mensaje", 64), rpad("real", 11), rpad("Naive Bayes", 13), "LLM")
for ((t, real), a, b) in zip(prueba, pred_nb, pred_llm)
    println(rpad(first(t, 62), 64), rpad(real, 11), rpad(a, 13), b)
end
reales = last.(prueba)
println("\nAciertos: Naive Bayes ", count(pred_nb .== reales), " de ", length(prueba),
        "; LLM ", count(pred_llm .== reales), " de ", length(prueba))

#=
En la grabación, el Naive Bayes acierta 3 de 8 y el LLM, 7 de 8. Con tan pocos
ejemplos de entrenamiento, el Naive Bayes solo reconoce las palabras que ha visto
("examen", "práctica"), y las palabras frecuentes de "prácticas" lo arrastran: en
cuanto el mensaje usa otras ("parcial", "concurso", "despacho" en otra frase),
se equivoca. El LLM no necesita ejemplos, porque ya sabe que un parcial es un
examen... y aun así clasifica "Julia me dice que no encuentra el paquete Plots"
como tutoría (¿quizá ha tomado "Julia" por una persona?). A cambio, cada
clasificación del LLM es una llamada de segundos; la del Naive Bayes,
microsegundos, y sin depender de ningún servidor.
=#

# EJERCICIO: haz la comparación justa en el otro sentido: ¿cuántos ejemplos de
# entrenamiento necesita el Naive Bayes para igualar al LLM? (Escribe tú más
# mensajes, o pídeselos al LLM... y piensa en qué problema tiene eso).


## ═══ 10. PROPUESTAS ═══════════════════════════════════════════════════════

#=
1. UN AGENTE LLM PARA LA BIBLIOTECA. Junta las piezas del tema: un agente ReAct
   con tres herramientas, `buscar_normativa(pregunta)` (RAG sobre biblioteca.txt,
   que devuelve los fragmentos), `buscar_libros(texto)` y `reservar_libro(codigo)`
   (con confirmación), y memoria de la conversación. Evalúalo con una batería de
   10 casos, repetidos 3 veces.

2. EL RECOLECTOR, CON MÁS O MENOS INFORMACIÓN. En el tema, el agente LLM recibía
   los costes calculados con A*. ¿Qué pasa si solo le das las posiciones (sin
   costes) y el plano como texto? ¿Y si le das además la utilidad del BDI de cada
   opción? Mide puntos, llamadas y tokens en 2 o 3 mundos.

3. PLANIFICAR CON VERIFICACIÓN. Escribe un bucle que pida al LLM un plan para los
   problemas de pddl/ (bloques-6, gripper-4), lo verifique con `simular` y le
   devuelva el error hasta 5 veces. Mide en qué fracción de los casos acaba con un
   plan correcto, y compara su longitud con la de A*. Prueba después a renombrar
   las acciones y los predicados del dominio con palabras sin sentido (como hizo
   Valmeekam): ¿empeora el LLM? ¿Y el planificador?

4. UN JUEZ. Usa el modelo para evaluar las respuestas de otro agente (por ejemplo,
   las del RAG del tema): pídele, en JSON, si la respuesta está apoyada por los
   fragmentos citados ("sí", "parcialmente", "no"). Compara su juicio con el
   tuyo en 15 respuestas: ¿cuánto se equivoca el juez?
=#
