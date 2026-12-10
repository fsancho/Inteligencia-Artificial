/* =====================================================================
   asistente.js — «Pregunta al libro»: el asistente del lector, fase 1 (PLAN_ASISTENTE.md)

   Sin servidor y sin modelo de lenguaje: busca en el ÍNDICE del libro (md/asistente_indice.js, que genera
   herramientas/asistente/indice.jl: conceptos del mapa con su resumen y sus requisitos, el texto de las
   secciones, las funciones de las librerías y los enunciados de ejercicios y proyectos, SIN las pistas de
   solución) y muestra lo que mejor responde a la pregunta, con enlaces.

   · Botón fijo «Pregunta al libro» (abajo a la derecha: a la izquierda está el «☰ Índice» de movil.js) o
     Ctrl/⌘ + K; Esc cierra. Si aparece el aviso de paquete nuevo de ejecutable.js, el botón sube por encima.
   · El índice (~3 MB) se descarga solo la primera vez que se abre.
   · Búsqueda léxica BM25 (sin modelo): títulos, alias y nombres de función pesan más; lo de la página
     actual, algo más.
   · Cada concepto enlaza a su ITINERARIO (Mapa/curso.html#o=id, con cuántos conceptos y capítulos reúne) y los
     itinerarios del catálogo del mapa son resultados; si la pregunta pide un camino («qué necesito para…») y nombra
     un concepto, su itinerario sale destacado arriba.
   · Al SELECCIONAR un trozo del texto aparece «Pregunta sobre esto»: el panel se abre con el fragmento (y su
     sección, que pesa más en la búsqueda); la duda es opcional, y al modelo se le dice de dónde sale.
   · Con modelo («✍ Redactar una respuesta», fase 2), de los conceptos que NOMBRA la pregunta se mandan, delante de los
     demás fragmentos, su ficha, la sección donde se explica y sus requisitos según el MAPA DE CONCEPTOS, con el porqué
     de cada relación (fase 6: fragmentosConMapa).
   · El núcleo (LibroAsistente.crearBuscador) no toca la página: se puede probar con Node.
   ===================================================================== */

(function () {
    'use strict';

    // ------------------------------------------------------------ núcleo: normalizar y buscar
    var VACIAS = new Set(('a al algo algun alguna algunas alguno algunos ante antes aqui asi aun cada como con contra ' +
        'cual cuales cuando de del desde donde dos durante e el ella ellas ello ellos en entre era es esa esas ese eso ' +
        'esos esta estan estas este esto estos fue fueron ha han hay hasta la las le les lo los mas me mi mis mucho muy ' +
        'nada ni no nos o os otra otras otro otros para pero poco por porque que quien se sea segun ser si sin sino ' +
        'sobre son su sus tambien tan tanto te tiene tienen todo todos tu un una unas uno unos y ya yo usar usa ' +
        'hace hacer puedo puede explica explicar sirve significa diferencia libro necesito necesita entender ' +
        'entiendo saber quiero funciona funcionan resuelvo resolver ejemplo algun cosa').split(' '));

    function normalizar(s) {
        return String(s || '').toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '');
    }
    // Raíz muy simple: quita plurales y algún sufijo frecuente (búsqueda ≈ búsquedas, heurística ≈ heurísticas)
    function raiz(p) {
        if (p.length > 5 && /(ciones|siones)$/.test(p)) return p.slice(0, -5);
        if (p.length > 4 && /(cion|sion)$/.test(p)) return p.slice(0, -3);
        if (p.length > 4 && /es$/.test(p) && !/[aeiou]es$/.test(p)) return p.slice(0, -2);
        if (p.length > 3 && /s$/.test(p)) return p.slice(0, -1);
        return p;
    }
    function fichas(texto) {
        var out = [], t = normalizar(texto);
        // Las palabras con guion cuentan también juntas: «Q-learning» → qlearning (y learning), «k-medias» → kmedias
        (t.match(/[a-z0-9]+(?:-[a-z0-9]+)+/g) || []).forEach(function (p) { out.push(raiz(p.replace(/-/g, ''))); });
        (t.match(/[a-z0-9_!]+/g) || []).forEach(function (p) {
            p = p.replace(/!+$/, '');
            if (p.length < 2 || VACIAS.has(p)) return;
            out.push(raiz(p));
        });
        return out;
    }

    // Campos de cada documento y su peso. `us`: los USOS de funciones y conceptos (los problemas en que se usan, con
    // palabras corrientes: herramientas/asistente/usos.jl), para encontrar por el problema y no solo por el método
    var CAMPOS = [['ti', 3], ['al', 3], ['fi', 2], ['ru', 1], ['tx', 1], ['re', 1], ['us', 1]];
    var EXTRA_TIPO = {c: 1.35, s: 1.0, f: 1.0, e: 0.85, p: 0.85, i: 1.2};   // i: itinerarios del catálogo del mapa

    function crearBuscador(docs) {
        var tf = [], lon = [], df = new Map(), total = 0;
        docs.forEach(function (d, i) {
            var m = new Map(), n = 0;
            CAMPOS.forEach(function (c) {
                fichas(d[c[0]]).forEach(function (f) { m.set(f, (m.get(f) || 0) + c[1]); n += c[1]; });
            });
            m.forEach(function (_, f) { df.set(f, (df.get(f) || 0) + 1); });
            tf.push(m); lon.push(n); total += n;
        });
        var media = total / Math.max(1, docs.length), N = docs.length, k1 = 1.4, b = 0.7;

        function buscar(pregunta, opciones) {
            opciones = opciones || {};
            var q = Array.from(new Set(fichas(pregunta)));
            if (!q.length) return [];
            var qn = normalizar(pregunta).trim();
            var res = [];
            for (var i = 0; i < N; i++) {
                var m = tf[i], s = 0, hits = 0;
                for (var j = 0; j < q.length; j++) {
                    var f = m.get(q[j]);
                    if (!f) continue;
                    hits++;
                    var idf = Math.log(1 + (N - df.get(q[j]) + 0.5) / (df.get(q[j]) + 0.5));
                    s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * lon[i] / media));
                }
                if (!s) continue;
                var d = docs[i];
                s *= (EXTRA_TIPO[d.t] || 1) * (0.6 + 0.4 * hits / q.length);   // que estén todas las palabras
                var ti = normalizar(d.ti);
                if (ti === qn || (d.al && normalizar(d.al).split(/,\s*/).indexOf(qn) >= 0)) s *= 2.2;   // el nombre exacto
                else if (qn.length > 3 && ti.indexOf(qn) >= 0) s *= 1.4;
                if (opciones.pagina && d.p === opciones.pagina) s *= 1.15;
                if (opciones.seccion && d.t === 's' && normalizar(d.ti) === opciones.seccion) s *= 1.4;   // donde está leyendo
                res.push({doc: d, puntos: s});
            }
            res.sort(function (x, y) { return y.puntos - x.puntos; });
            return res;
        }
        // Para el mapa (fase 6): cada concepto por su id y el primer trozo de cada sección por su enlace
        var porId = new Map(), primerTrozo = new Map();
        docs.forEach(function (d) {
            if (d.t === 'c' && d.id) porId.set(d.id, d);
            if (d.t === 's' && !primerTrozo.has(d.u)) primerTrozo.set(d.u, d);
        });
        return {buscar: buscar, fichas: fichas,
                concepto: function (id) { return porId.get(id); },
                trozoDe: function (u) { return primerTrozo.get(u); }};
    }

    // El trozo de texto (unas 32 palabras) donde más palabras de la pregunta aparecen
    function fragmento(texto, q, palabras) {
        palabras = palabras || 32;
        var p = String(texto || '').split(/\s+/);
        if (p.length <= palabras) return p.join(' ');
        var marca = p.map(function (w) { var f = fichas(w); return f.length && q.indexOf(f[0]) >= 0 ? 1 : 0; });
        var mejor = 0, ini = 0, suma = 0;
        for (var i = 0; i < p.length; i++) {
            suma += marca[i];
            if (i >= palabras) suma -= marca[i - palabras];
            if (i >= palabras - 1 && suma > mejor) { mejor = suma; ini = i - palabras + 1; }
        }
        return (ini > 0 ? '… ' : '') + p.slice(ini, ini + palabras).join(' ') + (ini + palabras < p.length ? ' …' : '');
    }

    // Los fragmentos que se mandan al modelo (motor con modelo, fase 2): los mejores resultados, sin repetir sección
    // ni documento, con su texto completo (el concepto, con su resumen; la función, con su firma). Como mucho `max`.
    // La misma selección la usa la evaluación (herramientas/asistente/evaluar.mjs).
    function fragmentosPara(resultados, max) {
        max = max || 8;
        var out = [], vistos = new Set();
        for (var i = 0; i < resultados.length && out.length < max; i++) {
            var d = resultados[i].doc, clave = d.t === 's' ? d.u : d.t + '|' + d.u + '|' + d.ti;
            if (vistos.has(clave)) continue;
            vistos.add(clave);
            var tx = d.t === 'c' ? (d.tx + (d.re ? ' ' + d.re : '') + (d.rq && d.rq.length ? ' (Requisitos: ' + d.rq.join(', ') + '.)' : ''))
                   : d.t === 'f' ? ((d.fi || '') + '\n' + (d.tx || ''))
                   : d.tx;
            if (d.us) tx += ' (Usos típicos: ' + d.us + ')';
            out.push({ti: d.ti, ru: d.ru, tx: tx, u: d.u, t: d.t});
        }
        return out;
    }

    // ------------------------------------------------------------ el mapa de conceptos como contexto (fase 6)
    // Los conceptos que NOMBRA la pregunta (su nombre o un alias, tal cual, con palabras completas) entre los 60 mejores
    // resultados: como mucho `max`, en el orden en que aparecen en la pregunta. Si dos nombres se solapan en el texto
    // («Q-learning con una red» y «Q-learning»), gana el más largo; a igual longitud, el nombre a un alias y, después,
    // el mejor resultado de la búsqueda.
    function nombresDe(d) {
        return [d.ti].concat(d.al ? d.al.split(/,\s*/) : []).map(function (n) {
            return normalizar(n).replace(/\s*\(.*\)$/, '').trim();      // «Búsqueda A* (A estrella)» → «búsqueda a*»
        });
    }
    function conceptosNombrados(res, pregunta, max) {
        var texto = normalizar(pregunta), hallados = [];
        res.slice(0, 60).forEach(function (r, k) {
            var d = r.doc, mejor = null;
            if (d.t !== 'c') return;
            nombresDe(d).forEach(function (n, i) {
                if (n.length < 2) return;
                // una sola palabra («consistente», alias de un concepto de CSP) ancla solo si el concepto está entre
                // los primeros resultados: si no, una pregunta sobre heurísticas anclaría un concepto de otro capítulo
                if (!/\s/.test(n) && k >= 12) return;
                var m = new RegExp('(^|[^a-z0-9])' + n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '($|[^a-z0-9])').exec(texto);
                if (m && (!mejor || n.length > mejor.largo)) mejor = {largo: n.length, ini: m.index + m[1].length, nombre: i === 0};
            });
            if (mejor) hallados.push({doc: d, largo: mejor.largo, ini: mejor.ini, fin: mejor.ini + mejor.largo, nombre: mejor.nombre, k: k});
        });
        hallados.sort(function (x, y) { return y.largo - x.largo || (y.nombre - x.nombre) || x.k - y.k; });
        var elegidos = [];
        hallados.forEach(function (h) {
            if (elegidos.length >= max) return;
            if (elegidos.some(function (e) { return h.ini < e.fin && e.ini < h.fin; })) return;
            if (elegidos.some(function (e) { return e.doc.id === h.doc.id; })) return;
            elegidos.push(h);
        });
        elegidos.sort(function (x, y) { return x.ini - y.ini; });
        return elegidos.map(function (h) { return h.doc; });
    }

    function recortar(s, n) { s = String(s || ''); return s.length <= n ? s : s.slice(0, n - 1).replace(/\s+\S*$/, '') + '…'; }

    // El fragmento «Mapa de conceptos» de un concepto: sus requisitos necesarios, cada uno con su capítulo, el porqué
    // de la relación (del mapa) y una descripción breve. Cabe en un fragmento (el servidor corta a 1500 caracteres).
    var MAX_REQUISITOS = 6;
    function fragmentoMapa(b, c) {
        var lineas = (c.rqi || []).slice(0, MAX_REQUISITOS).map(function (p) {
            var r = b.concepto(p[0]);
            if (!r) return null;
            var capitulo = String(r.ru || '').split(' › ')[0];
            return '- Necesita «' + r.ti + '» (' + capitulo + ')' + (p[1] ? ': ' + recortar(p[1], 220) : '.') +
                   ' [«' + r.ti + '»: ' + recortar(r.tx, 140) + ']';
        }).filter(Boolean);
        if (!lineas.length) return null;
        return {ti: 'Mapa de conceptos: requisitos de «' + c.ti + '»', ru: 'Mapa de conceptos del libro',
                tx: 'Según el mapa de conceptos del libro, para entender «' + c.ti + '» hace falta antes:\n' + lineas.join('\n'),
                u: 'Mapa/index.html#c=' + encodeURIComponent(c.id), t: 'm'};
    }

    // Los fragmentos que se mandan al modelo, CON el mapa: primero, de cada concepto que nombra la pregunta (como mucho
    // 2), su ficha, la sección donde se explica y sus requisitos según el mapa; después, los mejores resultados de la
    // búsqueda (fragmentosPara), sin repetir, hasta `max`. Sin conceptos nombrados, lo mismo que fragmentosPara.
    // La misma selección la usa la evaluación (herramientas/asistente/evaluar.mjs; --sin-mapa compara con la de antes).
    var MAX_ANCLADOS = 2;
    function fragmentosConMapa(b, res, pregunta, max) {
        max = max || 8;
        var anclados = conceptosNombrados(res, pregunta, MAX_ANCLADOS);
        if (!anclados.length) return fragmentosPara(res, max);
        var primero = [], mapa = [];
        anclados.forEach(function (c) {
            primero.push(c);
            // la sección donde se explica: el trozo de ella que mejor puntúa en la búsqueda o, si no sale, el primero
            var trozo = null;
            for (var i = 0; i < res.length && !trozo; i++) if (res[i].doc.t === 's' && res[i].doc.u === c.u) trozo = res[i].doc;
            trozo = trozo || b.trozoDe(c.u);
            if (trozo) primero.push(trozo);
            var m = fragmentoMapa(b, c);
            if (m) mapa.push(m);
        });
        var delante = fragmentosPara(primero.map(function (d) { return {doc: d}; }), primero.length);
        var vistos = new Set(delante.map(function (f) { return f.t === 's' ? f.u : f.t + '|' + f.u + '|' + f.ti; }));
        var resto = fragmentosPara(res.filter(function (r) {
            var d = r.doc;
            return !vistos.has(d.t === 's' ? d.u : d.t + '|' + d.u + '|' + d.ti);
        }), Math.max(0, max - delante.length - mapa.length));
        return delante.concat(mapa, resto);
    }

    var nucleo = {crearBuscador: crearBuscador, fichas: fichas, normalizar: normalizar, fragmento: fragmento,
                  fragmentosPara: fragmentosPara, fragmentosConMapa: fragmentosConMapa, conceptosNombrados: conceptosNombrados};
    if (typeof window !== 'undefined') window.LibroAsistente = nucleo;
    if (typeof module !== 'undefined') module.exports = nucleo;
    if (typeof document === 'undefined') return;          // (en Node: solo el núcleo)

    // ------------------------------------------------------------ la página
    var RAIZ = new URL('../', document.currentScript.src).href;
    var MD = document.currentScript.src.replace(/[^/]*$/, '');
    var pagina = decodeURIComponent(location.href.split('#')[0].split('?')[0]).replace(decodeURIComponent(RAIZ), '');
    var buscador = null, cargando = null, panel = null, entrada = null, zona = null, redactarYa = false;
    var contexto = null, chip = null;    // el trozo del texto seleccionado sobre el que se pregunta: {texto, seccion}

    function esc(s) {
        return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }
    function enlace(u) { return new URL(u, RAIZ).href; }
    // Un enlace a OTRA página se abre en una pestaña nueva (así no se pierde lo que muestra el asistente);
    // uno a la misma página solo baja a la sección, y el panel sigue abierto
    function destino(u) {
        return u.split('#')[0] === pagina ? '' : ' target="_blank" rel="noopener"';
    }
    function a(u, clase, dentro, titulo) {
        return '<a class="' + clase + '" href="' + esc(enlace(u)) + '"' + destino(u) +
               (titulo ? ' title="' + esc(titulo) + '"' : '') + '>' + dentro + '</a>';
    }
    function resaltar(texto, q) {
        return esc(texto).replace(/[^\s.,;:()¿?¡!«»"]+/g, function (w) {
            var f = fichas(w.replace(/&[a-z]+;/g, ''));
            return f.length && q.indexOf(f[0]) >= 0 ? '<mark>' + w + '</mark>' : w;
        });
    }

    function cargarIndice() {
        if (buscador) return Promise.resolve(buscador);
        if (cargando) return cargando;
        cargando = new Promise(function (ok, mal) {
            var s = document.createElement('script');
            s.src = MD + 'asistente_indice.js';
            s.onload = function () {
                buscador = crearBuscador((window.LIBRO_ASISTENTE || {}).docs || []);
                ok(buscador);
            };
            s.onerror = function () { mal(new Error('no se ha podido leer md/asistente_indice.js')); };
            document.head.appendChild(s);
        });
        return cargando;
    }

    var EJEMPLOS = ['¿qué es una heurística admisible?', 'entropía cruzada', '¿cómo resuelvo un sudoku con CSP?',
                    'iteración del valor', 'astar', '¿qué necesito para entender Q-learning?', 'ponme a prueba sobre la poda alfa-beta'];

    function pintarAyuda() {
        zona.innerHTML = '<p class="asis-nota">Escribe una duda o un tema. El asistente busca en el libro (conceptos, ' +
            'secciones, funciones de las librerías y enunciados de ejercicios) y te enlaza lo que mejor responde.</p>' +
            '<p class="asis-nota">Por ejemplo: ' + EJEMPLOS.map(function (e) {
                return '<button type="button" class="asis-ejemplo">' + esc(e) + '</button>';
            }).join(' ') + '</p>';
        zona.querySelectorAll('.asis-ejemplo').forEach(function (bt) {
            bt.addEventListener('click', function () { entrada.value = bt.textContent; preguntar(); });
        });
    }

    // ¿La pregunta busca un CAMINO para aprender algo? («qué necesito para…», «quiero entender…», «por dónde empiezo…»)
    var INTENCION_RUTA = /necesit|aprend|entend|estudi|empez|empiez|llegar|antes de|requisit|itinerari|ruta|camino para|base para|prepar/;

    // El enlace al curso que monta el mapa (Mapa/curso.html) con un itinerario hasta el concepto
    function itinerarioDe(d) {
        if (!d.id || !d.it || d.it[0] < 2) return '';
        return a('Mapa/curso.html#o=' + encodeURIComponent(d.id), 'asis-itin', '🧭 Itinerario para llegar aquí',
                 'Un curso montado con lo que hace falta para «' + d.ti + '»') +
               ' <span class="asis-ruta">' + d.it[0] + ' conceptos de ' + d.it[1] + (d.it[1] === 1 ? ' capítulo' : ' capítulos') + '</span>';
    }

    function grupo(titulo, items) {
        return items.length ? '<h4 class="asis-grupo">' + titulo + '</h4>' + items.join('') : '';
    }

    function pintar(res, q) {
        var vistos = new Set(), por = {c: [], s: [], f: [], ep: [], i: []};
        res.forEach(function (r, k) {
            var d = r.doc, clave = d.t + '|' + d.u + '|' + d.ti;
            if (vistos.has(clave)) return;
            vistos.add(clave);
            var g = d.t === 'e' || d.t === 'p' ? 'ep' : d.t;
            if (g === 'i' && k >= 12) return;                 // un itinerario, solo si está entre lo mejor
            var max = {c: 3, s: 5, f: 3, ep: 3, i: 2}[g];
            if (por[g].length >= max) return;
            if (g === 's' && por.s.some(function (x) { return x.u === d.u; })) return;   // un trozo por sección
            por[g].push(d);
        });
        var html = '';
        var texto = normalizar(entrada ? entrada.value : '');
        // «Ponme a prueba sobre X»: preguntas de autoevaluación del concepto (las del recuadro «¿Lo has entendido?»
        // de su capítulo; md/autoevaluacion.js). El concepto: el que nombra la pregunta o, si no, el primero encontrado.
        var prueba = null;
        if (INTENCION_PRUEBA.test(texto) && window.LibroAutoevaluacion) {
            prueba = conceptoNombrado(res, texto, function (d) { return true; }) ||
                     (res.filter(function (r) { return r.doc.t === 'c'; })[0] || {}).doc || null;
            if (prueba) {
                html += '<div class="asis-prueba md" id="asis-prueba"><h4 class="asis-grupo">Ponte a prueba: ' + esc(prueba.ti) +
                    '</h4></div>';
            }
        }
        // Si la pregunta pide un camino Y nombra un concepto (su nombre o un alias, tal cual), el itinerario hasta él,
        // destacado arriba. Si nombra varios, el de nombre más largo («Q-learning con una red» antes que «Q-learning»).
        var meta = !prueba && INTENCION_RUTA.test(texto) ? conceptoNombrado(res, texto, itinerarioDe) : null;
        if (meta) {
            html += '<div class="asis-ruta-destacada">Para llegar a <strong>' + esc(meta.ti) + '</strong>: ' +
                    itinerarioDe(meta) + '<br><span class="asis-ruta">El curso reúne, en orden de estudio, las ' +
                    'secciones que hacen falta (completas las más cercanas; el resto, en resumen).</span></div>';
        }
        html += grupo('Conceptos', por.c.map(function (d) {
            return '<div class="asis-res"><a class="asis-tit" href="' + esc(enlace(d.u)) + '"' + destino(d.u) + '>' + esc(d.ti) + '</a>' +
                '<div class="asis-ruta">' + esc(d.ru) + '</div>' +
                '<div class="asis-txt">' + resaltar(d.tx, q) + '</div>' +
                (d.rq && d.rq.length ? '<div class="asis-req">Necesita: ' + d.rq.map(esc).join(', ') + '</div>' : '') +
                (d.re ? '<details class="asis-mas"><summary>Lo mínimo para usarlo</summary>' + resaltar(d.re, q) + '</details>' : '') +
                (itinerarioDe(d) ? '<div class="asis-itinerario">' + itinerarioDe(d) + '</div>' : '') +
                '</div>';
        }));
        html += grupo('Itinerarios', por.i.map(function (d) {
            return '<div class="asis-res">' + a(d.u, 'asis-tit', '🧭 ' + esc(d.ti)) +
                '<div class="asis-ruta">' + esc(d.ru) + ' · ' + d.it[0] + ' conceptos de ' + d.it[1] + ' capítulos</div>' +
                '<div class="asis-txt">' + resaltar(d.tx, q) + '</div></div>';
        }));
        html += grupo('En el libro', por.s.map(function (d) {
            return '<div class="asis-res"><a class="asis-tit" href="' + esc(enlace(d.u)) + '"' + destino(d.u) + '>' + esc(d.ti) + '</a>' +
                '<div class="asis-ruta">' + esc(d.ru) + '</div>' +
                '<div class="asis-txt">' + resaltar(fragmento(d.tx, q), q) + '</div></div>';
        }));
        html += grupo('En las librerías', por.f.map(function (d) {
            return '<div class="asis-res"><a class="asis-tit" href="' + esc(enlace(d.u)) + '"' + destino(d.u) + '><code>' + esc(d.ti) + '</code></a>' +
                ' <span class="asis-ruta">' + esc(d.ru) + '</span>' +
                (d.fi ? '<pre class="asis-firma">' + esc(d.fi) + '</pre>' : '') +
                (d.tx ? '<div class="asis-txt">' + resaltar(fragmento(d.tx, q, 26), q) + '</div>' : '') + '</div>';
        }));
        html += grupo('Ejercicios y proyectos', por.ep.map(function (d) {
            return '<div class="asis-res"><a class="asis-tit" href="' + esc(enlace(d.u)) + '"' + destino(d.u) + '>' + esc(d.ti) + '</a>' +
                '<div class="asis-ruta">' + esc(d.ru) + '</div>' +
                '<div class="asis-txt">' + resaltar(fragmento(d.tx, q, 26), q) + '</div></div>';
        }));
        zona.innerHTML = html || '<p class="asis-nota">No he encontrado nada en el libro con esas palabras. Prueba con ' +
            'otras (el nombre de un algoritmo, de un concepto o de una función).</p>';
        var hueco = document.getElementById('asis-prueba');
        if (hueco) {
            var pagina = String(prueba.u || '').replace(/^Temas\//, '').split('#')[0];
            window.LibroAutoevaluacion.ponerConcepto(hueco, pagina, prueba.id, 5).then(function (n) {
                var caja = hueco.querySelector('details.autoeval');
                if (caja) { caja.open = true; caja.dispatchEvent(new Event('toggle')); }
                if (!n) {
                    hueco.insertAdjacentHTML('beforeend', '<p class="asis-nota">Aún no hay preguntas de autoevaluación ' +
                        'de este concepto. Prueba con otro, o mira los recuadros «¿Lo has entendido?» al final de las secciones de su capítulo.</p>');
                } else if (n > 5) {
                    hueco.insertAdjacentHTML('beforeend', '<p class="asis-nota">Hay ' + n + ' preguntas de este concepto: ' +
                        'el resto, en ' + a(prueba.u, 'asis-tit', 'su capítulo') + '.</p>');
                }
            }).catch(function () { hueco.remove(); });
        }
    }

    // ¿Pide preguntas para comprobar lo que sabe? («ponme a prueba sobre…», «pregúntame…», «examíname de…»)
    var INTENCION_PRUEBA = /pon(me|nos)? a prueba|ponerme a prueba|preguntame|examiname|evaluame|autoevalua|comprueba (si|lo que)|comprobar (si|lo que)|preguntas (de|sobre|para) (repaso|practicar|comprobar|autoevaluacion)|quiero practicar|practicar con preguntas|test (de|sobre)|quiz/;

    // El concepto que NOMBRA la pregunta (su nombre o un alias, tal cual) entre los resultados, el de nombre más largo,
    // entre los que cumplen `valido`; o null
    function conceptoNombrado(res, texto, valido) {
        var meta = null, largo = 0;
        res.slice(0, 60).forEach(function (r) {
            var d = r.doc;
            if (d.t !== 'c' || !valido(d)) return;
            [d.ti].concat(d.al ? d.al.split(/,\s*/) : []).forEach(function (n) {
                n = normalizar(n).replace(/\s*\(.*\)$/, '').trim();      // «Búsqueda A* (A estrella)» → «búsqueda a*»
                if (n.length < 2 || n.length <= largo) return;
                var re = new RegExp('(^|[^a-z0-9])' + n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '($|[^a-z0-9])');
                if (re.test(texto)) { meta = d; largo = n.length; }
            });
        });
        return meta;
    }

    // ------------------------------------------------------------ motor con modelo: el servidor del libro (fase 2)
    // Como ejecutable.js: si la página la sirve el propio servidor, él; si no (la web del libro), el del alumno, en el
    // puerto en que lo encuentre servidor.js (hayModelo, abajo, lo deja aquí antes de preguntarle nada)
    var SERVIDOR = window.LIBRO_SERVIDOR || 'http://127.0.0.1:8100';
    var servidor = null;                 // promesa: ¿hay servidor con modelo configurado? (true/false)
    var conServidor = false;             // ¿hay servidor (aunque no tenga modelo)? Entonces se puede configurar uno
    function hayModelo() {
        if (servidor) return servidor;
        servidor = window.libroServidor().then(function (s) {
            if (!s) return false;
            SERVIDOR = s.url;
            nucleo.servidor = s.url;
            conServidor = true;
            return s.salud.asistente === true;
        });
        return servidor;
    }
    // La página del servidor para configurar el modelo de lenguaje (Julia/Servidor/paginas/modelo.html): se abre desde
    // él, nunca desde la web, que no puede tocar esa configuración
    function enlaceModelo(texto) {
        return '<a href="' + SERVIDOR + '/configurar-modelo" target="_blank" rel="noopener">' + texto + '</a>';
    }

    // La respuesta del modelo: Markdown mínimo, fórmulas para MathJax y citas [n] enlazadas a los fragmentos.
    // Devuelve {html, citados} (los números de fragmento que cita, en orden de aparición).
    function respuestaHTML(texto, frag) {
        var guardadas = [], citados = [];
        function guardar(s) { guardadas.push(s); return '\u0000' + (guardadas.length - 1) + '\u0000'; }
        var h = String(texto);
        // 1. Código y fórmulas, aparte (que el resto del formato no los toque). MathJax, como lo configura
        //    markdeep, reconoce \( \) y \[ \], no $: se traducen.
        h = h.replace(/```(?:\w+)?\n?([\s\S]*?)```/g, function (_, c) { return guardar('<pre class="asis-firma">' + esc(c) + '</pre>'); });
        h = h.replace(/`([^`\n]+)`/g, function (_, c) { return guardar('<code>' + esc(c) + '</code>'); });
        h = h.replace(/\$\$([\s\S]+?)\$\$/g, function (_, m) { return guardar('\\[' + esc(m) + '\\]'); });
        h = h.replace(/\$([^$\n]+?)\$/g, function (_, m) { return guardar('\\(' + esc(m) + '\\)'); });
        // 2. El texto
        h = esc(h).replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>').replace(/(^|\n)\s*[*-]\s+/g, '$1• ');
        h = h.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, function (m, lista) {
            return lista.split(/\s*,\s*/).map(function (n) {
                var f = frag[+n - 1];
                if (!f) return '[' + n + ']';
                if (citados.indexOf(+n) < 0) citados.push(+n);
                return a(f.u, 'asis-cita', '[' + n + ']', f.ti + ' — ' + f.ru);
            }).join('');
        });
        h = h.replace(/\u0000(\d+)\u0000/g, function (_, k) { return guardadas[+k]; });
        var html = h.split(/\n{2,}/).map(function (p) {
            return /^<pre/.test(p) ? p : '<p>' + p.replace(/\n/g, '<br>') + '</p>';
        }).join('');
        return {html: html, citados: citados};
    }

    // MathJax: el que carga markdeep (con su configuración); si la página no tiene fórmulas no lo ha cargado
    var mathjax = null;
    function conMathJax() {
        if (window.MathJax && MathJax.typesetPromise) return Promise.resolve();
        if (mathjax) return mathjax;
        mathjax = new Promise(function (ok, mal) {
            // Solo se carga si NADIE lo ha pedido (ver autoevaluacion.js: cargarlo dos veces rompía MathJax)
            if (!window.MathJax && !document.querySelector('script[src*="mathjax"]')) {
                window.MathJax = {loader: {load: ['input/tex', 'output/chtml', '[tex]/mathtools', '[tex]/boldsymbol', '[tex]/color', '[tex]/cancel']},
                                  tex: {packages: {'[+]': ['mathtools', 'boldsymbol', 'color', 'cancel']}, tags: 'ams'}};
                var s = document.createElement('script');
                s.src = 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js';     // el mismo que markdeep
                s.onerror = mal;
                document.head.appendChild(s);
            }
            (function esperar() {
                if (window.MathJax && MathJax.startup && MathJax.startup.promise) MathJax.startup.promise.then(ok, mal);
                else setTimeout(esperar, 100);
            })();
        });
        return mathjax;
    }

    // Una respuesta del modelo ({respuesta, ...}) en `caja`: el texto con sus citas, las fuentes que cita (numeradas
    // como en la respuesta), una nota al pie y las fórmulas dibujadas. También la usa «¿Por qué falla?» (ejecutable.js).
    function pintarRespuesta(caja, j, frag, rotulo, pie) {
        var r = respuestaHTML(j.respuesta, frag);
        var fuentes = r.citados.sort(function (x, y) { return x - y; }).map(function (n) {
            var f = frag[n - 1];
            return '<li value="' + n + '">' + a(f.u, 'asis-tit', esc(f.ti)) + ' <span class="asis-ruta">' + esc(f.ru) + '</span></li>';
        }).join('');
        caja.innerHTML = '<div class="asis-respuesta">' + r.html + '</div>' +
            (fuentes ? '<div class="asis-fuentes"><div class="asis-grupo">' + esc(rotulo) + '</div><ol>' + fuentes + '</ol></div>' : '') +
            '<div class="asis-ruta">' + esc(pie) + '</div>';
        conMathJax().then(function () { return MathJax.typesetPromise([caja]); }).catch(function () {});
    }
    nucleo.pintarRespuesta = pintarRespuesta;
    nucleo.servidor = SERVIDOR;

    function redactar(caja, texto, frag) {
        var t0 = Date.now(), reloj;
        caja.innerHTML = '<p class="asis-nota">Redactando una respuesta a partir de ' + frag.length +
            ' fragmentos del libro… <span class="asis-reloj">0 s</span></p>';
        reloj = setInterval(function () {
            var r = caja.querySelector('.asis-reloj');
            if (r) r.textContent = Math.round((Date.now() - t0) / 1000) + ' s';
        }, 1000);
        fetch(SERVIDOR + '/api/preguntar', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({pregunta: texto, pagina: pagina, fragmentos: frag})
        }).then(function (r) { return r.json(); }).then(function (j) {
            clearInterval(reloj);
            if (j.error) throw new Error(j.error);
            pintarRespuesta(caja, j, frag, 'Fuentes de esta respuesta',
                'Redactada por ' + j.modelo + ' (' + j.segundos + ' s) solo con fragmentos del libro. ' +
                'Puede equivocarse: compruébalo en las fuentes.');
        }).catch(function (e) {
            clearInterval(reloj);
            caja.innerHTML = '<p class="asis-nota">No se ha podido redactar la respuesta: ' + esc(e.message) + '</p>';
        });
    }

    function preguntar() {
        var texto = entrada.value.trim();
        if (!texto && !contexto) { pintarAyuda(); return; }
        // Con un trozo seleccionado: se busca con sus palabras y las de la duda, y al modelo se le dice de dónde sale
        var busqueda = contexto ? texto + ' ' + contexto.texto : texto;
        var paraModelo = !contexto ? texto :
            (texto || 'Explícame este fragmento del libro') + '\n\n(Pregunta sobre este fragmento' +
            (contexto.seccion ? ' de la sección «' + contexto.seccion + '»' : '') + ': «' + contexto.texto + '»)';
        zona.innerHTML = '<p class="asis-nota">Buscando…</p>';
        cargarIndice().then(function (b) {
            var res = b.buscar(busqueda, {pagina: pagina, seccion: contexto && normalizar(contexto.seccion)}).slice(0, 200);
            pintar(res, b.fichas(busqueda));
            if (!res.length) return;
            hayModelo().then(function (si) {
                if (entrada.value.trim() !== texto) return;
                var caja = document.createElement('div');
                caja.className = 'asis-redactar';
                if (!si) {
                    // con servidor pero sin modelo: decir que se puede tener (sin servidor, nada: la búsqueda basta)
                    if (!conServidor) return;
                    caja.innerHTML = '<span class="asis-ruta">Con un modelo de lenguaje, el asistente también redacta ' +
                        'una respuesta citando el libro: ' + enlaceModelo('configura el tuyo') + '.</span>';
                    zona.insertBefore(caja, zona.firstChild);
                    return;
                }
                caja.innerHTML = '<button type="button">✍ Redactar una respuesta</button> ' +
                    '<span class="asis-ruta">con tu modelo de lenguaje (' + enlaceModelo('cambiarlo') + ')</span>';
                zona.insertBefore(caja, zona.firstChild);
                caja.querySelector('button').addEventListener('click', function () {
                    redactar(caja, paraModelo, fragmentosConMapa(b, res, busqueda, 8));
                });
                if (redactarYa) { redactarYa = false; caja.querySelector('button').click(); }
            });
        }).catch(function (e) {
            zona.innerHTML = '<p class="asis-nota">' + esc(e.message) + '</p>';
        });
    }

    // ------------------------------------------------------------ preguntar sobre un trozo seleccionado
    function fijarContexto(c) {
        contexto = c;
        chip.hidden = !c;
        entrada.placeholder = c ? 'Tu duda sobre él (opcional)' : 'Escribe una duda o un tema…';
        if (c) {
            var corto = c.texto.length > 140 ? c.texto.slice(0, 140) + '…' : c.texto;
            chip.querySelector('.asis-contexto-txt').innerHTML = 'Sobre: «' + esc(corto) + '»' +
                (c.seccion ? ' <span class="asis-ruta">(' + esc(c.seccion) + ')</span>' : '');
        }
    }

    // La sección en que está un nodo: el último encabezado de la página que va antes de él
    function seccionDe(nodo) {
        var hs = document.querySelectorAll('h1, h2, h3, h4, h5'), sec = '';
        for (var i = 0; i < hs.length; i++) {
            if (hs[i].compareDocumentPosition(nodo) & Node.DOCUMENT_POSITION_FOLLOWING) sec = hs[i].textContent;
            else break;
        }
        return sec.replace(/^\s*[\d.]+\s+/, '').trim();
    }

    // Al seleccionar un trozo del texto (de 4 a 600 caracteres) aparece, junto a él, «Pregunta sobre esto»
    function preguntarSobreSeleccion(abrir) {
        var flotante = document.createElement('button');
        flotante.type = 'button';
        flotante.className = 'asis-flotante';
        flotante.hidden = true;
        flotante.innerHTML = '<span aria-hidden="true">?</span> Pregunta sobre esto';
        document.body.appendChild(flotante);
        var elegido = null, espera = null;

        function revisar() {
            var sel = window.getSelection(), txt = sel ? String(sel).replace(/\s+/g, ' ').trim() : '';
            if (!sel || sel.isCollapsed || txt.length < 4 || txt.length > 600) { flotante.hidden = true; return; }
            var nodo = sel.anchorNode && (sel.anchorNode.nodeType === 1 ? sel.anchorNode : sel.anchorNode.parentElement);
            // No en el propio asistente, ni en los editores y resultados de los bloques ejecutables, ni en la barra
            if (!nodo || nodo.closest('.asis-panel, .asis-flotante, textarea, input, .ej-salida, .ej-barra, nav, header')) {
                flotante.hidden = true; return;
            }
            elegido = {texto: txt, seccion: seccionDe(nodo)};
            var r = sel.getRangeAt(0).getBoundingClientRect();
            flotante.hidden = false;
            var ancho = flotante.offsetWidth;
            flotante.style.top = (window.scrollY + r.bottom + 6) + 'px';
            flotante.style.left = Math.max(8, Math.min(window.scrollX + r.left, window.scrollX + document.documentElement.clientWidth - ancho - 8)) + 'px';
        }
        document.addEventListener('selectionchange', function () {
            clearTimeout(espera);
            espera = setTimeout(revisar, 350);          // (cuando la selección se queda quieta)
        });
        // mousedown: que pulsar el botón no borre la selección antes del clic
        flotante.addEventListener('mousedown', function (e) { e.preventDefault(); });
        flotante.addEventListener('click', function () {
            if (!elegido) return;
            flotante.hidden = true;
            abrir();
            fijarContexto(elegido);
            entrada.value = '';
            entrada.focus();
            preguntar();
        });
    }

    function crearPanel() {
        var css = document.createElement('link');
        css.rel = 'stylesheet';
        css.href = MD + 'asistente.css';
        document.head.appendChild(css);

        var boton = document.createElement('button');
        boton.type = 'button';
        boton.className = 'asis-boton';
        boton.title = 'Pregunta al libro (Ctrl+K)';
        boton.innerHTML = '<span aria-hidden="true">?</span> Pregunta al libro';
        document.body.appendChild(boton);

        panel = document.createElement('div');
        panel.className = 'asis-panel';
        panel.hidden = true;
        panel.setAttribute('role', 'dialog');
        panel.setAttribute('aria-label', 'Pregunta al libro');
        panel.innerHTML =
            '<div class="asis-cab"><strong>Pregunta al libro</strong>' +
            '<button type="button" class="asis-cerrar" aria-label="Cerrar">×</button></div>' +
            '<div class="asis-contexto" hidden><span class="asis-contexto-txt"></span>' +
            '<button type="button" class="asis-contexto-quitar" aria-label="Quitar el fragmento" title="Quitar el fragmento">×</button></div>' +
            '<form class="asis-form"><input type="search" class="asis-entrada" placeholder="Escribe una duda o un tema…" ' +
            'aria-label="Tu pregunta"><button type="submit">Buscar</button></form>' +
            '<div class="asis-zona" aria-live="polite"></div>' +
            '<div class="asis-pie">Busca en el libro, sin modelo de lenguaje: cada resultado enlaza a donde se explica.</div>';
        document.body.appendChild(panel);
        entrada = panel.querySelector('.asis-entrada');
        zona = panel.querySelector('.asis-zona');
        chip = panel.querySelector('.asis-contexto');
        chip.querySelector('.asis-contexto-quitar').addEventListener('click', function () { fijarContexto(null); entrada.focus(); });

        function abrir() {
            panel.hidden = false;
            boton.hidden = true;
            entrada.focus();
            if (!zona.innerHTML) pintarAyuda();
            cargarIndice().catch(function () {});        // empieza a descargar el índice mientras escribe
        }
        function cerrar() { panel.hidden = true; boton.hidden = false; }
        preguntarSobreSeleccion(abrir);
        // El aviso de paquete nuevo (ejecutable.js) también va abajo a la derecha: si está, el botón sube
        function colocar() {
            var av = document.querySelector('.ej-aviso');
            boton.style.bottom = av && av.offsetParent ? (av.offsetHeight + 28) + 'px' : '';
        }
        colocar();
        new MutationObserver(colocar).observe(document.body, {childList: true});
        boton.addEventListener('click', abrir);
        panel.querySelector('.asis-cerrar').addEventListener('click', cerrar);
        panel.querySelector('.asis-form').addEventListener('submit', function (e) { e.preventDefault(); preguntar(); });
        document.addEventListener('keydown', function (e) {
            if ((e.ctrlKey || e.metaKey) && (e.key === 'k' || e.key === 'K')) {
                e.preventDefault();
                panel.hidden ? abrir() : cerrar();
            } else if (e.key === 'Escape' && !panel.hidden) {
                cerrar();
            }
        });
        // Un enlace «página.html#pregunta=…» abre el asistente con esa pregunta hecha (para compartir una búsqueda);
        // con «&redactar» al final, además pide la respuesta redactada (si hay servidor con modelo)
        var m = /^#pregunta=(.+?)(&redactar)?$/.exec(location.hash);
        if (m) {
            abrir();
            entrada.value = decodeURIComponent(m[1].replace(/\+/g, ' '));
            redactarYa = !!m[2];
            preguntar();
        }
    }

    // Tras dibujar markdeep (que reescribe la página: lo añadido antes se perdería), con el mismo despachador que
    // los demás scripts del libro (window.libroTrasDibujar: markdeep 2 solo llama a UN postRenderCallback)
    var hecho = false;
    function unaVez() { if (!hecho) { hecho = true; crearPanel(); } }
    if (!window.libroTrasDibujar) {
        window.libroTrasDibujar = [];
        var despachar = function () {
            window.libroTrasDibujar.forEach(function (f) { try { f(); } catch (e) { console.error(e); } });
        };
        window.markdeepOptions = window.markdeepOptions || [];
        if (Array.isArray(window.markdeepOptions)) {
            window.markdeepOptions.push({postRenderCallback: despachar});
        } else {
            var anterior = window.markdeepOptions.postRenderCallback;
            window.markdeepOptions.postRenderCallback = function () { if (anterior) { anterior(); } despachar(); };
        }
    }
    window.libroTrasDibujar.push(unaVez);
})();
