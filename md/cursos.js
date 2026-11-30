/* =====================================================================
   cursos.js — la capa de los CURSOS sobre el libro
   (lo carga md/tema.js en todas las páginas; solo actúa donde hace falta)

   El libro es un recurso compartido; cada curso que lo usa es un ITINERARIO
   sobre él (Cursos/<id>/curso.json, con su página Cursos/<id>/index.html).

   - En la portada del libro, un <div class="cursos-registro"> se rellena con
     el registro de cursos (Cursos/cursos.js, que genera
     herramientas/cursos/actualizar_cursos.jl).
   - En la página de un curso, un <div class="curso-itinerario" data-curso="id">
     se rellena con su itinerario (Cursos/<id>/curso.js + libro.js): las
     tarjetas de los temas del libro, agrupadas como dice el curso. Además,
     la página apunta el curso en sessionStorage: mientras el alumno navegue
     por el libro, la barra superior (md/tema.js) le ofrece volver a su curso.
   ===================================================================== */

(function () {
    'use strict';

    var AQUI = document.currentScript.src.replace(/[^/]*$/, '');      // la carpeta md/
    var RAIZ = AQUI + '../';

    var hecho = false;
    trasDibujar(function () { if (!hecho) { hecho = true; empezar(); } });

    function trasDibujar(fn) {            // el mismo despachador que ejecutable.js y ayuda.js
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
        window.libroTrasDibujar.push(fn);
    }

    function cargarScript(src) {
        return new Promise(function (bien, mal) {
            var s = document.createElement('script');
            s.src = src + '?v=' + Date.now();          // siempre la versión actual (son ficheros pequeños)
            s.onload = bien; s.onerror = mal;
            document.head.append(s);
        });
    }
    function esc(s) {
        return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }

    /** El pie de todas las páginas: autoría y licencias (LICENCIA.md). */
    function pieLicencia() {
        if (document.querySelector('.pie-licencia')) { return; }
        var pie = document.createElement('div');
        pie.className = 'pie-licencia';
        var L = window.LIBRO || {};                   // (los datos del libro: libro.toml, vía md/tema.js)
        // Una página cuyo texto no es del autor (p. ej. una traducción) lo declara con un elemento
        // <div class="licencia-pagina">...</div>: su contenido encabeza el pie, en lugar del habitual
        var propia = document.querySelector('.licencia-pagina');
        if (propia) {
            pie.innerHTML = propia.innerHTML + ' · Código: <a href="' + RAIZ + 'LICENSE">' + esc(L.licencia_codigo || 'MIT') + '</a> · ' +
                '<a href="' + RAIZ + 'LICENCIA.md">Detalles y componentes de terceros</a>';
            var markdeep0 = document.querySelector('.markdeepFooter');
            if (markdeep0) { markdeep0.before(pie); } else { document.body.append(pie); }
            return;
        }
        var derechos = [L.anio, L.autor].filter(Boolean).join(' ');
        var textos = L.licencia_textos_url ? '<a href="' + esc(L.licencia_textos_url) + '" rel="license">' + esc(L.licencia_textos) + '</a>'
                                           : esc(L.licencia_textos || '');
        pie.innerHTML = (derechos ? '© ' + esc(derechos) + ' · ' : '') + (textos ? 'Textos y figuras propias: ' + textos + ' · ' : '') +
            'Código: <a href="' + RAIZ + 'LICENSE">' + esc(L.licencia_codigo || 'MIT') + '</a> · <a href="' + RAIZ + 'LICENCIA.md">Detalles y componentes de terceros</a>';
        var markdeep = document.querySelector('.markdeepFooter');
        if (markdeep) { markdeep.before(pie); } else { document.body.append(pie); }
    }

    /** Encima del título de un capítulo: «Capítulo N · Parte X» («Apéndice A» si lleva letra), tomado del manifiesto (libro.js),
        que numera los capítulos en el orden de la portada (herramientas/mapa/actualizar_mapa.jl). */
    function rotuloCapitulo() {
        var titulo = document.querySelector('#article h1');
        if (!titulo || document.querySelector('.capitulo-num')) { return; }
        var raiz = new URL(RAIZ).href;
        var aqui = location.href.split('#')[0].split('?')[0];
        if (aqui.indexOf(raiz) !== 0) { return; }
        var pagina = decodeURIComponent(aqui.slice(raiz.length));
        if (/\/$/.test(pagina) || pagina === '') { pagina += 'index.html'; }
        if (!/^Temas\//.test(pagina)) { return; }
        cargarScript(RAIZ + 'libro.js').then(function () {
            var L = window.LIBRO_MANIFIESTO;
            var u = L && L.unidades.filter(function (x) { return x.pagina === pagina; })[0];
            if (!u || !u.numero) { return; }
            var parte = L.bloques.filter(function (b) { return b.id === u.bloque; })[0];
            var nombreParte = parte && /^Parte /.test(parte.titulo) ? parte.titulo.split(' · ')[0] : '';
            var div = document.createElement('div');
            div.className = 'capitulo-num';
            div.textContent = /^[0-9]+$/.test(u.numero) ? 'Capítulo ' + u.numero + (nombreParte ? ' · ' + nombreParte : '')
                                                         : 'Apéndice ' + u.numero;   // (un apéndice lleva una letra)
            titulo.before(div);
        }).catch(function () {});
    }

    function empezar() {
        pieLicencia();
        rotuloCapitulo();
        var registro = document.querySelector('.cursos-registro');
        var enlaces = document.querySelector('.cursos-enlaces');
        if (registro || enlaces) {
            cargarScript(RAIZ + 'Cursos/cursos.js').then(function () {
                if (registro) { dibujarRegistro(registro, window.LIBRO_CURSOS); }
                if (enlaces) { dibujarEnlaces(enlaces, window.LIBRO_CURSOS); }
            }).catch(function () { if (registro) { registro.textContent = '(No se ha podido leer el registro de cursos.)'; } });
        }
        var itinerario = document.querySelector('.curso-itinerario[data-curso]');
        if (itinerario) {
            var id = itinerario.dataset.curso;
            Promise.all([cargarScript(RAIZ + 'libro.js'), cargarScript(RAIZ + 'Cursos/' + id + '/curso.js')])
                .then(function () { dibujarItinerario(itinerario, window.LIBRO_MANIFIESTO, window.LIBRO_CURSO); })
                .catch(function () { itinerario.textContent = '(No se ha podido leer el itinerario del curso.)'; });
        }
    }

    /** El registro: una tarjeta por curso que usa el libro. */
    function dibujarRegistro(div, R) {
        if (!R || !R.cursos.length) { div.textContent = 'Todavía no hay cursos registrados.'; return; }
        div.innerHTML = R.cursos.map(function (c) {
            return '<a class="tarjeta curso" href="' + esc(RAIZ + c.pagina) + '"><span class="num">🎓</span>' +
                   '<span class="tit">' + esc(c.titulo) + ' <span class="corto">' + esc(c.corto) + '</span></span>' +
                   '<span class="desc">' + esc(c.titulacion) + ' · ' + esc(c.institucion) + '</span>' +
                   '<span class="rel">' + esc(c.periodo) + ' · ' + esc(c.estado) + ' · ' + c.unidades + ' capítulos del libro</span></a>';
        }).join('');
    }

    /** Bajo el título de la portada: un acceso directo a la página de cada curso en marcha. */
    function dibujarEnlaces(div, R) {
        var activos = (R && R.cursos || []).filter(function (c) { return c.estado === 'en curso'; });
        if (!activos.length) { return; }
        div.innerHTML = 'Cursos en marcha: ' + activos.map(function (c) {
            return '<a href="' + esc(RAIZ + c.pagina) + '">' + esc(c.corto) + '</a>';
        }).join(' · ') + ' (itinerario, horarios y evaluación)';
    }

    /** El itinerario de un curso: sus grupos, cada uno con las tarjetas de sus temas del libro. */
    function dibujarItinerario(div, L, C) {
        var porId = {};
        L.unidades.forEach(function (u) { porId[u.id] = u; });
        div.innerHTML = '<div class="temario temario-' + Math.min(C.itinerario.length, 3) + '">' +
            C.itinerario.map(function (g) {
                return '<div class="bloque"><div class="bloque-tit">' + esc(g.titulo) + '</div>' +
                    g.unidades.map(function (id) {
                        var u = porId[id];
                        if (!u) { return ''; }
                        return '<a class="tarjeta" href="' + esc(RAIZ + u.pagina) + '"><span class="num">' + esc(u.numero) +
                               '</span><span class="tit">' + esc(u.titulo) + '</span><span class="desc">' +
                               esc(u.descripcion) + '</span></a>';
                    }).join('') + (g.nota ? '<div class="bloque-nota">' + esc(g.nota) + '</div>' : '') + '</div>';
            }).join('') + '</div>';
        // Los itinerarios del catálogo del mapa que recomienda el curso (campo opcional "itinerarios" de curso.json)
        if (C.itinerarios && C.itinerarios.length) {
            cargarScript(RAIZ + 'Mapa/itinerarios.js').then(function () {
                dibujarRecomendados(div, window.MAPA_ITINERARIOS || [], C.itinerarios);
            }).catch(function () {});
        }
        // El alumno navega desde aquí: la barra superior del libro le ofrecerá volver a su curso
        try {
            sessionStorage.setItem('libro-curso', JSON.stringify({id: C.id, corto: C.corto, ruta: 'Cursos/' + C.id + '/index.html'}));
        } catch (e) { /* sin almacenamiento: no pasa nada */ }
    }

    /** Los itinerarios recomendados por el curso: cada uno abre su curso montado (Mapa/curso.html), con el mismo
        aspecto que los apéndices de la portada. Los títulos pueden traer fórmulas sencillas ($A^*$): aquí, en texto. */
    function dibujarRecomendados(div, catalogo, ids) {
        var porId = {};
        catalogo.forEach(function (it) { porId[it.id] = it; });
        var sinFormulas = function (t) {
            return String(t).replace(/\$([^$]*)\$/g, function (m, x) { return x.replace(/\^\*/g, '*').replace(/[\\{}^]/g, ''); });
        };
        var lista = ids.map(function (id) { return porId[id]; }).filter(Boolean);
        if (!lista.length) { return; }
        var caja = document.createElement('div');
        caja.className = 'itinerarios-recomendados';
        caja.innerHTML = '<div class="apendices-tit">Itinerarios recomendados <span>cursos cortos montados con el ' +
            '<a href="' + esc(RAIZ + 'Mapa/index.html') + '">mapa de conceptos</a>: lo necesario, en orden de estudio</span></div>' +
            '<div class="apendices">' + lista.map(function (it) {
                var proyecto = it.grupo === 'proyectos';
                return '<a class="apendice" href="' + esc(RAIZ + 'Mapa/curso.html#' + it.enlace) + '">' +
                       '<span class="ico">' + (proyecto ? '🛠' : '🧭') + '</span><span class="tit">' + esc(sinFormulas(it.titulo)) + '</span>' +
                       '<span class="rel">' + (proyecto ? 'antes del proyecto' : 'itinerario') + '</span>' +
                       '<span class="desc">' + esc(it.descripcion || '') + '</span></a>';
            }).join('') + '</div>';
        div.appendChild(caja);
    }
})();
