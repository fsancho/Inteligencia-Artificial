// =====================================================================
// tema.js — tema de Markdeep 2 para las páginas del libro
//
// Primera línea de cada página (ajustando la ruta relativa a md/):
//   <meta charset="utf-8" lang="es"><script src="../../md/tema.js" markdeep="2"></script><plaintext>
//
// Qué hace:
//   - carga md/markdeep-plus.js (numeración automática, referencias, pestañas)
//     ANTES que markdeep, para que pueda preprocesar el texto;
//   - carga md/servidor.js (dónde está el servidor del códice del lector) y md/ejecutable.js (bloques de Julia
//     ejecutables con ese servidor);
//   - carga md/ayuda.js (al pasar el ratón sobre una función de las librerías, su docstring);
//   - aplica md/newsmag2.css (el estilo del libro adaptado a Markdeep 2) y, detrás, el aspecto propio
//     del libro (su color de acento y sus hojas de estilo en md/libro/: libro.toml);
//   - pone la barra superior con el enlace a la portada del libro;
//   - quita los números de sección (como en las páginas de Markdeep 1);
//   - carga md/markdeep2.min.js (copia local de Markdeep 2.01).
// =====================================================================

// markdeep-plus.js se carga de forma síncrona: así registra su preprocesado
// antes de que markdeep2.min.js (que se carga después, abajo) lea el documento.
document.write('<script src="' +
    document.currentScript.src.replace(/[^/]*$/, 'markdeep-plus.js') + '"><\/script>');
// servidor.js: dónde está el servidor del códice del lector (entre los puertos 8100 y 8119); lo usan los dos siguientes
document.write('<script src="' +
    document.currentScript.src.replace(/[^/]*$/, 'servidor.js') + '"><\/script>');
// ejecutable.js: los bloques ~~~~Julia live (los ejecuta el servidor del libro,
// Julia/Servidor). En una página sin esos bloques no hace nada.
document.write('<script src="' +
    document.currentScript.src.replace(/[^/]*$/, 'ejecutable.js') + '"><\/script>');
// ayuda.js: al pasar el ratón sobre una función de las librerías del libro en un bloque
// de código, su docstring (índice md/ayuda_julia.js, de herramientas/ayuda/generar_ayuda.jl)
document.write('<script src="' +
    document.currentScript.src.replace(/[^/]*$/, 'ayuda.js') + '"><\/script>');

// cursos.js: la capa de los cursos sobre el libro (registro en la portada, itinerario
// en la página de cada curso, en Cursos/<id>/)
document.write('<script src="' +
    document.currentScript.src.replace(/[^/]*$/, 'cursos.js') + '"><\/script>');
// plegables.js: los bloques de código con <details> se abren y cierran enteros
document.write('<script src="' +
    document.currentScript.src.replace(/[^/]*$/, 'plegables.js') + '"><\/script>');
// movil.js: en pantallas estrechas (sin índice lateral), un botón «☰ Índice» con el índice de la página
document.write('<script src="' +
    document.currentScript.src.replace(/[^/]*$/, 'movil.js') + '"><\/script>');
// creditos.js: «Imagen: autor · licencia» en un globo sobre las imágenes de terceros (registro
// img/creditos.json → img/creditos.js, de herramientas/imagenes/generar_creditos.jl)
document.write('<script src="' +
    document.currentScript.src.replace(/[^/]*$/, 'creditos.js') + '"><\/script>');
// referencias.js: las citas autor-año ([@id], {@id}) y la lista de referencias de cada capítulo
// (registro Bibliografia/referencias.json → referencias.js, de herramientas/bibliografia/actualizar_bibliografia.jl)
document.write('<script src="' +
    document.currentScript.src.replace(/[^/]*$/, 'referencias.js') + '"><\/script>');
// UNA PÁGINA DEL SISTEMA, no del libro (el tutorial, herramientas/tutorial/index.html: <script>paginaDelSistema = true;
// </script> antes de este fichero): sin «Pregunta al libro» ni la autoevaluación, que buscan en ESTE libro y no tienen
// que ver con ella; y, si la sirve el panel (/libro/…), la barra de arriba lleva de vuelta a él (CABECERA, abajo).
var PAGINA_DEL_SISTEMA = !!window.paginaDelSistema;
if (!PAGINA_DEL_SISTEMA) {
    // asistente.js: «Pregunta al libro» (botón abajo a la derecha, o Ctrl+K): busca en el índice del libro
    // (md/asistente_indice.js, de herramientas/asistente/indice.jl; se descarga al abrirlo). PLAN_ASISTENTE.md, fase 1
    document.write('<script src="' +
        document.currentScript.src.replace(/[^/]*$/, 'asistente.js') + '"><\/script>');
    // autoevaluacion.js: «¿Lo has entendido?» al final de cada sección (Temas/<capítulo>/index.preguntas.js, de
    // herramientas/asistente/preguntas.jl; solo las revisadas; ?autor muestra también el borrador). PLAN_ASISTENTE.md, fase 5
    document.write('<script src="' +
        document.currentScript.src.replace(/[^/]*$/, 'autoevaluacion.js') + '"><\/script>');
}

// EL LIBRO: título, carpeta de las librerías, nombre del paquete, autor y licencias. NO se cambia aquí: lo escribe, desde libro.toml, la tarea
// «Aplicar la configuración del libro» (herramientas/configuracion/aplicar.jl).
var LIBRO = {titulo: 'Inteligencia Artificial en Julia', librerias: 'Julia/IALib', clave: 'IAJulia', autor: 'Fernando Sancho Caparrini', anio: '2026', licencia_textos: 'CC BY-NC-SA 4.0', licencia_textos_url: 'https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es', licencia_codigo: 'MIT'};
window.LIBRO = LIBRO;
// LENGUAJES DE CÓDIGO propios de un libro (los bloques «~~~~ milenguaje» con color): un script propio (abajo) añade
//     (window.lenguajesCodigo ||= []).push({nombre: 'milenguaje', definicion: function (hljs) { return {…}; }});
// con la definición de highlight.js (https://highlightjs.readthedocs.io/en/latest/language-guide.html). markdeep trae
// highlight.js dentro (la variable global hljs, que nace al cargarlo, después de estos scripts): aquí se espera a que nazca
// y se le registran los lenguajes de la lista antes de que dibuje la página. Sin esto, un lenguaje que no conoce sale
// con un error en la consola y adivinado.
(function () {
    var lista = window.lenguajesCodigo = window.lenguajesCodigo || [];
    var registrar = function (h, l) {
        try { h.registerLanguage(l.nombre, l.definicion); } catch (e) { console.error('lenguaje ' + l.nombre + ': ' + e); }
    };
    var hljs;
    try {
        Object.defineProperty(window, 'hljs', {configurable: true, enumerable: true,
            get: function () { return hljs; },
            set: function (h) { hljs = h; if (h && h.registerLanguage) { lista.forEach(function (l) { registrar(h, l); }); } }});
    } catch (e) { /* (si no se puede, los bloques salen sin su color, como antes) */ }
    var meter = lista.push;                                   // (uno que llegue tarde, con hljs ya nacido)
    lista.push = function (l) { var n = meter.apply(lista, arguments); if (hljs && hljs.registerLanguage) { registrar(hljs, l); } return n; };
})();
// Los scripts PROPIOS de este libro (libro.toml, [web] scripts: rutas desde la raíz; p. ej. los widgets de otro
// proyecto), tras los del sistema y antes de markdeep, en todas las páginas. Vacío en un libro que no los tiene.
(LIBRO.scripts || []).forEach(function (s) {
    document.write('<script src="' + document.currentScript.src.replace(/[^/]*$/, '../' + s) + '"><\/script>');
});
// El ASPECTO propio de este libro (diseno/DIVISION.md, en el repositorio del sistema):
//  - el color de acento ([estilo] de libro.toml): «html:root» pesa más que el «:root» de las hojas del sistema, así que
//    gana sea cual sea el orden en que se carguen (los CSS de md/ y Mapa/ usan var(--acento), nunca el color fijo);
//  - sus hojas de estilo ([web] estilos, en md/libro/): tras newsmag2.css, en las opciones de markdeep (abajo).
if (LIBRO.acento) {
    document.write('<style id="estilo-libro">html:root { --acento: ' + LIBRO.acento + '; --acento-suave: ' +
                   (LIBRO.acento_suave || LIBRO.acento) + '; }<\/style>');
}
var HOJAS_DE_ESTILO = {'libro': 'newsmag2.css'};
(LIBRO.estilos || []).forEach(function (s, i) { HOJAS_DE_ESTILO['libro-propio-' + i] = '../' + s; });
// Las hojas del libro tienen que ser las ÚLTIMAS, para ganar a igual especificidad; pero los scripts del sistema añaden
// las suyas cuando les toca (ejecutable.css al dibujar, asistente.css al abrirlo…). Cada vez que llega una hoja a <head>
// detrás de las del libro, estas vuelven al final.
if ((LIBRO.estilos || []).length && window.MutationObserver) {
    (function () {
        var esDelLibro = function (n) {
            var h = n.tagName === 'LINK' ? (n.getAttribute('href') || '') : '';
            return LIBRO.estilos.some(function (s) { return h.slice(-s.length - 1) === '/' + s; });
        };
        var alFinal = function () {
            var hojas = Array.prototype.filter.call(document.head.children, function (n) {
                return n.tagName === 'STYLE' || (n.tagName === 'LINK' && n.rel === 'stylesheet');
            });
            var primera = hojas.findIndex(esDelLibro);
            if (primera < 0 || hojas.slice(primera).every(esDelLibro)) { return; }    // ya están al final
            hojas.filter(esDelLibro).forEach(function (n) { document.head.appendChild(n); });
        };
        new MutationObserver(alFinal).observe(document.head, {childList: true});
    })();
}

// Barra superior: el título del libro enlaza a su portada. Si el alumno ha llegado desde
// la página de un curso (que lo apunta en sessionStorage: md/cursos.js), un segundo enlace
// le devuelve a su curso.
// Entrar en la portada del libro es SALIR del curso: allí no se muestra y se olvida.
var CABECERA = '- [' + LIBRO.titulo + ']($theme/../index.html)';
try {
    var RAIZ_LIBRO = new URL('../', document.currentScript.src).href;
    var AQUI_PAGINA = location.href.split(/[?#]/)[0];
    var EN_PORTADA = AQUI_PAGINA === RAIZ_LIBRO || AQUI_PAGINA === RAIZ_LIBRO + 'index.html';
    if (EN_PORTADA) {
        sessionStorage.removeItem('libro-curso');
        document.documentElement.classList.add('portada');   // la portada, como una cubierta (md/index.css)
    }
    var CURSO_ACTIVO = EN_PORTADA ? null : JSON.parse(sessionStorage.getItem('libro-curso') || 'null');
    if (CURSO_ACTIVO && CURSO_ACTIVO.corto && CURSO_ACTIVO.ruta) {
        CABECERA += ' · [↩ ' + CURSO_ACTIVO.corto + ']($theme/../' + CURSO_ACTIVO.ruta + ')';
    }
} catch (e) { /* sin almacenamiento: solo el libro */ }
// (una página del sistema que sirve el panel, en /libro/…: la barra lleva de vuelta al panel, no a la portada del libro)
if (PAGINA_DEL_SISTEMA && /^\/libro\//.test(location.pathname)) { CABECERA = '- [← Volver al panel](/)'; }

( window.markdeepOptions ||=[] ).push({

    stylesheets: HOJAS_DE_ESTILO,

    showSectionNumbers: false,
    tocDepth: 4,         // título (h1) + tres niveles de secciones, como en Markdeep 1

    // Barra superior: el libro (y el curso, si se viene de uno). $theme es la carpeta md/.
    site_header: {content: CABECERA},

    // Por ahora, solo modo claro (newsmag usa colores fijos).
    initialColorScheme: 'light',
    enableColorSchemeChoice: false,

});

// Barra superior que se esconde al bajar por la página y reaparece al subir
// (la clase la usa newsmag2.css). Se pone en <html> porque markdeep reescribe <body>.
(function () {
    var anterior = 0;
    window.addEventListener('scroll', function () {
        var y = window.scrollY;
        if (Math.abs(y - anterior) < 8) { return; }              // ignora movimientos mínimos
        var ocultar = y > anterior && y > 80;                    // bajando y ya lejos del principio
        document.documentElement.classList.toggle('cabecera-oculta', ocultar);
        anterior = y;
    }, {passive: true});
})();

// Mandatory activation line. DO NOT MODIFY OR RELOCATE
((d,o)=>d.head.appendChild(((m)=>{m.dataset.theme=d.currentScript.src;return m;})(Object.assign(d.createElement('script'),{src:o.find((e)=>e.markdeepPath)?.markdeepPath??d.currentScript.src.replace(/[^/]*$/,'markdeep2.min.js')}))))(document,window.markdeepOptions);
