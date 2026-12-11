/* =====================================================================
   ejecutor_javascript.js — el EJECUTOR de los bloques `~~~~ JS live` (JavaScript), EN EL NAVEGADOR
   del sistema de códices. Lo carga md/ejecutable.js la primera vez que se ejecuta un bloque
   de JavaScript; no necesita el servidor del códice: funciona igual en la web publicada.

   El código corre en un WEB WORKER (su propio hilo): un bucle que no termina no cuelga la
   página, y «Detener» lo corta (se descarta el worker y la sesión empieza de cero, como al
   cortar Julia). Los bloques de una página comparten ese worker: lo que define uno lo usan
   los siguientes. Cada bloque se carga como un script del worker (importScripts): así sus
   `let`, `const`, `function` y `class` de primer nivel quedan para los siguientes. Para poder
   volver a ejecutar un bloque (o redefinir algo), las declaraciones `let`/`const`/`class` de
   PRIMER NIVEL se convierten en `var` (como hace la consola del navegador): un `const` de
   primer nivel se puede reasignar.

   Lo que se ve de un bloque: lo que escribe (console.log, .info, .warn, .error), el VALOR de
   su última expresión (si la última sentencia es una expresión; una promesa, ya resuelta) y
   sus figuras: un OffscreenCanvas como valor, o figura(x) con un OffscreenCanvas o el texto
   de un SVG. Las librerías del códice ([codigo.javascript] librerias de libro.toml) se cargan
   con cargar("Ejemplo.js"). Sin `await` de primer nivel (un script clásico no lo admite).

   window.LibroEjecutores.javascript = {sesion, ejecutar(codigo, {consola, base}), reiniciar,
   detener}: lo que md/ejecutable.js espera de un ejecutor en el navegador. El resultado tiene
   la forma del de /api/ejecutar: {salida, valor, figuras, error, segundos, sesion} (y, en
   modo consola, «consola»: una entrada por sentencia).
   ===================================================================== */

(function () {
    'use strict';

    // ── Lo que corre DENTRO del worker (se le pasa como texto: Function.toString) ──────────────
    function trabajador() {
        var BASE = '';                       // la carpeta de las librerías (URL), para cargar()
        var salida = [], figuras = [];

        // El texto de un valor, como lo enseña una consola: cadenas entre comillas (como valor), objetos con sus
        // claves, colecciones con su tamaño; sin pasar de 3 niveles ni de 100 elementos; lo circular, [Circular]
        function texto(v, enConsola) {
            var vistos = [];
            function t(v, nivel) {
                if (v === null) { return 'null'; }
                var tipo = typeof v;
                if (tipo === 'undefined') { return 'undefined'; }
                if (tipo === 'string') { return nivel === 0 && enConsola ? v : "'" + v.replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/\n/g, '\\n') + "'"; }
                if (tipo === 'number') { return Object.is(v, -0) ? '-0' : String(v); }
                if (tipo === 'bigint') { return v + 'n'; }
                if (tipo === 'boolean' || tipo === 'symbol') { return String(v); }
                if (tipo === 'function') {
                    return /^class[\s{]/.test(Function.prototype.toString.call(v)) ? '[class ' + (v.name || '(anónima)') + ']'
                                                                                     : '[Function: ' + (v.name || '(anónima)') + ']';
                }
                if (v instanceof Error) { return v.name + ': ' + v.message; }
                if (v instanceof Date) { return isNaN(v) ? 'Invalid Date' : v.toISOString(); }
                if (v instanceof RegExp) { return String(v); }
                if (vistos.indexOf(v) >= 0) { return '[Circular]'; }
                if (nivel > 2) { return Array.isArray(v) ? '[Array]' : '[Object]'; }
                vistos.push(v);
                var partes, abre, cierra, prefijo = '';
                try {
                    if (Array.isArray(v) || ArrayBuffer.isView(v)) {
                        partes = Array.prototype.slice.call(v, 0, 100).map(function (x) { return t(x, nivel + 1); });
                        if (v.length > 100) { partes.push('… ' + (v.length - 100) + ' más'); }
                        if (!Array.isArray(v)) { prefijo = v.constructor.name + '(' + v.length + ') '; }
                        abre = '['; cierra = ']';
                    } else if (v instanceof Map) {
                        partes = Array.from(v).slice(0, 100).map(function (kv) { return t(kv[0], nivel + 1) + ' => ' + t(kv[1], nivel + 1); });
                        prefijo = 'Map(' + v.size + ') '; abre = '{'; cierra = '}';
                    } else if (v instanceof Set) {
                        partes = Array.from(v).slice(0, 100).map(function (x) { return t(x, nivel + 1); });
                        prefijo = 'Set(' + v.size + ') '; abre = '{'; cierra = '}';
                    } else if (typeof v.then === 'function') {
                        return 'Promise { … }';
                    } else {
                        partes = Object.keys(v).slice(0, 100).map(function (k) {
                            return (/^[A-Za-z_$][\w$]*$/.test(k) ? k : "'" + k + "'") + ': ' + t(v[k], nivel + 1);
                        });
                        var c = Object.getPrototypeOf(v);
                        if (c === null) { prefijo = '[Object: null prototype] '; }
                        else if (c.constructor && c.constructor !== Object && c.constructor.name) { prefijo = c.constructor.name + ' '; }
                        abre = '{'; cierra = '}';
                    }
                } finally { vistos.pop(); }
                if (!partes.length) { return prefijo + abre + cierra; }
                var linea = prefijo + abre + ' ' + partes.join(', ') + ' ' + cierra;
                if (linea.length <= 76 && linea.indexOf('\n') < 0) { return linea; }
                var sangria = '  '.repeat(nivel + 1);
                return prefijo + abre + '\n' + partes.map(function (p) { return sangria + p.replace(/\n/g, '\n' + sangria); }).join(',\n') +
                       '\n' + '  '.repeat(nivel) + cierra;
            }
            return t(v, 0);
        }

        function escribir() {
            salida.push(Array.prototype.map.call(arguments, function (a) { return texto(a, true); }).join(' '));
        }
        console.log = console.info = console.debug = console.warn = console.error = escribir;
        console.table = function (x) { escribir(x); };
        // (lo que falla después, en un setTimeout o una promesa sin atender: a la salida del bloque en curso)
        self.addEventListener('error', function (e) { salida.push('Error: ' + e.message); e.preventDefault(); });
        self.addEventListener('unhandledrejection', function (e) { salida.push('Error (promesa): ' + texto(e.reason, true)); e.preventDefault(); });

        // Las ayudas para los bloques: cargar una librería del códice y añadir una figura
        self.cargar = function (nombre) { importScripts(new URL(nombre, BASE).href); };
        self.figura = function (x) { figuras.push(x); };
        function aFigura(x) {
            if (typeof OffscreenCanvas !== 'undefined' && x instanceof OffscreenCanvas) {
                return x.convertToBlob().then(function (b) {
                    var d = new FileReaderSync().readAsDataURL(b);
                    return {tipo: 'image/png', datos: d.slice(d.indexOf(',') + 1)};
                });
            }
            if (typeof x === 'string' && /^\s*<svg[\s>]/.test(x)) {
                return Promise.resolve({tipo: 'image/svg+xml', datos: btoa(unescape(encodeURIComponent(x)))});
            }
            return Promise.resolve(null);
        }

        // ── Leer el código sin un analizador: dónde acaba cada sentencia de PRIMER NIVEL ──
        // (fuera de cadenas, comentarios y paréntesis; se confirma después compilándolo con new Function)
        function cortes(codigo) {
            var r = [], prof = 0, i = 0, n = codigo.length, c;
            while (i < n) {
                c = codigo[i];
                if (c === '/' && codigo[i + 1] === '/') { while (i < n && codigo[i] !== '\n') { i++; } continue; }
                if (c === '/' && codigo[i + 1] === '*') { i = codigo.indexOf('*/', i + 2); if (i < 0) { break; } i += 2; continue; }
                if (c === '"' || c === "'" || c === '`') {
                    i++;
                    while (i < n && codigo[i] !== c) { if (codigo[i] === '\\') { i++; } i++; }
                    i++; continue;
                }
                if (c === '(' || c === '[' || c === '{') { prof++; }
                else if (c === ')' || c === ']' || c === '}') { prof = Math.max(0, prof - 1); if (prof === 0 && c === '}') { r.push(i + 1); } }
                else if (prof === 0 && (c === ';' || c === '\n')) { r.push(i + 1); }
                i++;
            }
            return r;
        }
        function compila(fuente) { try { new Function(fuente); return true; } catch (e) { return false; } }
        function esExpresion(s) { return compila('return [(' + s + '\n)]'); }
        // El código en (lo de antes, la última expresión): la expresión, la sentencia final más larga que lo sea
        function partir(codigo) {
            var limpio = codigo.replace(/[\s;]+$/, '');
            var bs = [0].concat(cortes(limpio));
            for (var k = 0; k < bs.length; k++) {
                var expr = limpio.slice(bs[k]).trim().replace(/;$/, '');
                if (!expr || /^(let|const|var|function|class|if|for|while|do|switch|try|return|throw|import|export|break|continue)\b/.test(expr)) { continue; }
                if (esExpresion(expr) && compila(limpio.slice(0, bs[k]))) { return {antes: limpio.slice(0, bs[k]), expr: expr}; }
            }
            return {antes: codigo, expr: null};
        }
        // Las sentencias de primer nivel, una a una (modo consola): el trozo más corto que compila, sin que la línea
        // siguiente lo continúe (empieza por . ) ] , ? : o un operador)
        function sentencias(codigo) {
            var r = [], inicio = 0, bs = cortes(codigo).concat([codigo.length]);
            bs.forEach(function (b) {
                if (b <= inicio) { return; }
                var trozo = codigo.slice(inicio, b);
                if (!trozo.trim() || !compila(trozo)) { return; }
                var sigue = codigo.slice(b).replace(/^\s+/, '');
                if (sigue && /^([.)\]},?:+\-*/%&|^=<>]|instanceof\b|in\b)/.test(sigue) && compila(codigo.slice(inicio, b) + sigue.split('\n')[0])) { return; }
                r.push(trozo.trim().replace(/;$/, ''));
                inicio = b;
            });
            if (codigo.slice(inicio).trim()) { r.push(codigo.slice(inicio).trim()); }
            return r.filter(function (s) { return s.trim(); });
        }
        // let/const/class de primer nivel → var (para poder volver a ejecutar el bloque)
        function redefinible(codigo) {
            var bs = [0].concat(cortes(codigo)), fuera = '', desde = 0;
            bs.forEach(function (b) {
                if (b < desde) { return; }           // (tras un } de primer nivel viene también el corte de su salto de línea)
                var resto = codigo.slice(b), m = /^(\s*)(let|const)(\s+)/.exec(resto), mc = /^(\s*)class\s+([A-Za-z_$][\w$]*)/.exec(resto);
                if (m) { fuera += codigo.slice(desde, b) + m[1] + 'var' + m[3]; desde = b + m[0].length; }
                else if (mc) { fuera += codigo.slice(desde, b) + mc[1] + 'var ' + mc[2] + ' = class ' + mc[2]; desde = b + mc[0].length; }
            });
            return fuera + codigo.slice(desde);
        }

        function mensajeDe(e, sinLinea) {
            var m = (e && e.name ? e.name + ': ' : '') + (e && e.message !== undefined ? e.message : String(e));
            m = m.replace(/Failed to execute 'importScripts' on 'WorkerGlobalScope': /, '');
            var l = /blob:[^\s)]*:(\d+):\d+/.exec(String(e && e.stack));
            return m + (l && !sinLinea ? ' (línea ' + l[1] + ')' : '');
        }

        // Ejecuta un trozo: {salida, valor, figuras, error}. (La expresión final, en la MISMA línea en que empezaba: así
        // la línea de un error es la del bloque; en modo consola, cada sentencia es su propio trozo y no se dice)
        function trozo(codigo, sinLinea) {
            salida = []; figuras = [];
            var p = partir(redefinible(codigo)), error = null, valor;
            var junta = (!p.antes || /\n$/.test(p.antes)) ? '' : '\n';
            var fuente = p.expr === null ? p.antes : p.antes + junta + 'self.__valorDelBloque = (' + p.expr + '\n);';
            self.__valorDelBloque = undefined;
            var url = URL.createObjectURL(new Blob([fuente], {type: 'text/javascript'}));
            try { importScripts(url); valor = self.__valorDelBloque; }
            catch (e) { error = mensajeDe(e, sinLinea); }
            finally { URL.revokeObjectURL(url); self.__valorDelBloque = undefined; }
            var espera = (!error && valor && typeof valor.then === 'function')
                ? Promise.resolve(valor).then(function (v) { valor = v; }, function (e) { error = 'Promesa rechazada: ' + mensajeDe(e); })
                : Promise.resolve();
            return espera.then(function () { return new Promise(function (r) { setTimeout(r, 0); }); }).then(function () {
                if (!error && typeof OffscreenCanvas !== 'undefined' && valor instanceof OffscreenCanvas) { figuras.push(valor); valor = undefined; }
                return Promise.all(figuras.map(aFigura));
            }).then(function (fs) {
                return {salida: salida.join('\n'), valor: (error || valor === undefined) ? null : texto(valor, false),
                        figuras: fs.filter(Boolean), error: error};
            });
        }

        onmessage = function (e) {
            var d = e.data;
            BASE = d.base || BASE;
            var hecho;
            if (d.consola) {
                var entradas = [];
                hecho = sentencias(d.codigo).reduce(function (p, s) {
                    return p.then(function () { return trozo(s, true).then(function (r) { r.codigo = s; entradas.push(r); }); });
                }, Promise.resolve()).then(function () {
                    return {salida: '', valor: null, figuras: [], error: null, consola: entradas};
                });
            } else {
                hecho = trozo(d.codigo);
            }
            hecho.then(function (r) { postMessage({id: d.id, resultado: r}); },
                       function (err) { postMessage({id: d.id, resultado: {salida: '', valor: null, figuras: [], error: mensajeDe(err)}}); });
        };
    }

    // ── En la página: el worker de la sesión y las peticiones pendientes ──────────────────────
    var worker = null, numero = 0, sesion = 0, pendientes = {};
    function nuevo() {
        if (worker) { worker.terminate(); }
        var url = URL.createObjectURL(new Blob(['(' + trabajador.toString() + ')()'], {type: 'text/javascript'}));
        worker = new Worker(url);
        URL.revokeObjectURL(url);
        sesion++;
        worker.onmessage = function (e) {
            var p = pendientes[e.data.id];
            if (!p) { return; }
            delete pendientes[e.data.id];
            var r = e.data.resultado;
            r.segundos = Math.round((performance.now() - p.inicio) / 10) / 100;
            r.sesion = 'js-' + sesion;
            p.bien(r);
        };
    }
    function cortarPendientes(resultado) {
        Object.keys(pendientes).forEach(function (id) {
            var p = pendientes[id];
            delete pendientes[id];
            p.bien(Object.assign({salida: '', valor: null, figuras: [], segundos: 0, sesion: 'js-' + sesion}, resultado));
        });
    }

    window.LibroEjecutores = window.LibroEjecutores || {};
    window.LibroEjecutores.javascript = {
        sesion: function () { return Promise.resolve('js-' + sesion); },
        ejecutar: function (codigo, opciones) {
            if (!worker) { nuevo(); }
            return new Promise(function (bien) {
                var id = ++numero;
                pendientes[id] = {bien: bien, inicio: performance.now()};
                worker.postMessage({id: id, codigo: codigo, consola: !!(opciones && opciones.consola), base: opciones && opciones.base});
            });
        },
        reiniciar: function () { nuevo(); cortarPendientes({error: 'Sesión reiniciada'}); return Promise.resolve('js-' + sesion); },
        detener: function () { nuevo(); cortarPendientes({error: 'Detenido', detenido: true}); return Promise.resolve(); }
    };
})();
