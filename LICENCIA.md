# Licencia

© 2026 Fernando Sancho Caparrini.

Este libro tiene dos licencias, una para los textos y otra para el código:

| Qué | Licencia | Qué permite |
|---|---|---|
| **Textos y figuras propias** (los temas en `Temas/`, los ejercicios, los proyectos, las guías, el mapa de conceptos y sus descripciones) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es) (Creative Commons Reconocimiento-NoComercial-CompartirIgual 4.0 Internacional) | Copiar, redistribuir y adaptar el material, **citando al autor**, **sin fines comerciales** y compartiendo las adaptaciones **con la misma licencia**. Para un uso comercial (p. ej. en un curso de pago), hay que pedir permiso al autor. |
| **Código** (las librerías de Julia en `Julia/IALib`, las prácticas y ejemplos en `Julia/Practicas` y `Julia/Proyectos`, el servidor del curso en `Julia/Servidor`, los scripts de `herramientas/` y el JavaScript y el CSS de `md/` escritos para este proyecto) | [MIT](LICENSE) | Usarlo, modificarlo y redistribuirlo libremente (también con fines comerciales), manteniendo el aviso de autoría y de licencia. |

Cómo citarlo: *Fernando Sancho Caparrini, Inteligencia Artificial en Julia (título provisional), https://www.cs.us.es/cursos/iaic-2026/, 2026.*

## Lo que no cubren estas licencias

Las piezas de terceros conservan sus propias licencias:

| Componente | Autoría y licencia |
|---|---|
| Markdeep 2.01 (`md/markdeep2.min.js`), que incluye highlight.js | Morgan McGuire, licencia BSD-2-Clause; highlight.js, Ivan Sagalaev y colaboradores, BSD-3-Clause |
| MathJax (lo carga Markdeep) | Apache 2.0 |
| Cytoscape.js (`md/cytoscape.min.js`) | The Cytoscape Consortium, MIT |
| plotly.js (`md/plotly.min.js`) | Plotly, Inc., MIT |
| Paquetes de Julia del entorno (`Project.toml`) | cada uno con su licencia |
| Conjuntos de datos de `Julia/Practicas/datasets` | cada uno con la licencia de su fuente (p. ej. MNIST: Y. LeCun, C. Cortes y C. Burges, CC BY-SA 3.0; iris, vinos, sonar, crabs, diabetes de los indios pima, california housing...: UCI Machine Learning Repository, StatLib y otras fuentes públicas). `biblioteca.txt` y los conjuntos generados para el curso siguen la licencia de los textos |
| Imágenes que no son del autor (fotografías, retratos, algunos diagramas) | cada una con su licencia (casi todas de Wikimedia Commons: dominio público, CC0, CC BY o CC BY-SA); se indican bajo cada imagen y en la lista de abajo |
| Respuestas grabadas de modelos de lenguaje (`Julia/Practicas/modelos/llm`) | generadas con el modelo gemma4:26b (Google, términos de uso de Gemma) en el servidor Llamus de la Universidad de Sevilla |

<!-- creditos:inicio -->

### Imágenes de terceros

Las imágenes que no son del autor, con su autoría, su fuente y su licencia (la misma información
aparece bajo cada imagen en la página). Las demás figuras son propias: muchas se generan con los
scripts `img/figuras.jl` de cada tema, con las librerías del libro. Esta lista la genera
`herramientas/imagenes/generar_creditos.jl` a partir de `img/creditos.json`.

**Compl/Ejercicios/index.html**

- `Albrecht_Dürer_Melencolia_I_magic_square_detail.jpg`: [Albrecht Dürer (1514); reproducción en Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Albrecht_D%C3%BCrer_-_Melencolia_I_%28detail%29.jpg) · Dominio público
- `compacto.jpg`: [Greg L (User:Greg L, Wikipedia en inglés)](https://commons.wikimedia.org/wiki/File:Close-packed_spheres.jpg) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/deed.es)

**Compl/Flujo_ML/index.html**

- `ML.jpg`: [INNOQ (ml-ops.org: L. Visengeriyeva, A. Kammer, I. Bär, A. Kniesz y M. Plöd)](https://ml-ops.org/content/end-to-end-ml-workflow) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es)
- `regression.png`: [Tomomi Imura (@girlie_mac), para el curso ML-For-Beginners de Microsoft](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/4-Logistic/README.md) · [MIT](https://opensource.org/license/mit)

**Compl/Pueden_Razonar_Planificar_LLM/index.html**

- `LLMs.jpg`: [Subbarao Kambhampati, adaptación de la viñeta xkcd 2347 «Dependency» de Randall Munroe](https://xkcd.com/2347/) · [CC BY-NC 2.5](https://creativecommons.org/licenses/by-nc/2.5/deed.es)
- `llm_ingeniero_conocimiento.jpg`: [Subbarao Kambhampati](https://arxiv.org/abs/2403.04121) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es)
- `sistema1_sistema2_llm.jpg`: [Subbarao Kambhampati](https://arxiv.org/abs/2403.04121) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es)

**Cursos/iaic-2026-27/index.html**

- `logo.svg`: [Stefan Karpinski (JuliaLang)](https://github.com/JuliaLang/julia-logo-graphics) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es)

**Temas/Arboles_de_Decision/index.html**

- `shannon_mfo.jpg`: [Konrad Jacobs (Archives of the Mathematisches Forschungsinstitut Oberwolfach)](https://commons.wikimedia.org/wiki/File:ClaudeShannon_MFO3807.jpg) · [CC BY-SA 2.0 DE](https://creativecommons.org/licenses/by-sa/2.0/de/deed.es)

**Temas/Clustering/index.html**

- `dbscan2.png`: [Chire (Wikimedia Commons)](https://commons.wikimedia.org/wiki/File:DBSCAN-Illustration.svg) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/deed.es)

**Temas/Graficos_con_Plots/index.html**

- `plotlyjs_tutorial.png`: [Documentación de Plots.jl (JuliaPlots; Thomas Breloff y colaboradores)](https://docs.juliaplots.org/stable/tutorial/) · [MIT](https://opensource.org/license/mit)

**Temas/Historia_de_la_IA/index.html**

- `calculadora_leibniz.jpg`: [Kolossos (User:Kolossos, Wikimedia Commons)](https://commons.wikimedia.org/wiki/File:Leibnitzrechenmaschine.jpg) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/deed.es)
- `deep_blue.jpg`: [James the photographer (Flickr)](https://commons.wikimedia.org/wiki/File:Deep_Blue.jpg) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/deed.es)
- `ibm701_consola.jpg`: [Dan (Flickr)](https://commons.wikimedia.org/wiki/File:IBM_701console.jpg) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/deed.es)
- `puertas_templo_heron.png`: [Grabado anónimo, en B. Woodcroft (ed.), The Pneumatics of Hero of Alexandria, Londres, 1851](https://commons.wikimedia.org/wiki/File:Heron_-_automatische_Tempelt%C3%BCr.png) · Dominio público
- `retrato_mccarthy.jpg`: ["null0" (Flickr)](https://commons.wikimedia.org/wiki/File:John_McCarthy_Stanford.jpg) · [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/deed.es)
- `retrato_minsky.jpg`: [David Orban (Flickr)](https://commons.wikimedia.org/wiki/File:Marvin_Minsky_%28cropped%29.jpg) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/deed.es)
- `retrato_selfridge.jpg`: [Daderot](https://commons.wikimedia.org/wiki/File:Oliver_Selfridge_at_BBN.jpg) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/deed.es)
- `retrato_shannon.jpg`: [MIT Photo Service (MIT Museum)](https://commons.wikimedia.org/wiki/File:Claude_Shannon_1958_MIT_portrait_cropped.jpg) · Dominio público
- `simon_newell_ajedrez.jpg`: [Fotógrafo desconocido (1958); subida a Flickr por Paolo Massa desde la web de la AAAI](https://commons.wikimedia.org/wiki/File:Herbert_A._Simon_and_Allen_Newell_Chess_Match.jpg) · Dominio público (PD-US-not renewed)

**Temas/Incertidumbre/index.html**

- `808px-mcts_english_-_updated_2017-11-19.svg.png`: [Mciura y Dicksonlaw583 (Wikimedia Commons)](https://commons.wikimedia.org/wiki/File:MCTS_%28English%29_-_Updated_2017-11-19.svg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.es)
- `tragaperras_fila.jpg`: [Tristan Surtel](https://commons.wikimedia.org/wiki/File:Slot_machines_at_Monte_Carlo_hotel,_Las_Vegas.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.es)

**Temas/Modelos_Basicos/index.html**

- `KnnClassification.svg`: [Antti Ajanki (AnAj, Wikimedia Commons)](https://commons.wikimedia.org/wiki/File:KnnClassification.svg) · [CC BY-SA 3.0 (también GFDL 1.2+ y CC BY-SA 2.5/2.0/1.0, a elegir)](https://creativecommons.org/licenses/by-sa/3.0/deed.es)

**Temas/Optimizacion/index.html**

- `herrero_forja.jpg`: [David Whelan](https://commons.wikimedia.org/wiki/File:Blacksmith_hammering_iron_%2829901113240%29.jpg) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/deed.es)
- `montaneros_cresta.jpg`: [David Bochot](https://commons.wikimedia.org/wiki/File:Mont_Maudit_-_Mountaineers_on_the_Kuffner_Ridge.jpg) · [CC BY-SA 2.0 fr](https://creativecommons.org/licenses/by-sa/2.0/fr/deed.es)

**Temas/Presentacion/index.html**

- `el_turco_racknitz.jpg`: [Joseph Friedrich zu Racknitz (1789); ejemplar de la Biblioteca de la Universidad Humboldt](https://commons.wikimedia.org/wiki/File:Racknitz_-_The_Turk_1.jpg) · Dominio público

**Temas/Procesos_Decision_Markov/index.html**

- `Andrei_Markov.jpg`: [Autor desconocido (1886)](https://commons.wikimedia.org/wiki/File:Andrei_Markov.jpg) · Dominio público

<!-- creditos:fin -->
