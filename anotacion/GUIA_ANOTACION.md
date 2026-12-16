# Guía de anotación: conjunto de prueba independiente y evaluación humana

Revisión para Frontiers in AI (observaciones R2.01, R1.05–R1.09, R1.16, R2.03a, R2.05a/b). Versión del 15/12/2026.

Esta guía se publica como material suplementario. Está pensada para dos anotadores. Al menos uno debe tener formación jurídica.

---

## 0. Principios

1. **No mirar el sistema.** Mientras redactan y anotan el conjunto de prueba, los anotadores no consultan el sistema RAG ni sus resultados.
2. **Trabajo independiente.** Cada anotador trabaja en su propia hoja. Los desacuerdos se resuelven al final, por adjudicación (§6), y no durante la anotación.
3. **Congelado antes de evaluar.** Cuando las consultas estén terminadas y adjudicadas, el archivo se congela con su huella SHA-256 (`python scripts/revision/freeze_test_set.py anotacion/consultas_test_final.xlsx`). Ninguna decisión del sistema se toma mirando este conjunto.
4. **Las 15 consultas originales** pasan a ser conjunto de **desarrollo**, no de prueba.

---

## 1. Materiales

| Archivo | Para qué |
|---|---|
| `muestra_documentos_test.xlsx` | 84 ediciones del Registro Oficial (2022–2026), estratificadas por año y repartidas por mes. Ninguna es del piloto ni de los conjuntos de desarrollo. Incluye la ruta del PDF y los tipos de instrumento que lista el sumario. |
| `consultas_test_plantilla.xlsx` | Redacción de consultas (hojas `Consultas_A1`, `Consultas_A2`) y cuotas por tipo (hoja `Cuotas`) |
| `validacion_sinteticas_parafrasis.csv` | Validación de las preguntas sintéticas y sus paráfrasis (§4) |
| Hojas de relevancia, respuestas y citas | Se generan después de congelar el conjunto (§3, §5) |

Nota: el corpus contiene **ediciones ordinarias**. Casi todas publican acuerdos y resoluciones. Los decretos y las ordenanzas son escasos, porque suelen salir en suplementos y ediciones especiales. No fuercen tipos de instrumento que no aparecen.

---

## 2. Redacción de consultas (R2.01, R1.05)

**Meta:** unas 66 consultas entre ambos anotadores, de las cuales al menos 50 deben quedar respondibles y válidas tras la adjudicación, más 12 no respondibles. Las cuotas por tipo están en la hoja `Cuotas`.

Para cada consulta, abran el PDF de la edición, lean el instrumento y escriban:
- **pregunta**: como la haría un abogado, un funcionario o un ciudadano.
- **edición principal** y **páginas** donde está la respuesta.
- **respuesta esperada**: una o dos frases.
- **palabras clave imprescindibles**: los datos sin los cuales la respuesta es incorrecta, como un número, un plazo, un monto, un nombre de entidad o una fecha. Pongan entre 1 y 4, separadas por `;`. No incluyan palabras genéricas.
- **instrumento citado**, si la pregunta nombra uno, por ejemplo «Resolución C.D. 698».

### Tipos de consulta

| Tipo | Definición | Ejemplo de forma (no copiar) |
|---|---|---|
| **factual-literal** | Pregunta por un dato concreto con palabras que también usa el texto. | «¿Cuál es el plazo para…?» |
| **semántica (paráfrasis)** | El mismo tipo de dato, formulado **sin** las palabras distintivas del texto: sinónimos, lenguaje no técnico, otra estructura. Esto mide lo que BM25 no capta. | «¿Cuánto tiempo tiene un negocio para…?» |
| **por entidad** | Nombra un instrumento por su número o su emisor y pregunta por su contenido. | «¿Qué reforma introdujo el Acuerdo Ministerial MDT-2024-…?» |
| **multi-documento** | La respuesta completa requiere dos o más ediciones o instrumentos, por ejemplo una norma y su reforma, o dos entidades que regulan lo mismo. | «¿Qué cambió entre la resolución X y su reforma?» |
| **ambigua** | Admite más de una lectura razonable. En **notas**, anoten las lecturas posibles y cuál consideran principal. | |
| **no respondible** | Plausible para el usuario, pero el corpus **no** contiene la respuesta (§2.1). | |

**2.1 No respondibles.** Usen preguntas sobre:
- hechos posteriores a septiembre de 2026;
- normas que no se publican en ediciones ordinarias;
- datos que ningún instrumento de la muestra trae, aunque el tema sí aparezca. Por ejemplo, el monto de algo que la norma no fija.

Comprueben, buscando en los PDF de la muestra, que la respuesta no está. No usen preguntas absurdas ni fuera del dominio normativo.

**2.2 Lo que hay que evitar:**
- copiar frases completas del texto, salvo en las factual-literales;
- preguntas que se responden con «sí» o «no» sin ningún dato;
- preguntas sobre el sumario o el índice;
- más de 2 consultas por edición.

---

## 3. Relevancia por chunk (R1.07, R2.03d)

Se hace **después** de congelar las consultas. El sistema y los baselines recuperan sus 10 primeros chunks para cada consulta, y la unión de esas listas forma el *pool* (método de TREC). Cada anotador recibe una hoja con la consulta, el texto completo de cada chunk del pool, en orden aleatorio y sin indicar qué sistema lo recuperó, y una columna de grado:

| Grado | Significado |
|---|---|
| **2** | Contiene la respuesta: con este chunk solo, se puede responder correctamente. |
| **1** | Parcialmente relevante: contiene parte de la respuesta o el contexto normativo directo, como la misma norma o la reforma, pero no basta. |
| **0** | No relevante, aunque comparta vocabulario o tema general. |

Reglas:
- Se juzga el **texto del chunk**, no el documento entero.
- Si el chunk trata del mismo tipo de instrumento pero de **otra entidad o con otro número**, es **0**.
- Un chunk que repite el sumario o el índice es **0**.

Con estos juicios se calculan Recall@k, MRR y nDCG@k. También permiten contar cuántas consultas sintéticas tienen más de una ubicación válida (R2.03d).

---

## 4. Validación de preguntas sintéticas y paráfrasis (R2.03a)

Archivo `validacion_sinteticas_parafrasis.csv`, separado por `;`, que abre en Excel. Las filas con `muestra_obligatoria = SI` son 40 o más y deben anotarlas **ambos** anotadores. Las demás son opcionales. Se usan solo las columnas con su prefijo (`A1_…` o `A2_…`).

| Columna | Valores | Pregunta que responde |
|---|---|---|
| `validez_original` | valida / ambigua / invalida | ¿La pregunta original se entiende y tiene una respuesta precisa? |
| `respondible_con_chunk` | si / no | ¿El extracto del chunk fuente basta para responderla? |
| `misma_intencion` | si / no | ¿La paráfrasis pregunta exactamente lo mismo que la original? |
| `otro_pasaje_tambien_responde` | si / no | Según lo que sepan o vean en la edición, ¿otro pasaje también la responde? |

**Inválida** significa que la pregunta:
- se refiere a «el texto» o «el documento» sin decir cuál;
- pregunta algo que el chunk no dice;
- está mal formada.

---

## 5. Evaluación de respuestas y de citas (R1.08, R1.09, R2.05a, R2.05b)

Se hace sobre las respuestas de las corridas finales. Las respuestas se presentan **sin indicar el sistema** que las produjo y en orden aleatorio, junto con la respuesta esperada y los chunks citados.

**Respuesta completa:**

| Criterio | 0 | 1 | 2 |
|---|---|---|---|
| **Corrección** | incorrecta o contradice la norma | parcialmente correcta, o con algún error menor | correcta |
| **Completitud** | omite lo esencial | omite algún elemento | completa |
| **Fidelidad a la evidencia citada** | no: afirma cosas que los chunks citados no dicen | parcial | sí: todo lo afirmado está en los chunks citados |

Una **abstención** («no se encontró información suficiente») se marca aparte:
- es **correcta** si la consulta es no respondible;
- es **incorrecta** si la respuesta estaba en los chunks entregados al generador.

**Cada oración con cita:** para cada oración y la fuente que cita, indicar si la fuente **la sustenta / la sustenta parcialmente / no la sustenta**. Esto mide si la reparación de citas (C2) asigna fuentes que realmente respaldan lo dicho.

---

## 6. Acuerdo y adjudicación

1. Al terminar cada tarea se calcula el acuerdo con `python scripts/revision/agreement.py <archivo> <col_A1> <col_A2>`:
   - **κ de Cohen** para las etiquetas nominales;
   - **α de Krippendorff ordinal** para los grados 0/1/2.
2. Los casos en desacuerdo se discuten entre los dos anotadores. Si no hay consenso, decide un tercero (adjudicador). Se registra el valor final y el motivo en una columna `adjudicado`.
3. En el artículo se reportan: el acuerdo **antes** de la adjudicación, el número de casos adjudicados y el procedimiento.

---

## 7. Registro de tiempos

Anoten el tiempo aproximado que dedican a cada tarea. Se reporta en el artículo como costo de construir el conjunto.
