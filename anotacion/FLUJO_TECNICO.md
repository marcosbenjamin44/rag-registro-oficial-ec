# Flujo técnico del conjunto de prueba y de las anotaciones

Este documento es para los autores, no para los anotadores. Se ejecuta todo desde la raíz del proyecto, en este orden.

| Paso | Qué | Comando | Ítem de la matriz |
|---|---|---|---|
| 1 | Los anotadores escriben las consultas en `consultas_test_plantilla.xlsx` (GUIA §2) y se adjudican los desacuerdos. Se guarda como `consultas_test_final.xlsx`. | — | R2.01, R1.05, R1.06 |
| 2 | Congelar el libro antes de cualquier corrida. | `python scripts/revision/freeze_test_set.py anotacion/consultas_test_final.xlsx` | R1.16 |
| 3 | Validar y convertir a `ai/eval/test_set.json`. Se niega a seguir si el libro cambió después de congelarlo. | `python scripts/revision/build_test_set.py anotacion/consultas_test_final.xlsx` | R2.01 |
| 4 | Pool de relevancia: corridas del sistema corregido y del original, y hoja ciega para A1 y A2 (GUIA §3). | `python scripts/revision/build_pool.py run ai/eval/test_set.json`; luego, con `RAG_SPARSE_MODE=tfidf RAG_JUDGE=rule`, el mismo comando; al final `python scripts/revision/build_pool.py sheet ai/eval/test_set.json` | R1.07, R2.03d |
| 5 | Acuerdo de los grados de relevancia (α ordinal) y adjudicación (GUIA §6). | `python scripts/revision/agreement.py anotacion/pool_relevancia.xlsx ...` | R1.06, R1.07 |
| 6 | Corridas de punta a punta en el conjunto de prueba, original y corregido, 5 semillas, guardando respuesta completa y fuentes. | `EVAL_SET=test REV_TAG=corregido python scripts/revision/e2e_numctx.py 5` (y el original con sus variables); las salidas llevan el sufijo `_test` | R1.03, R1.15, R1.16 |
| 7 | Hoja de soporte de citas por oración (GUIA §5), ciega y en orden aleatorio. | `python scripts/revision/build_citation_sheet.py e2e_numctx_test_original.jsonl@ctx=8192,seed=1 e2e_numctx_test_corregido.jsonl@ctx=8192,seed=1` | R1.09, R2.05b |
| 8 | Evaluación humana de respuestas (GUIA §5) y acuerdo. | `python scripts/revision/build_answer_sheet.py e2e_numctx_test_original.jsonl@ctx=8192 e2e_numctx_test_corregido.jsonl@ctx=8192` + `agreement.py` | R1.08, R2.05a |
| 9 | Validación de las preguntas sintéticas y sus paráfrasis (GUIA §4). | `validacion_sinteticas_parafrasis.csv` + `agreement.py` | R2.03a, R1.04 |

Las claves para desenmascarar (`*_CLAVE.csv`) no se entregan a los anotadores.
