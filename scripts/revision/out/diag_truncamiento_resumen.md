# Diagnóstico de truncamiento (Frontiers, R2 comentario 2: matriz R2.02a / R2.02b)

Fecha: 14/12/2026. Script: `scripts/revision/diag_truncation.py` y `diag_trunc_real.py`. Datos: `out/diag_trunc_*.json`.
Entorno: Ollama 0.40.21, qwen2.5:7b Q4_K_M, índice congelado (respaldo `antes_revision_frontiers_2026-12-14`).

## (a) Cross-encoder `mmarco-mMiniLMv2-L12-H384-v1`
- Longitud máxima efectiva: **512 tokens** (pregunta + chunk + 4 especiales). `truncation=True` conserva la pregunta y corta el **final** del chunk.
- Chunks (57 704, sin los de sumario): mediana de **577 palabras = 862 tokens** del cross-encoder (1,58 tokens/palabra).
- Con una pregunta típica (37 tokens) el chunk visible es de 471 tokens. **98,5 % de los chunks quedan truncados**; el re-ranker ve en promedio el **55 %** de cada chunk, y **el 47 % de los tokens del corpus nunca lo ve**.
- Efecto en el conjunto ampliado (120 consultas), agrupado según la fracción de términos de la pregunta que aparecen **solo** en la parte truncada del chunk fuente:

| Grupo | n | Δ MRR re-ranker vs híbrido (original) | Δ MRR (corregido) |
|---|---|---|---|
| Todos los términos visibles | 72 | +0,05 | −0,14 |
| Algunos términos solo en la cola | 43 | −0,10 | −0,22 |
| ≥50 % de los términos solo en la cola | 4 | −0,49 | −0,55 |

  Cuanto más de la evidencia cae fuera de la ventana, más daña el re-ranker al ranking. Es consistente con la hipótesis del revisor.
- Las preguntas sintéticas se generaron leyendo solo los primeros 2500 caracteres de cada chunk (`gen_synthetic.py`), por eso casi todas caen en la parte visible. Es un sesgo adicional del conjunto ampliado.
- En los baselines, `bge-reranker-v2-m3` también se corrió con `max_length=512`, así que también truncó. Hay que declararlo y, si se mantiene, re-correrlo con ventanas.
- En el conjunto de referencia, **todos** los chunks relevantes están truncados, y en 11 de las 13 consultas hay chunks relevantes con palabras clave solo en la cola.

## (b) Generador qwen2.5:7b vía Ollama (sin `num_ctx` en `ai/rag.py`)
- Contexto por defecto medido: `context_length = 4096` (`/api/ps`). El paper (IV-B) declara lo mismo.
- Tokenizador HF de Qwen2.5 validado contra Ollama: 1492 = 1492 tokens.
- Con el tokenizador de Qwen cada chunk mide **~1100–1300 tokens** (hasta 2178). Prompts reales de `/api/query` (3 chunks + instrucciones):
  - sistema original: mediana de **3976** tokens; **13 de 30** prompts (intento 1 + reintento) superan 4096;
  - sistema corregido: mediana de **4061**; **15 de 30** superan 4096;
  - sumando la respuesta (p90 ≈ 180–195 tokens): **22 de 30** y **25 de 30** se pasan del contexto.
  - El reintento añade unos 136 tokens, así que **los reintentos se truncan todavía más**.
- **Qué se pierde:** prueba con un prompt de 12 762 tokens: Ollama evaluó solo **2050**. El modelo **no recuperó** ni el código puesto al inicio del mensaje ni la clave del system prompt. Con `num_ctx=32768` recuperó ambos. Es decir, **se descarta el principio, que contiene el system prompt (reglas y citas) y la pregunta**.
- **Prompts reales** (consultas 1, 7 y 11; mismo prompt, T=0):
  - por defecto: 2050 tokens evaluados (de 4327, 5249 y 4468). El modelo responde **sobre otro tema**: Q7 habla de la reforma presupuestaria de 2025 en vez del presupuesto 2026; Q11 de una cooperativa de ahorro del Azuay en liquidación en vez de los cupos de transporte;
  - con `num_ctx=8192`: prompt completo. Q7 responde **correctamente** (2026, Res. C.D. 700, con cita); Q11 responde sobre los cupos de la cooperativa de transporte.

## Implicaciones para la revisión
1. Lo más probable es que el truncamiento sea la **causa raíz** de la falla que el paper atribuyó a la verificación posterior. El modelo responde fuera de tema porque no ve la pregunta; `_topic_ok` rechaza; el reintento, más largo, vuelve a truncarse; el sistema se abstiene. Esto **debe confirmarse** re-ejecutando la evaluación end-to-end con `num_ctx` fijo (G.05).
2. El paper debe declarar esta falla oculta y re-medir todo con `num_ctx` explícito (8192 cabe en 8 GB con Q4_K_M).
3. Re-ranker: probar max-passage (ventanas ≤512 con solape) o chunks más cortos (R2.02c) antes de decidir si se retira.
4. Chunker: 337 chunks superan las 600 palabras (hasta 2830). Son tablas sin puntuación, porque el chunker nunca divide una "oración". Hay que documentarlo (R2.02d) y corregirlo con un corte duro por palabras.
5. Chunks por documento: mediana 44, máximo 653 (R2.02f).
