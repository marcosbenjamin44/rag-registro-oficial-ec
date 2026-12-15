# BM25 por estrato de solapamiento léxico (Frontiers R2 comentario 3(iii); matriz R2.03c)

Fecha: 14/12/2026. Script: `scripts/revision/overlap_strata.py`. Datos: `out/overlap_strata.json`.
Solapamiento = fracción de términos de contenido de la pregunta presentes en el chunk fuente.

**1. El revisor tiene razón sobre el sesgo.** El solapamiento mediano es **0,88**. Dos tercios de las preguntas superan 0,83, solo 7 de 120 están por debajo de 0,70 y solo 4 por debajo de 0,60. El conjunto prácticamente no contiene preguntas léxicamente distantes de su fuente.

**2. MRR@10 por tercil** (IC 95 % bootstrap; diferencia pareada BM25 − método):

| Método | T1 bajo (0,12–0,82; n=38) | T2 medio (0,83–0,89; n=38) | T3 alto (0,90–1,00; n=44) |
|---|---|---|---|
| BM25 | 0,56 | 0,73 | 0,63 |
| Denso (bge-m3) | 0,41 (BM25 +0,16 [0,01; 0,30]) | 0,49 (+0,25*) | 0,51 (+0,12 n.s.) |
| Híbrido original | 0,39 (+0,17 [0,03; 0,31]) | 0,49 (+0,24*) | 0,54 (+0,10 n.s.) |
| Original + re-ranker producción | 0,47 (+0,10 [−0,06; 0,25] n.s.) | 0,44 (+0,29*) | 0,52 (+0,12*) |
| bge-reranker-v2-m3 | 0,56 (+0,01 n.s.) | 0,51 (+0,22*) | 0,66 (−0,02 n.s.) |
| Híbrido corregido (BM25+denso) | 0,57 (−0,01 n.s.) | 0,66 (+0,08*) | 0,67 (−0,03 n.s.) |
| Corregido + re-ranker producción | 0,51 (+0,06 n.s.) | 0,48 (+0,26*) | 0,50 (+0,13*) |

\* IC 95 % que excluye 0.

**3. Interpretación.**
- La ventaja de BM25 sobre el **denso** y el **híbrido original** persiste en el tercil de menor solapamiento. Se explica por la rama TF-IDF débil del sistema original, no solo por el sesgo léxico del conjunto.
- La ventaja de BM25 sobre el **pipeline completo con re-ranker** **no es significativa en el tercil bajo** (+0,10, IC incluye 0). Solo es significativa con solapamiento medio y alto. La afirmación "BM25 solo iguala o supera al pipeline completo" debe acotarse: depende del solapamiento léxico.
- El **híbrido corregido** iguala a BM25 en todos los terciles.
- Incluso el "tercil bajo" tiene un solapamiento alto en términos absolutos (hasta 0,82). Este análisis no basta para responder al revisor: hace falta la versión parafraseada del conjunto (R2.03b) y las preguntas semánticas del nuevo conjunto humano (R2.01).
