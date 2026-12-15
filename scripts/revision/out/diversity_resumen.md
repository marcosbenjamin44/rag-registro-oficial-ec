# Diversidad del conjunto sintético (R2.03e)

| Conjunto | n | Palabras | distinct-1 | distinct-2 | distinct-2 (2000 bigramas) | Aperturas distintas / n | Apertura más frecuente | Coseno medio entre pares |
|---|---|---|---|---|---|---|---|---|
| Original (120) | 120 | 25.6 | 0.288 | 0.603 | 0.648 | 0.24 | 0.22 ("cuál es la") | 0.395 |
| Original (114 emparejadas) | 114 | 25.6 | 0.296 | 0.613 | 0.653 | 0.25 | 0.22 ("cuál es la") | 0.395 |
| Parafraseado (114) | 114 | 23.5 | 0.288 | 0.668 | 0.696 | 0.87 | 0.03 ("cuál es la") | 0.401 |

Diferencia de coseno medio original − parafraseado: -0.006 [IC95 -0.010; -0.002]

Por estrato (114 emparejadas): distinct-2 / aperturas distintas / coseno medio
- entidad: original 0.595 / 0.30 / 0.436 -> parafraseado 0.683 / 0.96 / 0.444; aperturas top original [('cuál es la', 12), ('cuáles son las', 12), ('cuáles son los', 9)], parafraseado [('qué dice la', 2), ('qué tareas específicas', 2), ('qué condiciones para', 1)]
- puntual: original 0.740 / 0.30 / 0.379 -> parafraseado 0.781 / 0.88 / 0.397; aperturas top original [('cuál es la', 13), ('cuál es el', 11), ('cuáles son las', 11)], parafraseado [('cuál es la', 2), ('quién es la', 2), ('cuál es el', 2)]

Chunks fuente > 2500 caracteres (truncados en el prompt de generación): 119/120 (longitud media 3688 caracteres)
