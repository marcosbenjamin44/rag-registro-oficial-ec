# Chunks por documento y sesgo hacia documentos largos (R2.02f)

Documentos 1162, chunks sin sumario 57704. Chunks/documento: mín 5, p25 36, mediana 43, p75 54, p90 67, p99 148, máx 652, media 49.7. El 10 % de documentos más largos reúne el 22% de los chunks.

Consultas: 247 (referencia, ampliado, parafraseado). Se cuentan solo puestos del top-10 con chunks no relevantes de otros documentos.

| Método | Puestos | Q1 | Q2 | Q3 | Q4 | Q5 (más largos) | Spearman tamaño–razón | 10 % más largos obs/esp | Palabras mediana | >600 palabras |
|---|---|---|---|---|---|---|---|---|---|---|
| denso | 2105 | 1.16 | 1.06 | 1.14 | 1.09 | 0.78 | -0.03 | 0.66 | 576 | 0.1% |
| TF-IDF (original) | 2257 | 1.19 | 1.21 | 1.08 | 0.92 | 0.84 | -0.04 | 0.92 | 587 | 10.9% |
| BM25 (corregido) | 2023 | 1.19 | 0.90 | 1.04 | 1.09 | 0.90 | +0.05 | 0.83 | 579 | 0.1% |
| híbrido original | 2132 | 1.20 | 1.13 | 1.08 | 1.04 | 0.80 | -0.04 | 0.79 | 582 | 5.9% |
| híbrido corregido | 2010 | 1.22 | 1.01 | 1.12 | 1.10 | 0.79 | -0.01 | 0.70 | 577 | 0.1% |

Quintiles (chunks por documento): Q1 5–35, Q2 35–41, Q3 41–47, Q4 47–57, Q5 57–652
Corpus: mediana 577 palabras por chunk; 0.6% de chunks con más de 600 palabras.
Razón = proporción de puestos / proporción de chunks del corpus (1 = sin sesgo).
