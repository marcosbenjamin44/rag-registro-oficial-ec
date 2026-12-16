# Curva de escalabilidad (R1.12)

Consultas fijas: 72. Semillas de distractores por tamaño: 75: 3, 150: 3, 300: 3, 600: 3, 1162: 1

| Ediciones | Chunks | bm25 MRR [IC] | dense MRR [IC] | hybrid MRR [IC] | full MRR [IC] |
|---|---|---|---|---|---|
| 75 | 3819 | 0.816 [0.74, 0.89] | 0.621 [0.52, 0.72] | 0.799 [0.72, 0.87] | 0.662 [0.56, 0.76] |
| 150 | 7499 | 0.777 [0.70, 0.85] | 0.584 [0.48, 0.68] | 0.748 [0.67, 0.82] | 0.641 [0.54, 0.74] |
| 300 | 15338 | 0.731 [0.64, 0.81] | 0.534 [0.43, 0.64] | 0.698 [0.61, 0.78] | 0.625 [0.53, 0.72] |
| 600 | 30486 | 0.694 [0.60, 0.78] | 0.485 [0.38, 0.59] | 0.655 [0.57, 0.74] | 0.599 [0.50, 0.70] |
| 1162 | 58864 | 0.633 [0.53, 0.73] | 0.423 [0.32, 0.53] | 0.602 [0.51, 0.69] | 0.547 [0.45, 0.65] |

| Ediciones | bm25 R@5 | dense R@5 | hybrid R@5 | full R@5 | latencia mediana bm25 / dense / hybrid (s) |
|---|---|---|---|---|---|
| 75 | 0.944 | 0.736 | 0.903 | 0.722 | 0.08 / 2.44 / 4.86 |
| 150 | 0.889 | 0.708 | 0.880 | 0.722 | 0.08 / 2.96 / 5.32 |
| 300 | 0.852 | 0.648 | 0.852 | 0.708 | 0.09 / 3.16 / 5.44 |
| 600 | 0.792 | 0.593 | 0.819 | 0.681 | 0.17 / 2.78 / 5.87 |
| 1162 | 0.764 | 0.528 | 0.778 | 0.667 | 0.16 / 2.99 / 5.34 |

La latencia de 'full' no se reporta: el cross-encoder guarda en caché sus puntuaciones entre tamaños y semillas (cache/ce_scale.jsonl), así que solo el primer tamaño mide el costo real del re-ranking. Las latencias se tomaron con otros experimentos en la máquina; véase latency_clean.py para la medición limpia.
