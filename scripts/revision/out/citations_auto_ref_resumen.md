# Métricas automáticas de citas (R1.18)

Archivos: e2e_numctx_original_fuentes.jsonl, e2e_numctx_corregido_fuentes.jsonl. Solo respuestas no abstenidas a las 13 consultas respondibles; media por consulta (promediando semillas) y luego entre consultas; IC 95 % bootstrap por consulta.

| Sistema | Respuestas | Oraciones con cita | Citas resueltas en el contexto | Citas a la evidencia esperada | Soporte léxico | Respuestas sin cita |
|---|---|---|---|---|---|---|
| corregido_fuentes/8192 | 52 | 0.56 [0.41, 0.73] | 1.00 [1.00, 1.00] | 0.74 [0.50, 0.95] | 0.83 [0.72, 0.93] | 0/52 |
| original_fuentes/8192 | 52 | 0.53 [0.38, 0.70] | 1.00 [1.00, 1.00] | 0.67 [0.42, 0.90] | 0.70 [0.48, 0.89] | 0/52 |

El soporte léxico es un indicador burdo: una oración copiada del chunk con una entidad cambiada (p. ej. «en Francia») obtiene un soporte alto. La exactitud de las citas y la consistencia factual se miden con la anotación humana (anotacion/citas_por_oracion.xlsx, R1.09).
