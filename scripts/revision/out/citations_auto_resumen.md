# Métricas automáticas de citas (R1.18)

Archivos: e2e_models.jsonl. Solo respuestas no abstenidas a las 13 consultas respondibles; media por consulta (promediando semillas) y luego entre consultas; IC 95 % bootstrap por consulta.

| Sistema | Respuestas | Oraciones con cita | Citas resueltas en el contexto | Citas a la evidencia esperada | Soporte léxico | Respuestas sin cita |
|---|---|---|---|---|---|---|
| mistral:7b | 32 | 0.76 [0.60, 0.91] | 1.00 [1.00, 1.00] | 0.91 [0.74, 1.00] | 0.85 [0.78, 0.92] | 0/32 |
| qwen2.5:3b | 53 | 0.95 [0.86, 1.00] | 1.00 [1.00, 1.00] | 0.88 [0.70, 1.00] | 0.87 [0.79, 0.94] | 0/53 |

El soporte léxico es un indicador burdo: una oración copiada del chunk con una entidad cambiada (p. ej. «en Francia») obtiene un soporte alto. La exactitud de las citas y la consistencia factual se miden con la anotación humana (anotacion/citas_por_oracion.xlsx, R1.09).
