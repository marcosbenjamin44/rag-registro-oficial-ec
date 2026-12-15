# Recall parcial de palabras clave y desenlaces (13 consultas con respuesta × 5 repeticiones)

| Config | Ventana | Exactitud estricta | Recall parcial kw (abst.=0) | kw registrado | correcto | casi (falta 1) | incorrecto | abst. con evidencia | abst. sin evidencia |
|---|---|---|---|---|---|---|---|---|---|
| original | default | 0.215 [0.046, 0.415] | 0.341 [0.162, 0.523] | 0.382 | 14 | 13 | 3 | 30 | 5 |
| corregido | default | 0.292 [0.077, 0.538] | 0.536 [0.321, 0.744] | 0.567 | 19 | 24 | 17 | 5 | 0 |
| original | 8192 | 0.585 [0.308, 0.846] | 0.708 [0.492, 0.897] | 0.821 | 38 | 10 | 4 | 11 | 2 |
| corregido | 8192 | 0.615 [0.308, 0.846] | 0.723 [0.492, 0.923] | 0.831 | 40 | 10 | 1 | 14 | 0 |

Diferencia corregido − original (emparejada por consulta):
- default: exactitud 0.077 [-0.154, 0.308]; recall parcial 0.195 [0.005, 0.395]
- 8192: exactitud 0.031 [0.000, 0.092]; recall parcial 0.015 [-0.046, 0.092]

Transiciones por corrida emparejada original → corregido:
- default: near_miss->near_miss: 13; abst_ev->incorrect: 12; abst_ev->correct: 10; correct->correct: 9; abst_ev->near_miss: 8; abst_noev->abst_ev: 5; correct->near_miss: 3; incorrect->incorrect: 3; correct->incorrect: 2
- 8192: correct->correct: 38; near_miss->near_miss: 10; abst_ev->abst_ev: 9; incorrect->abst_ev: 3; abst_ev->correct: 2; abst_noev->abst_ev: 2; incorrect->incorrect: 1
