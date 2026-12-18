# Piloto con y sin num_ctx (R2: ¿truncaba también el piloto?) — 17/12/2026

Sistema original (TF-IDF, sin reparación de citas, juez por regla), índice completo restringido con filtro de Qdrant a las
20 ediciones del piloto (1044 chunks), 15 consultas de referencia, semillas 1-5, temperatura 0.1. Ollama 0.40.23 (los
resultados del paper usaron 0.40.21/0.40.22). Diferencia con el piloto real: pesos TF-IDF del índice completo.
Script: E2E_PILOT=1 REV_TAG=original_piloto scripts/revision/e2e_numctx.py 5 -> out/e2e_numctx_original_piloto.jsonl

| Ventana | Exactitud 13 respondibles [IC95] | 15 consultas | correctas/rep | corridas con llamada truncada | 1er prompt truncado | abstención en respondibles | chunk relevante en contexto |
|---|---|---|---|---|---|---|---|
| default (4096) | 35.4% [13.8, 58.5] | 44.0% | 3,5,5,5,5 | 52% | 40% | 55% | 100% |
| 8192 | 80.0% [58.5, 96.9] | 82.7% | 9,11,11,10,11 | 0% | 0% | 3% | 100% |

- Con 8192 el piloto reproduce el 80-87% publicado; con la ventana por defecto cae a 35%: el piloto publicado
  muy probablemente no truncaba (no hay registro de tokens de entonces; no se puede verificar la causa).
- Piloto − escala (mismas 13 consultas, emparejado; out/e2e_pilot_vs_scale.json):
  8192: 80.0% vs 58.5%, −21.5 pp [IC95 4.6, 41.5]; default: 35.4% vs 21.5%, −13.8 pp [−15.4, 41.5] (n.s.).
- Lectura: la caída publicada (80-87% -> 20-27%) mezcla escala (~22 pp a igual ventana) y truncamiento (~37 pp).
