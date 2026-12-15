# -*- coding: utf-8 -*-
"""
Experimento para el pendiente #3 de Bitacora_Cambios.md SS8:
validar el umbral relativo EXHAUSTIVE_REL_SCORE (tau=0.40) en mas consultas,
barriendo tau en el rango 0.30-0.50 sobre el pool ya reordenado por el
cross-encoder (_exhaustive_candidates), sin volver a golpear Qdrant/Ollama
por cada valor de tau.

Ejecutar desde la raiz del proyecto:
    PYTHONIOENCODING=utf-8 python scripts/tau_experiment.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "ai"))

from rag import _exhaustive_candidates, EXHAUSTIVE_MIN_SCORE  # noqa: E402

QUERIES = [
    "veda biologica del camaron",
    "cupos de transporte otorgados a la Cooperativa de Transportes Azuay",
    "reforma a la Resolucion C.D. 698",
    "requisitos para una nueva operadora de transporte publico",
    "Plan Anual de Retiro Voluntario del IESS",
    "presupuesto consolidado del IESS",
    "medio ambiente y Protocolo de Montreal",
    "tarifas de telecomunicaciones",
    "derechos de los servidores publicos segun la LOSEP",
    "reformas a la Ley Organica de Economia Popular y Solidaria",
]

TOP_N = 18

out = {}
for q in QUERIES:
    items = _exhaustive_candidates(q, None)
    top = items[0]["score"] if items else 0
    dump = []
    for i, r in enumerate(items[:TOP_N]):
        dump.append(
            {
                "rank": i + 1,
                "document": r["document"],
                "page": r["page"],
                "score": round(r["score"], 4),
                "rel_to_top": round(r["score"] / top, 3) if top else 0,
                "text": r["text"][:220].replace("\n", " "),
            }
        )
    out[q] = {"top_score": top, "n_candidates": len(items), "items": dump}
    print(f"OK: {q!r} -> {len(items)} candidatos, top={top:.3f}")

with open(Path(__file__).parent / "tau_experiment_raw.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print("Guardado en scripts/tau_experiment_raw.json")
