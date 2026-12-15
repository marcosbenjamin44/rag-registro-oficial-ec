# -*- coding: utf-8 -*-
"""
Experimento para el pendiente #5 de Bitacora_Cambios.md SS8:
establecer con datos la frontera de activacion del juez LLM J
(regla actual: activa si len(kept) > LLM_FILTER_MIN(6) y distinct_docs > 2).

Para cada consulta, se reproduce el pipeline de _keep_relevant() hasta el
filtro de entidad (umbral relativo + exigencia de numero de resolucion), y
LUEGO SIEMPRE se invoca al juez LLM (independientemente de si la regla actual
lo activaria), para poder comparar en toda la muestra:
  - que decidiria la regla actual (fire/no-fire)
  - que cambia realmente el juez (que indices quita)
para juzgar manualmente (leyendo el texto) si el juez mejora o empeora el
resultado en cada punto (len, distinct_docs), y así confirmar o ajustar la
regla ">6 y >=3 docs".

Ejecutar desde la raiz del proyecto:
    PYTHONIOENCODING=utf-8 python scripts/judge_frontier_experiment.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "ai"))

from rag import (  # noqa: E402
    _exhaustive_candidates,
    _require_resolution_numbers,
    _llm_relevant_indexes,
    _distinctive_tokens,
    EXHAUSTIVE_REL_SCORE,
    EXHAUSTIVE_MIN_SCORE,
    EXHAUSTIVE_MIN_DISTINCTIVE,
    LLM_FILTER_MIN,
    LLM_TRUSTED,
)

QUERIES = [
    "veda biologica del camaron",
    "cupos de transporte otorgados a la Cooperativa de Transportes Azuay",
    "reforma a la Resolucion C.D. 698",
    "requisitos para una nueva operadora de transporte publico",
    "sanciones y multas en la normativa de enero 2026",
    "requisitos y plazos para acceder a beneficios o compensaciones",
    "reformas normativas del Consejo Directivo del IESS",
    "presupuesto y recursos economicos aprobados en enero 2026",
    "contratacion publica y compras del Estado",
    "proteccion de especies y medio ambiente",
]

results = {}
for q in QUERIES:
    items = _exhaustive_candidates(q, None)
    top = items[0]["score"] if items else 0
    thr = max(EXHAUSTIVE_MIN_SCORE, EXHAUSTIVE_REL_SCORE * top)
    kept = [r for r in items if r["score"] >= thr]
    kept = _require_resolution_numbers(q, kept)

    # filtro lexico tambien se aplica antes de decidir tam. final (igual que _keep_relevant)
    q_toks = _distinctive_tokens(q)
    if len(q_toks) >= EXHAUSTIVE_MIN_DISTINCTIVE:
        kept = [r for r in kept if _distinctive_tokens(r["text"]) & q_toks]

    distinct_docs = len({r["document"] for r in kept})
    would_fire = len(kept) > LLM_FILTER_MIN and distinct_docs > 2

    relevant_idx = _llm_relevant_indexes(q, kept) if kept else set()
    trusted = [r for i, r in enumerate(kept) if i < LLM_TRUSTED]
    judged = [r for i, r in enumerate(kept) if relevant_idx and (i + 1) in relevant_idx]
    kept_with_judge = trusted + [r for r in judged if r not in trusted]

    removed_by_judge = [r for r in kept if r not in kept_with_judge]

    results[q] = {
        "n_pre_judge": len(kept),
        "distinct_docs_pre_judge": distinct_docs,
        "current_rule_would_fire": would_fire,
        "n_post_judge": len(kept_with_judge),
        "removed_by_judge": [
            {"document": r["document"], "page": r["page"], "score": round(r["score"], 3),
             "text": r["text"][:200].replace("\n", " ")}
            for r in removed_by_judge
        ],
        "kept_pre_judge_full": [
            {"document": r["document"], "page": r["page"], "score": round(r["score"], 3),
             "text": r["text"][:200].replace("\n", " ")}
            for r in kept
        ],
    }
    print(f"OK: {q!r} -> pre_judge={len(kept)} docs={distinct_docs} fire={would_fire} post_judge={len(kept_with_judge)}")

with open(Path(__file__).parent / "judge_frontier_raw.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("Guardado en scripts/judge_frontier_raw.json")
