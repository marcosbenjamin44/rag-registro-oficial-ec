# -*- coding: utf-8 -*-
"""
Pendiente #2 de Bitacora_Cambios.md SS8: barrido de sensibilidad de K
(CANDIDATE_K, pool de candidatos del prefetch hibrido) sobre Recall@5 y
latencia, en el corpus ya escalado (~58.000 fragmentos).

Se ejecuta UN valor de K por proceso (para liberar memoria entre corridas,
dado que ya hubo cortes por memoria en esta sesion) y se anexa el resultado
a scripts/k_sweep_results.json.

Uso:
    PYTHONIOENCODING=utf-8 python -u scripts/k_sweep_run.py --k 128
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "ai"))
sys.path.insert(0, str(Path(__file__).parent.parent / "ai" / "eval"))

import rag  # noqa: E402
from evaluate import keywords_in, retrieval_hit, is_abstention  # noqa: E402

GOLDEN_PATH = Path(__file__).parent.parent / "ai" / "eval" / "golden_set.json"
RESULTS_PATH = Path(__file__).parent / "k_sweep_results.json"


def run(k, top_k=5):
    rag.CANDIDATE_K = k

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    answer_items = [g for g in golden if g["expect"] == "answer"]
    abstain_items = [g for g in golden if g["expect"] == "abstain"]

    t0 = time.time()
    retrieval_ok = 0
    retrieval_latencies = []
    for item in answer_items:
        t1 = time.time()
        res = rag.search(item["question"], top_k=top_k)
        retrieval_latencies.append(time.time() - t1)
        if retrieval_hit(res, item):
            retrieval_ok += 1
    retrieval_time = time.time() - t0

    t0 = time.time()
    answer_ok = 0
    abstain_ok = 0
    unexpected_abstentions = []
    for item in answer_items:
        result = rag.ask(item["question"], top_k=top_k)
        if result["hasEvidence"] and not result["answer"].startswith("No se encontró"):
            missing = keywords_in(result["answer"], item["keywords"])
            ok = len(missing) == 0
            answer_ok += ok
        else:
            unexpected_abstentions.append(item["id"])
    for item in abstain_items:
        result = rag.ask(item["question"], top_k=top_k)
        abstained = not result["hasEvidence"] or is_abstention(result["answer"])
        abstain_ok += abstained
    answer_time = time.time() - t0

    total = len(answer_items) + len(abstain_items)
    correct = answer_ok + abstain_ok

    entry = {
        "k": k,
        "recall_at_5": retrieval_ok / len(answer_items),
        "retrieval_ok": retrieval_ok,
        "retrieval_total": len(answer_items),
        "avg_retrieval_latency_s": sum(retrieval_latencies) / len(retrieval_latencies),
        "precision_total": correct / total,
        "answer_ok": answer_ok,
        "answer_total": len(answer_items),
        "abstain_ok": abstain_ok,
        "abstain_total": len(abstain_items),
        "unexpected_abstentions": unexpected_abstentions,
        "retrieval_wall_s": retrieval_time,
        "answer_wall_s": answer_time,
    }

    results = []
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    results = [r for r in results if r["k"] != k] + [entry]
    results.sort(key=lambda r: r["k"])
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(entry, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    args = ap.parse_args()
    run(args.k)
