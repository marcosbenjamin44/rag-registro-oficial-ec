"""R2.01/R2.03/R1.10: calidad de recuperación por método en el conjunto de prueba independiente (80 consultas con respuesta).

Lee out/pool_runs.jsonl (rankings top-k de seis variantes por consulta: bm25, dense, hybrid, full = sistema corregido;
hybrid_tfidf, full_original = sistema original) y los textos/páginas de los chunks de out/../cache/corpus.jsonl.
Relevancia: criterio oficial (documento y páginas citadas por los abogados, common.is_rel). MRR@10 y Recall@5 con IC 95 %
bootstrap por consultas (10 000 remuestreos, semilla 13) y diferencias pareadas frente a 'full'.
Salida: out/test_retrieval_summary.json
Uso: python scripts/revision/analyze_test_retrieval.py
"""
import json
import random
import statistics
from collections import defaultdict

from common import OUT, is_rel

ROOT = OUT.parent.parent.parent
TS = {q["id"]: q for q in json.load(open(ROOT / "ai/eval/test_set.json", encoding="utf-8")) if q["expect"] == "answer"}
runs = defaultdict(dict)
for line in open(OUT / "pool_runs.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["id"] in TS:
        runs[r["variant"]][r["id"]] = r
need = {c for v in runs.values() for r in v.values() for c in r["chunks"]}
C = {}
for line in open(OUT.parent / "cache/corpus.jsonl", encoding="utf-8"):
    c = json.loads(line)
    if c["id"] in need:
        C[c["id"]] = c


def rank(qid, chunks):
    for i, cid in enumerate(chunks[:10], 1):
        c = C.get(cid)
        if c and is_rel({"document": c["document"], "page": c["page"], "page_end": c.get("page_end", c["page"])}, TS[qid]):
            return i
    return None


def boot(d):
    keys = sorted(d)
    rng = random.Random(13)
    bs = sorted(statistics.mean(d[rng.choice(keys)] for _ in keys) for _ in range(10000))
    return [statistics.mean(d.values()), bs[249], bs[9749]]


R = {v: {q: rank(q, r["chunks"]) for q, r in runs[v].items()} for v in runs}
mrr = {v: {q: (1 / k if k else 0.0) for q, k in R[v].items()} for v in R}
r5 = {v: {q: float(bool(k and k <= 5)) for q, k in R[v].items()} for v in R}
out = {"n": len(TS), "missing_chunks": len(need - set(C)), "methods": {}, "diff_vs_full": {}, "median_seconds": {}}
for v in R:
    out["methods"][v] = {"mrr": boot(mrr[v]), "r5": boot(r5[v])}
    out["median_seconds"][v] = statistics.median(r["seconds"] for r in runs[v].values())
    if v != "full":
        out["diff_vs_full"][v] = {"mrr": boot({q: mrr[v][q] - mrr["full"][q] for q in mrr[v]}),
                                  "r5": boot({q: r5[v][q] - r5["full"][q] for q in r5[v]})}
json.dump(out, open(OUT / "test_retrieval_summary.json", "w", encoding="utf-8"), indent=1)
for v, m in out["methods"].items():
    d = out["diff_vs_full"].get(v, {})
    print(f"{v:14s} MRR {m['mrr'][0]:.3f} [{m['mrr'][1]:.3f},{m['mrr'][2]:.3f}]  R@5 {m['r5'][0]:.3f}  "
          + (f"dMRR {d['mrr'][0]:+.3f} [{d['mrr'][1]:+.3f},{d['mrr'][2]:+.3f}] dR5 {d['r5'][0]:+.3f} [{d['r5'][1]:+.3f},{d['r5'][2]:+.3f}]" if d else ""))
print("missing chunks", out["missing_chunks"], "n", out["n"])
