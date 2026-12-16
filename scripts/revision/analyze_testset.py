"""Resultados sobre el conjunto de prueba congelado (anotacion/CONGELADO.txt; EVAL_SET=test).

Lee out/e2e_numctx_test_{original,corregido}_fuentes.jsonl (ctx=8192, semillas 1..5) y escribe
out/testset_summary.json + tabla en consola. La unidad de remuestreo es la consulta: cada consulta
aporta la media de sus repeticiones (las semillas no son independientes entre sí). IC 95 %: bootstrap
por consultas; diferencia corregido - original: bootstrap pareado por consulta.

Métricas (criterio automático por palabras clave, provisional hasta la evaluación humana):
  acc       consultas respondibles con todas las palabras clave (answer_ok)
  abst      abstenciones sobre respondibles
  kwrec     recall medio de palabras clave
  in_ctx    el fragmento relevante entró al contexto del generador
  abstOK    abstención correcta sobre las 20 no respondibles
"""
import json
import random
import sys
from collections import defaultdict

from common import OUT, bootstrap_ci, mean


def paired_ci(a, b, n=10000, seed=13):
    ids = sorted(set(a) & set(b))
    diffs = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    k = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return mean(diffs), (ms[int(0.025 * n)], ms[int(0.975 * n) - 1])

SYS = {"original": "original_fuentes", "corregido": "corregido_fuentes"}
TS = json.load(open(OUT.parent.parent.parent / "ai/eval/test_set.json", encoding="utf-8"))
META = {q["id"]: q for q in TS}


def load(tag):
    p = OUT / f"e2e_numctx_test_{tag}.jsonl"
    rows = [json.loads(l) for l in p.open(encoding="utf-8")] if p.exists() else []
    return [r for r in rows if r.get("ctx") == 8192]


def per_query(rows, field, expect="answer", ids=None):
    d = defaultdict(list)
    for r in rows:
        if r["expect"] == expect and (ids is None or r["id"] in ids):
            v = r.get(field)
            d[r["id"]].append(float(bool(v)) if field in ("in_ctx", "abstained", "answer_ok") else float(v or 0))
    return {k: mean(v) for k, v in d.items()}


def stat(pq):
    vals = list(pq.values())
    if not vals:
        return None
    lo, hi = bootstrap_ci(vals)
    return {"mean": mean(vals), "ci95": [lo, hi], "n_queries": len(vals)}


rows = {k: load(v) for k, v in SYS.items()}
summary = {"reps": {k: sorted({r["rep"] for r in v}) for k, v in rows.items()}, "systems": {}, "diff": {}, "by_type": {}}
METRICS = [("acc", "answer_ok", "answer"), ("abst", "abstained", "answer"), ("kwrec", "kw_recall", "answer"),
           ("in_ctx", "in_ctx", "answer"), ("abstOK", "abstained", "abstain")]
for k, rs in rows.items():
    summary["systems"][k] = {m: stat(per_query(rs, f, e)) for m, f, e in METRICS}
for m, f, e in METRICS:
    a, b = per_query(rows["original"], f, e), per_query(rows["corregido"], f, e)
    if a and b:
        d, (lo, hi) = paired_ci(a, b)
        summary["diff"][m] = {"mean": d, "ci95": [lo, hi]}
types = sorted({q["type"] for q in TS if q["expect"] == "answer"})
import re
RO = re.compile(r"Registro Oficial|R\.?\s?O\.?\s*(No|N[º°o])", re.I)  # la consulta nombra la edición del RO
ans = [q for q in TS if q["expect"] == "answer"]
groups = {t: {q["id"] for q in ans if q["type"] == t or q["author"] == t} for t in types + ["A1", "A2"]}
groups["cita_RO"] = {q["id"] for q in ans if RO.search(q["question"])}
groups["sin_RO"] = {q["id"] for q in ans} - groups["cita_RO"]
for t, ids in groups.items():
    summary["by_type"][t] = {k: {"acc": mean(list(per_query(rs, "answer_ok", ids=ids).values()) or [0]),
                                 "in_ctx": mean(list(per_query(rs, "in_ctx", ids=ids).values()) or [0]),
                                 "kwrec": mean(list(per_query(rs, "kw_recall", ids=ids).values()) or [0]),
                                 "n": len(ids)} for k, rs in rows.items()}

json.dump(summary, open(OUT / "testset_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
pct = lambda s: f"{100*s['mean']:5.1f} [{100*s['ci95'][0]:4.1f},{100*s['ci95'][1]:5.1f}]" if s else "   -"
print("repeticiones:", summary["reps"])
print(f"{'sistema':10} " + " ".join(f"{m:>19}" for m, _, _ in METRICS))
for k in SYS:
    print(f"{k:10} " + " ".join(f"{pct(summary['systems'][k][m]):>19}" for m, _, _ in METRICS))
print(f"{'dif(c-o)':10} " + " ".join(f"{pct(summary['diff'].get(m)):>19}" for m, _, _ in METRICS))
print("\npor tipo / autor (acc%, kwrec):")
for t, v in summary["by_type"].items():
    print(f"  {t:12} n={v['original']['n']:2}  orig {100*v['original']['acc']:5.1f} {v['original']['kwrec']:.2f}"
          f"   corr {100*v['corregido']['acc']:5.1f} {v['corregido']['kwrec']:.2f}")
