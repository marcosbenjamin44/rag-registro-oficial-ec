"""Análisis de e2e_numctx_{original,corregido}.jsonl -> out/e2e_numctx_summary.json + tabla en consola.

Exactitud = fracción de corridas correctas sobre las 13 consultas con respuesta (criterio de palabras
clave del paper). IC 95 %: bootstrap por consultas sobre la exactitud promedio de cada consulta a
través de las repeticiones (las repeticiones no son independientes entre sí; la unidad es la consulta).
Diferencia 8192 - default: bootstrap pareado por consulta.
"""
import json
import random
import sys
from collections import defaultdict

from common import OUT, bootstrap_ci, mean


def load(tag):
    p = OUT / f"e2e_numctx_{tag}.jsonl"
    return [json.loads(l) for l in p.open(encoding="utf-8")] if p.exists() else []


def per_query(rows, field, expect="answer"):
    d = defaultdict(list)
    for r in rows:
        if r["expect"] == expect:
            d[r["id"]].append(float(r[field]))
    return {k: mean(v) for k, v in d.items()}


def paired_ci(a, b, n=10000, seed=13):
    ids = sorted(set(a) & set(b))
    diffs = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    k = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return mean(diffs), (ms[int(0.025 * n)], ms[int(0.975 * n) - 1])


summary = {}
print(f"{'config':10} {'ctx':8} {'reps':>4} {'acc%':>6} {'IC95':>15} {'abst%':>6} {'trunc%':>7} {'calls':>5} {'kwrec':>5} {'abstOK':>6}")
for tag in ("original", "corregido"):
    rows = load(tag)
    if not rows:
        continue
    by_ctx = defaultdict(list)
    for r in rows:
        by_ctx[r["ctx"]].append(r)
    acc_q = {}
    for ctx in ("default", 8192):
        rs = by_ctx.get(ctx) or by_ctx.get(str(ctx)) or []
        if not rs:
            continue
        ans = [r for r in rs if r["expect"] == "answer"]
        abst_q = [r for r in rs if r["expect"] == "abstain"]
        q_acc = per_query(rs, "answer_ok")
        acc_q[ctx] = q_acc
        lo, hi = bootstrap_ci(list(q_acc.values()))
        reps = len({r["rep"] for r in rs})
        s = {"n_runs_answerable": len(ans), "reps": reps,
             "accuracy": mean([r["answer_ok"] for r in ans]), "ci95": [lo, hi],
             "correct_per_rep": {rep: sum(r["answer_ok"] for r in ans if r["rep"] == rep) for rep in sorted({r["rep"] for r in ans})},
             "abstention_rate_answerable": mean([r["abstained"] for r in ans]),
             "truncated_rate_any_call": mean([r["any_truncated"] for r in rs]),
             "truncated_rate_first_call": mean([r["first_truncated"] for r in rs]),
             "mean_gen_calls": mean([r["n_gen_calls"] for r in rs]),
             "kw_recall": mean([r["kw_recall"] for r in ans]),
             "abstain_queries_ok": mean([r["answer_ok"] for r in abst_q]) if abst_q else None,
             "acc_when_first_truncated": mean([r["answer_ok"] for r in ans if r["first_truncated"]]) if any(r["first_truncated"] for r in ans) else None,
             "acc_when_not_truncated": mean([r["answer_ok"] for r in ans if not r["first_truncated"]]) if any(not r["first_truncated"] for r in ans) else None,
             "per_query_accuracy": q_acc}
        summary[f"{tag}|{ctx}"] = s
        print(f"{tag:10} {str(ctx):8} {reps:>4} {100*s['accuracy']:6.1f} [{100*lo:5.1f},{100*hi:5.1f}] "
              f"{100*s['abstention_rate_answerable']:6.1f} {100*s['truncated_rate_any_call']:7.1f} "
              f"{s['mean_gen_calls']:5.2f} {s['kw_recall']:5.2f} {100*(s['abstain_queries_ok'] or 0):6.1f}")
    if "default" in acc_q and 8192 in acc_q:
        d, ci = paired_ci(acc_q["default"], acc_q[8192])
        summary[f"{tag}|diff_8192_minus_default"] = {"diff": d, "ci95": list(ci)}
        print(f"{tag:10} Δ(8192−default) = {100*d:+.1f} pp, IC95 [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}]")

print("\nPor consulta (exactitud media en las repeticiones):")
keys = [k for k in summary if "|diff" not in k]
ids = sorted({i for k in keys for i in summary[k]["per_query_accuracy"]})
print("id   " + "  ".join(f"{k:>20}" for k in keys))
for i in ids:
    print(f"{i:<4} " + "  ".join(f"{summary[k]['per_query_accuracy'].get(i, float('nan')):>20.2f}" for k in keys))
(OUT / "e2e_numctx_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
