"""Compara la recuperación en el conjunto ampliado original vs su versión parafraseada (R2.03b).

Para las preguntas con paráfrasis utilizable: MRR@10 y R@5 de cada método en ambas versiones
(mismas consultas, misma verdad de referencia), caída por método y diferencia pareada BM25 − método
en la versión parafraseada (IC 95 % bootstrap). Salida: out/compare_paraphrase.json
"""
import json
import random

from common import OUT, bootstrap_ci, mean


def load(name):
    p = OUT / name
    d = {}
    if p.exists():
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            if r["set"] == "synthetic":
                d[str(r["id"])] = r["rank"]
    return d


para = [r for r in json.loads((OUT / "synthetic_paraphrased.json").read_text(encoding="utf-8")) if r["usable"]]
SRC = {
    "orig": (load("baselines_lex.jsonl"), load("baselines_rr.jsonl"), load("baselines_rr_corregido.jsonl")),
    "para": (load("baselines_lex_para.jsonl"), load("baselines_rr_para.jsonl"), load("baselines_rr_para_corregido.jsonl")),
}
METHODS = {"BM25": (0, "bm25"), "Denso (bge-m3)": (0, "dense"), "Disperso TF-IDF (original)": (0, "sparse"),
           "Híbrido original": (0, "hybrid"), "Original + re-ranker (prod., con filtro)": (1, "mini-E"),
           "Híbrido corregido (BM25+denso)": (2, "hybrid"), "Corregido + re-ranker (prod., con filtro)": (2, "mini-E")}


def rr(k):
    return 0.0 if k in (None, "NA") or k > 10 else 1.0 / k


def r5(k):
    return 0.0 if k in (None, "NA") else float(k <= 5)


def paired(a, b, n=10000, seed=13):
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    k = len(d)
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return mean(d), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


ids = [(r["orig_id"], r["id"]) for r in para
       if all(o in SRC["orig"][0] for o in [r["orig_id"]]) and r["id"] in SRC["para"][0]]
print(f"Consultas comparables: {len(ids)}  |  solapamiento medio "
      f"{mean([r['overlap_original'] for r in para]):.2f} -> {mean([r['overlap_paraphrase'] for r in para]):.2f}\n")
res = {"n": len(ids), "methods": {}}
vals = {}
for m, (si, key) in METHODS.items():
    o = [rr(SRC["orig"][si].get(a, {}).get(key, "NA")) for a, _ in ids]
    p = [rr(SRC["para"][si].get(b, {}).get(key, "NA")) for _, b in ids]
    if not any(SRC["para"][si].get(b, {}).get(key) is not None or key in SRC["para"][si].get(b, {}) for _, b in ids):
        continue
    vals[m] = p
    lo, hi = bootstrap_ci(p)
    dr = paired(p, o)
    res["methods"][m] = {"MRR_orig": mean(o), "MRR_para": mean(p), "ci95_para": [lo, hi],
                         "R5_para": mean([r5(SRC["para"][si].get(b, {}).get(key, "NA")) for _, b in ids]),
                         "drop": {"diff": dr[0], "ci95": [dr[1], dr[2]]}}
    print(f"{m:44} MRR orig {mean(o):.2f} -> para {mean(p):.2f} [{lo:.2f}, {hi:.2f}]  cambio {dr[0]:+.2f} [{dr[1]:+.2f}, {dr[2]:+.2f}]")
print()
for m, p in vals.items():
    if m == "BM25":
        continue
    d = paired(vals["BM25"], p)
    res["methods"][m]["BM25_minus_method_para"] = {"diff": d[0], "ci95": [d[1], d[2]]}
    print(f"BM25 − {m:44} (parafraseado) = {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]")
(OUT / "compare_paraphrase.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
