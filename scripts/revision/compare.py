"""Comparación antes / después de las correcciones de la revisión.

Uso: python scripts/revision/compare.py
Salida: scripts/revision/out/compare.json
"""
import json
import statistics as st

from common import OUT, bootstrap_ci, mean


def load(name):
    f = OUT / name
    return [json.loads(l) for l in f.open(encoding="utf-8")] if f.exists() else []


def merged_sweep(rows):
    fix = {(r["orig_rep"], r["K"], r["id"]): r for r in rows if r.get("remeasure")}
    orig = [r for r in rows if not r.get("remeasure")]
    have = {(r["rep"], r["K"], r["id"]) for r in orig}
    return [fix.get((r["rep"], r["K"], r["id"]), r) for r in orig] + \
           [r | {"rep": r["orig_rep"]} for k, r in fix.items() if k not in have]


def mrr(r, d=10):
    return 1 / r if r and r <= d else 0.0


def sweep_stats(rows):
    out = {}
    for K in sorted({r["K"] for r in rows}):
        rk = [r for r in rows if r["K"] == K]
        reps = sorted({r["rep"] for r in rk})
        first = [r for r in rk if r["rep"] == reps[0] and r["expect"] == "answer"]
        per = []
        for rp in reps:
            rr = [r for r in rk if r["rep"] == rp]
            per.append({"ok": sum(r["answer_ok"] for r in rr if r["expect"] == "answer"),
                        "abst_ok": sum(r["answer_ok"] for r in rr if r["expect"] != "answer"),
                        "unexp": sum(r["abstained"] for r in rr if r["expect"] == "answer"),
                        "ret": mean([r["t_retrieval"] for r in rr]), "gen": mean([r["t_gen"] for r in rr]),
                        "total": mean([r["t_retrieval"] + r["t_ask_total"] for r in rr])})
        ans = [r for r in rk if r["expect"] == "answer"]
        out[K] = {"reps": len(reps), "R3": mean([r["hit3"] for r in first]), "R5": mean([r["hit5"] for r in first]),
                  "MRR": mean([mrr(r["rel_rank"]) for r in first]),
                  "in_ctx": mean([r["in_ctx"] for r in first]),
                  "ok": [p["ok"] for p in per], "abst_ok": [p["abst_ok"] for p in per], "unexp": [p["unexp"] for p in per],
                  "ret": mean([p["ret"] for p in per]), "ret_sd": st.stdev([p["ret"] for p in per]) if len(per) > 1 else 0,
                  "gen": mean([p["gen"] for p in per]), "total": mean([p["total"] for p in per]),
                  "rerank": mean([r["t_rerank"] for r in rk]), "gen_calls": mean([r["n_gen_calls"] for r in rk]),
                  "abst_with_ctx": sum(1 for r in ans if r["abstained"] and r["in_ctx"]),
                  "missing1": sum(1 for r in ans if not r["answer_ok"] and not r["abstained"] and len(r["missing_kw"]) == 1),
                  "per_query_ok": {i: sum(r["answer_ok"] for r in ans if r["id"] == i) for i in sorted({r["id"] for r in ans})}}
    return out


res = {"sweep_antes": sweep_stats(merged_sweep(load("k_sweep_reps.jsonl"))),
       "sweep_despues": sweep_stats(merged_sweep(load("k_sweep_reps_corregido.jsonl")))}

# líneas base: antes (lexico + rerank originales) y después (rerank con colección v2)
lex = {str(r["id"]): r for r in load("baselines_lex.jsonl")}
rr0 = {str(r["id"]): r for r in load("baselines_rr.jsonl")}
rr1 = {str(r["id"]): r for r in load("baselines_rr_corregido.jsonl")}
groups = {"golden": lambda r: r["set"] == "golden", "ampliado": lambda r: r["set"] == "synthetic",
          "puntual": lambda r: r["stratum"] == "puntual", "entidad": lambda r: r["stratum"] == "entidad"}
B = {}
for g, sel in groups.items():
    ids = [i for i, r in lex.items() if sel(r) and i in rr0 and i in rr1]
    cols = {"bm25": [lex[i]["rank"]["bm25"] for i in ids],
            "hybrid_antes": [lex[i]["rank"]["hybrid"] for i in ids],
            "mini_antes": [rr0[i]["rank"]["mini"] for i in ids],
            "miniE_antes": [rr0[i]["rank"]["mini-E"] for i in ids],
            "hybrid_despues": [rr1[i]["rank"]["hybrid"] for i in ids],
            "mini_despues": [rr1[i]["rank"]["mini"] for i in ids],
            "miniE_despues": [rr1[i]["rank"]["mini-E"] for i in ids],
            "pool_antes": [lex[i].get("in_pool") for i in ids],
            "pool_despues": [rr1[i].get("in_pool") for i in ids]}
    B[g] = {"n": len(ids)}
    for k, ranks in cols.items():
        if k.startswith("pool"):
            B[g][k] = mean([1.0 if r else 0.0 for r in ranks])
            continue
        m = [mrr(r) for r in ranks]
        r5 = [1.0 if r and r <= 5 else 0.0 for r in ranks]
        B[g][k] = {"R5": mean(r5), "MRR": mean(m), "MRR_ci": bootstrap_ci(m)}
    d = [mrr(a) - mrr(b) for a, b in zip(cols["miniE_despues"], cols["miniE_antes"])]
    B[g]["diff_prod"] = {"MRR": mean(d), "ci": bootstrap_ci(d)}
    d2 = [mrr(a) - mrr(b) for a, b in zip(cols["miniE_despues"], cols["bm25"])]
    B[g]["diff_prod_vs_bm25"] = {"MRR": mean(d2), "ci": bootstrap_ci(d2)}
    d3 = [mrr(a) - mrr(b) for a, b in zip(cols["hybrid_despues"], cols["hybrid_antes"])]
    B[g]["diff_hybrid"] = {"MRR": mean(d3), "ci": bootstrap_ci(d3)}
res["baselines"] = B

# /api/search
S = {}
for tag, f in (("antes", "search_ablation.json"), ("despues", "search_ablation_corregido.json")):
    A = json.loads((OUT / f).read_text(encoding="utf-8"))["per_query"]
    qs = sorted(A, key=int)
    S[tag] = {}
    for v in A[qs[0]]["variants"]:
        ms = [A[q]["variants"][v] for q in qs]
        P = [m["P"] for m in ms if m["P"] is not None]
        X = [m["X"] for m in ms]
        S[tag][v] = {"P": mean(P), "P_ci": bootstrap_ci(P), "X": mean(X), "X_ci": bootstrap_ci(X),
                     "n": mean([m["n"] for m in ms]), "hit": mean([m["hit"] for m in ms])}
    for t in A[qs[0]]["tau"]:
        ms = [A[q]["tau"][t] for q in qs]
        S[tag]["tau_" + t] = {"P": mean([m["P"] for m in ms if m["P"] is not None]), "X": mean([m["X"] for m in ms]),
                              "n": mean([m["n"] for m in ms]), "hit": mean([m["hit"] for m in ms])}
    S[tag]["pool_cov"] = mean([A[q]["pool_rel"] / A[q]["variants"]["full"]["R"] for q in qs])
    S[tag]["t_candidates"] = mean([A[q]["t_candidates"] for q in qs])
res["search"] = S
(OUT / "compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:9000])
