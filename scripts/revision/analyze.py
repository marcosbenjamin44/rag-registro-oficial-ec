"""Consolida los resultados de la revisión en scripts/revision/out/summary.json.

Uso: python scripts/revision/analyze.py
"""
import json
import random
from collections import defaultdict

from common import OUT, bootstrap_ci, mean, sd

GEN_OUTLIER_S = 600  # generación > 10 min: equipo suspendido u Ollama bloqueado
S = {}


def mrr(rank, depth=10):
    return 1.0 / rank if rank and rank <= depth else 0.0


# --- 1. barrido de K -----------------------------------------------------------
rows = [json.loads(l) for l in (OUT / "k_sweep_reps.jsonl").open(encoding="utf-8")]
# las re-mediciones de puntos anómalos (rep marcado como "re") sustituyen al original
fix = {(r["orig_rep"], r["K"], r["id"]): r for r in rows if r.get("remeasure")}
orig = [r for r in rows if not r.get("remeasure")]
have = {(r["rep"], r["K"], r["id"]) for r in orig}
rows = [fix.get((r["rep"], r["K"], r["id"]), r) for r in orig]
rows += [r | {"rep": r["orig_rep"]} for k, r in fix.items() if k not in have]  # puntos que faltaban
outliers = [(r["rep"], r["K"], r["id"], round(r["t_gen"])) for r in rows if r["t_gen"] > GEN_OUTLIER_S]
S["k_outliers_restantes"] = outliers
ks = {}
for K in sorted({r["K"] for r in rows}):
    rk = [r for r in rows if r["K"] == K]
    reps = sorted({r["rep"] for r in rk})
    ans = [r for r in rk if r["expect"] == "answer"]
    first = [r for r in ans if r["rep"] == reps[0]]
    # la recuperación es determinista: se verifica que el rango no cambie entre repeticiones
    stable = all(len({r["rel_rank"] for r in ans if r["id"] == i}) == 1 for i in {r["id"] for r in ans})
    ok_lat = [r for r in rk if r["t_gen"] <= GEN_OUTLIER_S]
    per_rep = []
    for rp in reps:
        rr = [r for r in rk if r["rep"] == rp]
        per_rep.append({"precision": sum(r["answer_ok"] for r in rr) / len(rr),
                        "answer_ok": sum(r["answer_ok"] for r in rr if r["expect"] == "answer"),
                        "abst_ok": sum(r["answer_ok"] for r in rr if r["expect"] != "answer"),
                        "unexp_abst": sum(r["abstained"] for r in rr if r["expect"] == "answer")})
    ctx = [r for r in ans if r["n_ctx"] > 0]
    ks[K] = {
        "reps": len(reps), "rank_stable": stable,
        "R1": mean([r["hit1"] for r in first]), "R3": mean([r["hit3"] for r in first]),
        "R5": mean([r["hit5"] for r in first]), "n5": sum(r["hit5"] for r in first),
        "n3": sum(r["hit3"] for r in first),
        "MRR10": mean([mrr(r["rel_rank"]) for r in first]),
        "in_ctx": mean([r["in_ctx"] for r in ans]),
        "PE_ctx": mean([r["ctx_rel"] / r["n_ctx"] for r in ctx]),
        "t_ret_mean": mean([r["t_retrieval"] for r in rk]), "t_ret_sd": sd([r["t_retrieval"] for r in rk]),
        "t_embed": mean([r["t_embed"] for r in rk]), "t_prefetch": mean([r["t_prefetch"] for r in rk]),
        "t_rerank": mean([r["t_rerank"] for r in rk]), "t_rerank_sd": sd([r["t_rerank"] for r in rk]),
        "t_gen": mean([r["t_gen"] for r in ok_lat]), "t_gen_sd": sd([r["t_gen"] for r in ok_lat]),
        "gen_calls": mean([r["n_gen_calls"] for r in ok_lat]),
        "t_total": mean([r["t_retrieval"] + r["t_ask_total"] for r in ok_lat]),
        "t_total_sd": sd([r["t_retrieval"] + r["t_ask_total"] for r in ok_lat]),
        "per_rep": per_rep,
        "prec_mean": mean([p["precision"] for p in per_rep]),
        "prec_min": min(p["precision"] for p in per_rep), "prec_max": max(p["precision"] for p in per_rep),
        "unexp_mean": mean([p["unexp_abst"] for p in per_rep]),
        "unexp_min": min(p["unexp_abst"] for p in per_rep), "unexp_max": max(p["unexp_abst"] for p in per_rep),
    }
S["k_sweep"] = ks
Kl = sorted(ks)
S["lambda"] = [{"from": a, "to": b, "dR5": 100 * (ks[b]["R5"] - ks[a]["R5"]),
                "dR3": 100 * (ks[b]["R3"] - ks[a]["R3"]),
                "dlat": ks[b]["t_ret_mean"] - ks[a]["t_ret_mean"]} for a, b in zip(Kl, Kl[1:])]

# análisis de errores por consulta (K=128)
err = []
for i in sorted({r["id"] for r in rows if r["expect"] == "answer"}):
    rr = [r for r in rows if r["K"] == 128 and r["id"] == i]
    if not rr:
        continue
    r0 = rr[0]
    n_ok = sum(r["answer_ok"] for r in rr)
    n_abs = sum(r["abstained"] for r in rr)
    if not r0["hit5"]:
        cause = "no recuperado (top-5)" if not r0["rel_rank"] or r0["rel_rank"] > 5 else "bajo s_min"
    elif not r0["in_ctx"]:
        cause = "fuera del contexto"
    elif n_ok == len(rr):
        cause = "correcta"
    elif n_abs:
        cause = "abstención con evidencia"
    else:
        cause = "faltan palabras clave"
    err.append({"id": i, "rank": r0["rel_rank"], "score": r0["rel_score"], "hit3": r0["hit3"], "hit5": r0["hit5"],
                "in_ctx": r0["in_ctx"], "ctx_rel": r0["ctx_rel"], "n_ctx": r0["n_ctx"], "abst": n_abs,
                "ok": n_ok, "n": len(rr), "cause": cause, "missing": rr[-1]["missing_kw"]})
S["errors_k128"] = err

# --- 2. líneas base -----------------------------------------------------------
def _load(name):
    f = OUT / name
    return {str(r["id"]): r for r in map(json.loads, f.open(encoding="utf-8"))} if f.exists() else {}


LEX, RR = _load("baselines_lex.jsonl"), _load("baselines_rr.jsonl")
B = []
for i, r in LEX.items():  # una consulta entra cuando tiene ambos modos
    if i in RR:
        B.append(r | {"rank": r["rank"] | RR[i]["rank"], "times": r["times"] | RR[i]["times"]})
S["baselines_coverage"] = {"lexico": len(LEX), "rerank": len(RR), "ambos": len(B)}
if B:
    methods = list(B[0]["rank"])
    groups = {"golden": [b for b in B if b["set"] == "golden"],
              "synthetic": [b for b in B if b["set"] == "synthetic"],
              "puntual": [b for b in B if b["stratum"] == "puntual"],
              "entidad": [b for b in B if b["stratum"] == "entidad"]}
    bl = {}
    for g, items in groups.items():
        bl[g] = {"n": len(items)}
        for m in methods:
            ranks = [b["rank"][m] for b in items]
            r5 = [1.0 if r and r <= 5 else 0.0 for r in ranks]
            mr = [mrr(r) for r in ranks]
            bl[g][m] = {"R1": mean([1.0 if r and r <= 1 else 0.0 for r in ranks]),
                        "R3": mean([1.0 if r and r <= 3 else 0.0 for r in ranks]),
                        "R5": mean(r5), "R5_ci": bootstrap_ci(r5), "MRR": mean(mr), "MRR_ci": bootstrap_ci(mr)}
        # diferencias pareadas frente a producción (mini-E)
        base = [mrr(b["rank"]["mini-E"]) for b in items]
        bl[g]["paired_vs_prod_MRR"] = {}
        for m in methods:
            d = [mrr(b["rank"][m]) - x for b, x in zip(items, base)]
            bl[g]["paired_vs_prod_MRR"][m] = {"diff": mean(d), "ci": bootstrap_ci(d)}
        bl[g]["pool_recall"] = mean([1.0 if b["in_pool"] else 0.0 for b in items])
    S["baselines"] = bl
    S["baseline_times"] = {m: mean([b["times"][m] for b in B]) for m in B[0]["times"]}
    ent = [b for b in B if b["has_entity"]]
    S["entity_queries"] = {"n": len(ent), "n_golden": sum(b["set"] == "golden" for b in ent),
                           "R5_without": mean([1.0 if b["rank"]["mini"] and b["rank"]["mini"] <= 5 else 0.0 for b in ent]),
                           "R5_with": mean([1.0 if b["rank"]["mini-E"] and b["rank"]["mini-E"] <= 5 else 0.0 for b in ent]),
                           "MRR_without": mean([mrr(b["rank"]["mini"]) for b in ent]),
                           "MRR_with": mean([mrr(b["rank"]["mini-E"]) for b in ent]),
                           "better": sum((b["rank"]["mini-E"] or 99) < (b["rank"]["mini"] or 99) for b in ent),
                           "worse": sum((b["rank"]["mini-E"] or 99) > (b["rank"]["mini"] or 99) for b in ent)}

# --- 3. /api/search: tau, J, ablaciones --------------------------------------
af = OUT / "search_ablation.json"
if af.exists():
    A = json.loads(af.read_text(encoding="utf-8"))["per_query"]
    qs = sorted(A, key=int)

    def agg(get):
        ms = [get(A[q]) for q in qs]
        P = [m["P"] for m in ms if m["P"] is not None]
        X = [m["X"] for m in ms if m["X"] is not None]
        return {"P": mean(P), "P_ci": bootstrap_ci(P), "X": mean(X), "X_ci": bootstrap_ci(X),
                "n": mean([m["n"] for m in ms]), "hit": mean([m["hit"] for m in ms]),
                "n_empty": sum(m["n"] == 0 for m in ms)}
    S["search_variants"] = {v: agg(lambda a, v=v: a["variants"][v]) for v in A[qs[0]]["variants"]}
    S["search_tau"] = {t: agg(lambda a, t=t: a["tau"][t]) for t in A[qs[0]]["tau"]}
    S["judge"] = {
        "rule_fired": sum(A[q]["variants"]["full"]["judge_fired"] for q in qs),
        "forced_pre": agg(lambda a: a["variants"]["J_forzado"]["pre"]),
        "forced_post": agg(lambda a: a["variants"]["J_forzado"]["post"]),
        "judge_s": mean([A[q]["variants"]["J_forzado"]["judge_s"] for q in qs if A[q]["variants"]["J_forzado"]["judge_fired"]]),
        "per_query": {q: {"pre_n": A[q]["variants"]["J_forzado"]["pre"]["n"], "pre_rel": A[q]["variants"]["J_forzado"]["pre"]["rel"],
                          "post_n": A[q]["variants"]["J_forzado"]["post"]["n"], "post_rel": A[q]["variants"]["J_forzado"]["post"]["rel"],
                          "R": A[q]["variants"]["full"]["R"], "fired_rule": A[q]["variants"]["full"]["judge_fired"],
                          "docs_pre": None} for q in qs},
    }
    S["search_R"] = {q: A[q]["variants"]["full"]["R"] for q in qs}
    S["search_pool"] = {"pool_rel_mean": mean([A[q]["pool_rel"] / A[q]["variants"]["full"]["R"] for q in qs]),
                        "t_candidates": mean([A[q]["t_candidates"] for q in qs])}

    def f2(m):
        p, x = m["P"] or 0.0, m["X"] or 0.0
        return 5 * p * x / (4 * p + x) if (p + x) > 0 else 0.0
    taus = [t for t in A[qs[0]]["tau"] if float(t) > 0]
    loo = []
    for out_q in qs:
        train = [q for q in qs if q != out_q]
        best = max(taus, key=lambda t: (mean([f2(A[q]["tau"][t]) for q in train]), -abs(float(t) - 0.4)))
        loo.append({"q": out_q, "tau": best, "f2": f2(A[out_q]["tau"][best]), "f2_040": f2(A[out_q]["tau"]["0.4"])})
    S["tau_loo"] = {"chosen": dict(sorted(defaultdict(int, {t: sum(l["tau"] == t for l in loo) for t in taus}).items())),
                    "f2_heldout": mean([l["f2"] for l in loo]), "f2_fixed_040": mean([l["f2_040"] for l in loo]),
                    "f2_all_by_tau": {t: mean([f2(A[q]["tau"][t]) for q in qs]) for t in A[qs[0]]["tau"]}}

# --- 4. auditoría IDF e ingesta ----------------------------------------------
S["idf"] = {k: v for k, v in json.loads((OUT / "idf_audit.json").read_text(encoding="utf-8")).items() if k != "incremental_bench"}
S["ingest"] = {k: v for k, v in json.loads((OUT / "ingest_regression.json").read_text(encoding="utf-8")).items() if k != "rows"}

(OUT / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps(S, ensure_ascii=False, indent=1, default=str))
