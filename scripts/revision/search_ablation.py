"""Precisión y exhaustividad de la evidencia en /api/search; barrido de tau, juez J
y ablaciones (pendientes del revisor §III-A, §V-B/C/G, §VI-B/C).

Definición operativa, por consulta q del conjunto de referencia:
  R(q)  = fragmentos del corpus que pertenecen al documento esperado y cuyas
          páginas se solapan con el rango esperado (mismo criterio de evaluate.py)
  E(q)  = lista final que devuelve /api/search
  Precision_E      = |E ∩ R| / |E|
  Exhaustividad(E) = |E ∩ R| / |R|
El re-ranking (K_s=500 por ranking, P=150) se calcula una sola vez por consulta
y luego se aplica una réplica de rag._keep_relevant con interruptores por
componente. La réplica se verifica contra la función de producción.

Uso: python scripts/revision/search_ablation.py
Salida: scripts/revision/out/search_ablation.json
"""
import json
import sys
import time

from common import CACHE, OUT, is_rel, load_golden, out_name

import rag  # noqa: E402

golden = [g for g in load_golden() if g["expect"] == "answer"]
if len(sys.argv) > 1:  # prueba rápida: solo las primeras n consultas, sin guardar
    golden = golden[:int(sys.argv[1])]
R = {g["id"]: 0 for g in golden}
with (CACHE / "corpus.jsonl").open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if rag._is_sumario(r["text"]):
            continue
        r["page_start"] = r["page"]
        for g in golden:
            if is_rel(r, g):
                R[g["id"]] += 1

judge_cache = {}


def judge(q, kept):
    key = (q, tuple(r["chunk_id"] for r in kept))
    if key not in judge_cache:
        t0 = time.perf_counter()
        judge_cache[key] = (rag._llm_relevant_indexes(q, kept), time.perf_counter() - t0)
    return judge_cache[key]


def keep(q, items, tau=rag.EXHAUSTIVE_REL_SCORE, ent=True, eps=True, J=getattr(rag, "JUDGE_MODE", "rule"), div=True, log=None):
    """Réplica de rag._keep_relevant con interruptores. J in {'rule','off','forced'}."""
    top = items[0]["score"] if items else 0
    thr = max(rag.EXHAUSTIVE_MIN_SCORE, tau * top)
    kept = [r for r in items if r["score"] >= thr]
    if ent:
        kept = rag._require_resolution_numbers(q, kept)
    docs = len({r["document"] for r in kept})
    fire = (J == "rule" and len(kept) > rag.LLM_FILTER_MIN and docs > 2) or (J == "forced" and len(kept) > rag.LLM_TRUSTED)
    if log is not None:
        log["pre_judge"] = list(kept)
        log["fired"] = fire
    if fire:
        rel, dt = judge(q, kept)
        if log is not None:
            log["judge_s"] = dt
        if rel is not None:
            trusted = [r for i, r in enumerate(kept) if i < rag.LLM_TRUSTED]
            judged = [r for i, r in enumerate(kept) if (i + 1) in rel]
            kept = trusted + [r for r in judged if r not in trusted]
    if log is not None:
        log["post_judge"] = list(kept)
    if eps:
        qt = rag._distinctive_tokens(q)
        if len(qt) >= rag.EXHAUSTIVE_MIN_DISTINCTIVE:
            kept = [r for r in kept if rag._distinctive_tokens(r["text"]) & qt]
    if div:
        if len({r["document"] for r in kept}) > 1:
            per, f2 = {}, []
            for r in kept:
                if per.get(r["document"], 0) >= rag.MAX_PER_DOC:
                    continue
                per[r["document"]] = per.get(r["document"], 0) + 1
                f2.append(r)
            kept = f2
    return kept


def metrics(E, g):
    rel = sum(is_rel(r, g) for r in E)
    return {"n": len(E), "rel": rel, "R": R[g["id"]],
            "P": rel / len(E) if E else None, "X": rel / R[g["id"]] if R[g["id"]] else None,
            "hit": rel > 0}


TAUS = [0.0, 0.30, 0.35, 0.40, 0.45, 0.50]
VARIANTS = {"full": {}, "-entidad": {"ent": False}, "-eps": {"eps": False},
            "-tau": {"tau": 0.0}, "-J": {"J": "off"}, "J_regla": {"J": "rule"}, "J_forzado": {"J": "forced"}}
res = {"R": R, "per_query": {}}
for g in golden:
    q = g["question"]
    t0 = time.perf_counter()
    items = rag._exhaustive_candidates(q, None)
    t_cand = time.perf_counter() - t0
    prod = rag._keep_relevant(q, items, rag.EXHAUSTIVE_MIN_SCORE, rag.MAX_PER_DOC)
    mine = keep(q, items)
    assert [r["chunk_id"] for r in prod] == [r["chunk_id"] for r in mine], f"réplica difiere en q{g['id']}"
    pq = {"t_candidates": t_cand, "pool": len(items), "pool_rel": sum(is_rel(r, g) for r in items),
          "variants": {}, "tau": {}}
    for name, kw in VARIANTS.items():
        log = {}
        E = keep(q, items, log=log, **kw)
        m = metrics(E, g)
        m["judge_fired"] = log["fired"]
        m["judge_s"] = log.get("judge_s", 0.0)
        if name == "J_forzado":
            m["pre"] = metrics(log["pre_judge"], g)
            m["post"] = metrics(log["post_judge"], g)
        pq["variants"][name] = m
    for tau in TAUS:
        pq["tau"][str(tau)] = metrics(keep(q, items, tau=tau), g)
    res["per_query"][g["id"]] = pq
    print(g["id"], {k: (v["n"], v["rel"], v["R"]) for k, v in pq["variants"].items()}, flush=True)

if len(sys.argv) == 1:
    (OUT / out_name("search_ablation.json")).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("FIN")
