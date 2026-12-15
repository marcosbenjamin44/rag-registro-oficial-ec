"""Barrido de K con repeticiones y latencia por etapa (pendientes del revisor, §V-E/§VI-F).

Ejecuta el pipeline de producción sin modificarlo (rag.search / rag.ask), solo
instrumentado con cronómetros por etapa: embedding de la consulta, prefetch
híbrido en Qdrant, re-ranking con cross-encoder y generación. Para cada
consulta del conjunto de referencia y cada K registra el rango y puntaje del
primer fragmento relevante, Recall@1/3/5, si el fragmento llega al contexto
del generador, la respuesta y la causa de error.

Uso: python scripts/revision/k_sweep_reps.py [reps] [desde_rep]
     python scripts/revision/k_sweep_reps.py remeasure REP:K:ID [...]
       (re-mide puntos anómalos; el registro nuevo sustituye al original en analyze.py)
Salida: scripts/revision/out/k_sweep_reps.jsonl
"""
import json
import sys
import time

from common import OUT, first_rel_rank, is_rel, load_golden, out_name

import rag  # noqa: E402
import requests  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

KS = [64, 128, 256, 512]
REMEASURE = [tuple(int(x) for x in a.split(":")) for a in sys.argv[2:]] if sys.argv[1:2] == ["remeasure"] else []
REPS = 1 if REMEASURE else (int(sys.argv[1]) if len(sys.argv) > 1 else 3)
FROM_REP = int(sys.argv[2]) if len(sys.argv) > 2 and not REMEASURE else 1  # retomar desde esta repetición
OUTF = OUT / out_name("k_sweep_reps.jsonl")
ABST = ["no se encontró información", "no se encuentra información", "no hay información",
        "evidencia suficiente", "no puedo responder", "no tengo información"]

T = {}


def timed(name, fn):
    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] = T.get(name, 0.0) + time.perf_counter() - t0
            T["n_" + name] = T.get("n_" + name, 0) + 1
    return w


rag.embed = timed("embed", rag.embed)
QdrantClient.query_points = timed("prefetch", QdrantClient.query_points)
rag.rerank_results = timed("rerank", rag.rerank_results)
_post = requests.post


def post(url, *a, **k):
    if url.endswith("/api/chat"):
        return timed("gen", _post)(url, *a, **k)
    return _post(url, *a, **k)


requests.post = post
_search = rag.search

golden = load_golden()
rag._get_reranker()
_search(golden[0]["question"])  # calentamiento (carga de modelos), no se registra

with OUTF.open("a", encoding="utf-8") as out:
    hecho = set()
    if OUTF.exists() and not REMEASURE:  # retomar: no repetir mediciones ya registradas
        for line in OUTF.open(encoding="utf-8"):
            r = json.loads(line)
            if not r.get("remeasure"):
                hecho.add((r["rep"], r["K"], r["id"]))
    plan = ([(rep, K, it) for rep, K, i in REMEASURE for it in golden if it["id"] == i] if REMEASURE else
            [(rep, K, it) for rep in range(FROM_REP, REPS + 1) for K in KS for it in golden
             if (rep, K, it["id"]) not in hecho])
    for rep, K, item in plan:
            rag.CANDIDATE_K = K
            if True:
                q = item["question"]
                T.clear()
                t0 = time.perf_counter()
                full = _search(q, top_k=K, min_score=0.0)
                t_ret = time.perf_counter() - t0
                prod = [r for r in full[:rag.TOP_K] if r["score"] >= rag.MIN_SCORE]
                rag.search = lambda *a, **k: [dict(r) for r in prod]
                t1 = time.perf_counter()
                res = rag.ask(q)
                t_ask = time.perf_counter() - t1
                rag.search = _search
                by_id = {r["chunk_id"]: r for r in full}
                ctx = [by_id[s["chunk_id"]] for s in res["sources"] if s["chunk_id"] in by_id]
                rec = {"rep": rep, "K": K, "id": item["id"], "expect": item["expect"],
                       "t_retrieval": t_ret, "t_embed": T.get("embed", 0), "t_prefetch": T.get("prefetch", 0),
                       "t_rerank": T.get("rerank", 0), "t_gen": T.get("gen", 0), "n_gen_calls": T.get("n_gen", 0),
                       "t_ask_total": t_ask, "pool": len(full),
                       "top1_score": full[0]["score"] if full else None,
                       "n_prod": len(prod), "n_ctx": len(ctx),
                       "answer": res["answer"][:600], "has_evidence": res["hasEvidence"]}
                ans = res["answer"].lower()
                if item["expect"] == "answer":
                    rk = first_rel_rank(full, item)
                    rec.update({
                        "rel_rank": rk,
                        "rel_score": full[rk - 1]["score"] if rk else None,
                        "hit1": bool(rk and rk <= 1 and full[rk - 1]["score"] >= rag.MIN_SCORE),
                        "hit3": any(is_rel(r, item) for r in prod[:3]),
                        "hit5": any(is_rel(r, item) for r in prod[:5]),
                        "in_ctx": any(is_rel(r, item) for r in ctx),
                        "ctx_rel": sum(is_rel(r, item) for r in ctx),
                        "missing_kw": [k for k in item["keywords"] if k.lower() not in ans],
                    })
                    rec["answer_ok"] = (res["hasEvidence"] and not res["answer"].startswith("No se encontró")
                                        and not rec["missing_kw"])
                    rec["abstained"] = not res["hasEvidence"]
                else:
                    rec["answer_ok"] = (not res["hasEvidence"]) or any(p in ans for p in ABST)
                    rec["abstained"] = rec["answer_ok"]
                if REMEASURE:
                    rec.update({"remeasure": True, "orig_rep": rep})
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(f"rep{rep} K={K} q{item['id']} ret={t_ret:.1f}s gen={T.get('gen', 0):.1f}s "
                      f"rank={rec.get('rel_rank')} ok={rec['answer_ok']}", flush=True)
print("FIN")
