"""Comparación de punta a punta: RAG convencional con BM25 frente al sistema corregido (Frontiers R1.10).

Todas las variantes usan la MISMA generación: rag.ask() con el mismo prompt, qwen2.5:7b, T=0.1, num_ctx 8192,
semillas 1-5 por repetición, mismas reglas de cita y verificación, y el mismo tope de contexto (ASK_CAP = 3 chunks
tras _boost_context). Solo cambia la lista de evidencia que devuelve la búsqueda:

  bm25      rama BM25 de la colección corregida (Qdrant, IDF en consulta), top-5
  bm25_rr   BM25 top-64 -> cross-encoder de producción -> top-5
  dense     bge-m3 solo, top-5
  hybrid    RRF denso + BM25, top-5, sin re-ranking
  full      sistema corregido completo (rag.search: híbrido, filtro de entidad, cross-encoder, MIN_SCORE)

Las variantes sin puntaje calibrado reciben score = 1 en todos sus chunks, de modo que el filtro relativo de ask()
(score >= 0,5 x máximo) no recorta su contexto: entregan siempre 3 chunks al generador. Todas excluyen sumarios.
rag.py no se modifica.

Uso (desde la raíz):  python scripts/revision/e2e_bm25rag.py [reps]     (por defecto 5)
Salida: scripts/revision/out/e2e_bm25rag.jsonl (retoma si se interrumpe)
"""
import functools
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, "ai")
from common import OUT, first_rel_rank, is_rel, load_golden  # noqa: E402

import rag  # noqa: E402
import requests  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import SparseVector  # noqa: E402

assert rag.SPARSE_MODE == "bm25" and rag.COLLECTION == "registros_oficiales_v2", "usar el sistema corregido"
rag.QdrantClient = functools.partial(QdrantClient, timeout=120)
client = QdrantClient(host="localhost", port=6333, timeout=120)

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
CTX = 8192
VARIANTS = ["bm25", "bm25_rr", "dense", "hybrid", "full"]
OUTF = OUT / "e2e_bm25rag.jsonl"
ABST = ["no se encontró información", "no se encuentra información", "no hay información",
        "evidencia suficiente", "no puedo responder", "no tengo información"]

STATE = {"seed": None, "calls": 0}
_post = requests.post


def post(url, *a, **k):
    if url.endswith("/api/chat") and "json" in k:
        body = dict(k["json"])
        opts = dict(body.get("options") or {})
        opts["num_ctx"] = CTX
        opts.setdefault("seed", STATE["seed"])
        body["options"] = opts
        k["json"] = body
        STATE["calls"] += 1
    return _post(url, *a, **k)


requests.post = post


def as_dict(p, score=1.0):
    pl = p.payload
    return {"chunk_id": p.id, "text": pl["text"], "document": pl["document_name"], "page": pl["page"],
            "page_start": pl["page"], "page_end": pl.get("page_end", pl["page"]), "score": score}


def single(q, using, limit):
    if using == "dense":
        query = rag.embed(q)
    else:
        idx, val = rag.sparse_query(q)
        if not idx:
            return []
        query = SparseVector(indices=idx, values=val)
    pts = client.query_points(rag.COLLECTION, query=query, using=using, limit=limit + 40, with_payload=True).points
    return [p for p in pts if not rag._is_sumario(p.payload["text"])][:limit]


def retrieve(q, variant):
    if variant == "bm25":
        return [as_dict(p) for p in single(q, "sparse", rag.TOP_K)]
    if variant == "dense":
        return [as_dict(p) for p in single(q, "dense", rag.TOP_K)]
    if variant == "hybrid":
        pts = [p for p in rag.hybrid_search(q, candidate_k=rag.CANDIDATE_K, top_k=rag.CANDIDATE_K)
               if not rag._is_sumario(p.payload["text"])]
        return [as_dict(p) for p in pts[:rag.TOP_K]]
    if variant == "bm25_rr":
        pool = single(q, "sparse", rag.CANDIDATE_K)
        return [as_dict(p, 1.0) for p, _ in rag.rerank_results(pool, q, top_k=rag.TOP_K)]
    full = _search(q, top_k=rag.CANDIDATE_K, min_score=0.0)
    return [r for r in full[:rag.TOP_K] if r["score"] >= rag.MIN_SCORE]


golden = load_golden()
_search = rag.search
retr = {}
for it in golden:
    for v in VARIANTS:
        t0 = time.perf_counter()
        lst = retrieve(it["question"], v)
        retr[(v, it["id"])] = (lst, time.perf_counter() - t0)
    print("retrieval q%s" % it["id"], {v: round(retr[(v, it["id"])][1], 1) for v in VARIANTS}, flush=True)

done = set()
if OUTF.exists():
    for line in OUTF.open(encoding="utf-8"):
        r = json.loads(line)
        done.add((r["variant"], r["rep"], r["id"]))

with OUTF.open("a", encoding="utf-8") as out:
    for rep in range(1, REPS + 1):
        for v in VARIANTS:
            for item in golden:
                if (v, rep, item["id"]) in done:
                    continue
                lst, t_ret = retr[(v, item["id"])]
                rag.search = lambda *a, _l=lst, **k: [dict(r) for r in _l]
                STATE.update(seed=rep, calls=0)
                t1 = time.perf_counter()
                res = rag.ask(item["question"])
                t_ask = time.perf_counter() - t1
                rag.search = _search
                ids = {s["chunk_id"] for s in res["sources"]}
                ctxr = [r for r in lst if r["chunk_id"] in ids]
                ans = res["answer"].lower()
                rec = {"variant": v, "rep": rep, "seed": rep, "id": item["id"], "expect": item["expect"],
                       "n_retrieved": len(lst), "t_retrieval": t_ret, "t_ask": t_ask, "n_gen_calls": STATE["calls"],
                       "answer": res["answer"], "sources": [{k: s.get(k) for k in ("chunk_id", "document", "page", "score", "fragment")} for s in res["sources"]], "has_evidence": res["hasEvidence"],
                       "n_sources": len(res["sources"])}
                if item["expect"] == "answer":
                    rec.update({"rel_rank": first_rel_rank(lst, item), "in_ctx": any(is_rel(r, item) for r in ctxr),
                                "missing_kw": [k for k in item["keywords"] if k.lower() not in ans],
                                "kw_recall": sum(k.lower() in ans for k in item["keywords"]) / len(item["keywords"])})
                    rec["answer_ok"] = (res["hasEvidence"] and not res["answer"].startswith("No se encontró")
                                        and not rec["missing_kw"])
                    rec["abstained"] = not res["hasEvidence"]
                else:
                    rec["answer_ok"] = (not res["hasEvidence"]) or any(p in ans for p in ABST)
                    rec["abstained"] = rec["answer_ok"]
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{v} rep{rep} q{item['id']} ok={rec['answer_ok']} abst={rec['abstained']} "
                      f"rank={rec.get('rel_rank')} {t_ask:.0f}s", flush=True)
print("FIN")
