"""Líneas base y ablaciones de recuperación (pendiente del revisor §V-G).

Para cada consulta (conjunto de referencia + conjunto sintético ampliado) se
calcula el rango del primer fragmento relevante bajo:
  bm25          BM25 (k1=1.2, b=0.75) en memoria sobre los 58 864 fragmentos,
                con el mismo tokenizador del sistema
  sparse        índice disperso del sistema (TF x IDF, Qdrant), solo
  dense         bge-m3 (Qdrant HNSW), solo
  hybrid        RRF denso+disperso, K=128, sin re-ranking
  mini / mini-E  híbrido + cross-encoder de producción, sin / con filtro de entidad
  bge  / bge-E   híbrido + bge-reranker-v2-m3, sin / con filtro de entidad
Todas las variantes excluyen fragmentos de sumario, como el pipeline. Las
métricas se calculan sobre el ranking, antes de cualquier umbral.

Para limitar la memoria se ejecuta en dos procesos separados:
  python scripts/revision/baselines.py lexico   -> out/baselines_lex.jsonl
  python scripts/revision/baselines.py rerank   -> out/baselines_rr.jsonl
(analyze.py une ambos archivos por consulta). Cada modo retoma donde quedó.
"""
import json
import math
import os
import re
import sys
import time
from array import array
from collections import Counter, defaultdict

from common import CACHE, OUT, first_rel_rank, load_golden, out_name

import rag  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import SparseVector  # noqa: E402
from textproc import load_vocab, tokenize, tokens_to_sparse  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "lexico"
assert MODE in ("lexico", "rerank"), MODE
K = 128
DEPTH = 10
OUTF = OUT / out_name("baselines_lex.jsonl" if MODE == "lexico" else "baselines_rr.jsonl")

# SYNTH_SET permite evaluar otra versión del conjunto ampliado (p. ej. synthetic_paraphrased.json,
# revisión Frontiers R2.03b); en ese caso se omite el conjunto de referencia y se usan solo las filas utilizables.
SYNTH_SET = os.environ.get("SYNTH_SET", "synthetic_set.json")
golden = [g for g in load_golden() if g["expect"] == "answer"] if SYNTH_SET == "synthetic_set.json" else []
for g in golden:
    g["set"], g["stratum"] = "golden", "golden"
synth = [s for s in json.loads((OUT / SYNTH_SET).read_text(encoding="utf-8")) if s.get("usable", True) and s.get("question")]
for s in synth:
    s["set"] = "synthetic"
queries = golden + synth

done = set()
if OUTF.exists():
    for line in OUTF.open(encoding="utf-8"):
        done.add(str(json.loads(line)["id"]))

client = QdrantClient(host="localhost", port=6333, timeout=120)


def chunk(p):
    pl = p.payload
    return {"chunk_id": str(p.id), "text": pl["text"], "document": pl["document_name"],
            "page": pl["page"], "page_start": pl["page"], "page_end": pl.get("page_end", pl["page"])}


def hybrid_pool(q):
    return [chunk(p) for p in rag.hybrid_search(q, candidate_k=K, top_k=K) if not rag._is_sumario(p.payload["text"])]


if MODE == "lexico":
    # --- BM25 en memoria, con listas de postings compactas ---------------------
    meta, postings, dl = [], {}, array("I")
    with (CACHE / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if rag._is_sumario(r["text"]):
                continue
            i = len(meta)
            meta.append((r["document"], r["page"], r["page_end"]))
            tf = Counter(tokenize(r["text"]))
            dl.append(sum(tf.values()))
            for t, c in tf.items():
                pl = postings.get(t)
                if pl is None:
                    pl = postings[t] = (array("I"), array("H"))
                pl[0].append(i)
                pl[1].append(min(c, 65535))
    N = len(meta)
    avgdl = sum(dl) / N
    print("BM25 indexado:", N, "fragmentos", flush=True)

    def bm25(q, k1=1.2, b=0.75):
        sc = defaultdict(float)
        for t in set(tokenize(q)):
            p = postings.get(t)
            if not p:
                continue
            n = len(p[0])
            idf = math.log(1 + (N - n + 0.5) / (n + 0.5))
            for i, c in zip(p[0], p[1]):
                sc[i] += idf * c * (k1 + 1) / (c + k1 * (1 - b + b * dl[i] / avgdl))
        top = sorted(sc.items(), key=lambda x: -x[1])[:DEPTH]
        return [{"document": meta[i][0], "page": meta[i][1], "page_start": meta[i][1], "page_end": meta[i][2]}
                for i, _ in top]

    vocab, idf = load_vocab(rag.VOCAB_PATH)

    def qdrant(query, using):
        pts = client.query_points(rag.COLLECTION, query=query, using=using, limit=40, with_payload=True).points
        return [chunk(p) for p in pts if not rag._is_sumario(p.payload["text"])][:DEPTH]
else:
    from sentence_transformers import CrossEncoder

    mini = rag._get_reranker()
    # BASELINES_BGE=0 omite bge-reranker-v2-m3 (~5 min/consulta en CPU)
    bge = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512) if os.environ.get("BASELINES_BGE", "1") == "1" else None


def ranked(pool, scores):
    return [p for p, _ in sorted(zip(pool, scores), key=lambda x: -x[1])]


def entity_keep(pool, q):
    nums = rag._resolution_numbers(q)
    if not nums:
        return None
    w = [p for p in pool if any(re.search(r"\b%d\b" % n, p["text"]) for n in nums)]
    return {p["chunk_id"] for p in (w or pool)}


with OUTF.open("a", encoding="utf-8") as out:
    for item in queries:
        if str(item["id"]) in done:
            continue
        q = item["question"]
        rec = {"id": item["id"], "set": item["set"], "stratum": item["stratum"],
               "has_entity": bool(rag._resolution_numbers(q))}
        lists, times = {}, {}
        hyb = hybrid_pool(q)
        if MODE == "lexico":
            t0 = time.perf_counter(); lists["bm25"] = bm25(q); times["bm25"] = time.perf_counter() - t0
            idx, val = tokens_to_sparse(tokenize(q), vocab, idf)
            lists["dense"] = qdrant(rag.embed(q), "dense")
            lists["sparse"] = qdrant(SparseVector(indices=idx, values=val), "sparse") if idx else []
            lists["hybrid"] = hyb[:DEPTH]
            rec["in_pool"] = first_rel_rank(hyb, item)
        else:
            pairs = [[q, p["text"]] for p in hyb]
            t0 = time.perf_counter(); s_mini = list(mini.predict(pairs)) if pairs else []; times["mini"] = time.perf_counter() - t0
            if bge is not None:
                t0 = time.perf_counter(); s_bge = list(bge.predict(pairs)) if pairs else []; times["bge"] = time.perf_counter() - t0
            lists["mini"] = ranked(hyb, s_mini)
            if bge is not None:
                lists["bge"] = ranked(hyb, s_bge)
            lists["hybrid"] = hyb[:DEPTH]
            rec["in_pool"] = first_rel_rank(hyb, item)
            keep = entity_keep(hyb, q)
            for m in [x for x in ("mini", "bge") if x in lists]:
                lists[m + "-E"] = lists[m] if keep is None else [p for p in lists[m] if p["chunk_id"] in keep]
        rec["rank"] = {k: first_rel_rank(v[:DEPTH], item) for k, v in lists.items()}
        rec["times"] = times
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        print(MODE, item["id"], rec["rank"], {k: round(v, 1) for k, v in times.items()}, flush=True)
print("FIN")
