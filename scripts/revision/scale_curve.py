"""Curva de escalabilidad en tamaños intermedios del corpus (Frontiers R1.12).

Diseño
- Consultas FIJAS en todos los tamaños: las 13 de referencia con respuesta, más las sintéticas cuyo documento de
  origen está en una muestra fija de 55 ediciones (semilla 0).
- Tamaños anidados: 75, 150, 300, 600 y 1162 ediciones. Cada subcorpus contiene siempre las 20 ediciones del piloto
  y las 55 con respuesta; el resto son distractores al azar, con 3 semillas de muestreo (anidados dentro de cada semilla).
- Cada subcorpus es una colección propia de Qdrant con los mismos vectores ya calculados (densos y BM25), copiados
  sin volver a embeber. Qdrant calcula la IDF de BM25 sobre cada colección, de modo que la IDF corresponde al
  subcorpus. La normalización por longitud usa el avgdl del corpus completo (horneado en los pesos al construir
  la colección); entre subconjuntos aleatorios la diferencia es mínima. El tamaño 1162 es la colección de producción.
- Métodos (sistema corregido): BM25, denso, híbrido (RRF, top-64) y producción completa (filtro de entidad +
  cross-encoder sobre el pool de 64). Los puntajes del cross-encoder se guardan en caché por (consulta, chunk):
  los subcorpus anidados comparten la mayoría de los chunks candidatos.
- Métricas: rango del primer chunk relevante (MRR@10, Recall@5) y latencia de cada etapa.

Uso (desde la raíz):  python scripts/revision/scale_curve.py
Salida: scripts/revision/out/scale_curve.jsonl (retoma), cache/ce_scale.jsonl, colecciones temporales borradas al final.
"""
import functools
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, "ai")
from common import CACHE, OUT, first_rel_rank, load_golden  # noqa: E402

import rag  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import (FieldCondition, Filter, HnswConfigDiff, MatchAny, PointStruct,  # noqa: E402
                                  SparseVector, SparseVectorParams, SparseIndexParams, VectorParams, Distance, Modifier)

assert rag.SPARSE_MODE == "bm25"
FULL = "registros_oficiales_v2"
SIZES = [75, 150, 300, 600, 1162]
SEEDS = [1, 2, 3]
N_ANSWER_DOCS = 55
OUTF = OUT / "scale_curve.jsonl"
CEF = CACHE / "ce_scale.jsonl"
rag.QdrantClient = functools.partial(QdrantClient, timeout=180)
import time as _time  # noqa: E402
_orig_post = rag.requests.post


def _post_retry(*a, **k):  # Ollama compartido con otros experimentos: más tiempo y reintentos
    k["timeout"] = max(k.get("timeout") or 0, 600)
    for i in range(5):
        try:
            return _orig_post(*a, **k)
        except rag.requests.exceptions.RequestException:
            if i == 4:
                raise
            _time.sleep(30)


rag.requests.post = _post_retry
client = QdrantClient(host="localhost", port=6333, timeout=180)

# ---- consultas y documentos -------------------------------------------------------------------------------
golden = [g for g in load_golden() if g["expect"] == "answer"]
for g in golden:
    g["set"], g["stratum"] = "golden", "golden"
synth = [s for s in json.loads((OUT / "synthetic_set.json").read_text(encoding="utf-8"))
         if s.get("usable", True) and s.get("question")]
for s in synth:
    s["set"] = "synthetic"

all_docs = set()
off = None
while True:
    pts, off = client.scroll(FULL, limit=2000, offset=off, with_payload=["document_name"], with_vectors=False)
    all_docs.update(p.payload["document_name"] for p in pts)
    if off is None:
        break
all_docs = sorted(all_docs)
pilot = sorted(d for d in all_docs if " - 2026-01-" in d)
assert len(pilot) == 20, len(pilot)
synth_docs = sorted({s["doc"] for s in synth} - set(pilot))
answer_docs = sorted(random.Random(0).sample(synth_docs, N_ANSWER_DOCS))
queries = golden + [s for s in synth if s["doc"] in set(answer_docs) | set(pilot)]
core = pilot + answer_docs
others = [d for d in all_docs if d not in set(core)]
print(f"ediciones {len(all_docs)}; núcleo {len(core)}; consultas {len(queries)} "
      f"({sum(q['set'] == 'golden' for q in queries)} de referencia)", flush=True)


def subset(size, seed):
    if size >= len(all_docs):
        return None
    rest = others[:]
    random.Random(seed).shuffle(rest)
    return set(core) | set(rest[: size - len(core)])   # anidados: prefijos de la misma permutación


# ---- caché del cross-encoder -----------------------------------------------------------------------------
ce_cache = {}
if CEF.exists():
    for line in CEF.open(encoding="utf-8"):
        k, v = json.loads(line)
        ce_cache[k] = v
_ce = rag._get_reranker()
cef = CEF.open("a", encoding="utf-8")


class CachedCE:
    def predict(self, pairs):
        keys = [hashlib.sha1((q + "\x00" + t).encode("utf-8")).hexdigest() for q, t in pairs]
        todo = [i for i, k in enumerate(keys) if k not in ce_cache]
        if todo:
            sc = _ce.predict([pairs[i] for i in todo])
            for i, s in zip(todo, sc):
                ce_cache[keys[i]] = float(s)
                cef.write(json.dumps([keys[i], float(s)]) + "\n")
            cef.flush()
        return [ce_cache[k] for k in keys]


rag._get_reranker = lambda: CachedCE()


# ---- colecciones -----------------------------------------------------------------------------------------
def build(name, docs):
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name, vectors_config={"dense": VectorParams(size=1024, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams(index=SparseIndexParams(on_disk=True), modifier=Modifier.IDF)},
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100), on_disk_payload=True)
    flt = Filter(must=[FieldCondition(key="document_name", match=MatchAny(any=sorted(docs)))])
    off, n = None, 0
    while True:
        pts, off = client.scroll(FULL, scroll_filter=flt, limit=500, offset=off, with_payload=True, with_vectors=True)
        if pts:
            client.upsert(name, [PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in pts], wait=True)
            n += len(pts)
        if off is None:
            break
    while client.get_collection(name).status.value != "green":
        time.sleep(2)
    return n


def single(coll, q, using, limit=10):
    if using == "dense":
        query = rag.embed(q)
    else:
        idx, val = rag.sparse_query(q)
        if not idx:
            return []
        query = SparseVector(indices=idx, values=val)
    pts = client.query_points(coll, query=query, using=using, limit=limit + 30, with_payload=True).points
    return [{"document": p.payload["document_name"], "page": p.payload["page"], "page_start": p.payload["page"],
             "page_end": p.payload.get("page_end", p.payload["page"])}
            for p in pts if not rag._is_sumario(p.payload["text"])][:limit]


done = set()
if OUTF.exists():
    for line in OUTF.open(encoding="utf-8"):
        r = json.loads(line)
        done.add((r["size"], r["seed"]))
    # una combinación (tamaño, semilla) solo cuenta como hecha si tiene todas sus consultas
    _cnt = {}
    for line in OUTF.open(encoding="utf-8"):
        r = json.loads(line)
        _cnt[(r["size"], r["seed"])] = _cnt.get((r["size"], r["seed"]), 0) + 1
    done = {k for k in done if _cnt[k] >= 72}

with OUTF.open("a", encoding="utf-8") as out:
    for seed in SEEDS:
        for size in SIZES:
            if (size, seed) in done or (size == 1162 and seed != SEEDS[0]):
                continue
            docs = subset(size, seed)
            coll = FULL if docs is None else f"scale_s{seed}_{size}"
            t0 = time.perf_counter()
            n_pts = build(coll, docs) if docs is not None else client.count(FULL).count
            t_build = time.perf_counter() - t0
            print(f"seed {seed} size {size}: {n_pts} chunks ({t_build:.0f}s)", flush=True)
            rag.COLLECTION = coll
            for item in queries:
                q = item["question"]
                rec = {"size": size, "seed": seed, "n_chunks": n_pts, "id": item["id"], "set": item["set"],
                       "stratum": item["stratum"], "rank": {}, "t": {}}
                for m, using in (("bm25", "sparse"), ("dense", "dense")):
                    t1 = time.perf_counter()
                    rec["rank"][m] = first_rel_rank(single(coll, q, using), item)
                    rec["t"][m] = time.perf_counter() - t1
                t1 = time.perf_counter()
                hyb = [p for p in rag.hybrid_search(q, candidate_k=rag.CANDIDATE_K, top_k=rag.CANDIDATE_K)
                       if not rag._is_sumario(p.payload["text"])]
                rec["t"]["hybrid"] = time.perf_counter() - t1
                hl = [{"document": p.payload["document_name"], "page": p.payload["page"], "page_start": p.payload["page"],
                       "page_end": p.payload.get("page_end", p.payload["page"])} for p in hyb]
                rec["rank"]["hybrid"] = first_rel_rank(hl[:10], item)
                rec["in_pool"] = first_rel_rank(hl, item)
                t1 = time.perf_counter()
                full = rag.search(q, top_k=rag.CANDIDATE_K, min_score=0.0)
                rec["t"]["full"] = time.perf_counter() - t1
                rec["rank"]["full"] = first_rel_rank(full[:10], item)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
            print(f"  ok seed {seed} size {size}", flush=True)
            if coll != FULL:
                client.delete_collection(coll)
rag.COLLECTION = FULL
print("FIN")
