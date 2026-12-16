"""Tamaño de chunk: 200, 400 y 600 palabras sobre un subcorpus (Frontiers R2.02c).

Subcorpus: las 300 ediciones de scale_curve.py con semilla 1 (20 del piloto + 55 con respuesta + 225 distractores).
Son las mismas 72 consultas fijas. Para cada tamaño se re-trocea el texto ya extraído con el mismo procedimiento de
ai/ingest.py (empaquetado de oraciones, solapamiento de oraciones completas en proporción 1/6: 33, 67 y 100 palabras;
el OCR sale de la caché), se embebe con bge-m3 (num_ctx 8192, sin truncar) y se construye la rama BM25 con el avgdl
del propio subcorpus. 600 palabras reproduce la configuración de producción y sirve de control.

Métodos: BM25, denso, híbrido (RRF, top-64) y producción completa (filtro de entidad + cross-encoder, caché compartida
con scale_curve.py). Relevancia: mismo criterio de documento y páginas que el resto del artículo. Costo: chunks, tiempo
de embebido y latencia por etapa.

Uso (desde la raíz):  python scripts/revision/chunk_sizes.py
Salida: scripts/revision/out/chunk_sizes.jsonl (consultas), out/chunk_sizes_build.json (costo de indexado).
"""
import csv
import functools
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, "ai")
from common import CACHE, OUT, first_rel_rank, load_golden  # noqa: E402

import ingest  # noqa: E402
import rag  # noqa: E402
import requests  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import (Distance, FieldCondition, Filter, HnswConfigDiff, MatchAny, Modifier,  # noqa: E402
                                  PointStruct, SparseVector, SparseVectorParams, SparseIndexParams, VectorParams)
from textproc import bm25_doc_vector, load_vocab, tokenize  # noqa: E402

FULL = "registros_oficiales_v2"
SIZES = [(200, 33), (400, 67), (600, 100)]
N_DOCS, SEED = 300, 1
OUTF = OUT / "chunk_sizes.jsonl"
BUILDF = OUT / "chunk_sizes_build.json"
CEF = CACHE / "ce_scale.jsonl"
rag.QdrantClient = functools.partial(QdrantClient, timeout=180)
client = QdrantClient(host="localhost", port=6333, timeout=180)
vocab, _ = load_vocab(rag.VOCAB_PATH)

# ---- mismo subcorpus y mismas consultas que scale_curve.py (semilla 1, 300 ediciones) ---------------------
golden = [g for g in load_golden() if g["expect"] == "answer"]
for g in golden:
    g["set"], g["stratum"] = "golden", "golden"
synth = [s for s in json.loads((OUT / "synthetic_set.json").read_text(encoding="utf-8"))
         if s.get("usable", True) and s.get("question")]
for s in synth:
    s["set"] = "synthetic"
man = {r["documento"]: r for r in csv.DictReader(open("scripts/release/corpus_indexed.csv", encoding="utf-8"))}
all_docs = sorted(man)
pilot = sorted(d for d in all_docs if " - 2026-01-" in d)
synth_docs = sorted({s["doc"] for s in synth} - set(pilot))
answer_docs = sorted(random.Random(0).sample(synth_docs, 55))
core = pilot + answer_docs
others = [d for d in all_docs if d not in set(core)]
random.Random(SEED).shuffle(others)
docs = sorted(set(core) | set(others[: N_DOCS - len(core)]))
queries = golden + [s for s in synth if s["doc"] in set(core)]
print(f"ediciones {len(docs)}; consultas {len(queries)}", flush=True)


def embed(texts, batch=16):
    res = []
    for i in range(0, len(texts), batch):
        res.extend(_embed_batch(texts[i:i + batch]))
    return res


def _post_embed(inp):
    for k in range(5):
        try:
            return requests.post(f"{rag.OLLAMA_URL}/api/embed", timeout=900,
                                 json={"model": rag.EMBED_MODEL, "input": inp, "options": {"num_ctx": 8192}})
        except requests.exceptions.RequestException as e:
            print(f"  reintento embed {k + 1}: {e}", flush=True)
            time.sleep(30)
    raise RuntimeError("embed: sin respuesta tras 5 intentos")


def _embed_batch(inp):
    """Un 400 de Ollama en un lote se resuelve texto a texto; un texto que sigue fallando se registra y se
    embebe recortado (primeras 1500 palabras) o, si está vacío, como un espacio."""
    r = _post_embed(inp)
    if r.ok:
        return r.json()["embeddings"]
    print(f"  embed {r.status_code} en lote de {len(inp)}: {r.text[:200]}", flush=True)
    out = []
    for x in inp:
        r = _post_embed([x])
        if not r.ok:
            alt = " ".join(x.split()[:1500]) or " "
            print(f"  texto problemático ({len(x)} car., {len(x.split())} palabras): {r.text[:200]!r}; "
                  f"se embebe recortado", flush=True)
            with open(OUTF.with_name("chunk_sizes_embed_fallos.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"chars": len(x), "words": len(x.split()), "error": r.text[:500],
                                    "head": x[:300]}, ensure_ascii=False) + "\n")
            r = _post_embed([alt])
            r.raise_for_status()
        out.extend(r.json()["embeddings"])
    return out


# ---- texto por página (una vez) ---------------------------------------------------------------------------
pages_cache = CACHE / "pages_chunk_sizes.json"
if pages_cache.exists():
    PAGES = json.loads(pages_cache.read_text(encoding="utf-8"))
else:
    PAGES = {}
    for i, d in enumerate(docs, 1):
        m = man[d]
        PAGES[d] = ingest.extract_pages(str(Path(m["carpeta"]) / m["archivo"]))
        if i % 25 == 0:
            print(f"  extraídas {i}/{len(docs)}", flush=True)
    pages_cache.write_text(json.dumps(PAGES, ensure_ascii=False), encoding="utf-8")

# ---- control: con 600 palabras los chunks deben coincidir con los de producción ----------------------------
prod = {}
flt = Filter(must=[FieldCondition(key="document_name", match=MatchAny(any=docs))])
off = None
while True:
    pts, off = client.scroll(FULL, scroll_filter=flt, limit=1000, offset=off, with_payload=["text"], with_vectors=False)
    for p in pts:
        prod[p.payload["text"]] = 1
    if off is None:
        break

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

build = json.loads(BUILDF.read_text(encoding="utf-8")) if BUILDF.exists() else {}
done = set()
if OUTF.exists():
    for line in OUTF.open(encoding="utf-8"):
        r = json.loads(line)
        done.add(r["words"])


def as_item(p):
    pl = p.payload
    return {"document": pl["document_name"], "page": pl["page"], "page_start": pl["page"],
            "page_end": pl.get("page_end", pl["page"])}


with OUTF.open("a", encoding="utf-8") as out:
    for size, overlap in SIZES:
        if size in done:
            continue
        coll = f"chunks_w{size}"
        chunks = []
        for d in docs:
            for idx, ch in enumerate(ingest.chunk_document(PAGES[d], size=size, overlap=overlap)):
                pg = [s["page"] for s in ch]
                chunks.append({"document_name": d, "page": pg[0], "page_end": pg[-1], "chunk_index": idx,
                               "text": " ".join(s["text"] for s in ch)})
        toks = [tokenize(c["text"]) for c in chunks]
        avgdl = sum(map(len, toks)) / len(toks)
        t0 = time.perf_counter()
        vecs = embed([c["text"] for c in chunks])
        t_embed = time.perf_counter() - t0
        if client.collection_exists(coll):
            client.delete_collection(coll)
        client.create_collection(
            coll, vectors_config={"dense": VectorParams(size=1024, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams(index=SparseIndexParams(on_disk=True), modifier=Modifier.IDF)},
            hnsw_config=HnswConfigDiff(m=16, ef_construct=100), on_disk_payload=True)
        pts = []
        for c, t, v in zip(chunks, toks, vecs):
            idx, val = bm25_doc_vector(t, vocab, avgdl)
            pts.append(PointStruct(id=str(uuid4()), payload=c,
                                   vector={"dense": v, "sparse": SparseVector(indices=idx, values=val)}))
        for i in range(0, len(pts), 200):
            client.upsert(coll, pts[i:i + 200], wait=True)
        while client.get_collection(coll).status.value != "green":
            time.sleep(2)
        same = sum(c["text"] in prod for c in chunks)
        build[str(size)] = {"overlap": overlap, "chunks": len(chunks), "avgdl_tokens": avgdl,
                            "median_words": sorted(len(c["text"].split()) for c in chunks)[len(chunks) // 2],
                            "t_embed_s": t_embed, "identical_to_production": same}
        BUILDF.write_text(json.dumps(build, indent=1), encoding="utf-8")
        print(f"{size} palabras: {len(chunks)} chunks, embebido {t_embed:.0f}s, idénticos a producción {same}", flush=True)

        rag.COLLECTION = coll
        for item in queries:
            q = item["question"]
            rec = {"words": size, "id": item["id"], "set": item["set"], "stratum": item["stratum"], "rank": {}, "t": {}}
            for m, using in (("bm25", "sparse"), ("dense", "dense")):
                t1 = time.perf_counter()
                if using == "dense":
                    query = rag.embed(q)
                else:
                    ii, vv = rag.sparse_query(q)
                    query = SparseVector(indices=ii, values=vv)
                res = client.query_points(coll, query=query, using=using, limit=40, with_payload=True).points
                lst = [as_item(p) for p in res if not rag._is_sumario(p.payload["text"])][:10]
                rec["t"][m] = time.perf_counter() - t1
                rec["rank"][m] = first_rel_rank(lst, item)
            t1 = time.perf_counter()
            hyb = [p for p in rag.hybrid_search(q, candidate_k=rag.CANDIDATE_K, top_k=rag.CANDIDATE_K)
                   if not rag._is_sumario(p.payload["text"])]
            rec["t"]["hybrid"] = time.perf_counter() - t1
            rec["rank"]["hybrid"] = first_rel_rank([as_item(p) for p in hyb[:10]], item)
            rec["in_pool"] = first_rel_rank([as_item(p) for p in hyb], item)
            t1 = time.perf_counter()
            full = rag.search(q, top_k=rag.CANDIDATE_K, min_score=0.0)
            rec["t"]["full"] = time.perf_counter() - t1
            rec["rank"]["full"] = first_rel_rank(full[:10], item)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
        print(f"  ok {size}", flush=True)
rag.COLLECTION = FULL
print("FIN  (colecciones chunks_w* conservadas para la evaluación de respuestas)")
