"""Construye la colección corregida con rama dispersa BM25 (corrección §VI-D2/§VI-E).

Copia los vectores densos y el payload de la colección original y reemplaza el
vector disperso: en lugar de TF x IDF horneado al ingerir, se almacena solo el
componente de frecuencia de BM25,
    w(t, d) = tf (k1 + 1) / (tf + k1 (1 - b + b |d| / avgdl)),
y la IDF la aplica Qdrant en tiempo de consulta (Modifier.IDF, misma fórmula que
BM25: ln((N - n + 0.5) / (n + 0.5) + 1)), calculada sobre los fragmentos
almacenados. La IDF queda así siempre consistente con el índice, sin
estadísticas propias que mantener.

Uso: python ai/build_bm25_collection.py
"""
import json
import sys
import time
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    Modifier,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

sys.path.insert(0, str(Path(__file__).parent))
from textproc import bm25_doc_vector, load_vocab, save_bm25_params, tokenize  # noqa: E402

SRC = "registros_oficiales"
DST = "registros_oficiales_v2"
VOCAB_PATH = "ai/data/vocab.json"
BM25_PATH = "ai/data/bm25.json"
K1, B = 1.2, 0.75
BATCH = 128

client = QdrantClient(host="localhost", port=6333, timeout=300)
vocab, _ = load_vocab(VOCAB_PATH)

# 1. longitud media de los fragmentos (en tokens del tokenizador del sistema)
total, n, offset = 0, 0, None
while True:
    pts, offset = client.scroll(SRC, limit=1000, offset=offset, with_payload=["text"], with_vectors=False)
    for p in pts:
        total += len(tokenize(p.payload["text"]))
        n += 1
    if offset is None:
        break
avgdl = total / n
save_bm25_params(BM25_PATH, {"k1": K1, "b": B, "avgdl": avgdl, "n_chunks_at_build": n})
print(f"fragmentos: {n}, avgdl: {avgdl:.1f}", flush=True)

# 2. colección destino
if client.collection_exists(DST):
    client.delete_collection(DST)
client.create_collection(
    collection_name=DST,
    vectors_config={"dense": VectorParams(size=1024, distance=Distance.COSINE)},
    sparse_vectors_config={"sparse": SparseVectorParams(index=SparseIndexParams(on_disk=True), modifier=Modifier.IDF)},
    hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
)

# 3. copia con el nuevo vector disperso
t0, copied, missing, offset = time.time(), 0, 0, None
while True:
    pts, offset = client.scroll(SRC, limit=BATCH, offset=offset, with_payload=True, with_vectors=["dense"])
    batch = []
    for p in pts:
        idx, val = bm25_doc_vector(tokenize(p.payload["text"]), vocab, avgdl, K1, B)
        missing += 0 if idx else 1
        vec = {"dense": p.vector["dense"]}
        if idx:
            vec["sparse"] = SparseVector(indices=idx, values=val)
        batch.append(PointStruct(id=p.id, vector=vec, payload=p.payload))
    client.upsert(DST, points=batch, wait=True)
    copied += len(batch)
    if copied % 5120 < BATCH:
        print(f"copiados {copied}/{n} ({time.time() - t0:.0f}s)", flush=True)
    if offset is None:
        break
print(json.dumps({"copiados": copied, "sin_vector_disperso": missing, "segundos": round(time.time() - t0)}))
