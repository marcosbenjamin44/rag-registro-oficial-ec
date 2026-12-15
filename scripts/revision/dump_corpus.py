"""Vuelca la colección de Qdrant (payload + vector disperso) a un JSONL local.

Uso: python scripts/revision/dump_corpus.py
Salida: scripts/revision/cache/corpus.jsonl (una línea por fragmento)
"""
import json
from pathlib import Path

from qdrant_client import QdrantClient

OUT = Path(__file__).parent / "cache" / "corpus.jsonl"
client = QdrantClient(host="localhost", port=6333, timeout=120)

n = 0
offset = None
with OUT.open("w", encoding="utf-8") as f:
    while True:
        pts, offset = client.scroll(
            "registros_oficiales", limit=500, offset=offset,
            with_payload=True, with_vectors=["sparse"],
        )
        for p in pts:
            sv = p.vector.get("sparse") if p.vector else None
            pl = p.payload
            f.write(json.dumps({
                "id": str(p.id),
                "document_id": pl.get("document_id"),
                "document": pl.get("document_name"),
                "page": pl.get("page"),
                "page_end": pl.get("page_end", pl.get("page")),
                "chunk_index": pl.get("chunk_index"),
                "source_path": pl.get("source_path"),
                "created_at": pl.get("created_at"),
                "text": pl.get("text"),
                "sp_idx": list(sv.indices) if sv else [],
                "sp_val": list(sv.values) if sv else [],
            }, ensure_ascii=False) + "\n")
            n += 1
        if offset is None:
            break
print("fragmentos volcados:", n)
