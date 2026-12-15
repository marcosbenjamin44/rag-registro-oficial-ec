"""Comprobación rápida: ranking de la rama dispersa sola (antes / después) en el conjunto de referencia.

Uso: RAG_SPARSE_MODE=bm25|tfidf python scripts/revision/check_sparse.py
"""
from common import first_rel_rank, load_golden

import rag  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import SparseVector  # noqa: E402

client = QdrantClient(host="localhost", port=6333)
ranks = []
for g in [x for x in load_golden() if x["expect"] == "answer"]:
    idx, val = rag.sparse_query(g["question"])
    pts = client.query_points(rag.COLLECTION, query=SparseVector(indices=idx, values=val), using="sparse",
                              limit=40, with_payload=True).points
    res = [{"document": p.payload["document_name"], "page": p.payload["page"], "page_start": p.payload["page"],
            "page_end": p.payload.get("page_end", p.payload["page"])}
           for p in pts if not rag._is_sumario(p.payload["text"])][:10]
    ranks.append(first_rel_rank(res, g))
mrr = sum(1 / r for r in ranks if r) / len(ranks)
print(rag.SPARSE_MODE, rag.COLLECTION, "rangos", ranks, "R@5", sum(1 for r in ranks if r and r <= 5), "/", len(ranks), "MRR %.3f" % mrr)
