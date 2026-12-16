"""G.03 / R2.02b: re-embebe con la ventana completa los chunks que Ollama truncó a 2048 tokens al indexar.

Al indexar, /api/embed se llamó sin num_ctx y Ollama truncó la entrada de bge-m3 a 2048 tokens: 350 de los 58 864
chunks la superan (out/bge_m3_lengths.json). Desde el 15/12/2026 rag.py e ingest.py pasan num_ctx = 8192. Este
script corrige el índice ya construido:
  1. tokeniza todos los chunks (scripts/revision/cache/corpus.jsonl) con el tokenizador de BAAI/bge-m3 y selecciona
     los que superan 2048 tokens (los 2 que superan 8192 siguen truncados, ahora a 8192);
  2. guarda los vectores densos actuales de esos puntos en out/reembed_backup_<colección>.json (para revertir);
  3. los re-embebe con num_ctx 8192 y actualiza solo el vector denso ("dense") en la colección;
  4. comprueba que el vector guardado coincide con el recién calculado.
Por defecto solo informa (dry run). Con --apply modifica la colección. Con --revert restaura la copia.
Uso (desde la raíz, SIN experimentos que lean la colección en marcha):
  python scripts/revision/reembed_long_chunks.py [--collection registros_oficiales_v2] [--apply | --revert]
La colección original (registros_oficiales, TF-IDF) se deja como está: representa el sistema enviado.
"""
import json
import sys
from pathlib import Path

import numpy as np
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import PointVectors

OUT = Path("scripts/revision/out")
CORPUS = Path("scripts/revision/cache/corpus.jsonl")
COLL = sys.argv[sys.argv.index("--collection") + 1] if "--collection" in sys.argv else "registros_oficiales_v2"
BACKUP = OUT / f"reembed_backup_{COLL}.json"
LIMIT, CTX = 2048, 8192
client = QdrantClient(host="localhost", port=6333, timeout=300)

if "--revert" in sys.argv:
    bk = json.load(open(BACKUP, encoding="utf-8"))
    for i in range(0, len(bk), 32):
        client.update_vectors(COLL, points=[PointVectors(id=b["id"], vector={"dense": b["dense"]}) for b in bk[i:i + 32]])
    print(f"Restaurados {len(bk)} vectores desde {BACKUP}")
    sys.exit()

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
long_ids, texts = [], {}
for line in open(CORPUS, encoding="utf-8"):
    c = json.loads(line)
    n = len(tok(c["text"], add_special_tokens=True)["input_ids"])
    if n > LIMIT:
        long_ids.append((c["id"], n))
        texts[c["id"]] = c["text"]
print(f"Chunks > {LIMIT} tokens: {len(long_ids)} (> {CTX}: {sum(n > CTX for _, n in long_ids)})")
if "--apply" not in sys.argv:
    print("Dry run: no se modificó nada. Use --apply.")
    sys.exit()

ids = [i for i, _ in long_ids]
old = {}
for i in range(0, len(ids), 64):
    for p in client.retrieve(COLL, ids=ids[i:i + 64], with_vectors=["dense"]):
        old[str(p.id)] = p.vector["dense"]
missing = set(ids) - set(old)
if missing:
    sys.exit(f"{len(missing)} ids no están en {COLL}; no se modifica nada.")
if not BACKUP.exists():   # no sobrescribir una copia anterior: es la del índice original
    json.dump([{"id": i, "dense": old[i]} for i in ids], open(BACKUP, "w", encoding="utf-8"))
    print(f"Copia de los vectores actuales en {BACKUP}")

new, cos = {}, []
for k in range(0, len(ids), 8):
    batch = ids[k:k + 8]
    r = requests.post("http://localhost:11434/api/embed", timeout=900,
                      json={"model": "bge-m3", "input": [texts[i] for i in batch], "options": {"num_ctx": CTX}})
    r.raise_for_status()
    for i, v in zip(batch, r.json()["embeddings"]):
        new[i] = v
        a, b = np.array(old[i]), np.array(v)
        cos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    print(f"  {min(k + 8, len(ids))}/{len(ids)}", flush=True)
for k in range(0, len(ids), 32):
    client.update_vectors(COLL, points=[PointVectors(id=i, vector={"dense": new[i]}) for i in ids[k:k + 32]])
check = client.retrieve(COLL, ids=ids[:20], with_vectors=["dense"])
ok = all(np.allclose(np.array(p.vector["dense"]), np.array(new[str(p.id)]) / np.linalg.norm(new[str(p.id)]), atol=1e-4)
         or np.allclose(np.array(p.vector["dense"]), np.array(new[str(p.id)]), atol=1e-4) for p in check)
summ = {"collection": COLL, "n": len(ids), "gt_ctx": sum(n > CTX for _, n in long_ids),
        "cos_old_new": {"min": min(cos), "median": float(np.median(cos)), "mean": float(np.mean(cos))},
        "verified_first_20": bool(ok)}
json.dump(summ, open(OUT / f"reembed_{COLL}.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(summ, indent=1))
