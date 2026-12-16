"""R1.10: medición limpia de latencias por etapa de las cinco variantes de recuperación de e2e_bm25rag.py.

Las latencias de e2e_bm25rag.jsonl se tomaron con otros experimentos compartiendo CPU y GPU. Este script repite la
medición con la máquina dedicada: comprueba que no haya otros procesos de los experimentos en marcha, calienta los
modelos (bge-m3, qwen2.5:7b, cross-encoder) y mide, para las 15 consultas de referencia:
  - recuperación de cada variante (bm25, bm25_rr, dense, hybrid, full), REPS repeticiones (por defecto 3);
  - generación (rag.ask con la evidencia de la variante 'full', semilla 1, num_ctx 8192), 1 repetición.
Registra además la carga de CPU y de GPU al inicio. No modifica rag.py.
Uso (desde la raíz, sin otros experimentos corriendo):  python scripts/revision/latency_clean.py [reps]
Salida: scripts/revision/out/latency_clean.jsonl y latency_clean_summary.json
"""
import functools
import json
import os
import statistics as st
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, "ai")
from common import OUT, load_golden  # noqa: E402
import rag  # noqa: E402
import requests  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import SparseVector  # noqa: E402

assert rag.SPARSE_MODE == "bm25" and rag.COLLECTION == "registros_oficiales_v2", "usar el sistema corregido"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
VARIANTS = ["bm25", "bm25_rr", "dense", "hybrid", "full"]
rag.QdrantClient = functools.partial(QdrantClient, timeout=120)
client = QdrantClient(host="localhost", port=6333, timeout=120)

# 1) la máquina debe estar dedicada
ps = subprocess.run(["powershell", "-NoProfile", "-Command",
                     "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*scripts/revision/*' } "
                     "| Select-Object -ExpandProperty CommandLine"], capture_output=True, text=True).stdout
otros = [l for l in ps.splitlines() if l.strip() and "latency_clean" not in l and "powershell" not in l.lower()]
if otros and "--force" not in sys.argv:
    sys.exit("Hay otros experimentos en marcha; no se mide:\n" + "\n".join(otros))
try:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
except OSError:
    gpu = ""
env = {"gpu_at_start": gpu, "ollama": requests.get(f"{rag.OLLAMA_URL}/api/version", timeout=10).json().get("version"),
       "reps": REPS, "time": time.strftime("%Y-%m-%d %H:%M")}

_post = requests.post


def post(url, *a, **k):
    if url.endswith("/api/chat") and "json" in k:
        body = dict(k["json"])
        opts = dict(body.get("options") or {})
        opts["num_ctx"] = 8192
        opts.setdefault("seed", 1)
        body["options"] = opts
        k["json"] = body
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


_search = rag.search


def retrieve(q, variant):  # idéntico a e2e_bm25rag.retrieve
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
# 2) calentamiento (carga de modelos y cachés) fuera de la medición
for v in VARIANTS:
    retrieve(golden[0]["question"], v)
rag.ask(golden[0]["question"])

rows = []
with open(OUT / "latency_clean.jsonl", "w", encoding="utf-8") as out:
    for rep in range(1, REPS + 1):
        for it in golden:
            for v in VARIANTS:
                t0 = time.perf_counter()
                retrieve(it["question"], v)
                r = {"rep": rep, "id": it["id"], "variant": v, "stage": "retrieval", "seconds": time.perf_counter() - t0}
                rows.append(r)
                out.write(json.dumps(r) + "\n")
            print(f"rep {rep} q{it['id']}", flush=True)
    full_ctx = {it["id"]: retrieve(it["question"], "full") for it in golden}
    rag.search = lambda question, *a, **k: full_ctx[CUR["id"]]  # noqa: E731
    CUR = {}
    for it in golden:
        CUR["id"] = it["id"]
        t0 = time.perf_counter()
        rag.ask(it["question"])
        r = {"rep": 1, "id": it["id"], "variant": "all", "stage": "generation", "seconds": time.perf_counter() - t0}
        rows.append(r)
        out.write(json.dumps(r) + "\n")
        print(f"gen q{it['id']} {r['seconds']:.1f}s", flush=True)

summ = {"env": env}
for v in VARIANTS + ["all"]:
    s = [r["seconds"] for r in rows if r["variant"] == v]
    if s:
        summ[v] = {"mean": st.mean(s), "median": st.median(s), "p90": sorted(s)[int(0.9 * (len(s) - 1))], "n": len(s)}
json.dump(summ, open(OUT / "latency_clean_summary.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(summ, indent=1))
print("FIN")
