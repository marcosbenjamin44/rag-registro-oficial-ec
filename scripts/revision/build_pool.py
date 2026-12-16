"""R1.07 / R2.03d: pool de relevancia por chunk (método TREC) para el conjunto de prueba nuevo.

Paso 1, "run" (requiere Qdrant, Ollama y el cross-encoder): recupera los 10 primeros chunks de cada consulta con
varias variantes y los acumula en out/pool_runs.jsonl (retoma por consulta y variante). Las variantes dependen
del sistema activo por variables de entorno, así que se ejecuta dos veces:
  python scripts/revision/build_pool.py run <consultas.json>                       # sistema corregido (BM25)
  RAG_SPARSE_MODE=tfidf RAG_JUDGE=rule python scripts/revision/build_pool.py run <consultas.json>   # original
  Variantes con el corregido: bm25, dense, hybrid, full (rag.search); con el original: hybrid_tfidf, full_original.
Paso 2, "sheet": une las listas por consulta y escribe anotacion/pool_relevancia.xlsx: una hoja por anotador
(A1, A2), una fila por (consulta, chunk) con el texto completo del chunk, en orden aleatorio por consulta
(semilla 2026) y sin indicar el sistema; columna "Grado" con lista 0/1/2 (GUIA_ANOTACION.md §3). La clave
(qué variantes y en qué posición recuperaron cada chunk) va en anotacion/pool_relevancia_CLAVE.csv.
<consultas.json>: lista de {"id", "question"} (p. ej. ai/eval/test_set.json una vez congelado).
Opciones de prueba: --limit N (primeras N consultas), --variants a,b
"""
import csv
import functools
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
OUT = Path("scripts/revision/out")
RUNS = OUT / "pool_runs.jsonl"
DEST = Path("anotacion/pool_relevancia.xlsx")
KEY = Path("anotacion/pool_relevancia_CLAVE.csv")
DEPTH = 10


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def run(qfile):
    sys.path.insert(0, "ai")
    import rag
    from qdrant_client import QdrantClient
    from qdrant_client.models import SparseVector

    rag.QdrantClient = functools.partial(QdrantClient, timeout=180)
    client = QdrantClient(host="localhost", port=6333, timeout=180)
    corrected = rag.SPARSE_MODE == "bm25"
    allv = ["bm25", "dense", "hybrid", "full"] if corrected else ["hybrid_tfidf", "full_original"]
    variants = arg("--variants", ",".join(allv)).split(",")
    assert set(variants) <= set(allv), f"variantes válidas con este sistema: {allv}"

    def single(q, using):
        query = rag.embed(q) if using == "dense" else None
        if using != "dense":
            idx, val = rag.sparse_query(q)
            if not idx:
                return []
            query = SparseVector(indices=idx, values=val)
        pts = client.query_points(rag.COLLECTION, query=query, using=using, limit=DEPTH + 40,
                                  with_payload=True).points
        return [p.id for p in pts if not rag._is_sumario(p.payload["text"])][:DEPTH]

    def retrieve(q, v):
        if v == "bm25":
            return single(q, "sparse")
        if v == "dense":
            return single(q, "dense")
        if v in ("hybrid", "hybrid_tfidf"):
            pts = rag.hybrid_search(q, candidate_k=rag.CANDIDATE_K, top_k=rag.CANDIDATE_K)
            return [p.id for p in pts if not rag._is_sumario(p.payload["text"])][:DEPTH]
        res = rag.search(q, top_k=rag.CANDIDATE_K, min_score=0.0)   # full / full_original: sin umbral
        return [r["chunk_id"] for r in res][:DEPTH]

    queries = json.load(open(qfile, encoding="utf-8"))
    if arg("--limit"):
        queries = queries[:int(arg("--limit"))]
    done = set()
    if RUNS.exists():
        for line in RUNS.open(encoding="utf-8"):
            r = json.loads(line)
            done.add((str(r["id"]), r["variant"]))
    with RUNS.open("a", encoding="utf-8") as out:
        for q in queries:
            for v in variants:
                if (str(q["id"]), v) in done:
                    continue
                t0 = time.perf_counter()
                ids = retrieve(q["question"], v)
                out.write(json.dumps({"id": q["id"], "variant": v, "collection": rag.COLLECTION,
                                      "chunks": [str(c) for c in ids], "seconds": time.perf_counter() - t0}) + "\n")
                out.flush()
            print(f"q{q['id']} ok", flush=True)


def sheet(qfile):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    queries = {str(q["id"]): q["question"] for q in json.load(open(qfile, encoding="utf-8"))}
    pool = defaultdict(dict)            # id -> chunk -> {variant: rank}
    for line in RUNS.open(encoding="utf-8"):
        r = json.loads(line)
        for rank, c in enumerate(r["chunks"], start=1):
            pool[str(r["id"])].setdefault(c, {})[r["variant"]] = rank
    need = {c for d in pool.values() for c in d}
    text, meta = {}, {}
    for line in open("scripts/revision/cache/corpus.jsonl", encoding="utf-8"):
        c = json.loads(line)
        if c["id"] in need:
            text[c["id"]] = c["text"]
            meta[c["id"]] = (c["document"], c["page"])
    missing = need - set(text)
    if missing:
        print(f"AVISO: {len(missing)} chunks no están en la caché del corpus (¿colección distinta?)")
    rnd = random.Random(2026)
    wb = Workbook()
    wb.remove(wb.active)
    keyrows = []
    for ann in ("A1", "A2"):
        ws = wb.create_sheet(f"Pool_{ann}")
        ws.append(["id consulta", "consulta", "nº", "documento", "página", "texto del chunk", "Grado (0/1/2)",
                   "comentario"])
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="DDEBF7")
        for qid in sorted(pool, key=lambda x: (len(x), x)):
            chunks = sorted(pool[qid])
            random.Random(f"{qid}-2026").shuffle(chunks)
            for n, c in enumerate(chunks, start=1):
                doc, page = meta.get(c, ("", ""))
                ws.append([qid, queries.get(qid, ""), n, doc, page, text.get(c, "(no disponible)"), "", ""])
                if ann == "A1":
                    keyrows.append({"id": qid, "n": n, "chunk_id": c,
                                    "variantes": ";".join(f"{v}@{k}" for v, k in sorted(pool[qid][c].items()))})
        for i, w in enumerate([8, 40, 5, 26, 7, 100, 10, 30]):
            ws.column_dimensions[chr(65 + i)].width = w
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"G2:G{ws.max_row}")
        ws.freeze_panes = "C2"
    del rnd
    DEST.parent.mkdir(exist_ok=True)
    wb.save(DEST)
    with open(KEY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "n", "chunk_id", "variantes"])
        w.writeheader()
        w.writerows(keyrows)
    sizes = [len(d) for d in pool.values()]
    print(f"{DEST}: {len(pool)} consultas, {sum(sizes)} pares (media {sum(sizes)/len(sizes):.1f} chunks por consulta)")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "sheet"):
        sys.exit(__doc__)
    if arg("--out-prefix"):
        RUNS = OUT / f"{arg('--out-prefix')}_runs.jsonl"
    (run if sys.argv[1] == "run" else sheet)(sys.argv[2])
