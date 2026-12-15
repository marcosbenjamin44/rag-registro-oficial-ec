"""Distribución de chunks por documento y sesgo de la recuperación hacia documentos largos (Frontiers R2 comentario 2; matriz R2.02f).

1) Distribución: chunks (sin sumario) por edición del Registro Oficial, desde cache/corpus.jsonl.
2) Sesgo: para cada consulta (referencia 13 + ampliado 120 + parafraseado 114) y cada método se toma el top-10 y se
   cuentan SOLO los puestos ocupados por chunks NO relevantes de documentos distintos al esperado (los relevantes
   dependen de qué se preguntó, no del sesgo). Sin sesgo, un documento con el x % de los chunks del corpus debería
   ocupar el x % de esos puestos. Se reporta, por quintil de tamaño de documento, la razón observada/esperada
   (>1 = sobrerrepresentado) y la correlación de Spearman entre nº de chunks del documento y razón por documento.
   Además, el mismo análisis por longitud del CHUNK (palabras), porque TF-IDF sin normalización favorece chunks largos.
Métodos: denso, disperso TF-IDF (original), disperso BM25 (corregido), híbrido original, híbrido corregido. No usa el
cross-encoder (la CPU está ocupada por maxpassage.py); el re-ranker se analiza aparte si hace falta.
Salida: out/doc_bias.json, out/doc_bias_resumen.md, out/chunks_por_documento.csv
Uso: python scripts/revision/doc_bias.py   (desde la raíz; requiere Qdrant y Ollama)
"""
import csv
import json
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "scripts/revision")
sys.path.insert(0, "ai")
from common import CACHE, OUT, is_rel, load_golden, mean  # noqa: E402
import rag  # noqa: E402
import functools  # noqa: E402
from qdrant_client import QdrantClient as _QC  # noqa: E402
# rag.hybrid_search usa el timeout por defecto de QdrantClient; con la CPU saturada no basta.
rag.QdrantClient = functools.partial(_QC, timeout=120)
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import SparseVector  # noqa: E402

DEPTH = 10
client = QdrantClient(host="localhost", port=6333, timeout=120)

# --- 1) distribución --------------------------------------------------------------
nchunks, chunk_words = Counter(), {}
with open(CACHE / "corpus.jsonl", encoding="utf-8") as f:
    for l in f:
        c = json.loads(l)
        if rag._is_sumario(c["text"]):
            continue
        nchunks[c["document"]] += 1
TOTAL = sum(nchunks.values())
sizes = sorted(nchunks.values())


def pct(p):
    return sizes[min(len(sizes) - 1, int(p * len(sizes)))]


dist = {"documents": len(sizes), "chunks": TOTAL, "min": sizes[0], "p10": pct(.1), "p25": pct(.25), "median": pct(.5),
        "p75": pct(.75), "p90": pct(.9), "p99": pct(.99), "max": sizes[-1], "mean": TOTAL / len(sizes),
        "share_chunks_top10pct_docs": sum(sizes[-len(sizes) // 10:]) / TOTAL}
with open(OUT / "chunks_por_documento.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["documento", "chunks"])
    for d, n in nchunks.most_common():
        w.writerow([d, n])

# quintiles de tamaño (por documentos)
order = sorted(nchunks, key=lambda d: nchunks[d])
quint = {d: min(4, i * 5 // len(order)) for i, d in enumerate(order)}
q_chunks = Counter()
for d, q in quint.items():
    q_chunks[q] += nchunks[d]
q_range = {q: (min(nchunks[d] for d in order if quint[d] == q), max(nchunks[d] for d in order if quint[d] == q)) for q in range(5)}

# --- 2) consultas -------------------------------------------------------------------
golden = [g for g in load_golden() if g["expect"] == "answer"]
synth = json.loads((OUT / "synthetic_set.json").read_text(encoding="utf-8"))
para = [s for s in json.loads((OUT / "synthetic_paraphrased.json").read_text(encoding="utf-8")) if s["usable"]]
queries = [("referencia", g) for g in golden] + [("ampliado", s) for s in synth] + [("parafraseado", s) for s in para]


def item(p):
    pl = p.payload
    return {"document": pl["document_name"], "page": pl["page"], "page_start": pl["page"],
            "page_end": pl.get("page_end", pl["page"]), "words": len(pl["text"].split())}


def single(coll, query, using):
    pts = client.query_points(coll, query=query, using=using, limit=40, with_payload=True).points
    return [item(p) for p in pts if not rag._is_sumario(p.payload["text"])][:DEPTH]


def hybrid(mode, coll, q):
    rag.SPARSE_MODE, rag.COLLECTION = mode, coll
    return [item(p) for p in rag.hybrid_search(q, candidate_k=128, top_k=40) if not rag._is_sumario(p.payload["text"])][:DEPTH]


slots = defaultdict(Counter)          # método -> documento -> puestos no relevantes
qslots = defaultdict(Counter)         # método -> quintil -> puestos
wlen = defaultdict(list)              # método -> palabras de los chunks no relevantes del top-10
for i, (setname, it) in enumerate(queries):
    q = it["question"]
    dense = rag.embed(q)
    rag.SPARSE_MODE = "tfidf"
    ti, tv = rag.sparse_query(q)
    rag.SPARSE_MODE = "bm25"
    bi, bv = rag.sparse_query(q)
    lists = {"denso": single("registros_oficiales_v2", dense, "dense"),
             "TF-IDF (original)": single("registros_oficiales", SparseVector(indices=ti, values=tv), "sparse") if ti else [],
             "BM25 (corregido)": single("registros_oficiales_v2", SparseVector(indices=bi, values=bv), "sparse") if bi else [],
             "híbrido original": hybrid("tfidf", "registros_oficiales", q),
             "híbrido corregido": hybrid("bm25", "registros_oficiales_v2", q)}
    for m, lst in lists.items():
        for r in lst:
            if is_rel(r, it) or r["document"] == it["doc"]:
                continue
            slots[m][r["document"]] += 1
            qslots[m][quint.get(r["document"], 0)] += 1
            wlen[m].append(r["words"])
    if i % 25 == 0:
        print(i, setname, flush=True)


def spearman(x, y):
    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


corpus_words = []
with open(CACHE / "corpus.jsonl", encoding="utf-8") as f:
    for l in f:
        c = json.loads(l)
        if not rag._is_sumario(c["text"]):
            corpus_words.append(len(c["text"].split()))
corpus_words.sort()
cw_med = corpus_words[len(corpus_words) // 2]
share_long_corpus = sum(w > 600 for w in corpus_words) / len(corpus_words)

res = {"distribution": dist, "quintile_ranges": q_range, "n_queries": len(queries), "methods": {}}
docs = list(nchunks)
for m in slots:
    tot = sum(slots[m].values())
    ratio_q = {q: (qslots[m][q] / tot) / (q_chunks[q] / TOTAL) for q in range(5)}
    per_doc = [(slots[m][d] / tot) / (nchunks[d] / TOTAL) for d in docs]
    ws = sorted(wlen[m])
    res["methods"][m] = {"non_relevant_slots": tot, "ratio_by_quintile": ratio_q,
                         "spearman_size_vs_ratio": spearman([nchunks[d] for d in docs], per_doc),
                         "top10_docs_share_vs_expected": (sum(slots[m][d] for d in sorted(docs, key=lambda d: -nchunks[d])[:len(docs) // 10]) / tot)
                         / dist["share_chunks_top10pct_docs"],
                         "median_words_retrieved": ws[len(ws) // 2], "share_over_600_words": sum(w > 600 for w in ws) / len(ws)}
res["corpus_chunk_words"] = {"median": cw_med, "share_over_600": share_long_corpus}
(OUT / "doc_bias.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

md = ["# Chunks por documento y sesgo hacia documentos largos (R2.02f)", "",
      f"Documentos {dist['documents']}, chunks sin sumario {dist['chunks']}. Chunks/documento: mín {dist['min']}, p25 {dist['p25']}, "
      f"mediana {dist['median']}, p75 {dist['p75']}, p90 {dist['p90']}, p99 {dist['p99']}, máx {dist['max']}, media {dist['mean']:.1f}. "
      f"El 10 % de documentos más largos reúne el {dist['share_chunks_top10pct_docs']:.0%} de los chunks.", "",
      f"Consultas: {len(queries)} (referencia, ampliado, parafraseado). Se cuentan solo puestos del top-10 con chunks no relevantes de otros documentos.", "",
      "| Método | Puestos | Q1 | Q2 | Q3 | Q4 | Q5 (más largos) | Spearman tamaño–razón | 10 % más largos obs/esp | Palabras mediana | >600 palabras |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for m, r in res["methods"].items():
    rq = r["ratio_by_quintile"]
    md.append(f"| {m} | {r['non_relevant_slots']} | " + " | ".join(f"{rq[q]:.2f}" for q in range(5))
              + f" | {r['spearman_size_vs_ratio']:+.2f} | {r['top10_docs_share_vs_expected']:.2f} | {r['median_words_retrieved']} | {r['share_over_600_words']:.1%} |")
md += ["", "Quintiles (chunks por documento): " + ", ".join(f"Q{q+1} {a}–{b}" for q, (a, b) in q_range.items()),
       f"Corpus: mediana {cw_med} palabras por chunk; {share_long_corpus:.1%} de chunks con más de 600 palabras.",
       "Razón = proporción de puestos / proporción de chunks del corpus (1 = sin sesgo)."]
(OUT / "doc_bias_resumen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
