"""Auditoría del índice disperso (respuesta a los pendientes del revisor sobre IDF).

1. Compara df(t) y N_doc persistidos en ai/data/vocab.json con los valores
   reales recalculados a nivel de documento sobre el corpus indexado.
2. Mide la obsolescencia de los pesos dispersos almacenados: cada vector se
   generó con la IDF vigente al ingerir su lote; se compara con el vector que
   resultaría de la IDF vigente hoy (la que usa la consulta).
3. Micro-benchmark del mantenimiento incremental: reproduce, lote por lote y en
   el orden real de ingesta, exactamente las operaciones de index_points()
   (actualización de vocab/df, recálculo de IDF, serialización de vocab.json)
   y las cronometra por separado del OCR y de los embeddings.

Uso: python scripts/revision/idf_audit.py
Salida: scripts/revision/out/idf_audit.json
"""
import json
import math
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai"))
from textproc import compute_idf_from_df, save_vocab, tokenize  # noqa: E402

CORPUS = Path(__file__).parent / "cache" / "corpus.jsonl"
OUT = Path(__file__).parent / "out" / "idf_audit.json"

stored = json.loads((ROOT / "ai/data/vocab.json").read_text(encoding="utf-8"))
vocab, idf_now, df_stored, n_stored = stored["vocab"], stored["idf"], stored["df"], stored["n_docs"]
rev = {v: k for k, v in vocab.items()}

docs = defaultdict(lambda: {"tokens": set(), "chunks": 0, "created": None, "path": None, "name": None})
chunks = []
with CORPUS.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        toks = tokenize(r["text"] or "")
        d = docs[r["document_id"]]
        d["tokens"].update(toks)
        d["chunks"] += 1
        d["created"] = min(d["created"] or r["created_at"], r["created_at"])
        d["path"], d["name"] = r["source_path"], r["document"]
        chunks.append((toks, r["sp_idx"], r["sp_val"]))

# --- 1. df real a nivel de documento -------------------------------------
n_true = len(docs)
df_true = defaultdict(int)
for d in docs.values():
    for t in d["tokens"]:
        df_true[t] += 1
idf_true = compute_idf_from_df(df_true, n_true)

names = defaultdict(int)
for d in docs.values():
    names[d["name"]] += 1
dup_names = {k: v for k, v in names.items() if v > 1}

ratios = []
for t, dft in df_true.items():
    if t in df_stored and dft > 0:
        ratios.append(df_stored[t] / dft)
idf_rel = [abs(idf_now[t] - idf_true[t]) / idf_true[t] for t in df_true if t in idf_now]

# --- 2. obsolescencia de los vectores almacenados -------------------------
def cos(a, b):
    num = sum(a[k] * b.get(k, 0.0) for k in a)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return num / (na * nb) if na and nb else 1.0

rel_l2, cosines, max_rel_w = [], [], []
for toks, idx, val in chunks:
    if not idx:
        continue
    stored_v = dict(zip(idx, val))
    tf = defaultdict(int)
    for t in toks:
        if t in vocab:
            tf[vocab[t]] += 1
    cur_v = {tid: c * idf_now.get(rev[tid], 1.0) for tid, c in tf.items()}
    diff = math.sqrt(sum((stored_v.get(k, 0.0) - cur_v.get(k, 0.0)) ** 2 for k in set(stored_v) | set(cur_v)))
    norm = math.sqrt(sum(v * v for v in cur_v.values())) or 1.0
    rel_l2.append(diff / norm)
    cosines.append(cos(stored_v, cur_v))
    max_rel_w.append(max(abs(stored_v.get(k, 0.0) - v) / v for k, v in cur_v.items() if v > 0))

def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]

# --- 3. micro-benchmark del mantenimiento incremental ---------------------
# Lotes = carpeta mensual de origen, en orden de ingesta real (created_at).
batches = defaultdict(list)
for did, d in docs.items():
    p = (d["path"] or "").replace("\\", "/").split("/")
    key = "/".join(p[1:3]) if len(p) >= 4 else "piloto"
    batches[key].append(d)
order = sorted(batches, key=lambda k: min(d["created"] for d in batches[k]))

v_sim, df_sim, n_sim = {}, {}, 0
cum_chunks = 0
bench = []
tmpdir = Path(tempfile.mkdtemp())
for key in order:
    group = batches[key]
    t0 = time.perf_counter()
    for d in group:
        for t in d["tokens"]:
            if t not in v_sim:
                v_sim[t] = len(v_sim)
                df_sim[t] = 0
    for d in group:
        n_sim += 1
        for t in d["tokens"]:
            df_sim[t] += 1
    t1 = time.perf_counter()
    idf_sim = compute_idf_from_df(df_sim, n_sim)
    t2 = time.perf_counter()
    save_vocab(v_sim, idf_sim, tmpdir / "vocab.json", df=df_sim, n_docs=n_sim)
    t3 = time.perf_counter()
    cum_chunks += sum(d["chunks"] for d in group)
    bench.append({
        "batch": key, "n_docs": len(group), "cum_chunks": cum_chunks, "vocab_size": len(v_sim),
        "t_df_s": t1 - t0, "t_idf_s": t2 - t1, "t_save_s": t3 - t2, "t_total_s": t3 - t0,
    })

def pearson(x, y):
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)

res = {
    "n_docs_stored": n_stored,
    "n_docs_true": n_true,
    "n_chunks": len(chunks),
    "duplicate_document_names": dup_names,
    "vocab_size": len(vocab),
    "df_ratio_stored_over_true": {"median": statistics.median(ratios), "p10": q(ratios, .1), "p90": q(ratios, .9), "mean": statistics.fmean(ratios)},
    "idf_rel_err_now_vs_true": {"median": statistics.median(idf_rel), "p90": q(idf_rel, .9), "max": max(idf_rel)},
    "stale_vectors": {
        "n": len(rel_l2),
        "rel_l2_median": statistics.median(rel_l2), "rel_l2_p90": q(rel_l2, .9), "rel_l2_max": max(rel_l2),
        "cos_median": statistics.median(cosines), "cos_p10": q(cosines, .1), "cos_min": min(cosines),
        "max_rel_weight_err_median": statistics.median(max_rel_w), "max_rel_weight_err_p90": q(max_rel_w, .9),
        "frac_exactly_current": sum(1 for x in rel_l2 if x < 1e-6) / len(rel_l2),
    },
    "incremental_bench": bench,
    "bench_corr_total_vs_cumchunks": pearson([b["cum_chunks"] for b in bench], [b["t_total_s"] for b in bench]),
    "bench_corr_idf_vs_vocab": pearson([b["vocab_size"] for b in bench], [b["t_idf_s"] for b in bench]),
}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "incremental_bench"}, ensure_ascii=False, indent=1))
print("primer lote:", bench[0]); print("último lote:", bench[-1])
