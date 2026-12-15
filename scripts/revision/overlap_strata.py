"""Resultados de recuperación por estrato de solapamiento léxico pregunta–fuente
(Frontiers R2 comentario 3(iii); matriz R2.03c).

Solapamiento(q) = fracción de los términos de contenido de la pregunta (mismo filtro que el
sistema: rag._content_tokens, >=4 caracteres, sin tildes, sin stopwords) que aparecen en el chunk
fuente. Se forman terciles sobre el conjunto ampliado (120 consultas) y se reporta, por tercil,
MRR@10 y Recall@5 de cada método, con IC bootstrap, y la diferencia pareada BM25 − método.

Fuentes: out/baselines_lex.jsonl (bm25, dense, sparse, hybrid del sistema original),
out/baselines_rr.jsonl (re-rankers, sistema original) y out/baselines_rr_corregido.jsonl
(híbrido BM25 corregido y re-ranker). Salida: out/overlap_strata.json
"""
import json
import random
import sys
from collections import defaultdict

sys.path.insert(0, "ai")
from common import CACHE, OUT, ROOT, bootstrap_ci, mean  # noqa: E402

sys.path.insert(0, str(ROOT / "ai"))
import rag  # noqa: E402

synth = json.loads((OUT / "synthetic_set.json").read_text(encoding="utf-8"))
need = {q["source_chunk"] for q in synth}
chunks = {}
with open(CACHE / "corpus.jsonl", encoding="utf-8") as f:
    for l in f:
        c = json.loads(l)
        if c["id"] in need:
            chunks[c["id"]] = c["text"]


def overlap(question, text):
    qt = rag._content_tokens(question)
    return len(qt & rag._content_tokens(text)) / len(qt) if qt else 0.0


def load(name):
    p = OUT / name
    d = {}
    if p.exists():
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            if r["set"] == "synthetic":
                d[str(r["id"])] = r["rank"]
    return d


lex, rr, rrc = load("baselines_lex.jsonl"), load("baselines_rr.jsonl"), load("baselines_rr_corregido.jsonl")
METHODS = {  # etiqueta -> (fuente, clave)
    "BM25": (lex, "bm25"),
    "Denso (bge-m3)": (lex, "dense"),
    "Disperso TF-IDF (original)": (lex, "sparse"),
    "Híbrido original": (lex, "hybrid"),
    "Original + re-ranker (prod., con filtro)": (rr, "mini-E"),
    "bge-reranker-v2-m3 (con filtro)": (rr, "bge-E"),
    "Híbrido corregido (BM25+denso)": (rrc, "hybrid"),
    "Corregido + re-ranker (prod., con filtro)": (rrc, "mini-E"),
}

rows = []
for q in synth:
    i = str(q["id"])
    if q["source_chunk"] not in chunks:
        continue
    row = {"id": i, "stratum": q["stratum"], "overlap": overlap(q["question"], chunks[q["source_chunk"]])}
    for m, (src, key) in METHODS.items():
        rk = src.get(i, {}).get(key, "NA")
        row[m] = rk
    rows.append(row)

ov = sorted(r["overlap"] for r in rows)
t1, t2 = ov[len(ov) // 3], ov[2 * len(ov) // 3]
for r in rows:
    r["tercile"] = "T1 bajo" if r["overlap"] < t1 else ("T2 medio" if r["overlap"] < t2 else "T3 alto")


def rr_(rank):
    return 0.0 if rank in (None, "NA") or rank > 10 else 1.0 / rank


def r5(rank):
    return 0.0 if rank in (None, "NA") else float(rank <= 5)


def paired(a, b, n=10000, seed=13):
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    k = len(d)
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return mean(d), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


out = {"cuts": [t1, t2], "overlap_stats": {"min": ov[0], "median": ov[len(ov) // 2], "max": ov[-1]},
       "by_tercile": {}, "rows": rows}
print(f"Cortes de terciles: {t1:.2f} / {t2:.2f}  (solapamiento mediano {ov[len(ov)//2]:.2f})\n")
for terc in ("T1 bajo", "T2 medio", "T3 alto", "Todos"):
    sub = [r for r in rows if terc == "Todos" or r["tercile"] == terc]
    rng_ = (min(r["overlap"] for r in sub), max(r["overlap"] for r in sub))
    print(f"== {terc}: n={len(sub)}, solapamiento {rng_[0]:.2f}–{rng_[1]:.2f}")
    res = {}
    bm = [rr_(r["BM25"]) for r in sub]
    for m in METHODS:
        if any(r[m] == "NA" for r in sub):
            continue
        v = [rr_(r[m]) for r in sub]
        lo, hi = bootstrap_ci(v)
        d = paired(bm, v) if m != "BM25" else None
        res[m] = {"MRR": mean(v), "ci95": [lo, hi], "R@5": mean([r5(r[m]) for r in sub]),
                  "BM25_minus_method": None if d is None else {"diff": d[0], "ci95": [d[1], d[2]]}}
        ds = "" if d is None else f"  BM25−m = {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"
        print(f"   {m:44} MRR {mean(v):.2f} [{lo:.2f}, {hi:.2f}]  R@5 {100*res[m]['R@5']:5.1f}%{ds}")
    out["by_tercile"][terc] = {"n": len(sub), "overlap_range": rng_, "methods": res}
    print()

# Estratos de generación (puntual / entidad) para referencia
print("Solapamiento medio por estrato de generación:",
      {s: round(mean([r["overlap"] for r in rows if r["stratum"] == s]), 2) for s in sorted({r["stratum"] for r in rows})})
(OUT / "overlap_strata.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
