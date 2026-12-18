"""Definiciones compartidas de compare_paraphrase.py (generado; no editar)."""
import json
import random

from common import OUT, bootstrap_ci, mean


def load(name):
    p = OUT / name
    d = {}
    if p.exists():
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            if r["set"] == "synthetic":
                d[str(r["id"])] = r["rank"]
    return d


para = [r for r in json.loads((OUT / "synthetic_paraphrased.json").read_text(encoding="utf-8")) if r["usable"]]
SRC = {
    "orig": (load("baselines_lex.jsonl"), load("baselines_rr.jsonl"), load("baselines_rr_corregido.jsonl")),
    "para": (load("baselines_lex_para.jsonl"), load("baselines_rr_para.jsonl"), load("baselines_rr_para_corregido.jsonl")),
}
METHODS = {"BM25": (0, "bm25"), "Denso (bge-m3)": (0, "dense"), "Disperso TF-IDF (original)": (0, "sparse"),
           "Híbrido original": (0, "hybrid"), "Original + re-ranker (prod., con filtro)": (1, "mini-E"),
           "Híbrido corregido (BM25+denso)": (2, "hybrid"), "Corregido + re-ranker (prod., con filtro)": (2, "mini-E")}


def rr(k):
    return 0.0 if k in (None, "NA") or k > 10 else 1.0 / k


def r5(k):
    return 0.0 if k in (None, "NA") else float(k <= 5)


def paired(a, b, n=10000, seed=13):
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    k = len(d)
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return mean(d), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


