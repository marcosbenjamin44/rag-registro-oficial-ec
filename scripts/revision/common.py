"""Utilidades compartidas por los experimentos de la revisión."""
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai"))
OUT = Path(__file__).parent / "out"
CACHE = Path(__file__).parent / "cache"
# Etiqueta de la condición evaluada: "" = sistema original (antes),
# "corregido" = tras las correcciones de la revisión (después).
TAG = os.environ.get("REV_TAG", "")


def out_name(name):
    if not TAG:
        return name
    stem, dot, ext = name.rpartition(".")
    return f"{stem}_{TAG}.{ext}"


def load_golden():
    return json.loads((ROOT / "ai/eval/golden_set.json").read_text(encoding="utf-8"))


def is_rel(r, item):
    """Mismo criterio que ai/eval/evaluate.py: documento esperado y solape de páginas."""
    if r["document"] != item["doc"]:
        return False
    s, e = r.get("page_start", r["page"]), r.get("page_end", r["page"])
    return not (e < item["pages"][0] or s > item["pages"][1])


def first_rel_rank(results, item):
    for i, r in enumerate(results, 1):
        if is_rel(r, item):
            return i
    return None


def bootstrap_ci(values, n=10000, seed=13, alpha=0.05):
    """IC percentil del promedio por remuestreo de consultas."""
    rng = random.Random(seed)
    k = len(values)
    if k == 0:
        return (float("nan"), float("nan"))
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n) - 1]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
