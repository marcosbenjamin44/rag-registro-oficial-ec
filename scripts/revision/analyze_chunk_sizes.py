"""Análisis del tamaño de chunk (Frontiers R2.02c).

Lee out/chunk_sizes.jsonl y out/chunk_sizes_build.json (chunk_sizes.py). Si una consulta aparece repetida para un
tamaño (reanudaciones), se conserva la primera fila. Para cada tamaño (200, 400, 600 palabras) y método (bm25, dense,
hybrid, full): MRR@10 y Recall@5 con IC 95 % bootstrap por consultas (10 000 remuestreos, semilla 13); diferencias
pareadas frente a 600 palabras (configuración de producción); desglose por estrato; costo de indexado.
Salida: out/chunk_sizes_summary.json y out/chunk_sizes_resumen.md
Uso: python scripts/revision/analyze_chunk_sizes.py
"""
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).parent / "out"
METHODS = ["bm25", "dense", "hybrid", "full"]

rows, seen, dups = [], set(), 0
for line in (OUT / "chunk_sizes.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    k = (r["words"], r["set"], r["id"])
    if k in seen:
        dups += 1
        continue
    seen.add(k)
    rows.append(r)
build = json.loads((OUT / "chunk_sizes_build.json").read_text(encoding="utf-8"))
sizes = sorted({r["words"] for r in rows})


def val(r, m, metric):
    k = r["rank"][m]
    return (1 / k if k else 0.0) if metric == "mrr" else float(bool(k and k <= 5))


def per_query(size, m, metric, stratum=None):
    return {(r["set"], r["id"]): val(r, m, metric) for r in rows
            if r["words"] == size and (stratum is None or r["stratum"] == stratum)}


def boot(d, paired=None):
    keys = sorted(d)
    if paired is not None:
        keys = [k for k in keys if k in paired]
        d = {k: d[k] - paired[k] for k in keys}
    rng = random.Random(13)
    bs = sorted(statistics.mean(d[rng.choice(keys)] for _ in keys) for _ in range(10000))
    return [statistics.mean(d[k] for k in keys), bs[249], bs[9749], len(keys)]


summ = {"duplicates_dropped": dups, "build": build, "n": {}, "methods": {}, "diff_vs_600": {}, "strata": {},
        "latency_median_s": {}}
for s in sizes:
    summ["n"][s] = sum(r["words"] == s for r in rows)
for m in METHODS:
    summ["methods"][m] = {s: {met: boot(per_query(s, m, met)) for met in ("mrr", "r5")} for s in sizes}
    summ["diff_vs_600"][m] = {s: {met: boot(per_query(s, m, met), per_query(600, m, met)) for met in ("mrr", "r5")}
                              for s in sizes if s != 600}
    summ["latency_median_s"][m] = {s: statistics.median(r["t"][m] for r in rows if r["words"] == s) for s in sizes}
for st in sorted({r["stratum"] for r in rows}):
    summ["strata"][st] = {m: {s: statistics.mean(per_query(s, m, "mrr", st).values()) for s in sizes}
                          for m in METHODS}
(OUT / "chunk_sizes_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")

f = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"  # noqa: E731
md = [f"# Tamaño de chunk (R2.02c) — {len(rows)} filas, {dups} duplicadas descartadas\n",
      "| palabras | chunks | mediana palabras | embebido (h) |", "|---|---|---|---|"]
for s in sizes:
    b = build[str(s)]
    md.append(f"| {s} | {b['chunks']} | {b['median_words']} | {b['t_embed_s'] / 3600:.2f} |")
md += ["", "| método | " + " | ".join(f"MRR {s}" for s in sizes) + " | Δ200−600 | Δ400−600 |",
       "|---" * (len(sizes) + 3) + "|"]
for m in METHODS:
    md.append(f"| {m} | " + " | ".join(f(summ['methods'][m][s]['mrr']) for s in sizes) + " | "
              + " | ".join(f(summ['diff_vs_600'][m][s]['mrr']) for s in sizes if s != 600) + " |")
md += ["", "| método | " + " | ".join(f"R@5 {s}" for s in sizes) + " |", "|---" * (len(sizes) + 1) + "|"]
for m in METHODS:
    md.append(f"| {m} | " + " | ".join(f(summ['methods'][m][s]['r5']) for s in sizes) + " |")
md += ["", "MRR por estrato:"]
for st, d in summ["strata"].items():
    md.append(f"- {st}: " + "; ".join(f"{m} " + "/".join(f"{d[m][s]:.2f}" for s in sizes) for m in METHODS))
md += ["", "Latencia mediana (s, máquina compartida): "
       + "; ".join(f"{m} " + "/".join(f"{summ['latency_median_s'][m][s]:.2f}" for s in sizes) for m in METHODS)]
(OUT / "chunk_sizes_resumen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
