"""Análisis y figura de la curva de escalabilidad (Frontiers R1.12).

Lee out/scale_curve.jsonl (scale_curve.py). Para cada método y tamaño: MRR@10 y Recall@5 medios sobre las consultas
fijas. El IC 95 % es bootstrap por consultas (10 000 remuestreos, semilla 13), promediando antes las 3 semillas de
muestreo de distractores. También reporta la latencia mediana de cada etapa.
Salida: out/scale_curve_summary.json, out/scale_curve_resumen.md y la figura figs/fig_scale_curve.pdf/.png
(en el directorio dado como argumento).
Uso: python scripts/revision/analyze_scale_curve.py <dir_figura>
"""
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent / "out"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
METHODS = [("bm25", "BM25", "#257de0", "o"), ("hybrid", "Hybrid (no re-ranking)", "#f47230", "s"),
           ("full", "Full corrected pipeline", "#00b894", "^")]
rows = [json.loads(line) for line in (OUT / "scale_curve.jsonl").open(encoding="utf-8")]
sizes = sorted({r["size"] for r in rows})
ids = sorted({r["id"] for r in rows}, key=str)


def rr(k):
    return 1 / k if k else 0.0


def per_query(size, m, metric):
    v = defaultdict(list)
    for r in rows:
        if r["size"] == size:
            k = r["rank"][m]
            v[r["id"]].append(rr(k) if metric == "mrr" else float(bool(k and k <= 5)))
    return {q: statistics.mean(x) for q, x in v.items()}


def ci(d):
    keys = list(d)
    rng = random.Random(13)
    bs = sorted(statistics.mean(d[rng.choice(keys)] for _ in keys) for _ in range(10000))
    return statistics.mean(d.values()), bs[249], bs[9749]


summ = {"sizes": sizes, "n_queries": len(ids), "chunks": {}, "methods": {}, "latency_median_s": {}}
for s in sizes:
    summ["chunks"][s] = statistics.mean(r["n_chunks"] for r in rows if r["size"] == s)
for m, *_ in METHODS + [("dense",)]:
    summ["methods"][m] = {}
    for s in sizes:
        summ["methods"][m][s] = {met: ci(per_query(s, m, met)) for met in ("mrr", "r5")}
for m in ("bm25", "dense", "hybrid", "full"):
    summ["latency_median_s"][m] = {s: statistics.median(r["t"][m] for r in rows if r["size"] == s) for s in sizes}
(OUT / "scale_curve_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")

lines = [f"# Curva de escalabilidad (R1.12)\n\nConsultas fijas: {len(ids)}. Semillas de distractores por tamaño: "
         + ", ".join(f"{s}: {len({r['seed'] for r in rows if r['size'] == s})}" for s in sizes) + "\n",
         "| Ediciones | Chunks | " + " | ".join(f"{m} MRR [IC]" for m in ("bm25", "dense", "hybrid", "full")) + " |",
         "|---|---|" + "---|" * 4]
for s in sizes:
    cells = [f"{summ['methods'][m][s]['mrr'][0]:.3f} [{summ['methods'][m][s]['mrr'][1]:.2f}, {summ['methods'][m][s]['mrr'][2]:.2f}]"
             for m in ("bm25", "dense", "hybrid", "full")]
    lines.append(f"| {s} | {summ['chunks'][s]:.0f} | " + " | ".join(cells) + " |")
lines += ["", "| Ediciones | " + " | ".join(f"{m} R@5" for m in ("bm25", "dense", "hybrid", "full"))
          + " | latencia mediana bm25 / dense / hybrid (s) |", "|---|" + "---|" * 5]
for s in sizes:
    lat = " / ".join(f"{summ['latency_median_s'][m][s]:.2f}" for m in ("bm25", "dense", "hybrid"))
    lines.append(f"| {s} | " + " | ".join(f"{summ['methods'][m][s]['r5'][0]:.3f}" for m in ("bm25", "dense", "hybrid", "full"))
                 + f" | {lat} |")
lines += ["", "La latencia de 'full' no se reporta: el cross-encoder guarda en caché sus puntuaciones entre tamaños y "
          "semillas (cache/ce_scale.jsonl), así que solo el primer tamaño mide el costo real del re-ranking. Las "
          "latencias se tomaron con otros experimentos en la máquina; véase latency_clean.py para la medición limpia."]
(OUT / "scale_curve_resumen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, ax = plt.subplots(figsize=(3.5, 2.7))
x = [summ["chunks"][s] for s in sizes]
for m, name, color, marker in METHODS:
    y = [summ["methods"][m][s]["mrr"][0] for s in sizes]
    lo = [summ["methods"][m][s]["mrr"][1] for s in sizes]
    hi = [summ["methods"][m][s]["mrr"][2] for s in sizes]
    ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
    ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor="white",
            markeredgewidth=1.2, label=name, zorder=3)
ax.set_xscale("log")
ax.set_xticks(x)
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xticklabels([f"{s}\n({c / 1000:.0f}k)" for s, c in zip(sizes, x)])
ax.set_xlabel("Issues in the index (chunks)")
ax.set_ylabel(f"MRR@10 ({len(ids)} fixed queries)")
ax.set_ylim(0, 1)
ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout()
DEST.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(DEST / f"fig_scale_curve.{ext}", dpi=300)
