"""Figura de chunks por documento y sesgo por tamaño de documento (Frontiers R2.02f).

(a) Histograma de chunks por documento (sin sumarios), eje x logarítmico, con la mediana.
(b) Razón observada/esperada de los puestos no relevantes del top-10 por quintil de tamaño de documento,
    para los dos sistemas de producción (híbrido original y corregido) y el denso solo. 1 = sin sesgo.
Fuente: out/chunks_por_documento.csv y out/doc_bias.json (doc_bias.py).
Uso: python scripts/revision/fig_doc_bias.py <dir_salida>
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).parent / "out"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e5e5e5", "#9a9a9a"
SERIES = [("híbrido original", "Original system", "#257de0", "o"),
          ("híbrido corregido", "Corrected system", "#f47230", "s"),
          ("denso", "Dense only", "#00b894", "^")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})
d = json.loads((OUT / "doc_bias.json").read_text(encoding="utf-8"))
n = [int(r["chunks"]) for r in csv.DictReader((OUT / "chunks_por_documento.csv").open(encoding="utf-8"))]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.15]})
bins = np.logspace(np.log10(5), np.log10(700), 36)
a.hist(n, bins=bins, color=NEUTRAL, edgecolor="white", linewidth=0.8, zorder=2)
a.set_xscale("log")
a.set_xticks([5, 10, 20, 50, 100, 200, 500])
a.set_xticklabels(["5", "10", "20", "50", "100", "200", "500"])
med = d["distribution"]["median"]
a.axvline(med, color=TEXT, linewidth=1, linestyle="--", zorder=3)
a.set_ylim(0, a.get_ylim()[1] * 1.15)
a.text(med * 1.08, a.get_ylim()[1] * 0.98, f"median {med}", color=TEXT, va="top")
a.set_xlabel("Chunks per document (log scale)")
a.set_ylabel("Documents")
a.set_title("(a) 1162 documents, 57 704 chunks", loc="left", color=TEXT, fontsize=8)
a.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)

q = d["quintile_ranges"]
x = np.arange(5)
b.axhline(1, color=TEXT2, linewidth=0.8, zorder=1)
b.text(4.35, 1.015, "no bias", color=TEXT2, va="bottom", ha="right")
for key, name, color, marker in SERIES:
    r = d["methods"][key]["ratio_by_quintile"]
    y = [r[str(i)] for i in range(5)]
    b.plot(x, y, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor="white",
           markeredgewidth=1.2, label=name, zorder=3)
b.set_xticks(x)
b.set_xticklabels([f"Q{i + 1}\n{q[str(i)][0]}–{q[str(i)][1]}" for i in range(5)])
b.set_xlabel("Document-size quintile (chunks per document)")
b.set_ylabel("Observed / expected share")
b.set_ylim(0.6, 1.4)
b.set_title("(b) Non-relevant top-10 slots, 247 queries", loc="left", color=TEXT, fontsize=8)
b.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
b.legend(frameon=False, loc="upper right", fontsize=7, ncol=1)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
DEST.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(DEST / f"fig_doc_bias.{ext}", dpi=300)
print("ok", DEST)
