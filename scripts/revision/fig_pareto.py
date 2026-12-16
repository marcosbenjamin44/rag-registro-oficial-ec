"""R1.10: figura de Pareto exactitud de respuesta vs. latencia de recuperación de las cinco variantes de e2e_bm25rag.

Exactitud (13 consultas con respuesta x 5 semillas, IC 95 % por bootstrap) de out/e2e_bm25rag_summary.json.
Latencia: media por consulta de out/latency_clean_summary.json si existe (medición limpia); si no, la media de
t_retrieval de e2e_bm25rag (medida con otros experimentos en paralelo) y la figura se marca como PROVISIONAL.
Salida: paper/revision_frontiers/figs/fig_pareto.pdf y .png
Uso (desde la raíz): python scripts/revision/fig_pareto.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("scripts/revision/out")
FIG = Path("paper/revision_frontiers/figs")
S = json.load(open(OUT / "e2e_bm25rag_summary.json", encoding="utf-8"))
clean = OUT / "latency_clean_summary.json"
L = json.load(open(clean, encoding="utf-8")) if clean.exists() else None
NAMES = {"bm25": "BM25", "bm25_rr": "BM25 + re-ranker", "dense": "Dense (bge-m3)",
         "hybrid": "Hybrid RRF", "full": "Full pipeline"}
TEXT, TEXT2, GRID, C1, NEUTRAL = "#191919", "#666666", "#e5e5e5", "#257de0", "#9a9a9a"

pts = []
for v, name in NAMES.items():
    lat = L[v]["mean"] if L else S[v]["t_ret"]
    pts.append((v, name, lat, S[v]["acc"], S[v]["ci"]))
# frontera: ninguna otra variante es a la vez más rápida y más exacta
front = {v for v, _, x, y, _ in pts if not any(x2 <= x and y2 >= y and (x2, y2) != (x, y) for _, _, x2, y2, _ in pts)}

plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for v, name, x, y, ci in pts:
    col = C1 if v in front else NEUTRAL
    ax.errorbar(x, 100 * y, yerr=[[100 * (y - ci[0])], [100 * (ci[1] - y)]], fmt="o", ms=5, color=col,
                ecolor=col, elinewidth=1, capsize=0, mec="white", mew=1, zorder=3)
    if v == "full":   # debajo del punto, para no chocar con Hybrid RRF
        ax.annotate(name, (x, 100 * y - 9), fontsize=7, color=TEXT, va="top", ha="center")
    else:
        ax.annotate(name, (x * 1.25, 100 * y), fontsize=7, color=TEXT, va="center", ha="left")
fr = sorted((x, 100 * y) for v, _, x, y, _ in pts if v in front)
ax.plot([a for a, _ in fr], [b for _, b in fr], color=C1, lw=1, ls="--", zorder=2)
ax.set_xscale("log")
ax.set_xticks([0.1, 1, 10, 100])
ax.set_xticklabels(["0.1", "1", "10", "100"])
ax.set_xlim(0.07, 300)
ax.set_xlabel("Retrieval latency per query (s, log scale)", color=TEXT)
ax.set_ylabel("Answer accuracy (%)", color=TEXT)
ax.set_ylim(0, 100)
ax.grid(True, color=GRID, lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(TEXT2)
ax.tick_params(colors=TEXT2)
if not L:
    ax.set_title("PROVISIONAL: latencies measured on a shared machine", fontsize=7, color="#c0392b")
fig.tight_layout()
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "fig_pareto.pdf")
fig.savefig(FIG / "fig_pareto.png", dpi=200)
print("frontera:", sorted(front), "| latencia", "limpia" if L else "PROVISIONAL")
