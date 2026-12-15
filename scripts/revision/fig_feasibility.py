"""Figura del frente alcanzable precisión–exhaustividad en /api/search (Frontiers R1.14).

Puntos: cada variante de ablación de search_ablation*.json (media sobre las 13 consultas de referencia), para el sistema
original y el corregido. Líneas verticales: techo de exhaustividad impuesto por el pool de candidatos (fracción media del
conjunto relevante presente en el pool de P=150). Región sombreada: cotas de la Ec. (6) (Q_min = X_min = 0,50).
Salida: PDF y PNG en la ruta dada (por defecto, el directorio actual).
Uso: python scripts/revision/fig_feasibility.py <dir_salida>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent / "out"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
SERIES = {"original": ("search_ablation.json", "#257de0", "o", "Original system"),
          "corregido": ("search_ablation_corregido.json", "#f47230", "s", "Corrected system")}
LABELS = {"full": "full", "-tau": r"no $\tau$", "-J": "no $J$", "J_forzado": "$J$ always",
          "-entidad": "no entity filter", "J_regla": "pilot $J$ rule", "-eps": None}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ax.add_patch(plt.Rectangle((0.5, 0.5), 0.5, 0.5, facecolor="#f0f0f0", edgecolor="none", zorder=0))
ax.text(0.75, 0.75, "Feasible\n(Eq. 6)", ha="center", va="center", color=TEXT2, fontsize=8)
ax.grid(color=GRID, linewidth=0.6, zorder=0)
data = {}
for key, (fname, color, marker, name) in SERIES.items():
    d = json.loads((OUT / fname).read_text(encoding="utf-8"))
    pq, R = d["per_query"], d["R"]
    ceil = sum(q["pool_rel"] / R[k] for k, q in pq.items()) / len(pq)
    pts = {}
    for v in pq["1"]["variants"]:
        P = sum(q["variants"][v]["P"] for q in pq.values()) / len(pq)
        X = sum(q["variants"][v]["X"] for q in pq.values()) / len(pq)
        pts[v] = (X, P)
    data[key] = {"ceiling": ceil, "points": pts}
    xs, ys = zip(*pts.values())
    ax.scatter(xs, ys, s=28, color=color, marker=marker, edgecolor="white", linewidth=1.2, zorder=3, label=name)
    ax.axvline(ceil, color=color, linestyle=(0, (3, 2)), linewidth=1.2, zorder=2)
    left = key == "original"
    ax.text(ceil + (-0.01 if left else 0.01), 0.97, f"pool\nceiling\n{ceil:.2f}", color=TEXT2, fontsize=6.5, va="top",
            ha="right" if left else "left", bbox=dict(facecolor="white", edgecolor="none", pad=0.5) if left else None)
# etiquetas directas selectivas
ax.annotate("J active\n(both systems)", (0.215, 0.37), xytext=(0.03, 0.47), fontsize=6.5, color=TEXT,
            arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.6))
for key, offs in (("original", {"-J": (4, 4)}),
                  ("corregido", {"full": (6, -3), "-tau": (4, 3), "-entidad": (4, -6)})):
    for v, (dx, dy) in offs.items():
        X, P = data[key]["points"][v]
        ax.annotate(LABELS[v], (X, P), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=TEXT,
                    ha="right" if dx < 0 else "left")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Exhaustiveness (mean over 13 queries)")
ax.set_ylabel("Evidence precision")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), frameon=False, fontsize=7, handletextpad=0.3)
fig.tight_layout()
DEST.mkdir(parents=True, exist_ok=True)
fig.savefig(DEST / "fig_feasibility.pdf")
fig.savefig(DEST / "fig_feasibility.png", dpi=200)
(OUT / "feasibility.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
print("ok", {k: round(v["ceiling"], 3) for k, v in data.items()})
