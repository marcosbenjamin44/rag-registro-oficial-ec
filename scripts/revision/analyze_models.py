"""R1.13: análisis de la comparación de generadores (out/e2e_models.jsonl).

Sistema corregido, num_ctx 8192, T = 0.1, semillas 1-5, 15 consultas de referencia (13 con respuesta, 2 fuera del
corpus). Misma recuperación y mismos prompts (escritos para Qwen2.5 7B) para todos los modelos.
Métricas por modelo: exactitud estricta (13 con respuesta), recall parcial de palabras clave (abstención = 0),
abstenciones con evidencia en contexto, abstención correcta en las 2 consultas fuera del corpus, tiempo de generación.
IC 95 %: bootstrap percentil sobre consultas (10 000, semilla 13); diferencias emparejadas por consulta frente a
qwen2.5:7b. Salida: out/e2e_models_summary.json y out/e2e_models_resumen.md
Uso (desde la raíz): python scripts/revision/analyze_models.py
"""
import ast
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("scripts/revision/out")
MODELS = ["qwen2.5:7b", "llama3.1:8b", "mistral:7b", "qwen2.5:3b"]
B = lambda v: v in (True, "True")  # noqa: E731

rows = {}
for line in open(OUT / "e2e_models.jsonl", encoding="utf-8"):
    r = json.loads(line)
    rows[(r["model"], str(r["rep"]), str(r["id"]))] = r  # última fila por clave (retomas)

rng = np.random.default_rng(13)


def boot(v, n=10000):
    """Mismo bootstrap que el resto del artículo: semilla 13 nueva en cada llamada, percentiles por índice."""
    import random
    v = [float(x) for x in v]
    r = random.Random(13)
    m = sorted(sum(v[r.randrange(len(v))] for _ in v) / len(v) for _ in range(n))
    return [sum(v) / len(v), m[int(0.025 * n) - 1], m[int(0.975 * n) - 1]]


def perq(m, f, expect="answer"):
    d = defaultdict(list)
    for (mm, _, q), r in rows.items():
        if mm == m and (r["expect"] == "answer") == (expect == "answer"):
            d[q].append(f(r))
    return {q: float(np.mean(v)) for q, v in d.items()}


def kw(r):
    if B(r["abstained"]):
        return 0.0
    return float(r["kw_recall"])


res = {}
base_acc = perq(MODELS[0], lambda r: float(B(r["answer_ok"])))
base_kw = perq(MODELS[0], kw)
for m in MODELS:
    sel = [r for (mm, _, _), r in rows.items() if mm == m]
    ans = [r for r in sel if r["expect"] == "answer"]
    una = [r for r in sel if r["expect"] != "answer"]
    acc = perq(m, lambda r: float(B(r["answer_ok"])))
    k = perq(m, kw)
    qs = sorted(acc)
    res[m] = {
        "runs": len(sel),
        "correct": sum(B(r["answer_ok"]) for r in ans), "answerable_runs": len(ans),
        "acc": boot(list(acc.values())), "kw_partial": boot(list(k.values())),
        "abst_with_evidence": sum(B(r["abstained"]) and B(r["in_ctx"]) for r in ans),
        "abst_without_evidence": sum(B(r["abstained"]) and not B(r["in_ctx"]) for r in ans),
        "near_miss": sum((not B(r["answer_ok"])) and (not B(r["abstained"]))
                         and len(r["missing_kw"] if isinstance(r["missing_kw"], list)
                                 else ast.literal_eval(r["missing_kw"])) == 1 for r in ans),
        "unanswerable_abstained": sum(B(r["abstained"]) for r in una), "unanswerable_runs": len(una),
        "t_gen_mean": float(np.mean([float(r["t_ask"]) for r in sel])),
        "t_gen_median": float(np.median([float(r["t_ask"]) for r in sel])),
        "diff_acc_vs_qwen7b": boot([acc[q] - base_acc[q] for q in qs]),
        "diff_kw_vs_qwen7b": boot([k[q] - base_kw[q] for q in qs]),
        "per_query_acc": acc,
    }
json.dump(res, open(OUT / "e2e_models_summary.json", "w", encoding="utf-8"), indent=1)


def f(x, p=1):
    return f"{100*x[0]:.{p}f} [{100*x[1]:.{p}f}, {100*x[2]:.{p}f}]"


L = ["# Comparación de generadores (sistema corregido, num_ctx 8192, T 0.1, 5 semillas)", "",
     "| Modelo | Correctas | Exactitud % [IC] | Δ vs qwen2.5:7b (pp) | Recall parcial % | Abst. con evidencia | Falta 1 kw | Fuera de corpus: abstiene | t gen. media/mediana (s) |",
     "|---|---|---|---|---|---|---|---|---|"]
for m in MODELS:
    x = res[m]
    L.append(f"| {m} | {x['correct']}/{x['answerable_runs']} | {f(x['acc'])} | "
             + ("—" if m == MODELS[0] else f(x['diff_acc_vs_qwen7b']))
             + f" | {f(x['kw_partial'])} | {x['abst_with_evidence']} | {x['near_miss']} | "
               f"{x['unanswerable_abstained']}/{x['unanswerable_runs']} | {x['t_gen_mean']:.1f} / {x['t_gen_median']:.1f} |")
L += ["", "Exactitud por consulta (fracción de 5 corridas):", "",
      "| q | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
for q in sorted(res[MODELS[0]]["per_query_acc"], key=int):
    L.append(f"| {q} | " + " | ".join(f"{res[m]['per_query_acc'][q]:.1f}" for m in MODELS) + " |")
(OUT / "e2e_models_resumen.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
