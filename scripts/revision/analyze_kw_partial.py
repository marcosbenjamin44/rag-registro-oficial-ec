"""R2.05a / R2.05b: recall parcial de palabras clave y descomposición de desenlaces (Tabla VII revisada).

Fuente: out/e2e_numctx_{original,corregido}.jsonl (15 consultas de referencia, 5 repeticiones, semillas 1-5,
ventana de contexto por defecto del servidor y 8192). Solo las 13 consultas con respuesta (expect == 'answer').
- kw_recall_ok: recall parcial de palabras clave con las abstenciones puntuadas como 0 (el kw_recall registrado
  da crédito a abstenciones que repiten palabras de la pregunta).
- Desenlace de cada corrida: correcto | casi (falta exactamente 1 palabra clave) | incorrecto (faltan >= 2) |
  abstención con evidencia en contexto | abstención sin evidencia en contexto.
- IC 95 %: bootstrap percentil sobre consultas (10 000 remuestreos, semilla 13); repeticiones promediadas por consulta.
Salida: out/kw_partial.json y out/kw_partial_resumen.md
Uso (desde la raíz): python scripts/revision/analyze_kw_partial.py
"""
import ast
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("scripts/revision/out")
CATS = ["correct", "near_miss", "incorrect", "abst_ev", "abst_noev"]


def outcome(r):
    if r["answer_ok"]:
        return "correct"
    if r["abstained"]:
        return "abst_ev" if r["in_ctx"] else "abst_noev"
    return "near_miss" if len(r["missing_kw"]) == 1 else "incorrect"


def load(cfg):
    rows = []
    for line in open(OUT / f"e2e_numctx_{cfg}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["expect"] != "answer":
            continue
        for k in ("answer_ok", "abstained", "in_ctx"):
            if isinstance(r[k], str):
                r[k] = r[k] == "True"
        if isinstance(r["missing_kw"], str):
            r["missing_kw"] = ast.literal_eval(r["missing_kw"])
        r["kw_recall"] = float(r["kw_recall"])
        r["kw_ok"] = 0.0 if r["abstained"] else r["kw_recall"]
        r["out"] = outcome(r)
        rows.append(r)
    return rows


def per_query(rows, ctx, f):
    d = defaultdict(list)
    for r in rows:
        if str(r["ctx"]) == ctx:
            d[r["id"]].append(f(r))
    return {q: float(np.mean(v)) for q, v in d.items()}


rng = np.random.default_rng(13)


def boot(vals, B=10000):
    v = np.array(vals)
    idx = rng.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_diff(a, b, B=10000):
    qs = sorted(a)
    d = np.array([b[q] - a[q] for q in qs])
    return boot(d, B)


data = {c: load(c) for c in ("original", "corregido")}
res = {}
for ctx in ("default", "8192"):
    for cfg, rows in data.items():
        key = f"{cfg}|{ctx}"
        sel = [r for r in rows if str(r["ctx"]) == ctx]
        res[key] = {"n_runs": len(sel), "n_queries": len({r['id'] for r in sel}),
                    "strict_acc": boot(list(per_query(rows, ctx, lambda r: float(r["answer_ok"])).values())),
                    "kw_partial_raw": boot(list(per_query(rows, ctx, lambda r: r["kw_recall"]).values())),
                    "kw_partial": boot(list(per_query(rows, ctx, lambda r: r["kw_ok"]).values())),
                    "outcomes": {c: sum(r["out"] == c for r in sel) for c in CATS}}
    a = {"acc": per_query(data["original"], ctx, lambda r: float(r["answer_ok"])),
         "kw": per_query(data["original"], ctx, lambda r: r["kw_ok"])}
    b = {"acc": per_query(data["corregido"], ctx, lambda r: float(r["answer_ok"])),
         "kw": per_query(data["corregido"], ctx, lambda r: r["kw_ok"])}
    res[f"diff|{ctx}"] = {"strict_acc": boot_diff(a["acc"], b["acc"]), "kw_partial": boot_diff(a["kw"], b["kw"])}

# R2.05b: transición por corrida emparejada (misma consulta, semilla y ventana) original -> corregido
trans = {}
for ctx in ("default", "8192"):
    o = {(r["id"], r["seed"]): r["out"] for r in data["original"] if str(r["ctx"]) == ctx}
    c = {(r["id"], r["seed"]): r["out"] for r in data["corregido"] if str(r["ctx"]) == ctx}
    t = defaultdict(int)
    for k in o:
        t[f"{o[k]}->{c[k]}"] += 1
    trans[ctx] = dict(sorted(t.items(), key=lambda x: -x[1]))
res["transitions"] = trans
json.dump(res, open(OUT / "kw_partial.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def f3(x):
    return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"


L = ["# Recall parcial de palabras clave y desenlaces (13 consultas con respuesta × 5 repeticiones)", "",
     "| Config | Ventana | Exactitud estricta | Recall parcial kw (abst.=0) | kw registrado | correcto | casi (falta 1) | incorrecto | abst. con evidencia | abst. sin evidencia |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for ctx in ("default", "8192"):
    for cfg in ("original", "corregido"):
        x = res[f"{cfg}|{ctx}"]
        oc = x["outcomes"]
        L.append(f"| {cfg} | {ctx} | {f3(x['strict_acc'])} | {f3(x['kw_partial'])} | {x['kw_partial_raw'][0]:.3f} | "
                 + " | ".join(str(oc[c]) for c in CATS) + " |")
L += ["", "Diferencia corregido − original (emparejada por consulta):"]
for ctx in ("default", "8192"):
    d = res[f"diff|{ctx}"]
    L.append(f"- {ctx}: exactitud {f3(d['strict_acc'])}; recall parcial {f3(d['kw_partial'])}")
L += ["", "Transiciones por corrida emparejada original → corregido:"]
for ctx in ("default", "8192"):
    L.append(f"- {ctx}: " + "; ".join(f"{k}: {v}" for k, v in trans[ctx].items()))
(OUT / "kw_partial_resumen.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
