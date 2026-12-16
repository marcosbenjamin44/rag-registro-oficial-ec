"""Análisis del experimento max-passage (R2.02a / R1.11). Lee out/maxpassage.jsonl y, si existe, out/maxpassage_para.jsonl.

Para cada sistema (original, corregido) y conjunto (referencia, ampliado por estrato, parafraseado):
MRR@10 y R@5 de hybrid, mini (truncado, producción), maxp, con y sin filtro de entidad; diferencias pareadas
maxp − mini y maxp − hybrid con IC 95 % bootstrap. En el ampliado, además, por grupo de truncamiento
(out/diag_trunc_ce.json: términos de la pregunta solo en la cola del chunk fuente).
Salida: out/maxpassage_summary.json y out/maxpassage_resumen.md
"""
import json
import random
import sys

sys.path.insert(0, "scripts/revision")
from common import OUT, bootstrap_ci, mean  # noqa: E402

METHODS = ["hybrid", "mini", "mini-E", "maxp", "maxp-E", "first"]


def rr(k):
    return 0.0 if k is None or k > 10 else 1.0 / k


def r5(k):
    return 0.0 if k is None else float(k <= 5)


def paired(a, b, n=10000, seed=13):
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    k = len(d)
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return [mean(d), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]]


def load(name):
    p = OUT / name
    if not p.exists():
        return []
    # Dos cadenas corrieron a la vez el 15/12 (9:12-14:50) y duplicaron filas: se conserva la primera por consulta.
    rows, seen = [], set()
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        k = (r.get("set"), str(r["id"]))
        if k not in seen:
            seen.add(k)
            rows.append(r)
    return rows


base, para = load("maxpassage.jsonl"), load("maxpassage_para.jsonl")
groups = {}
diag = json.loads((OUT / "diag_trunc_ce.json").read_text(encoding="utf-8"))["synthetic_by_truncation_group"]
for d in diag["original"]["detail"]:
    groups[str(d["id"])] = d["group"]

subsets = {"referencia": [r for r in base if r["set"] == "golden"],
           "ampliado": [r for r in base if r["set"] == "synthetic"],
           "ampliado-puntual": [r for r in base if r["set"] == "synthetic" and r["stratum"] == "puntual"],
           "ampliado-entidad": [r for r in base if r["set"] == "synthetic" and r["stratum"] == "entidad"],
           "parafraseado": para}
for g in sorted(set(groups.values())):
    subsets["ampliado-" + g] = [r for r in base if r["set"] == "synthetic" and groups.get(str(r["id"])) == g]

res, md = {}, ["# Max-passage vs cross-encoder truncado (R2.02a)", "",
               f"Consultas: base {len(base)}, parafraseado {len(para)}. "
               f"Ventanas por chunk (media): {mean([r['windows']['corregido'] for r in base]) if base else float('nan'):.2f}. "
               f"Segundos por consulta (ambos sistemas): {mean([r['seconds'] for r in base + para]) if base else float('nan'):.0f}.", ""]
for sysname in ("original", "corregido"):
    md += [f"## Sistema {sysname}", "",
           "| Conjunto | n | hybrid | mini (prod.) | mini-E | maxp | maxp-E | maxp − mini [IC95] | maxp-E − mini-E [IC95] | maxp − hybrid [IC95] |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    res[sysname] = {}
    for name, rows in subsets.items():
        if not rows:
            continue
        v = {m: [rr(r["rank"][sysname][m]) for r in rows] for m in METHODS}
        r = {"n": len(rows), "MRR": {m: mean(x) for m, x in v.items()},
             "R5": {m: mean([r5(q["rank"][sysname][m]) for q in rows]) for m in METHODS},
             "MRR_ci": {m: list(bootstrap_ci(x)) for m, x in v.items()},
             "maxp_minus_mini": paired(v["maxp"], v["mini"]), "maxpE_minus_miniE": paired(v["maxp-E"], v["mini-E"]),
             "maxp_minus_hybrid": paired(v["maxp"], v["hybrid"]),
             "first_equals_mini": sum(q["rank"][sysname]["first"] == q["rank"][sysname]["mini"] for q in rows) / len(rows)}
        res[sysname][name] = r
        f = lambda d: f"{d[0]:+.2f} [{d[1]:+.2f}; {d[2]:+.2f}]"
        md.append(f"| {name} | {r['n']} | " + " | ".join(f"{r['MRR'][m]:.2f}" for m in METHODS[:5])
                  + f" | {f(r['maxp_minus_mini'])} | {f(r['maxpE_minus_miniE'])} | {f(r['maxp_minus_hybrid'])} |")
    md.append("")
md.append("MRR@10. 'first' (solo 1a ventana) coincide con 'mini' en: "
          + ", ".join(f"{s} {res[s]['ampliado']['first_equals_mini']:.0%}" for s in res if "ampliado" in res[s]))
(OUT / "maxpassage_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
(OUT / "maxpassage_resumen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
