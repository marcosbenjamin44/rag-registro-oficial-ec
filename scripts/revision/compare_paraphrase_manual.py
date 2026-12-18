"""Tabla de paráfrasis restringida por la revisión manual (R2.03a/b).

Lee anotacion/recibido/validacion_parafrasis_manual.xlsx (o, si no está, out/validacion_parafrasis_manual.csv; muestra de 40) y repite la comparación de
compare_paraphrase.py sobre: (a) la muestra completa, (b) las paráfrasis con misma_intencion = si,
(c) las que no. Salida: out/compare_paraphrase_manual.json
"""
import json
from pathlib import Path

import openpyxl

from common import OUT, bootstrap_ci, mean
from compare_paraphrase_lib import METHODS, SRC, para, paired, r5, rr

ROOT = Path(__file__).resolve().parents[2]
XLSX = ROOT / "anotacion/recibido/validacion_parafrasis_manual.xlsx"
if XLSX.exists():
    ws = openpyxl.load_workbook(XLSX)["Validacion"]
    H = [c.value for c in ws[1]]
    lab = {r[0]: dict(zip(H, r)) for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}
else:  # copia publicada de los juicios (sin el extracto del chunk): out/validacion_parafrasis_manual.csv
    import csv
    with open(OUT / "validacion_parafrasis_manual.csv", encoding="utf-8") as f:
        lab = {r["id"]: r for r in csv.DictReader(f) if r["id"]}
orig_of = {r["id"]: r["orig_id"] for r in para}


def run(sel):
    ids = [(orig_of[i], i) for i in sel if i in orig_of and i in SRC["para"][0]]
    out = {"n": len(ids), "methods": {}}
    vals = {}
    for m, (si, key) in METHODS.items():
        o = [rr(SRC["orig"][si].get(a, {}).get(key, "NA")) for a, _ in ids]
        p = [rr(SRC["para"][si].get(b, {}).get(key, "NA")) for _, b in ids]
        vals[m] = p
        lo, hi = bootstrap_ci(p)
        dr = paired(p, o)
        out["methods"][m] = {"MRR_orig": mean(o), "MRR_para": mean(p), "ci95_para": [lo, hi],
                             "R5_para": mean([r5(SRC["para"][si].get(b, {}).get(key, "NA")) for _, b in ids]),
                             "drop": {"diff": dr[0], "ci95": [dr[1], dr[2]]}}
    for m, p in vals.items():
        if m != "BM25":
            d = paired(vals["BM25"], p)
            out["methods"][m]["BM25_minus_method_para"] = {"diff": d[0], "ci95": [d[1], d[2]]}
    return out


si = lambda r, c: str(r.get(c) or "").strip().lower() in ("si", "sí")
subsets = {
    "muestra_40": list(lab),
    "misma_intencion_si": [i for i, r in lab.items() if si(r, "misma_intencion")],
    "misma_intencion_no": [i for i, r in lab.items() if not si(r, "misma_intencion")],
    "intencion_si_y_original_valida_respondible": [i for i, r in lab.items() if si(r, "misma_intencion")
                                                    and str(r.get("validez_original")).lower() == "valida"
                                                    and si(r, "respondible_con_chunk")],
}
res = {k: run(v) for k, v in subsets.items()}
for k, v in res.items():
    print(f"\n== {k} (n={v['n']})")
    for m, d in v["methods"].items():
        b = d.get("BM25_minus_method_para")
        print(f"  {m:44} orig {d['MRR_orig']:.2f} para {d['MRR_para']:.2f} [{d['ci95_para'][0]:.2f},{d['ci95_para'][1]:.2f}]"
              + (f"  BM25-m {b['diff']:+.2f} [{b['ci95'][0]:+.2f},{b['ci95'][1]:+.2f}]" if b else ""))
(OUT / "compare_paraphrase_manual.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
