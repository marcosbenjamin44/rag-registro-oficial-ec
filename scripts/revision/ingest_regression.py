"""Costo de ingesta por lote controlando por OCR (pendiente del revisor §VI-D1).

Por lote mensual: duración total, archivos, fragmentos nuevos, páginas con OCR
(claves de ai/ocr/cache.json) y fragmentos acumulados. Ajusta por MCO
  duración = b0 + b1*páginas_OCR + b2*fragmentos_nuevos + b3*acumulado
y reporta b3 con su IC del 95 %. Los lotes reintentados tras un fallo reutilizan
el OCR en caché, por lo que se controlan con una variable indicadora o se excluyen.

Uso: python scripts/revision/ingest_regression.py
Salida: scripts/revision/out/ingest_regression.json
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common import CACHE, OUT, ROOT

MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
         "agosto": 8, "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}
summ = json.loads((ROOT / "scripts/ingest_batches_summary.json").read_text(encoding="utf-8"))
ocr = json.loads((ROOT / "ai/ocr/cache.json").read_text(encoding="utf-8"))
ocr_by_file = Counter(k.split("::")[0] for k in ocr)

file_batch, pages_by_batch = {}, Counter()
with (CACHE / "corpus.jsonl").open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        p = (r["source_path"] or "").replace("\\", "/").split("/")
        if len(p) >= 4:
            file_batch[p[-1]] = f"{p[1]}-{p[2]}"
ocr_batch = Counter()
for fn, n in ocr_by_file.items():
    if fn in file_batch:
        ocr_batch[file_batch[fn]] += n

retried = set(re.findall(r"ERROR (\d{4}-\w+) tras", (ROOT / "scripts/ingest_batches.log").read_text(encoding="utf-8")))
order = sorted(summ, key=lambda k: (int(k.split("-")[0]), MESES[k.split("-")[1]]))
rows, cum = [], 1044
for k in order:
    v = summ[k]
    if v["n_new_docs"] == 0:
        continue
    cum += v["n_new_chunks"]
    rows.append({"batch": k, "dur": v["duration_s"], "files": v["n_files"], "chunks": v["n_new_chunks"],
                 "ocr_pages": ocr_batch.get(k, 0), "cum": cum, "retried": int(k in retried)})

def ols(rows, names, cols):
    y = np.array([r["dur"] for r in rows])
    X = np.column_stack([np.ones(len(rows))] + [[r[c] for r in rows] for c in cols])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    se = np.sqrt(np.diag(resid @ resid / dof * np.linalg.inv(X.T @ X)))
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    t = {51: 2.008, 50: 2.009, 37: 2.026, 38: 2.024, 39: 2.023, 40: 2.021}.get(dof, 2.02)
    return {"n": len(y), "dof": dof, "r2": r2,
            "coef": {n: {"b": b, "se": s, "ci95": [b - t * s, b + t * s]} for n, b, s in zip(names, beta, se)}}


cols = ["ocr_pages", "chunks", "cum"]
names = ["intercepto"] + cols
fresh = [r for r in rows if not r["retried"]]
res = {"todos_con_dummy": ols(rows, names + ["retried"], cols + ["retried"]),
       "solo_no_reintentados": ols(fresh, names, cols),
       "n_retried": sum(r["retried"] for r in rows),
       "corr_dur_ocr_fresh": float(np.corrcoef([r["dur"] for r in fresh], [r["ocr_pages"] for r in fresh])[0, 1]),
       "corr_dur_cum_fresh": float(np.corrcoef([r["dur"] / r["files"] for r in fresh], [r["cum"] for r in fresh])[0, 1]),
       "total_ocr_pages": sum(r["ocr_pages"] for r in rows), "rows": rows}
(OUT / "ingest_regression.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
