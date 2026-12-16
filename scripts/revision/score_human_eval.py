"""Evaluación humana sobre el conjunto de referencia (R1.06, R1.08, R1.09, R2.05a/b) y revisión manual de paráfrasis (R2.03a).

Lee las hojas devueltas por los abogados en anotacion/recibido/ (mismo nombre que se entregó):
  evaluacion_respuestas_ref_A1.xlsx / _A2.xlsx   + anotacion/evaluacion_respuestas_ref_CLAVE.csv
  citas_por_oracion_ref_A1.xlsx    / _A2.xlsx    + anotacion/citas_por_oracion_ref_CLAVE.csv
  validacion_parafrasis_manual.xlsx              (una sola persona; sin kappa)
Escribe scripts/revision/out/human_eval_summary.json y una tabla en consola.

Controles de integridad: se rechaza (se informa y no se usa) una hoja con marcas de pre-anotación automática
("Pre-anotación", "IA") en los comentarios; se informan los minutos declarados. Las dos hojas deben ser independientes:
si dos anotadores coinciden en el 100 % de las filas y comentarios, se marca para revisión.

Uso: python scripts/revision/score_human_eval.py [carpeta_recibido]
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import openpyxl

from agreement import cohen, kripp
from common import OUT, mean

ROOT = Path(__file__).resolve().parents[2]
ANOT = ROOT / "anotacion"
REC = Path(sys.argv[1]) if len(sys.argv) > 1 else ANOT / "recibido"
SUSP = re.compile(r"pre-?anotaci|\bIA\b|generad[oa] por|chatgpt|claude|gpt", re.I)


def norm(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    if s == "":
        return None
    s = {"sí": "si", "s": "si", "yes": "si", "n": "no"}.get(s, s)
    try:
        return int(float(s))
    except ValueError:
        return s


def read_sheet(path, prefix):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = next(w for w in wb if w.title.startswith(prefix))
    head = [str(c.value or "").strip() for c in ws[1]]
    rows = [dict(zip(head, [c.value for c in r])) for r in ws.iter_rows(min_row=2) if r[0].value]
    minutes = None
    for w in wb:
        for r in w.iter_rows():
            for c in r:
                if isinstance(c.value, str) and c.value.lower().startswith("minutos dedicados"):
                    nxt = w.cell(row=c.row, column=c.column + 1).value
                    minutes = nxt if nxt not in (None, "") else minutes
    return head, rows, minutes


def col(head, start):
    return next(h for h in head if h.lower().startswith(start.lower()))


def key(path):
    return {r["codigo"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def integrity(rows, ccol):
    flagged = [r for r in rows if r.get(ccol) and SUSP.search(str(r[ccol]))]
    return len(flagged)


def load_pair(base, prefix):
    out = {}
    for a in ("A1", "A2"):
        p = REC / f"{base}_{a}.xlsx"
        if p.exists():
            out[a] = read_sheet(p, prefix)
    return out


S = {"answers": {}, "citations": {}, "paraphrase": {}, "warnings": []}

# ---------------------------------------------------------------- respuestas
K = key(ANOT / "evaluacion_respuestas_ref_CLAVE.csv")
P = load_pair("evaluacion_respuestas_ref", "Respuestas")
if P:
    crit = {"correccion": "Corrección", "completitud": "Completitud", "fidelidad": "Fidelidad", "abstencion": "Abstención"}
    lab = {}
    for a, (head, rows, minutes) in P.items():
        cc = col(head, "Comentario")
        nflag = integrity(rows, cc)
        S["answers"][f"minutos_{a}"] = minutes
        if nflag:
            S["warnings"].append(f"respuestas {a}: {nflag} comentarios con marca de pre-anotación automática; hoja excluida")
            continue
        lab[a] = {r[col(head, 'Código')]: {k: norm(r[col(head, v)]) for k, v in crit.items()} for r in rows}
    S["answers"]["anotadores_validos"] = sorted(lab)
    if len(lab) == 2:
        for k in crit:
            pairs = [(lab["A1"][c][k], lab["A2"][c][k]) for c in lab["A1"] if c in lab["A2"]]
            pairs = [p for p in pairs if None not in p]
            if pairs:
                po, kap = cohen(pairs)
                S["answers"][f"kappa_{k}"] = {"n": len(pairs), "acuerdo": po, "kappa": kap,
                                              "alfa_ordinal": kripp(pairs, k != "abstencion") if k != "abstencion" else None}
        same = sum(1 for c in lab["A1"] if lab["A1"][c] == lab["A2"].get(c))
        if lab["A1"] and same == len(lab["A1"]):
            S["warnings"].append("respuestas: A1 y A2 idénticas en todas las filas; verificar independencia")
    # media por sistema (promedio de anotadores válidos) y acuerdo humano vs criterio automático
    per_sys = defaultdict(lambda: defaultdict(list))
    auto_vs_h = []
    for c, kr in K.items():
        vals = [lab[a][c] for a in lab if c in lab[a]]
        if not vals:
            continue
        sysn = kr["config"].replace("_fuentes", "")
        for k in ("correccion", "completitud", "fidelidad"):
            xs = [v[k] for v in vals if isinstance(v[k], int)]
            if xs and kr["expect"] == "answer":
                per_sys[sysn][k].append(mean(xs))
        corr = [v["correccion"] for v in vals if isinstance(v["correccion"], int)]
        if corr and kr["expect"] == "answer":
            per_sys[sysn]["correcta_2"].append(mean([x == 2 for x in corr]))
            auto_vs_h.append((kr["answer_ok_keywords"] == "True", mean(corr) >= 1.5))
    S["answers"]["por_sistema"] = {s: {k: (mean(v), len(v)) for k, v in d.items()} for s, d in per_sys.items()}
    if auto_vs_h:
        S["answers"]["auto_vs_humano"] = {"n": len(auto_vs_h), "acuerdo": mean([a == b for a, b in auto_vs_h]),
                                          "kappa": cohen(auto_vs_h)[1],
                                          "auto_ok_humano_no": sum(a and not b for a, b in auto_vs_h),
                                          "auto_no_humano_ok": sum(b and not a for a, b in auto_vs_h)}

# ---------------------------------------------------------------- citas
KC = key(ANOT / "citas_por_oracion_ref_CLAVE.csv")
P = load_pair("citas_por_oracion_ref", "Oraciones")
if P:
    lab = {}
    for a, (head, rows, minutes) in P.items():
        S["citations"][f"minutos_{a}"] = minutes
        if integrity(rows, col(head, "Comentario")):
            S["warnings"].append(f"citas {a}: marcas de pre-anotación automática; hoja excluida")
            continue
        lab[a] = {(r[col(head, 'Código')], r[col(head, 'N')]): (norm(r[col(head, 'Requiere')]), norm(r[col(head, 'Sustenta')]))
                  for r in rows}
    S["citations"]["anotadores_validos"] = sorted(lab)
    if len(lab) == 2:
        for i, k in enumerate(("requiere_cita", "sustenta")):
            pairs = [(lab["A1"][x][i], lab["A2"][x][i]) for x in lab["A1"] if x in lab["A2"]]
            pairs = [p for p in pairs if None not in p]
            if pairs:
                po, kap = cohen(pairs)
                S["citations"][f"kappa_{k}"] = {"n": len(pairs), "acuerdo": po, "kappa": kap}
    per = defaultdict(lambda: defaultdict(int))
    for x in set().union(*[set(v) for v in lab.values()]) if lab else []:
        sysn = KC[x[0]]["config"].replace("_fuentes", "")
        for a in lab:
            if x in lab[a] and lab[a][x][1] is not None:
                per[sysn][lab[a][x][1]] += 1
    S["citations"]["sustenta_por_sistema"] = {s: dict(d) for s, d in per.items()}

# ---------------------------------------------------------------- paráfrasis (una persona)
p = REC / "validacion_parafrasis_manual.xlsx"
if p.exists():
    head, rows, minutes = read_sheet(p, "Validacion")
    S["paraphrase"]["minutos"] = minutes
    if integrity(rows, col(head, "comentario")):
        S["warnings"].append("paráfrasis: marcas de pre-anotación automática; hoja excluida")
    else:
        for c in ("validez_original", "respondible_con_chunk", "misma_intencion", "otro_pasaje_tambien_responde"):
            vals = [norm(r[c]) for r in rows if norm(r[c]) is not None]
            S["paraphrase"][c] = {str(v): vals.count(v) for v in sorted(set(vals), key=str)} | {"n": len(vals)}

json.dump(S, open(OUT / "human_eval_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(S, indent=1, ensure_ascii=False, default=str))
