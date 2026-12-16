"""R1.09 / R2.05b: hoja de anotación del soporte de citas, oración por oración.

Lee una o más corridas e2e (*.jsonl) que guarden la respuesta completa y sus fuentes ("sources": chunk_id,
document, page) y escribe anotacion/citas_por_oracion.xlsx:
- Hoja "Oraciones": una fila por oración de cada respuesta no abstenida, con la pregunta, la oración, la cita que
  lleva (si lleva) y el texto COMPLETO del chunk citado (de scripts/revision/cache/corpus.jsonl). Los anotadores
  juzgan: ¿la oración es una afirmación que requiere cita? y ¿el chunk citado la sustenta (Sí / Parcial / No)?
- El sistema y la semilla de cada respuesta NO se muestran (anotación ciega); el orden de las respuestas es aleatorio
  (semilla 2026). La clave para desenmascarar va en anotacion/citas_por_oracion_CLAVE.csv (no se entrega a los
  anotadores).
Citas reconocidas: "[Fuente N]" (N-ésima fuente del contexto) y "[Registro Oficial No. X, pág. Y]" (se busca entre
las fuentes del contexto por número de edición y página; si no está, se marca "cita fuera del contexto").
Uso (desde la raíz):
  python scripts/revision/build_citation_sheet.py out1.jsonl[@filtro] [out2.jsonl[@filtro] ...]
  filtro opcional: campo=valor[,campo=valor], p. ej. e2e_numctx_corregido.jsonl@ctx=8192,seed=1
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(".")
OUTD = ROOT / "scripts/revision/out"
CORPUS = ROOT / "scripts/revision/cache/corpus.jsonl"
DEST = ROOT / "anotacion/citas_por_oracion.xlsx"
KEY = ROOT / "anotacion/citas_por_oracion_CLAVE.csv"

CIT = re.compile(r"\[([^\[\]]+)\]")
FUENTE = re.compile(r"^\s*Fuente\s+(\d+)\b", re.I)
RO = re.compile(r"Registro\s+Oficial\s+(?:No\.?|N[°º.]+|Nro\.?)\s*(\d+)\b.*?(?:p[áa]g(?:ina)?\.?:?|p\.)\s*(\d+)", re.I)
# Corte de oraciones como en ai/rag.py (_SENT_SPLIT_RE), protegiendo abreviaturas frecuentes.
ABBR = ["Nro.", "No.", "Art.", "Ing.", "Dr.", "Dra.", "Sr.", "Sra.", "Mgs.", "pág.", "Pág.", "Lcdo.", "Abg.", "Econ."]
SPLIT = re.compile(r"\n+|(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ\"“¿¡])")


def sentences(text):
    t = text
    for i, a in enumerate(ABBR):
        t = t.replace(a, f"§{i}§")
    out = []
    for s in SPLIT.split(t):
        for i, a in enumerate(ABBR):
            s = s.replace(f"§{i}§", a)
        s = s.strip(" -*•\t")
        if len(s) >= 3:
            out.append(s)
    # una cita suelta en su propia línea pertenece a la oración anterior
    merged = []
    for s in out:
        if merged and CIT.fullmatch(s.strip()):
            merged[-1] += " " + s
        else:
            merged.append(s)
    return merged


def parse_filter(arg):
    if "@" not in arg:
        return arg, {}
    path, flt = arg.split("@", 1)
    return path, dict(kv.split("=", 1) for kv in flt.split(","))


def main(args):
    runs = []
    for a in args:
        path, flt = parse_filter(a)
        p = Path(path) if Path(path).exists() else OUTD / path
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if all(str(r.get(k)) == v for k, v in flt.items()):
                r["_file"] = p.name
                runs.append(r)
    runs = [r for r in runs if r.get("sources") and str(r.get("abstained")) not in ("True",)]
    if not runs:
        sys.exit("No hay corridas con respuesta y fuentes que cumplan el filtro.")
    need = {s["chunk_id"] for r in runs for s in r["sources"]}
    text = {}
    for line in open(CORPUS, encoding="utf-8"):
        c = json.loads(line)
        if c["id"] in need:
            text[c["id"]] = c["text"]
    questions = {}
    for name in ("golden_set.json", "test_set.json"):   # ids del conjunto de prueba: "t001", ...
        f = ROOT / "ai/eval" / name
        if f.exists():
            questions.update({str(g["id"]): g["question"] for g in json.load(open(f, encoding="utf-8"))})

    random.Random(2026).shuffle(runs)
    wb = Workbook()
    ins = wb.active
    ins.title = "Instrucciones"
    for i, t in enumerate([
        "Anotación del soporte de citas (ver GUIA_ANOTACION.md, §5). Una fila por oración de cada respuesta.",
        "Col. 'Requiere cita': Sí si la oración afirma un hecho sobre la normativa; No si es conectiva, una "
        "introducción o una advertencia ('Según el contexto…', 'No hay información sobre…').",
        "Col. 'Sustenta': solo si la oración lleva cita. Sí = el texto del chunk citado dice lo que afirma la oración; "
        "Parcial = sustenta una parte o la afirmación es más fuerte que el texto; No = el chunk no lo dice o dice otra cosa.",
        "Si la cita está 'fuera del contexto', marque Sustenta = No.",
        "Si una oración sin cita requiere cita, deje 'Sustenta' vacío: cuenta para el recall de citas.",
        "No intente adivinar qué sistema produjo la respuesta; cada respuesta tiene solo un código.",
    ], start=1):
        ins.cell(i, 1, t).alignment = Alignment(wrap_text=True)
    ins.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Oraciones")
    head = ["Código respuesta", "Nº oración", "Pregunta", "Oración", "Cita", "Documento citado", "Página citada",
            "Texto del chunk citado", "Requiere cita (Sí/No)", "Sustenta (Sí/Parcial/No)", "Comentario"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDEBF7")
    key_rows = []
    n_sent = 0
    for k, r in enumerate(runs, start=1):
        code = f"R{k:04d}"
        key_rows.append({"codigo": code, "archivo": r["_file"], "config": r.get("config") or r.get("variant") or "",
                         "modelo": r.get("model", ""), "ctx": r.get("ctx", ""), "semilla": r.get("seed", ""),
                         "consulta": r["id"], "answer_ok": r.get("answer_ok", "")})
        srcs = r["sources"]
        for j, s in enumerate(sentences(r["answer"]), start=1):
            cits = CIT.findall(s)
            target, label = None, ""
            for c in cits:
                m = RO.search(c)          # 1) edición y página explícitas: se buscan en el contexto
                if m:
                    label = c
                    for src in srcs:
                        if re.search(rf"No\.\s*{m.group(1)}\b", src["document"]) and str(src["page"]) == m.group(2):
                            target = src
                            break
                    break
                m = FUENTE.match(c)       # 2) solo "Fuente N"
                if m and 1 <= int(m.group(1)) <= len(srcs):
                    target, label = srcs[int(m.group(1)) - 1], c
                    break
            # corchetes que no son citas (p. ej. [Artículo 17]) se ignoran
            chunk = text.get(target["chunk_id"], target.get("fragment", "")) if target else (
                "(cita fuera del contexto: ninguna fuente del contexto coincide)" if label else "")
            ws.append([code, j, questions.get(str(r["id"]), ""), s, label,
                       target["document"] if target else "", target["page"] if target else "", chunk, "", "", ""])
            n_sent += 1
    widths = [10, 6, 40, 60, 22, 26, 8, 90, 12, 14, 30]
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    dv1 = DataValidation(type="list", formula1='"Sí,No"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"Sí,Parcial,No"', allow_blank=True)
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"I2:I{ws.max_row}")
    dv2.add(f"J2:J{ws.max_row}")
    ws.freeze_panes = "D2"
    DEST.parent.mkdir(exist_ok=True)
    wb.save(DEST)
    with open(KEY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0]))
        w.writeheader()
        w.writerows(key_rows)
    print(f"{DEST}: {len(runs)} respuestas, {n_sent} oraciones; clave en {KEY}")


if __name__ == "__main__":
    main(sys.argv[1:])
