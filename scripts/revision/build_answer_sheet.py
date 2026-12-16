"""R1.08 / R2.05a: hoja de evaluación humana de respuestas (GUIA_ANOTACION.md §5).

Lee corridas e2e (*.jsonl con respuesta completa y fuentes) y escribe anotacion/evaluacion_respuestas.xlsx con una
hoja por anotador (Respuestas_A1, Respuestas_A2): una fila por respuesta, con la pregunta, la respuesta esperada y sus
palabras clave, la respuesta del sistema y el texto de los chunks que el generador recibió. Columnas a llenar:
Corrección, Completitud y Fidelidad (0/1/2) y, si la respuesta es una abstención, "Abstención correcta" (Sí/No).
Anotación ciega y en orden aleatorio (semilla 2026); la clave va en anotacion/evaluacion_respuestas_CLAVE.csv.
Uso (desde la raíz):
  python scripts/revision/build_answer_sheet.py e2e_numctx_test_original.jsonl@ctx=8192 e2e_numctx_test_corregido.jsonl@ctx=8192
  (mismo formato de filtro que build_citation_sheet.py: archivo@campo=valor[,campo=valor])
"""
import csv
import json
import random
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).parent))
from build_citation_sheet import CORPUS, OUTD, parse_filter  # noqa: E402

ROOT = Path(".")
DEST = ROOT / "anotacion/evaluacion_respuestas.xlsx"
KEY = ROOT / "anotacion/evaluacion_respuestas_CLAVE.csv"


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
    if not runs:
        sys.exit("Ninguna corrida cumple el filtro.")
    if any("sources" not in r for r in runs):
        sys.exit("Alguna corrida no guarda las fuentes: use corridas hechas con los scripts actuales.")
    items = {}
    for name in ("golden_set.json", "test_set.json"):
        f = ROOT / "ai/eval" / name
        if f.exists():
            items.update({str(g["id"]): g for g in json.load(open(f, encoding="utf-8"))})
    need = {s["chunk_id"] for r in runs for s in r["sources"]}
    text = {}
    for line in open(CORPUS, encoding="utf-8"):
        c = json.loads(line)
        if c["id"] in need:
            text[c["id"]] = c["text"]
    random.Random(2026).shuffle(runs)

    wb = Workbook()
    ins = wb.active
    ins.title = "Instrucciones"
    for i, t in enumerate([
        "Evaluación de respuestas (GUIA_ANOTACION.md §5). Una fila por respuesta; no intente adivinar el sistema.",
        "Corrección: 0 incorrecta o contradice la norma; 1 parcialmente correcta o con un error menor; 2 correcta.",
        "Completitud: 0 omite lo esencial; 1 omite algún elemento; 2 completa (respecto de la respuesta esperada).",
        "Fidelidad: 0 afirma cosas que los chunks entregados no dicen; 1 parcial; 2 todo lo afirmado está en ellos.",
        "Si la respuesta es una abstención, deje las tres columnas vacías y marque 'Abstención correcta': Sí si la "
        "consulta es no respondible; No si la respuesta estaba en los chunks entregados.",
    ], start=1):
        ins.cell(i, 1, t).alignment = Alignment(wrap_text=True)
    ins.column_dimensions["A"].width = 120
    head = ["Código", "Pregunta", "Respuesta esperada", "Palabras clave", "Respuesta del sistema",
            "Chunks entregados al generador", "Corrección (0/1/2)", "Completitud (0/1/2)", "Fidelidad (0/1/2)",
            "Abstención correcta (Sí/No)", "Comentario"]
    keyrows = []
    for ann in ("A1", "A2"):
        ws = wb.create_sheet(f"Respuestas_{ann}")
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="DDEBF7")
        for k, r in enumerate(runs, start=1):
            it = items.get(str(r["id"]), {})
            ctx = "\n\n".join(f"[Fuente {i}] {s['document']} | pág. {s['page']}\n{text.get(s['chunk_id'], s.get('fragment', ''))}"
                              for i, s in enumerate(r["sources"], start=1))
            ws.append([f"A{k:04d}", it.get("question", ""), it.get("expected_answer") or "",
                       "; ".join(it.get("keywords", [])), r["answer"], ctx, "", "", "", "", ""])
            if ann == "A1":
                keyrows.append({"codigo": f"A{k:04d}", "archivo": r["_file"], "config": r.get("config", ""),
                                "modelo": r.get("model", ""), "ctx": r.get("ctx", ""), "semilla": r.get("seed", ""),
                                "consulta": r["id"], "expect": r.get("expect", ""), "abstained": r.get("abstained", ""),
                                "answer_ok_keywords": r.get("answer_ok", "")})
        for i, w in enumerate([8, 40, 40, 20, 70, 90, 11, 11, 11, 12, 30]):
            ws.column_dimensions[chr(65 + i)].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True)
        dv2 = DataValidation(type="list", formula1='"Sí,No"', allow_blank=True)
        ws.add_data_validation(dv)
        ws.add_data_validation(dv2)
        dv.add(f"G2:I{ws.max_row}")
        dv2.add(f"J2:J{ws.max_row}")
        ws.freeze_panes = "C2"
    DEST.parent.mkdir(exist_ok=True)
    wb.save(DEST)
    with open(KEY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(keyrows[0]))
        w.writeheader()
        w.writerows(keyrows)
    print(f"{DEST}: {len(runs)} respuestas por anotador; clave en {KEY}")


if __name__ == "__main__":
    main(sys.argv[1:])
