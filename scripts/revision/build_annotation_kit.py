"""Paquete de anotación para el conjunto de prueba independiente (Frontiers R2.01, R1.05, R1.06, R1.16).

Genera en anotacion/:
  muestra_documentos_test.xlsx  ediciones estratificadas por año (2022-2026) y tipo de instrumento, EXCLUYENDO el
                                piloto y todas las ediciones usadas por los conjuntos de desarrollo (referencia y
                                sintético), con ruta local del PDF e instrumentos listados en su sumario.
  consultas_test_plantilla.xlsx plantilla para redactar las consultas (una hoja por anotador), con listas desplegables
                                para el tipo de consulta y la edición, y una hoja de cuotas por tipo con conteo automático.
  validacion_sinteticas_parafrasis.csv  copia de scripts/revision/out/validacion_parafrasis.csv (R2.03a).
Uso (desde la raíz):  python scripts/revision/build_annotation_kit.py
"""
import csv
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "ai")
sys.path.insert(0, "scripts/revision")
import rag  # noqa: E402
from common import load_golden  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

DEST = Path("anotacion")
DEST.mkdir(exist_ok=True)
PER_YEAR = {"2022": 18, "2023": 18, "2024": 18, "2025": 18, "2026": 12}   # 84 ediciones
TYPES = {"acuerdo": r"\bACUERDOS?\b", "resolución": r"\bRESOLUCI[ÓO]N(ES)?\b", "decreto": r"\bDECRETOS?\b",
         "ordenanza": r"\bORDENANZAS?\b", "oficio/circular": r"\b(OFICIOS?|CIRCULAR(ES)?)\b",
         "sentencia/dictamen": r"\b(SENTENCIAS?|DICT[ÁA]MEN(ES)?)\b"}

man = {r["documento"]: r for r in csv.DictReader(open("scripts/release/corpus_indexed.csv", encoding="utf-8"))}
dev_docs = {g["doc"] for g in load_golden()} | {
    s["doc"] for s in json.loads(Path("scripts/revision/out/synthetic_set.json").read_text(encoding="utf-8"))}
pilot = {d for d in man if " - 2026-01-" in d}
types = defaultdict(set)
with open("scripts/revision/cache/corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        if rag._is_sumario(c["text"]):
            for t, rx in TYPES.items():
                if re.search(rx, c["text"]):
                    types[c["document"]].add(t)

cands = defaultdict(list)
for d, r in man.items():
    if d in dev_docs or d in pilot:
        continue
    cands[r["fecha"][:4]].append(d)

rng = random.Random(20261215)
sample = []
for year, k in PER_YEAR.items():
    pool = sorted(cands[year])
    rng.shuffle(pool)
    chosen, have = [], Counter()
    # voraz: prioriza ediciones que aportan tipos de instrumento poco cubiertos en el año, y repartidas por mes
    months = Counter()
    while len(chosen) < k and pool:
        def gain(d):
            m = man[d]["fecha"][5:7]
            return (sum(1 / (1 + have[t]) for t in types[d]) - 0.5 * months[m], rng.random())
        pool.sort(key=gain, reverse=True)
        d = pool.pop(0)
        chosen.append(d)
        have.update(types[d])
        months[man[d]["fecha"][5:7]] += 1
    sample += sorted(chosen, key=lambda d: man[d]["fecha"])

# ---- muestra de documentos ----------------------------------------------------------------------------------
wb = Workbook()
ws = wb.active
ws.title = "Ediciones"
hdr = ["n", "edición", "fecha", "año", "páginas", "chunks", "instrumentos en el sumario", "archivo PDF (ruta local)",
       "uuid del portal", "sha256"]
ws.append(hdr)
for i, d in enumerate(sample, 1):
    r = man[d]
    ws.append([i, d, r["fecha"], r["fecha"][:4], int(r["paginas"]), int(r["chunks"]), ", ".join(sorted(types[d])) or "(no detectado)",
               f'{r["carpeta"]}/{r["archivo"]}', r["uuid_portal"], r["sha256"]])
for c in ws[1]:
    c.font = Font(bold=True)
    c.fill = PatternFill("solid", fgColor="DDEBF7")
for col, w in zip("ABCDEFGHIJ", [5, 40, 12, 6, 9, 8, 45, 60, 38, 20]):
    ws.column_dimensions[col].width = w
ws.freeze_panes = "A2"
s2 = wb.create_sheet("Resumen")
s2.append(["año", "ediciones"])
for y, n in sorted(Counter(man[d]["fecha"][:4] for d in sample).items()):
    s2.append([y, n])
s2.append([])
s2.append(["tipo de instrumento", "ediciones que lo contienen"])
for t in TYPES:
    s2.append([t, sum(t in types[d] for d in sample)])
s2.append([])
s2.append(["Excluidas: piloto (20) y ediciones de los conjuntos de desarrollo", len(pilot | dev_docs)])
wb.save(DEST / "muestra_documentos_test.xlsx")

# ---- plantilla de consultas ---------------------------------------------------------------------------------
QTYPES = ["factual-literal", "semántica (paráfrasis)", "por entidad (nº de instrumento)", "multi-documento",
          "ambigua", "no respondible"]
QUOTA = {"factual-literal": 12, "semántica (paráfrasis)": 12, "por entidad (nº de instrumento)": 12,
         "multi-documento": 10, "ambigua": 8, "no respondible": 12}
wb = Workbook()
ins = wb.active
ins.title = "Instrucciones"
for line in [
    "Plantilla de redacción de consultas del conjunto de PRUEBA. Lea primero anotacion/GUIA_ANOTACION.md.",
    "1. Cada anotador redacta en su propia hoja (Consultas_A1 o Consultas_A2), sin ver las respuestas del sistema.",
    "2. Use solo ediciones de la hoja 'Ediciones' (lista desplegable). Para multi-documento, escriba las demás en 'otras ediciones'.",
    "3. Tipo semántica: NO copie palabras distintivas del texto; formule la pregunta como la haría un usuario.",
    "4. Tipo no respondible: la respuesta NO está en el corpus (ver guía, §3.6); deje vacías ediciones y páginas.",
    "5. La hoja 'Cuotas' cuenta cuántas consultas lleva cada anotador por tipo.",
    "6. Al terminar, NO edite más el archivo: se congela con su huella SHA-256 (scripts/revision/freeze_test_set.py).",
]:
    ins.append([line])
ins.column_dimensions["A"].width = 130
ed = wb.create_sheet("Ediciones")
ed.append(["edición", "fecha", "instrumentos en el sumario"])
for d in sample:
    ed.append([d, man[d]["fecha"], ", ".join(sorted(types[d]))])
ed.column_dimensions["A"].width = 42
ed.column_dimensions["C"].width = 50
tp = wb.create_sheet("Tipos")
for t in QTYPES:
    tp.append([t])
cols = ["id", "tipo", "pregunta", "edición principal", "páginas (p. ej. 12-14)", "otras ediciones (multi-documento)",
        "respuesta esperada (breve)", "palabras clave imprescindibles (separadas por ;)", "instrumento citado (si aplica)",
        "notas / por qué es ambigua o no respondible"]
for a in ("A1", "A2"):
    ws = wb.create_sheet(f"Consultas_{a}")
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="E2EFDA")
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for i in range(2, 62):
        ws.cell(i, 1).value = f"{a}-{i - 1:02d}"
    dv1 = DataValidation(type="list", formula1=f"=Tipos!$A$1:$A${len(QTYPES)}", allow_blank=True)
    dv2 = DataValidation(type="list", formula1=f"=Ediciones!$A$2:$A${len(sample) + 1}", allow_blank=True)
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add("B2:B61")
    dv2.add("D2:D61")
    for col, w in zip("ABCDEFGHIJ", [8, 26, 60, 40, 14, 30, 45, 35, 22, 35]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "C2"
cu = wb.create_sheet("Cuotas")
cu.append(["tipo", "meta total (A1 + A2)", "A1", "A2", "total", "falta"])
for i, t in enumerate(QTYPES, 2):
    cu.append([t, QUOTA[t], f'=COUNTIF(Consultas_A1!$B:$B,A{i})', f'=COUNTIF(Consultas_A2!$B:$B,A{i})',
               f"=C{i}+D{i}", f"=MAX(0,B{i}-E{i})"])
n = len(QTYPES) + 2
cu.append(["TOTAL", f"=SUM(B2:B{n - 1})", f"=SUM(C2:C{n - 1})", f"=SUM(D2:D{n - 1})", f"=SUM(E2:E{n - 1})",
           f"=SUM(F2:F{n - 1})"])
cu.column_dimensions["A"].width = 32
wb.save(DEST / "consultas_test_plantilla.xlsx")

shutil.copy("scripts/revision/out/validacion_parafrasis.csv", DEST / "validacion_sinteticas_parafrasis.csv")
print("ediciones", len(sample), Counter(man[d]["fecha"][:4] for d in sample))
print("tipos", {t: sum(t in types[d] for d in sample) for t in TYPES})
print("excluidas", len(pilot | dev_docs))
