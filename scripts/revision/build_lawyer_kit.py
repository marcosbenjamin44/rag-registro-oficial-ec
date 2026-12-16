"""Paquete de entrega a los dos abogados (Frontiers R2.01, R1.05, R1.06): 50 consultas cada uno.

Lee anotacion/muestra_documentos_test.xlsx (84 ediciones, de build_annotation_kit.py) y reparte las ediciones entre
los anotadores (A1 = filas impares, A2 = pares; 42 cada uno, mismas proporciones por año) para que no escriban sobre
las mismas ediciones. Escribe, por anotador:
  anotacion/entrega_A1/consultas_A1.xlsx   instrucciones completas, sus ediciones, hoja Consultas_A1 (50 filas)
                                           con listas desplegables, columna de minutos y hoja de cuotas.
  anotacion/entrega_A1/PDFs/RO_<n>_<fecha>.pdf  copias de sus 42 PDF con nombre legible.
Al recibirlos, merge:  python scripts/revision/build_lawyer_kit.py merge entrega_A1.xlsx entrega_A2.xlsx
  -> anotacion/consultas_test_final.xlsx (formato que esperan freeze_test_set.py y build_test_set.py).
Uso (desde la raíz):  python scripts/revision/build_lawyer_kit.py
"""
import re
import shutil
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

DEST = Path("anotacion")
N_ROWS = 50
QTYPES = ["factual-literal", "semántica (paráfrasis)", "por entidad (nº de instrumento)", "multi-documento",
          "ambigua", "no respondible"]
QUOTA = dict(zip(QTYPES, [9, 9, 9, 7, 6, 10]))   # por abogado; 50 = 40 respondibles + 10 no respondibles
COLS = ["id", "tipo", "pregunta", "edición principal", "páginas (p. ej. 12-14)", "otras ediciones (multi-documento)",
        "respuesta esperada (breve)", "palabras clave imprescindibles (separadas por ;)", "instrumento citado (si aplica)",
        "notas / por qué es ambigua o no respondible", "minutos dedicados"]

INSTR = [
    ("INSTRUCCIONES PARA REDACTAR LAS PREGUNTAS", "h"),
    ("Objetivo: construir un conjunto de preguntas de prueba, escritas por abogados, para evaluar un sistema que "
     "responde consultas sobre el Registro Oficial del Ecuador (ediciones ordinarias 2022-2026). Sus preguntas y "
     "respuestas esperadas son la «verdad de referencia» contra la que se medirá el sistema.", ""),
    ("REGLAS IMPORTANTES", "h"),
    ("1. Trabaje solo. No comparta sus preguntas con el otro abogado hasta que ambos terminen.", ""),
    ("2. No use el sistema que se evalúa ni ninguna herramienta de IA (ChatGPT, Copilot, Gemini, etc.) para redactar "
     "preguntas o respuestas. Deben ser de su autoría.", ""),
    ("3. Use solo las ediciones de la hoja «Mis_ediciones» (sus PDF están en la carpeta PDFs). Máximo 2 preguntas "
     "por edición.", ""),
    ("4. Escriba 50 preguntas en la hoja de consultas, respetando las cantidades por tipo de la hoja «Cuotas».", ""),
    ("5. Cuando entregue el archivo, ya no lo modifique: se registra su huella digital y queda congelado.", ""),
    ("CÓMO LLENAR CADA FILA", "h"),
    ("• tipo: elija de la lista (ver tipos abajo).", ""),
    ("• pregunta: como la haría un abogado, un funcionario o un ciudadano. Que tenga una respuesta concreta (un dato, "
     "plazo, monto, entidad, fecha, obligación). Evite preguntas de sí/no sin dato y preguntas sobre el sumario o índice.", ""),
    ("• edición principal: elija de la lista la edición donde está la respuesta.", ""),
    ("• páginas: número de página DEL VISOR DE PDF (la que muestra el lector, contando la portada como 1), no el número "
     "impreso en la hoja. Rango «12-14» o lista «12,15».", ""),
    ("• otras ediciones: solo en multi-documento. Pueden ser de sus ediciones o de CUALQUIER otra edición ordinaria del "
     "Registro Oficial de enero 2022 a septiembre 2026 (p. ej. donde se publicó la norma reformada; puede descargarla de "
     "registroficial.gob.ec). Escriba número y fecha de cada una, separadas por «;», con este formato: «Registro Oficial "
     "No. 512 - 2024-03-15». No use suplementos ni ediciones especiales: no forman parte del sistema.", ""),
    ("• respuesta esperada: una o dos frases con la respuesta correcta.", ""),
    ("• palabras clave imprescindibles: de 1 a 4 datos sin los cuales la respuesta sería incorrecta (un número, "
     "plazo, monto, nombre de entidad o fecha), separados por «;». Escríbalos tal como aparecen en el PDF. No ponga "
     "palabras genéricas como «resolución» o «ministerio».", ""),
    ("• instrumento citado: si la pregunta nombra uno, p. ej. «Resolución Nro. SEPS-IGT-2024-0012».", ""),
    ("• notas: obligatorio en ambiguas (escriba las lecturas posibles y cuál considera principal) y en no "
     "respondibles (por qué el corpus no la responde).", ""),
    ("• minutos dedicados: tiempo aproximado que le tomó la pregunta (se reporta como costo en el artículo).", ""),
    ("TIPOS DE PREGUNTA", "h"),
    ("• factual-literal: pide un dato concreto usando palabras que también usa el texto. Ej. de forma: «¿Cuál es el "
     "plazo para…?»", ""),
    ("• semántica (paráfrasis): el mismo tipo de dato, pero SIN las palabras distintivas del texto (sinónimos, "
     "lenguaje no técnico, otra estructura). Ej.: el texto dice «contribuyentes» → «¿cuánto tiempo tiene un negocio "
     "para…?»", ""),
    ("• por entidad (nº de instrumento): nombra un acuerdo, resolución, ordenanza, etc. por su número o su emisor y "
     "pregunta por su contenido.", ""),
    ("• multi-documento: la respuesta completa requiere dos o más ediciones o instrumentos (p. ej. una norma y su "
     "reforma, o dos entidades que regulan lo mismo).", ""),
    ("• ambigua: admite más de una lectura razonable; anote las lecturas en «notas».", ""),
    ("• no respondible: plausible para un usuario, pero el corpus NO tiene la respuesta: hechos posteriores a "
     "septiembre de 2026, normas que no se publican en ediciones ordinarias, o un dato que la norma no fija aunque el "
     "tema sí aparezca. Deje vacías edición y páginas. Verifique en sus PDF que la respuesta no está. Nada absurdo ni "
     "fuera del ámbito normativo.", ""),
    ("QUÉ SIGUE DESPUÉS", "h"),
    ("Cuando los dos terminen, se correrán las 100 preguntas en el sistema. Recibirá un segundo Excel con las "
     "respuestas del sistema (sin indicar qué versión las produjo y en orden aleatorio) para calificarlas. Ambos "
     "abogados califican TODAS las respuestas, incluidas las preguntas del otro, para poder medir el acuerdo entre "
     "evaluadores.", ""),
]


def build():
    ms = load_workbook(DEST / "muestra_documentos_test.xlsx")["Ediciones"]
    rows = [r for r in ms.iter_rows(min_row=2, values_only=True) if r[1]]
    for k, a in enumerate(("A1", "A2")):
        mine = rows[k::2]
        out = DEST / f"entrega_{a}"
        (out / "PDFs").mkdir(parents=True, exist_ok=True)
        wb = Workbook()
        ins = wb.active
        ins.title = "Instrucciones"
        for text, kind in INSTR:
            ins.append([text])
            c = ins.cell(ins.max_row, 1)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if kind == "h":
                c.font = Font(bold=True, size=12)
                c.fill = PatternFill("solid", fgColor="DDEBF7")
        ins.column_dimensions["A"].width = 140
        ed = wb.create_sheet("Mis_ediciones")
        ed.append(["edición", "fecha", "páginas", "instrumentos en el sumario", "archivo en la carpeta PDFs"])
        for r in mine:
            num = re.search(r"No\. (\d+)", r[1]).group(1)
            fn = f"RO_{num}_{r[2]}.pdf"
            src = Path(r[7])
            if not (out / "PDFs" / fn).exists():
                shutil.copy2(src, out / "PDFs" / fn)
            ed.append([r[1], r[2], r[4], r[6], fn])
        for c in ed[1]:
            c.font = Font(bold=True)
        for col, w in zip("ABCDE", [42, 12, 9, 40, 30]):
            ed.column_dimensions[col].width = w
        tp = wb.create_sheet("Tipos")
        for t in QTYPES:
            tp.append([t])
        tp.sheet_state = "hidden"
        ws = wb.create_sheet(f"Consultas_{a}")
        ws.append(COLS)
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="E2EFDA")
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for i in range(2, N_ROWS + 2):
            ws.cell(i, 1).value = f"{a}-{i - 1:02d}"
            for j in range(2, len(COLS) + 1):
                ws.cell(i, j).alignment = Alignment(wrap_text=True, vertical="top")
        dv1 = DataValidation(type="list", formula1=f"=Tipos!$A$1:$A${len(QTYPES)}", allow_blank=True)
        dv2 = DataValidation(type="list", formula1=f"=Mis_ediciones!$A$2:$A${len(mine) + 1}", allow_blank=True)
        dv3 = DataValidation(type="whole", operator="between", formula1="1", formula2="600", allow_blank=True)
        for dv, rng in ((dv1, "B"), (dv2, "D"), (dv3, "K")):
            ws.add_data_validation(dv)
            dv.add(f"{rng}2:{rng}{N_ROWS + 1}")
        for col, w in zip("ABCDEFGHIJK", [8, 26, 60, 40, 14, 30, 45, 35, 22, 35, 10]):
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "C2"
        cu = wb.create_sheet("Cuotas")
        cu.append(["tipo", "meta", "llevo", "falta"])
        for i, t in enumerate(QTYPES, 2):
            cu.append([t, QUOTA[t], f"=COUNTIF(Consultas_{a}!$B:$B,A{i})", f"=MAX(0,B{i}-C{i})"])
        n = len(QTYPES) + 1
        cu.append(["TOTAL", f"=SUM(B2:B{n})", f"=SUM(C2:C{n})", f"=SUM(D2:D{n})"])
        cu.column_dimensions["A"].width = 32
        for c in cu[1]:
            c.font = Font(bold=True)
        wb.move_sheet("Cuotas", offset=-(len(wb.sheetnames) - 2))
        wb.active = wb.sheetnames.index("Instrucciones")
        wb.save(out / f"consultas_{a}.xlsx")
        print(a, len(mine), "ediciones;", sum(f.stat().st_size for f in (out / "PDFs").iterdir()) // 2**20, "MB")


def merge(f1, f2):
    """Une las dos entregas en anotacion/consultas_test_final.xlsx (hojas Ediciones, Consultas_A1, Consultas_A2)."""
    ms = load_workbook(DEST / "muestra_documentos_test.xlsx")["Ediciones"]
    wb = Workbook()
    ed = wb.active
    ed.title = "Ediciones"
    ed.append(["edición", "fecha"])
    for r in ms.iter_rows(min_row=2, values_only=True):
        if r[1]:
            ed.append([r[1], r[2]])
    for f, a in ((f1, "A1"), (f2, "A2")):
        src = load_workbook(f, data_only=True)[f"Consultas_{a}"]
        ws = wb.create_sheet(f"Consultas_{a}")
        for r in src.iter_rows(values_only=True):
            ws.append(list(r))
    wb.save(DEST / "consultas_test_final.xlsx")
    print("Escrito", DEST / "consultas_test_final.xlsx", "— congelar con freeze_test_set.py antes de build_test_set.py")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(sys.argv[2], sys.argv[3])
    else:
        build()
