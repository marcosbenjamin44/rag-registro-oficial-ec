"""R2.03a / R1.04: hojas de validación de preguntas sintéticas y sus paráfrasis (GUIA_ANOTACION.md §4), una por abogado.

Entrada: anotacion/validacion_sinteticas_parafrasis.csv (filas con muestra_obligatoria = SI: 40, 20 por estrato).
Salida : anotacion/entrega_eval/validacion_parafrasis_A1.xlsx y _A2.xlsx. Cada abogado ve solo sus columnas; no se
         muestran solape ni coseno (podrían sesgar el juicio). Orden aleatorio (semilla 2026), el mismo para ambos.
Resultado: agreement.py sobre las dos hojas devueltas en anotacion/recibido/.
Uso (desde la raíz): python scripts/revision/build_paraphrase_sheet.py
"""
import csv
import random
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SRC = Path("anotacion/validacion_sinteticas_parafrasis.csv")
DEST = Path("anotacion/entrega_eval")
COLS = [  # (encabezado, valores permitidos, pregunta)
    ("validez_original", "valida,ambigua,invalida",
     "¿La pregunta ORIGINAL se entiende y tiene una respuesta precisa? «invalida»: habla de «el texto» o «el documento» "
     "sin decir cuál, pregunta algo que el extracto no dice, o está mal formada."),
    ("respondible_con_chunk", "si,no", "¿El extracto basta para responder la pregunta original?"),
    ("misma_intencion", "si,no", "¿La PARÁFRASIS pregunta exactamente lo mismo que la original?"),
    ("otro_pasaje_tambien_responde", "si,no",
     "Según lo que sepan o vean en la edición, ¿otro pasaje (de esta u otra edición) también responde la pregunta?"),
]
WRAP = Alignment(wrap_text=True, vertical="top")
HEAD = PatternFill("solid", fgColor="DDEBF7")
FILL = PatternFill("solid", fgColor="FFF2CC")


def main():
    rows = [r for r in csv.DictReader(SRC.open(encoding="utf-8-sig"), delimiter=";") if r["muestra_obligatoria"] == "SI"]
    random.Random(2026).shuffle(rows)
    DEST.mkdir(exist_ok=True)
    for a in ("A1", "A2"):
        wb = Workbook()
        ins = wb.active
        ins.title = "Instrucciones"
        lines = [
            f"Validación de preguntas sintéticas y paráfrasis — anotador {a}",
            "",
            f"Son {len(rows)} filas. Cada fila tiene una pregunta generada automáticamente a partir de un fragmento (chunk) "
            "de un Registro Oficial, una paráfrasis de esa pregunta escrita sin las palabras del fragmento, y el extracto "
            "del fragmento (hasta 1500 caracteres).",
            "Trabaje solo, sin consultar al otro anotador. Llene las cuatro columnas amarillas con la lista desplegable.",
            "",
        ] + [f"• {c}: {q} ({v.replace(',', ' / ')})" for c, v, q in COLS] + [
            "",
            "Si marca «si» en otro_pasaje_tambien_responde, indique la edición y página en «otro pasaje (edición, página)».",
            "Use «comentario» para cualquier duda. Registre al final los minutos dedicados en la celda indicada.",
            "Puede abrir el PDF de la edición si el extracto no basta para decidir.",
        ]
        for i, t in enumerate(lines, 1):
            ins.cell(i, 1, t).alignment = WRAP
        ins["A1"].font = Font(bold=True, size=13)
        ins.column_dimensions["A"].width = 120
        ins.cell(len(lines) + 2, 1, "Minutos dedicados en total:").font = Font(bold=True)
        ins.cell(len(lines) + 2, 2).fill = FILL

        ws = wb.create_sheet(f"Validacion_{a}")
        head = ["id", "estrato", "edición", "páginas", "pregunta original", "paráfrasis", "extracto del chunk fuente"] + \
               [c for c, _, _ in COLS] + ["otro pasaje (edición, página)", "comentario"]
        ws.append(head)
        for c in ws[1]:
            c.font, c.fill, c.alignment = Font(bold=True), HEAD, WRAP
        for r in rows:
            ws.append([r["id"], r["estrato"], r["documento"], r["paginas"], r["pregunta_original"], r["parafrasis"],
                       r["extracto_chunk_fuente"]] + [None] * (len(COLS) + 2))
        n = len(rows) + 1
        for j, (c, vals, q) in enumerate(COLS, start=8):
            col = ws.cell(1, j).column_letter
            dv = DataValidation(type="list", formula1=f'"{vals}"', allow_blank=True, showErrorMessage=True,
                                promptTitle=c, prompt=q[:250], showInputMessage=True)
            dv.add(f"{col}2:{col}{n}")
            ws.add_data_validation(dv)
            for i in range(2, n + 1):
                ws.cell(i, j).fill = FILL
        for i in range(2, n + 1):
            for j in (5, 6, 7):
                ws.cell(i, j).alignment = WRAP
        for col, w in zip("ABCDEFGHIJKLM", [11, 9, 30, 8, 45, 45, 80, 14, 14, 14, 14, 22, 30]):
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "E2"
        wb.active = 1
        out = DEST / f"validacion_parafrasis_{a}.xlsx"
        wb.save(out)
        print("Escrito", out, len(rows), "filas")


if __name__ == "__main__":
    main()
