"""R2.01 / R1.16: convierte las consultas escritas por los anotadores en el conjunto de prueba ai/eval/test_set.json.

Entrada: el libro de consultas ya adjudicado (misma estructura que anotacion/consultas_test_plantilla.xlsx, hojas
Consultas_A1 y Consultas_A2). Antes de convertir, el libro debe estar CONGELADO con freeze_test_set.py: este script
comprueba que su SHA-256 coincide con la última línea de anotacion/CONGELADO.txt y se niega a seguir si no.
Valida cada consulta (campos obligatorios, tipo, edición de la muestra, páginas, 1-4 palabras clave, máximo 2
consultas por edición, cuotas por tipo) y escribe:
  ai/eval/test_set.json         formato del golden set: id, question, doc, pages [inicio, fin], keywords, expect, más pages_list, type,
                                docs_extra, expected_answer, instrument, author (A1/A2)
  anotacion/test_set_informe.md  validación y conteos por tipo y por año
Uso (desde la raíz):  python scripts/revision/build_test_set.py anotacion/consultas_test_final.xlsx [--allow-unfrozen]
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import openpyxl

TYPES = {"factual-literal": "factual", "semántica (paráfrasis)": "semantic", "por entidad (nº de instrumento)": "entity",
         "multi-documento": "multi_doc", "ambigua": "ambiguous", "no respondible": "unanswerable"}
QUOTA = {"factual": 18, "semantic": 18, "entity": 18, "multi_doc": 14, "ambiguous": 12, "unanswerable": 20}  # 2 abogados x 50
COLS = ["id", "tipo", "pregunta", "edición principal", "páginas", "otras ediciones", "respuesta esperada",
        "palabras clave", "instrumento", "notas"]


_CORPUS = None


def corpus_edition(text):
    """Normaliza «Registro Oficial No. 512 - 2024-03-15» (o «RO 512, 15/03/2024») al nombre del corpus indexado."""
    global _CORPUS
    if _CORPUS is None:
        import csv
        _CORPUS = {(r["numero"], r["fecha"]): r["documento"]
                   for r in csv.DictReader(open("scripts/release/corpus_indexed.csv", encoding="utf-8"))}
    num = re.search(r"(?:No\.?|N[º°o]\.?|RO)\s*(\d+)", text, re.I) or re.search(r"\b(\d{1,4})\b", text)
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if m:
        y, mo, d = m.groups()
    else:
        m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", text)
        if not m:
            return None
        d, mo, y = m.groups()
    return _CORPUS.get((num.group(1), f"{y}-{int(mo):02d}-{int(d):02d}")) if num else None


def pages(s):
    s = str(s or "").replace(" ", "")
    out = []
    for part in filter(None, s.split(",")):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError(f"páginas ilegibles: {s!r}")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        out.extend(range(a, b + 1))
    return out


def main(path):
    p = Path(path)
    if "--allow-unfrozen" not in sys.argv:
        log = Path("anotacion/CONGELADO.txt")
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        last = log.read_text(encoding="utf-8").strip().splitlines()[-1] if log.exists() else ""
        if h not in last:
            sys.exit(f"El archivo no coincide con el último registro de {log} (o no se congeló): no se convierte.")
    wb = openpyxl.load_workbook(p, data_only=True)
    editions = {r[0] for r in wb["Ediciones"].iter_rows(min_row=2, values_only=True) if r[0]}
    items, errors = [], []
    for sheet, author in (("Consultas_A1", "A1"), ("Consultas_A2", "A2")):
        for i, row in enumerate(wb[sheet].iter_rows(min_row=2, values_only=True), start=2):
            row = dict(zip(COLS, list(row) + [None] * (len(COLS) - len(row))))
            if not row["pregunta"]:
                continue
            where = f"{sheet} fila {i}"
            t = TYPES.get(str(row["tipo"]).strip())
            if not t:
                errors.append(f"{where}: tipo desconocido {row['tipo']!r}")
                continue
            kw = [k.strip() for k in str(row["palabras clave"] or "").split(";") if k.strip()]
            it = {"id": f"t{len(items) + 1:03d}", "question": str(row["pregunta"]).strip(), "type": t, "author": author,
                  "expect": "abstain" if t == "unanswerable" else "answer", "doc": row["edición principal"],
                  "pages": [], "keywords": kw, "docs_extra": [], "expected_answer": row["respuesta esperada"],
                  "instrument": row["instrumento"], "notes": row["notas"], "source_row": where}
            if t != "unanswerable":
                if row["edición principal"] not in editions:
                    errors.append(f"{where}: edición fuera de la muestra {row['edición principal']!r}")
                try:
                    pl = pages(row["páginas"])
                    it["pages"] = [min(pl), max(pl)]   # intervalo, como en golden_set.json (common.is_rel)
                    it["pages_list"] = pl
                except ValueError as e:
                    errors.append(f"{where}: {e}")
                if not 1 <= len(kw) <= 4:
                    errors.append(f"{where}: {len(kw)} palabras clave (se piden 1-4)")
                if not row["respuesta esperada"]:
                    errors.append(f"{where}: falta la respuesta esperada")
                it["docs_extra"] = []
                for d in filter(None, (x.strip() for x in str(row["otras ediciones"] or "").split(";"))):
                    ed = corpus_edition(d)
                    if ed:
                        it["docs_extra"].append(ed)
                    else:
                        errors.append(f"{where}: otra edición {d!r} no está en el corpus indexado (¿suplemento o formato?)")
                if t == "multi_doc" and not it["docs_extra"]:
                    errors.append(f"{where}: multi-documento sin otras ediciones")
            if t == "ambiguous" and not row["notas"]:
                errors.append(f"{where}: ambigua sin las lecturas posibles en notas")
            items.append(it)
    per_ed = Counter(i["doc"] for i in items if i["expect"] == "answer")
    errors += [f"edición {e}: {n} consultas (máximo 2)" for e, n in per_ed.items() if n > 2]
    counts = Counter(i["type"] for i in items)
    rep = ["# Conjunto de prueba: validación", "", f"Archivo: `{p.as_posix()}`", "",
           f"Consultas: {len(items)} (respondibles {sum(i['expect'] == 'answer' for i in items)}, "
           f"no respondibles {counts['unanswerable']})", "", "| Tipo | n | cuota |", "|---|---|---|"]
    rep += [f"| {t} | {counts[t]} | {q} |" for t, q in QUOTA.items()]
    years = Counter(str(i["doc"])[-10:-6] for i in items if i["expect"] == "answer")
    rep += ["", "Por año: " + ", ".join(f"{y}: {n}" for y, n in sorted(years.items())), "",
            "## Errores" if errors else "Sin errores de validación.", ""] + [f"- {e}" for e in errors]
    Path("anotacion/test_set_informe.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    if errors:
        sys.exit("Hay errores: corrija el libro, vuelva a congelarlo y repita.")
    json.dump(items, open("ai/eval/test_set.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Escrito ai/eval/test_set.json")


if __name__ == "__main__":
    main(sys.argv[1])
