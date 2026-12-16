"""Restaura acentos, eñes y signos de apertura perdidos en la transcripción de las consultas de los anotadores.

Los libros recibidos (anotacion/recibido/consultas_A?.xlsx) llegaron con cada carácter no ASCII cambiado por "?".
Para cada palabra con "?" se prueban las lecturas posibles de cada "?" (vocal acentuada, ñ, ü; "¿" al inicio de la
palabra; "?" literal al final) y se elige la que da una palabra del vocabulario del corpus indexado
(scripts/revision/cache/corpus.jsonl), la más frecuente. Las palabras sin lectura en el vocabulario quedan igual y se
listan para revisión manual. Los archivos recibidos NO se modifican.
Salida: anotacion/recibido/restaurado/consultas_A?.xlsx y anotacion/recibido/restaurado/cambios.csv (cada cambio).
Uso (desde la raíz):  python scripts/revision/fix_encoding_received.py
"""
import csv
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import openpyxl

SRC = Path("anotacion/recibido")
DST = SRC / "restaurado"
QTYPES = ["factual-literal", "semántica (paráfrasis)", "por entidad (nº de instrumento)", "multi-documento",
          "ambigua", "no respondible"]
ACC = "áéíóúñü"
WORD = re.compile(r"[\w?¿¡]+", re.UNICODE)

vocab = Counter()
with open("scripts/revision/cache/corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        vocab.update(w.lower() for w in re.findall(r"\w+", json.loads(line)["text"]))
# palabras interrogativas y frecuentes de la redacción de preguntas que pueden faltar en el corpus
for w in ["qué", "cuál", "cuáles", "cómo", "cuándo", "dónde", "cuánto", "cuánta", "cuántos", "cuántas", "quién",
          "quiénes", "según", "también", "está", "están", "sólo", "aún", "más", "paráfrasis"]:
    vocab[w] += 1


def case_like(src, dst):
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def fix_token(tok):
    if "?" not in tok:
        return tok, False
    pos = [i for i, c in enumerate(tok) if c == "?"]
    best, best_score = None, -1
    for choice in itertools.product(*[(["¿"] if i == 0 else []) + (["?"] if i == len(tok) - 1 else []) + list(ACC)
                                      for i in pos]):
        cand = list(tok)
        for i, c in zip(pos, choice):
            cand[i] = c
        cand = "".join(cand)
        core = cand.strip("¿?")
        if not core:
            score = 1 if all(c in "¿?" for c in cand) else 0
        elif re.fullmatch(r"[\d\W_]+", core):
            score = 10 ** 9            # número o código: los "?" de los extremos son signos
        else:
            score = vocab.get(core.lower(), 0)
        if score > best_score:
            best, best_score = cand, score
    if best_score <= 0:
        return tok, False
    lead = "¿" if best.startswith("¿") else ""
    trail = "?" if best.endswith("?") else ""
    core = best[len(lead):len(best) - len(trail)] if trail else best[len(lead):]
    return lead + case_like(tok.strip("?")[:len(core)] if tok.strip("?") else core, core) + trail, True


def fix_text(s):
    log, unresolved = [], []

    def rep(m):
        new, ok = fix_token(m.group(0))
        if ok and new != m.group(0):
            log.append((m.group(0), new))
        elif "?" in m.group(0) and not ok:
            unresolved.append(m.group(0))
        return new
    out = WORD.sub(rep, s)
    # signo de apertura que quedó suelto antes de una palabra ("? Qué" no ocurre; "?" pegado ya se trató)
    return out, log, unresolved


def main():
    DST.mkdir(exist_ok=True)
    rows_log, unresolved_all = [], Counter()
    for a in ("A1", "A2"):
        wb = openpyxl.load_workbook(SRC / f"consultas_{a}.xlsx")
        ws = wb[f"Consultas_{a}"]
        for row in ws.iter_rows(min_row=2):
            for c in row:
                if not isinstance(c.value, str) or "?" not in c.value:
                    continue
                if c.column == 2:                       # tipo: elegir de la lista cerrada
                    pat = re.compile("^" + re.escape(c.value).replace(r"\?", ".") + "$")
                    m = [t for t in QTYPES if pat.match(t)]
                    if len(m) == 1:
                        rows_log.append((a, c.coordinate, c.value, m[0]))
                        c.value = m[0]
                    continue
                new, log, unres = fix_text(c.value)
                for old, nw in log:
                    rows_log.append((a, c.coordinate, old, nw))
                unresolved_all.update(unres)
                c.value = new
        wb.save(DST / f"consultas_{a}.xlsx")
    with open(DST / "cambios.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["anotador", "celda", "antes", "después"])
        w.writerows(rows_log)
    print("cambios:", len(rows_log), "| palabras con '?' sin resolver:", sum(unresolved_all.values()))
    for t, n in unresolved_all.most_common(40):
        print("  ", t, n)


if __name__ == "__main__":
    main()
