"""Manifiesto del corpus INDEXADO para el repositorio público (Frontiers R1.17).

Para cada una de las ediciones del Registro Oficial presentes en el índice (scripts/revision/cache/corpus.jsonl):
nombre, número, fecha, nº de chunks (con y sin sumario), páginas, archivo fuente, uuid del portal (si figura en
scripts/corpus_manifest.csv), año/mes de la carpeta y sha256 del PDF local. Con esto un tercero puede descargar las
mismas ediciones (scripts/download_ro_corpus.py) y comprobar que los archivos son idénticos.
No copia ningún PDF.

Uso (desde la raíz):  python scripts/release/build_corpus_manifest.py
Salida: scripts/release/corpus_indexed.csv y un resumen por pantalla.
"""
import csv
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "ai")
import rag  # noqa: E402

ROOT = Path(".")
OUTF = ROOT / "scripts/release/corpus_indexed.csv"

docs = defaultdict(lambda: {"chunks": 0, "sumario": 0, "pages": 0, "src": set()})
with open("scripts/revision/cache/corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        d = docs[c["document"]]
        d["chunks"] += 1
        d["sumario"] += rag._is_sumario(c["text"])
        d["pages"] = max(d["pages"], c["page_end"])
        if c.get("source_path"):
            d["src"].add(os.path.basename(c["source_path"]))

manifest = {}
with open("scripts/corpus_manifest.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["status"] == "ok":
            manifest[r["uuid"] + ".pdf"] = r

local = {p.name: p for p in (ROOT / "PDFs").rglob("*.pdf")}

# Diez ediciones del piloto (enero de 2026) se indexaron antes de que se guardara source_path. Se identificaron
# por el número impreso en la primera página del PDF (15/12/2026).
PILOT_SRC = {"200": "3ec1d3c5-f5e9-4902-a753-024b316548fe", "202": "f3cb2172-eb67-458d-a274-589bac4f07ab",
             "203": "150c7ca6-7d74-4aec-b230-937a26771820", "204": "174f0044-c6df-4bde-a61b-bca58f41ccfc",
             "205": "b88c673d-3db2-45c3-ba81-bc73a54cbace", "206": "da87be44-8757-4d1d-ba72-9186b5685fd2",
             "207": "94232092-d34f-4204-bb41-a78e7dfec5c4", "211": "b329916e-0bba-4855-baf4-93c191ae6c07",
             "213": "aec404ac-d84c-4745-9b3e-2fb6d24b15e5", "214": "5fd9dccd-5c8c-4d70-8301-400c8927e121"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


rows, missing = [], []
for name, d in sorted(docs.items()):
    m = re.match(r"Registro Oficial No\. (\S+) - (\S+)", name)
    src = next(iter(d["src"]), "")
    if not src and m and m.group(2).startswith("2026-01") and m.group(1) in PILOT_SRC:
        src = PILOT_SRC[m.group(1)] + ".pdf"
    man = manifest.get(src, {})
    p = local.get(src) if src else None
    if p is None:
        missing.append(name)
    rows.append({"documento": name, "numero": m.group(1) if m else "", "fecha": m.group(2) if m else "",
                 "chunks": d["chunks"], "chunks_sumario": d["sumario"], "paginas": d["pages"],
                 "archivo": src, "uuid_portal": man.get("uuid") or src.removesuffix(".pdf"),
                 "carpeta": str(p.parent.relative_to(ROOT)).replace("\\", "/") if p else "",
                 "en_manifiesto_descarga": bool(man), "sha256": sha256(p) if p else ""})

OUTF.parent.mkdir(parents=True, exist_ok=True)
with open(OUTF, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"ediciones {len(rows)}; con sha256 {sum(bool(r['sha256']) for r in rows)}; "
      f"en manifiesto de descarga {sum(r['en_manifiesto_descarga'] for r in rows)}; sin PDF local {len(missing)}")
print("sin PDF local:", missing)
