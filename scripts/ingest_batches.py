# -*- coding: utf-8 -*-
"""
Reindexado del corpus ampliado, por lotes mensuales (uno por carpeta PDFs/<year>/<mes>/).

ai.ingest.ingest_files() ya deduplica por document_name, así que reingestar
los 20 documentos originales (enero 2026) no los duplica: build_points_for_file
se ejecuta pero index_points() se omite para esos. Se ingiere mes por mes (en
vez de todo el arbol de una vez) por dos razones:
  1) checkpoint real: si algo falla, solo se pierde el lote en curso, no todo.
  2) genera el dato empirico que pide el pendiente #4 de la bitacora: tiempo
     de ingesta por lote a medida que crece el corpus (~1044 -> ~50000 frags),
     para confirmar que el costo por lote no crece con el tamaño del corpus
     (IDF incremental O(delta), no O(corpus)).

Ejecutar desde la raiz del proyecto:
    PYTHONIOENCODING=utf-8 python scripts/ingest_batches.py
"""
import json
import sys
import time
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent / "ai"))

from ingest import ingest_files  # noqa: E402

ROOT = Path(__file__).parent.parent
PDFS_ROOT = ROOT / "PDFs"
LOG_PATH = Path(__file__).parent / "ingest_batches.log"
SUMMARY_PATH = Path(__file__).parent / "ingest_batches_summary.json"

MESES_ORDEN = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_summary():
    if SUMMARY_PATH.exists():
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return {}


def save_summary(summary):
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    batches = defaultdict(list)
    for pdf in PDFS_ROOT.rglob("*.pdf"):
        year = pdf.parent.parent.name
        month = pdf.parent.name
        batches[(year, month)].append(str(pdf.relative_to(ROOT)))

    def sort_key(item):
        (year, month), _ = item
        month_idx = MESES_ORDEN.index(month) if month in MESES_ORDEN else 0
        return (int(year), month_idx)

    ordered = sorted(batches.items(), key=sort_key)
    summary = load_summary()

    log(f"Total de lotes (mes): {len(ordered)}")

    for (year, month), files in ordered:
        key = f"{year}-{month}"
        if key in summary and summary[key].get("status") == "ok":
            log(f"SKIP {key}: ya procesado en una corrida anterior ({summary[key]['n_files']} archivos, {summary[key]['duration_s']:.1f}s)")
            continue

        files = sorted(files)
        t0 = time.time()
        try:
            result = ingest_files(files)
            n_indexed = sum(1 for r in result if r[2] > 0) if result else 0
            n_chunks = sum(r[2] for r in result) if result else 0
        except Exception as e:
            duration = time.time() - t0
            log(f"ERROR {key} tras {duration:.1f}s: {e}")
            summary[key] = {"status": "error", "n_files": len(files), "duration_s": duration, "error": str(e)}
            save_summary(summary)
            continue

        duration = time.time() - t0
        log(f"OK {key}: {len(files)} archivos, {n_indexed} nuevos documentos indexados, {n_chunks} chunks nuevos, {duration:.1f}s")
        summary[key] = {
            "status": "ok",
            "n_files": len(files),
            "n_new_docs": n_indexed,
            "n_new_chunks": n_chunks,
            "duration_s": duration,
        }
        save_summary(summary)

    log("FIN de la ingesta por lotes.")


if __name__ == "__main__":
    main()
