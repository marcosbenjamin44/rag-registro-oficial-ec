# -*- coding: utf-8 -*-
"""
Descarga masiva de ediciones ordinarias del Registro Oficial de Ecuador
desde registroficial.gob.ec, para escalar el corpus del RAG local.

Uso:
    python scripts/download_ro_corpus.py --start 2022-01 --end 2026-09

Genera:
    PDFs/<year>/<mes_es>/<uuid>.pdf   (mismo layout que el corpus ya indexado)
    scripts/corpus_manifest.csv       (metadatos: numero, fecha, paginas, uuid, ruta, estado)
    scripts/download_ro_corpus.log    (log de progreso, reanudable)
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import base64
from datetime import datetime

import requests

BASE = "https://www.registroficial.gob.ec"
AJAX_URL = f"{BASE}/wp-admin/admin-ajax.php"
TREE_JSON = os.path.join(os.path.dirname(__file__), "ro_tree.json")
PDFS_ROOT = os.path.join(os.path.dirname(__file__), "..", "PDFs")
MANIFEST_PATH = os.path.join(os.path.dirname(__file__), "corpus_manifest.csv")
LOG_PATH = os.path.join(os.path.dirname(__file__), "download_ro_corpus.log")

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; RAG-research-corpus-download/1.0)"}

MESES_ES = [
    "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
    "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre",
]

CARD_RE = re.compile(
    r"card__title_numero_imagen'>\s*(?P<numero>[^<]+?)\s*<.*?"
    r"txt_fecha_post_imagen'>\s*(?P<fecha>[^<]+?)\s*<.*?"
    r"txt_fecha_post_imagen'>\s*(?P<paginas>[^<]+?)\s*<.*?"
    r"href='(?P<href>[^']+)'",
    re.S,
)

RATE_DELAY = 0.6  # segundos entre requests HTTP (cortesía con el servidor)


def log(msg):
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def month_range(start, end):
    """start/end: 'YYYY-MM' strings, inclusive."""
    sy, sm = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    y, m = sy, sm
    while (y, m) <= (ey, em):
        yield y, m
        m += 1
        if m > 12:
            m = 1
            y += 1


def load_tree():
    with open(TREE_JSON, encoding="utf-8") as f:
        return json.load(f)


def extract_uuid(href):
    # href = https://esacc.corteconstitucional.gob.ec/storage/api/v1/10_DWL_FL/<base64>
    b64 = href.rstrip("/").split("/")[-1]
    padded = b64 + "=" * (-len(b64) % 4)
    decoded = json.loads(base64.b64decode(padded).decode("utf-8"))
    return decoded["uuid"].replace(".pdf", "")


def fetch_month_page(session, year_id, mes_id, id_carpeta, name_folder, page):
    data = {
        "action": "get_term_post_kilur_con_imagen",
        "year_id": year_id,
        "mes_id": mes_id,
        "name_folder": name_folder,
        "page": page,
        "id_carpeta": id_carpeta,
    }
    resp = session.post(AJAX_URL, data=data, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json().get("data", "")


def parse_cards(html):
    out = []
    for m in CARD_RE.finditer(html):
        out.append(m.groupdict())
    return out


def ensure_manifest_header():
    if not os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["year", "month", "numero", "fecha", "paginas", "uuid", "local_path", "status"])


def append_manifest(row):
    with open(MANIFEST_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(row)


def already_in_manifest():
    """Solo cuenta como 'ya resuelto' lo que se descargo con exito; los 'error'
    deben poder reintentarse en una corrida posterior."""
    seen = set()
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                if row.get("status") == "ok":
                    seen.add(row["uuid"])
    return seen


def download_pdf(session, href, dest_path, retries=4):
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(href, headers=HEADERS, timeout=120, stream=True)
            resp.raise_for_status()
            tmp_path = dest_path + ".part"
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp_path, dest_path)
            return os.path.getsize(dest_path)
        except Exception as e:
            last_exc = e
            wait = min(2 ** attempt, 30)
            log(f"  reintento {attempt}/{retries} en {wait}s tras error: {e}")
            time.sleep(wait)
    raise last_exc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM inclusive")
    ap.add_argument("--end", required=True, help="YYYY-MM inclusive")
    ap.add_argument("--max-pages-per-month", type=int, default=10)
    args = ap.parse_args()

    tree = load_tree()
    ensure_manifest_header()
    seen_uuids = already_in_manifest()

    session = requests.Session()

    total_new = 0
    total_bytes = 0
    total_skipped = 0
    total_errors = 0

    for year, month in month_range(args.start, args.end):
        year_s = str(year)
        month_name = MESES_ES[month - 1]
        if year_s not in tree:
            log(f"AVISO: no hay entrada en el arbol para el ano {year_s}, se omite.")
            continue
        month_entry = next((e for e in tree[year_s] if e["month"] == month_name), None)
        if not month_entry:
            log(f"AVISO: no hay entrada para {month_name} {year_s}, se omite.")
            continue

        month_dir = os.path.join(PDFS_ROOT, year_s, month_name.lower())
        os.makedirs(month_dir, exist_ok=True)

        page = 1
        month_count = 0
        while page <= args.max_pages_per_month:
            try:
                html = fetch_month_page(
                    session,
                    month_entry["year_id"],
                    month_entry["mes_id"],
                    month_entry["id_carpeta"],
                    month_name,
                    page,
                )
            except Exception as e:
                log(f"ERROR AJAX {year_s}-{month_name} pagina {page}: {e}")
                total_errors += 1
                break

            cards = parse_cards(html)
            if not cards:
                break

            for c in cards:
                try:
                    uid = extract_uuid(c["href"])
                except Exception as e:
                    log(f"ERROR parseando uuid en {year_s}-{month_name}: {e} href={c['href'][:80]}")
                    total_errors += 1
                    continue

                dest_path = os.path.join(month_dir, f"{uid}.pdf")
                rel_path = os.path.relpath(dest_path, os.path.dirname(__file__))

                if uid in seen_uuids or os.path.exists(dest_path):
                    total_skipped += 1
                    continue

                try:
                    size = download_pdf(session, c["href"], dest_path)
                except Exception as e:
                    log(f"ERROR descargando {uid} ({year_s}-{month_name} {c['numero']}): {e}")
                    append_manifest([year_s, month_name, c["numero"], c["fecha"], c["paginas"], uid, rel_path, "error"])
                    total_errors += 1
                    time.sleep(RATE_DELAY)
                    continue

                append_manifest([year_s, month_name, c["numero"], c["fecha"], c["paginas"], uid, rel_path, "ok"])
                seen_uuids.add(uid)
                total_new += 1
                total_bytes += size
                month_count += 1
                log(f"OK {year_s}-{month_name} {c['numero']} ({c['fecha']}) -> {uid}.pdf ({size/1e6:.1f} MB)")
                time.sleep(RATE_DELAY)

            page += 1
            time.sleep(RATE_DELAY)

        log(f"== {month_name} {year_s}: {month_count} PDFs nuevos ==")

    log(
        f"FIN. Nuevos: {total_new}, omitidos(ya existian): {total_skipped}, "
        f"errores: {total_errors}, descargado: {total_bytes/1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
