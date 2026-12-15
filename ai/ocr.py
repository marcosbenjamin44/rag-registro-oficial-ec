import io
import json
import os
import time
from pathlib import Path

import fitz
import pytesseract
from PIL import Image

TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSDATA_DIR = str(Path(__file__).resolve().parent / "ocr" / "tessdata")
CACHE_PATH = Path(__file__).resolve().parent / "ocr" / "cache.json"

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

_cache = None


def _load_cache():
    global _cache
    if _cache is None:
        if CACHE_PATH.exists():
            _cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        else:
            _cache = {}
    return _cache


def _save_cache():
    CACHE_PATH.write_text(json.dumps(_cache, ensure_ascii=False), encoding="utf-8")


def ocr_page(pdf_path, page_index, lang="spa", dpi=300):
    key = f"{os.path.basename(pdf_path)}::{page_index}"
    cache = _load_cache()
    if key in cache:
        return cache[key]
    doc = fitz.open(pdf_path)
    page = doc[page_index]
    pix = page.get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    # pytesseract escribe/lee archivos temporales via subprocess; en Windows, un
    # antivirus u otro proceso puede retener el handle un instante y provocar
    # WinError 32 ("archivo en uso"). Es transitorio: reintentar con backoff.
    last_exc = None
    for attempt in range(3):
        try:
            text = pytesseract.image_to_string(img, lang=lang, config=f"--tessdata-dir {TESSDATA_DIR}")
            break
        except PermissionError as e:
            last_exc = e
            time.sleep(1 + attempt)
    else:
        raise last_exc
    cache[key] = text
    _save_cache()
    return text
