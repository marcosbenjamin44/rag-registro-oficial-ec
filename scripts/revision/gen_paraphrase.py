"""Versión léxicamente distante del conjunto ampliado (Frontiers R2 comentario 3(ii); matriz R2.03b).

Cada una de las 120 preguntas sintéticas se reescribe con OTRO modelo (llama3.1:8b, no qwen2.5:7b
que las generó), a temperatura 0.7, prohibiéndole las palabras de la pregunta que también aparecen
en el chunk fuente. Se generan 5 candidatas (semillas 1-5); entre las que pasan los filtros y tienen solapamiento <= 0.5
se elige la de mayor similitud semántica (si ninguna, la de menor solapamiento). Filtros:
  - termina en '?', 6-60 palabras, sin 'fragmento/texto/documento anterior';
  - estrato entidad: conserva literalmente el identificador (para que el filtro de entidad aplique);
  - similitud semántica con la pregunta original (coseno bge-m3) >= 0.62 (evita cambiar la intención).
La verdad de referencia (documento, páginas, chunk fuente) no cambia.

Salidas:
  out/synthetic_paraphrased.json      mismo formato que synthetic_set.json (+ campos de auditoría)
  out/validacion_parafrasis.csv       para la validación MANUAL (dos anotadores): columnas a llenar
Uso: python scripts/revision/gen_paraphrase.py   (desde la raíz del proyecto)
"""
import csv
import json
import math
import random
import re
import sys

import requests

sys.path.insert(0, "scripts/revision")
sys.path.insert(0, "ai")
from common import CACHE, OUT  # noqa: E402
import rag  # noqa: E402

MODEL = "llama3.1:8b"
SEEDS = [1, 2, 3, 4, 5]
TEMP = 0.7
MIN_COS = 0.62
OUTF = OUT / "synthetic_paraphrased.json"

PROMPT = (
    "Reescribe la siguiente pregunta tal como la formularía un ciudadano ecuatoriano que NO ha leído la "
    "norma: debe pedir exactamente la misma información, pero con otras palabras (sinónimos, otra "
    "estructura, lenguaje cotidiano).\n"
    "PROHIBIDO usar estas palabras o sus variantes: {forbidden}.\n"
    "{keep}"
    "No menciones 'fragmento', 'texto' ni 'documento'. Devuelve SOLO la pregunta reescrita, en español, "
    "en una sola línea y terminada en '?'.\n\nPregunta original: {q}"
)

synth = json.loads((OUT / "synthetic_set.json").read_text(encoding="utf-8"))
if len(sys.argv) > 1:  # prueba: solo las primeras N, en archivo aparte
    synth = synth[:int(sys.argv[1])]
    OUTF = OUT / "synthetic_paraphrased_prueba.json"
need = {q["source_chunk"] for q in synth}
chunks = {}
with open(CACHE / "corpus.jsonl", encoding="utf-8") as f:
    for l in f:
        c = json.loads(l)
        if c["id"] in need:
            chunks[c["id"]] = c["text"]


def overlap(question, text):
    qt = rag._content_tokens(question)
    return len(qt & rag._content_tokens(text)) / len(qt) if qt else 0.0


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def forbidden_words(q, chunk, ident):
    ct = rag._content_tokens(chunk)
    ident_toks = rag._content_tokens(ident or "")
    words = re.findall(r"[A-Za-zÁÉÍÓÚÑáéíóúñü]{4,}", q)
    out, seen = [], set()
    for w in words:
        n = rag._content_tokens(w)
        if n and (n & ct) and not (n & ident_toks) and w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out


def chat(prompt, seed):
    r = requests.post("http://localhost:11434/api/chat", json={
        "model": MODEL, "stream": False, "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": TEMP, "seed": seed, "num_predict": 120, "num_ctx": 2048}}, timeout=300)
    r.raise_for_status()
    txt = r.json()["message"]["content"].strip().strip('"').strip()
    return txt.splitlines()[0].strip() if txt else ""


def valid(p, item):
    if not p.endswith("?") or not (6 <= len(p.split()) <= 60):
        return False
    if re.search(r"fragmento|el texto|documento anterior", p, re.I):
        return False
    if item.get("ident") and item["ident"] not in p:
        return False
    return True


done = {}
if OUTF.exists():
    for x in json.loads(OUTF.read_text(encoding="utf-8")):
        done[x["orig_id"]] = x

out = []
for item in synth:
    if item["id"] in done:
        out.append(done[item["id"]])
        continue
    chunk = chunks[item["source_chunk"]]
    forb = forbidden_words(item["question"], chunk, item.get("ident"))
    keep = (f"Debes conservar LITERALMENTE el identificador \"{item['ident']}\".\n" if item.get("ident") else "")
    e_orig = rag.embed(item["question"])
    cands = []
    for s in SEEDS:
        p = chat(PROMPT.format(forbidden=", ".join(forb) or "(ninguna)", keep=keep, q=item["question"]), s)
        c = {"seed": s, "text": p, "valid": valid(p, item)}
        if c["valid"]:
            c["overlap"] = overlap(p, chunk)
            c["cos"] = cos(e_orig, rag.embed(p))
            c["valid"] = c["cos"] >= MIN_COS
        cands.append(c)
    ok = [c for c in cands if c["valid"]]
    # entre las candidatas suficientemente distantes (solape <= 0.5) se elige la más fiel (mayor coseno);
    # si ninguna llega a 0.5, la de menor solape
    far = [c for c in ok if c["overlap"] <= 0.5]
    best = max(far, key=lambda c: c["cos"]) if far else (min(ok, key=lambda c: c["overlap"]) if ok else None)
    rec = dict(item)
    rec.update({"id": item["id"] + "_para", "orig_id": item["id"], "original_question": item["question"],
                "overlap_original": overlap(item["question"], chunk), "forbidden": forb,
                "paraphrase_model": MODEL, "temperature": TEMP, "candidates": cands,
                "question": best["text"] if best else None,
                "overlap_paraphrase": best["overlap"] if best else None,
                "cos_to_original": best["cos"] if best else None, "usable": best is not None})
    out.append(rec)
    print(f"{item['id']}: {rec['overlap_original']:.2f} -> "
          f"{rec['overlap_paraphrase'] if best else 'SIN CANDIDATA'} | {rec['question']}", flush=True)
    OUTF.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

OUTF.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

# CSV para validación manual: todas las filas; 40 marcadas al azar (estratificadas) como muestra obligatoria
rng = random.Random(2026)
usable = [r for r in out if r["usable"]]
sample = set()
for s in ("puntual", "entidad"):
    ids = [r["id"] for r in usable if r["stratum"] == s]
    sample |= set(rng.sample(ids, min(20, len(ids))))
with open(OUT / "validacion_parafrasis.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["id", "muestra_obligatoria", "estrato", "pregunta_original", "parafrasis", "solape_original",
                "solape_parafrasis", "coseno", "documento", "paginas", "extracto_chunk_fuente",
                "A1_misma_intencion(si/no)", "A1_respondible_con_chunk(si/no)", "A1_otro_pasaje_tambien_responde(si/no)",
                "A1_validez_original(valida/ambigua/invalida)",
                "A2_misma_intencion(si/no)", "A2_respondible_con_chunk(si/no)", "A2_otro_pasaje_tambien_responde(si/no)",
                "A2_validez_original(valida/ambigua/invalida)", "otro_pasaje_edicion_pagina", "comentario"])
    for r in out:
        if not r["usable"]:
            continue
        w.writerow([r["id"], "SI" if r["id"] in sample else "", r["stratum"], r["original_question"], r["question"],
                    f"{r['overlap_original']:.2f}", f"{r['overlap_paraphrase']:.2f}", f"{r['cos_to_original']:.2f}",
                    r["doc"], f"{r['pages'][0]}-{r['pages'][1]}", chunks[r["source_chunk"]][:1500].replace("\n", " "),
                    "", "", "", "", "", "", "", "", "", ""])
ov_o = [r["overlap_original"] for r in usable]
ov_p = [r["overlap_paraphrase"] for r in usable]
print(f"\nUtilizables: {len(usable)}/{len(out)}  solapamiento medio {sum(ov_o)/len(ov_o):.2f} -> {sum(ov_p)/len(ov_p):.2f}")
