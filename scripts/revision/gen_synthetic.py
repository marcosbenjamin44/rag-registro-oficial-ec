"""Genera un conjunto de evaluación ampliado de consultas sintéticas (recuperación).

Estratos:
  - puntual: pregunta factual sobre un fragmento muestreado al azar.
  - entidad: pregunta que cita explícitamente el identificador numérico de una
    resolución/acuerdo presente en el fragmento (lo reconoce el filtro de entidad).
La verdad de referencia es el documento y rango de páginas del fragmento fuente.
Las preguntas las redacta el propio generador local (qwen2.5:7b, temperatura 0,
semilla fija) y se filtran solo con reglas automáticas; no hay revisión manual.

Uso: python scripts/revision/gen_synthetic.py [n_por_estrato]
Salida: scripts/revision/out/synthetic_set.json
"""
import json
import random
import re
import sys

import requests

from common import CACHE, OUT

import rag  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
rng = random.Random(2026)

PROMPT_P = (
    "Lee el siguiente fragmento de un Registro Oficial de Ecuador y formula UNA pregunta concreta "
    "en español cuya respuesta esté explícitamente en el fragmento, como la haría un abogado o un "
    "ciudadano que busca esa norma. La pregunta debe ser autocontenida: nombra la institución, la "
    "norma o el tema, y no uses expresiones como 'el fragmento', 'el texto', 'el documento' o 'según "
    "lo anterior'. No copies frases largas del fragmento. Devuelve SOLO la pregunta.\n\nFragmento:\n{t}"
)
PROMPT_E = (
    "Lee el siguiente fragmento de un Registro Oficial de Ecuador. Formula UNA pregunta concreta en "
    "español sobre lo que dispone, aprueba o establece el instrumento identificado como \"{ident}\", "
    "cuya respuesta esté en el fragmento. La pregunta DEBE contener literalmente \"{ident}\" y nombrar "
    "también la institución que lo expide si aparece en el fragmento. No uses "
    "expresiones como 'el fragmento' o 'el texto'. Devuelve SOLO la pregunta.\n\nFragmento:\n{t}"
)
BAD = re.compile(r"fragmento|el texto|el documento|según lo anterior|mencionad", re.IGNORECASE)
IDENT_RE = re.compile(
    r"\b(?:Resoluci[oó]n|Acuerdo(?:\s+Ministerial)?)\s+(?:Nro\.|No\.|N\.?[º°])\s*(\d{2,4})\b"
    r"|\b(C\.\s?D\.\s?\d{3,4})\b",
)


def chat(prompt):
    r = requests.post(f"{rag.OLLAMA_URL}/api/chat", json={
        "model": rag.LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0.0, "seed": 7, "num_predict": 120}, "stream": False}, timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"].strip().strip('"').split("\n")[0].strip()


def prose_like(t):
    words = t.split()
    alpha = sum(1 for w in words if re.fullmatch(r"[A-Za-zÁÉÍÓÚÑáéíóúñü,.;:()]+", w))
    return len(words) >= 150 and alpha / len(words) > 0.75 and not rag._is_sumario(t)


chunks = []
with (CACHE / "corpus.jsonl").open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if prose_like(r["text"]):
            chunks.append({k: r[k] for k in ("id", "document", "page", "page_end", "text")})
rng.shuffle(chunks)
print("fragmentos elegibles:", len(chunks))

out, seen_docs = [], set()
for stratum in ("puntual", "entidad"):
    got, tried = 0, 0
    for c in chunks:
        if got >= N:
            break
        key = (stratum, c["document"])
        if key in seen_docs:
            continue
        if stratum == "entidad":
            m = IDENT_RE.search(c["text"])
            if not m or (m.group(1) and int(m.group(1)) < 20):
                continue
            ident = (f"Resolución Nro. {m.group(1)}" if m.group(1) else m.group(2).replace(" ", ""))
            q = chat(PROMPT_E.format(ident=ident, t=c["text"][:2500]))
            ok = ident.split()[-1] in q and rag._resolution_numbers(q)
        else:
            ident = None
            q = chat(PROMPT_P.format(t=c["text"][:2500]))
            ok = True
        tried += 1
        n_words = len(q.split())
        if not (ok and q.endswith("?") and 6 <= n_words <= 40 and not BAD.search(q)):
            continue
        seen_docs.add(key)
        got += 1
        out.append({"id": f"{stratum[0]}{got:03d}", "stratum": stratum, "question": q, "ident": ident,
                    "doc": c["document"], "pages": [c["page"], c["page_end"]], "source_chunk": c["id"],
                    "expect": "answer"})
        print(stratum, got, q, flush=True)
    print(stratum, "aceptadas", got, "de", tried, "intentos")

(OUT / "synthetic_set.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("total", len(out))
