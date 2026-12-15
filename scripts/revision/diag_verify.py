"""Diagnóstico de la verificación posterior a la generación (pendiente §VI-E).

Para cada consulta con respuesta del conjunto de referencia reproduce ask()
hasta el primer intento de generación y registra qué verificación falla:
  - grounded vacío (todas las oraciones se eliminaron por falta de soporte)
  - abstención del propio modelo
  - _topic_ok falso (cobertura < 35 % de los términos de la pregunta)
  - sin citas válidas tras reescribirlas
Uso: python scripts/revision/diag_verify.py [K] [reps]
Salida: scripts/revision/out/diag_verify.jsonl
"""
import json
import sys

import requests

from common import OUT, is_rel, load_golden

import rag  # noqa: E402

K = int(sys.argv[1]) if len(sys.argv) > 1 else 64
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
rag.CANDIDATE_K = K
OUTF = OUT / "diag_verify.jsonl"

with OUTF.open("a", encoding="utf-8") as out:
    for rep in range(1, REPS + 1):
        for item in [g for g in load_golden() if g["expect"] == "answer"]:
            q = item["question"]
            results = rag.search(q)
            if not results:
                out.write(json.dumps({"K": K, "rep": rep, "id": item["id"], "stage": "sin resultados"}) + "\n")
                continue
            results = rag._boost_context(results, q)
            ctx = results[:rag.ASK_CAP]
            mx = max(r["score"] for r in ctx)
            ctx = [r for r in ctx if r["score"] >= 0.5 * mx] or results[:1]
            prompt = rag._build_user_prompt(q, rag.build_context(ctx), rag._detect_format(q))
            resp = requests.post(f"{rag.OLLAMA_URL}/api/chat", json={
                "model": rag.LLM_MODEL,
                "messages": [{"role": "system", "content": rag.SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                "options": {"temperature": rag.LLM_TEMPERATURE}, "stream": False}, timeout=600)
            raw = resp.json()["message"]["content"]
            grounded = rag._ground_answer(raw, ctx)
            rec = {"K": K, "rep": rep, "id": item["id"], "in_ctx": any(is_rel(r, item) for r in ctx),
                   "raw_abstains": rag._is_abstention(raw), "raw_has_cit": bool(rag._CIT_RE.search(raw)),
                   "grounded_empty": not grounded,
                   "grounded_abstains": bool(grounded) and rag._is_abstention(grounded),
                   "topic_ok": bool(grounded) and rag._topic_ok(q, grounded),
                   "grounded_has_cit": bool(rag._CIT_RE.search(grounded or "")),
                   "key_terms": rag._key_terms(q),
                   "raw_kw": [k for k in item["keywords"] if k.lower() in raw.lower()],
                   "grounded_kw": [k for k in item["keywords"] if k.lower() in (grounded or "").lower()],
                   "raw": raw[:900], "grounded": (grounded or "")[:900]}
            if rec["grounded_empty"]:
                rec["stage"] = "grounding vació la respuesta"
            elif rec["grounded_abstains"]:
                rec["stage"] = "abstención del modelo"
            elif not rec["topic_ok"]:
                rec["stage"] = "falla cobertura de términos"
            elif not rec["grounded_has_cit"]:
                rec["stage"] = "sin citas válidas"
            else:
                rec["stage"] = "pasa"
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(rep, item["id"], rec["stage"], rec["raw_kw"], flush=True)
print("FIN")
