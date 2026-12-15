"""Prueba directa (R2.02b): mismo prompt real de /api/query con el contexto por defecto de Ollama
y con num_ctx=8192. Registra tokens evaluados y la respuesta. Salida: out/diag_trunc_real_<modo>.json"""
import json, sys, uuid, requests
sys.path.insert(0, "scripts/revision"); sys.path.insert(0, "ai")
from common import OUT, load_golden
import rag
ids = [int(x) for x in sys.argv[1:]] or [1, 7, 11]
out = []
for it in load_golden():
    if it["id"] not in ids:
        continue
    q = it["question"]
    res = rag._boost_context(rag.search(q, top_k=rag.TOP_K, min_score=rag.MIN_SCORE), q)
    ctx = res[:rag.ASK_CAP]; mx = max(r["score"] for r in ctx)
    ctx = [r for r in ctx if r["score"] >= 0.5 * mx] or res[:1]
    user = rag._build_user_prompt(q, rag.build_context(ctx), rag._detect_format(q))
    row = {"id": it["id"], "question": q, "keywords": it["keywords"]}
    for label, opts in (("default", {}), ("num_ctx_8192", {"num_ctx": 8192})):
        # nonce al final del system prompt: evita reutilizar caché de prefijos entre llamadas sin alterar las reglas
        sysmsg = rag.SYSTEM_PROMPT + f"\n<!-- {uuid.uuid4().hex} -->"
        r = requests.post("http://localhost:11434/api/chat", json={"model": rag.LLM_MODEL, "stream": False,
             "messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": user}],
             "options": {"temperature": 0, "seed": 1, **opts}}, timeout=600).json()
        a = r["message"]["content"]
        row[label] = {"prompt_eval_count": r.get("prompt_eval_count"), "eval_count": r.get("eval_count"),
                      "answer": a, "kw_found": [k for k in it["keywords"] if k.lower() in a.lower()],
                      "has_citation": bool(rag._CIT_RE.search(a))}
    out.append(row); print(json.dumps(row, ensure_ascii=False)[:1500], flush=True)
(OUT / f"diag_trunc_real_{rag.SPARSE_MODE}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
