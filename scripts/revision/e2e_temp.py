"""Sensibilidad de la exactitud de respuesta a la temperatura del generador (Frontiers R2.04).

Sistema corregido (producción), num_ctx = 8192, mismas consultas de referencia (13 + 2 de abstención) y la misma
recuperación (calculada una vez por consulta). Se varía la temperatura del GENERADOR, T en {0, 0.1, 0.3, 0.7},
con semillas 1-5 por repetición; el juez (si se activa) conserva T=0, seed=42. rag.py no se modifica:
rag.LLM_TEMPERATURE se cambia en memoria y la semilla se inyecta en la llamada HTTP a Ollama.

Uso (desde la raíz):  python scripts/revision/e2e_temp.py [reps]      (por defecto 5)
Salida: scripts/revision/out/e2e_temp.jsonl  (retoma si se interrumpe)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, "ai")
from common import OUT, first_rel_rank, is_rel, load_golden, out_name  # noqa: E402

import rag  # noqa: E402
import requests  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
TEMPS = [0.0, 0.1, 0.3, 0.7]
CTX = 8192
DEFAULT_CTX = 4096
OUTF = OUT / "e2e_temp.jsonl"
ABST = ["no se encontró información", "no se encuentra información", "no hay información",
        "evidencia suficiente", "no puedo responder", "no tengo información"]

tk = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
STATE = {"ctx": CTX, "seed": None, "calls": []}
_post = requests.post


def post(url, *a, **k):
    if url.endswith("/api/chat") and "json" in k:
        body = dict(k["json"])
        opts = dict(body.get("options") or {})
        if STATE["ctx"]:
            opts["num_ctx"] = STATE["ctx"]
        else:
            opts.pop("num_ctx", None)  # condición "por defecto": rag.py ya fija num_ctx desde dic. 2026
        opts["seed"] = STATE["seed"] if "seed" not in opts else opts["seed"]
        body["options"] = opts
        k["json"] = body
        text = tk.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True)
        n = len(tk(text, add_special_tokens=False)["input_ids"])
        t0 = time.perf_counter()
        r = _post(url, *a, **k)
        js = r.json() if r.ok else {}
        STATE["calls"].append({"prompt_tokens": n, "ctx": STATE["ctx"] or DEFAULT_CTX,
                               "truncated": n > (STATE["ctx"] or DEFAULT_CTX),
                               "prompt_eval_count": js.get("prompt_eval_count"),
                               "eval_count": js.get("eval_count"), "t": round(time.perf_counter() - t0, 2)})
        return r
    return _post(url, *a, **k)


requests.post = post

golden = load_golden()
# La recuperación es determinista: se calcula una vez por consulta y se reutiliza.
_search = rag.search
retr = {}
for it in golden:
    t0 = time.perf_counter()
    full = _search(it["question"], top_k=rag.CANDIDATE_K, min_score=0.0)
    retr[it["id"]] = (full, time.perf_counter() - t0)
    print(f"retrieval q{it['id']} {retr[it['id']][1]:.1f}s", flush=True)

hecho = set()
if OUTF.exists():
    for line in OUTF.open(encoding="utf-8"):
        r = json.loads(line)
        hecho.add((r["temperature"], r["rep"], r["id"]))

with OUTF.open("a", encoding="utf-8") as out:
    for T in TEMPS:
        rag.LLM_TEMPERATURE = T
        ctx = CTX
        for rep in range(1, REPS + 1):
            for item in golden:
                key = (T, rep, item["id"])
                if key in hecho:
                    continue
                full, t_ret = retr[item["id"]]
                prod = [r for r in full[:rag.TOP_K] if r["score"] >= rag.MIN_SCORE]
                rag.search = lambda *a, **k: [dict(r) for r in prod]
                STATE.update(ctx=ctx, seed=rep, calls=[])
                t1 = time.perf_counter()
                res = rag.ask(item["question"])
                t_ask = time.perf_counter() - t1
                rag.search = _search
                by_id = {r["chunk_id"]: r for r in full}
                ctxr = [by_id[s["chunk_id"]] for s in res["sources"] if s["chunk_id"] in by_id]
                ans = res["answer"].lower()
                rec = {"config": os.environ.get("REV_TAG", ""), "sparse": rag.SPARSE_MODE,
                       "cite_repair": rag.CITE_REPAIR, "ctx": ctx, "temperature": T, "rep": rep, "seed": rep,
                       "id": item["id"], "expect": item["expect"], "t_retrieval": t_ret, "t_ask": t_ask,
                       "n_gen_calls": len(STATE["calls"]), "calls": STATE["calls"],
                       "any_truncated": any(c["truncated"] for c in STATE["calls"]),
                       "first_truncated": bool(STATE["calls"] and STATE["calls"][0]["truncated"]),
                       "answer": res["answer"], "sources": [{k: s.get(k) for k in ("chunk_id", "document", "page", "score", "fragment")} for s in res["sources"]], "has_evidence": res["hasEvidence"]}
                if item["expect"] == "answer":
                    rk = first_rel_rank(full, item)
                    rec.update({"rel_rank": rk, "in_ctx": any(is_rel(r, item) for r in ctxr),
                                "missing_kw": [k for k in item["keywords"] if k.lower() not in ans],
                                "kw_recall": sum(k.lower() in ans for k in item["keywords"]) / len(item["keywords"])})
                    rec["answer_ok"] = (res["hasEvidence"] and not res["answer"].startswith("No se encontró")
                                        and not rec["missing_kw"])
                    rec["abstained"] = not res["hasEvidence"]
                else:
                    rec["answer_ok"] = (not res["hasEvidence"]) or any(p in ans for p in ABST)
                    rec["abstained"] = rec["answer_ok"]
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(f"T={T} rep{rep} q{item['id']} calls={rec['n_gen_calls']} "
                      f"trunc={rec['any_truncated']} ok={rec['answer_ok']} abst={rec['abstained']} {t_ask:.0f}s", flush=True)
print("FIN")
