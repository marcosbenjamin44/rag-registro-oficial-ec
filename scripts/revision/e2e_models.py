"""Generalización a otros generadores locales (Frontiers R1.13).

Sistema corregido, num_ctx = 8192, T = 0.1, semillas 1-5 y la misma recuperación (calculada una vez por consulta).
Solo cambia el modelo generador (rag.LLM_MODEL): mismo prompt, mismas reglas de cita y verificación. El juez está
desactivado en el sistema corregido, así que no interviene. Además de la exactitud se registran la latencia de
generación y los tokens evaluados (eval_count) de cada llamada.

Uso (desde la raíz):  python scripts/revision/e2e_models.py [reps] [modelo1,modelo2,...]
Salida: scripts/revision/out/e2e_models.jsonl  (retoma si se interrumpe)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, "ai")
from common import OUT, first_rel_rank, is_rel, load_golden, out_name  # noqa: E402

import rag  # noqa: E402
import functools  # noqa: E402
from qdrant_client import QdrantClient as _QC  # noqa: E402
rag.QdrantClient = functools.partial(_QC, timeout=180)
import time as _time  # noqa: E402
_orig_post = rag.requests.post


def _post_retry(*a, **k):  # Ollama compartido con otros experimentos: más tiempo y reintentos
    k["timeout"] = max(k.get("timeout") or 0, 900)
    for i in range(4):
        try:
            return _orig_post(*a, **k)
        except rag.requests.exceptions.RequestException:
            if i == 3:
                raise
            _time.sleep(60)


rag.requests.post = _post_retry
import requests  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
MODELS = (sys.argv[2].split(",") if len(sys.argv) > 2
          else ["qwen2.5:7b", "llama3.1:8b", "mistral:7b", "qwen2.5:3b"])
CTX = 8192
DEFAULT_CTX = 4096
OUTF = OUT / "e2e_models.jsonl"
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
        hecho.add((r["model"], r["rep"], r["id"]))

with OUTF.open("a", encoding="utf-8") as out:
    for M in MODELS:
        rag.LLM_MODEL = M
        ctx = CTX
        for rep in range(1, REPS + 1):
            for item in golden:
                key = (M, rep, item["id"])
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
                       "cite_repair": rag.CITE_REPAIR, "ctx": ctx, "model": M, "temperature": rag.LLM_TEMPERATURE, "rep": rep, "seed": rep,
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
                print(f"{M} rep{rep} q{item['id']} calls={rec['n_gen_calls']} "
                      f"trunc={rec['any_truncated']} ok={rec['answer_ok']} abst={rec['abstained']} {t_ask:.0f}s", flush=True)
print("FIN")
