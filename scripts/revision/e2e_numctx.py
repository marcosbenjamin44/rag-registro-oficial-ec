"""Evaluación end-to-end con y sin num_ctx explícito (Frontiers R2.02b / G.05).

Hipótesis: con el contexto por defecto de Ollama (4096) los prompts de /api/query
(~4000 tokens) se truncan por el INICIO (system prompt + pregunta), el modelo
responde fuera de tema, la verificación posterior lo rechaza y el reintento acaba
en abstención. Se compara, en el MISMO entorno y con las mismas semillas:
    ctx = default  (como en el paper)   vs   ctx = 8192
para el sistema original y el corregido. rag.py NO se modifica: num_ctx y la
semilla se inyectan en la llamada HTTP a Ollama.

Uso (desde la raíz del proyecto; un proceso por configuración del sistema):
  RAG_SPARSE_MODE=tfidf RAG_CITE_REPAIR=0 RAG_JUDGE=rule REV_TAG=original \
      python scripts/revision/e2e_numctx.py 5
  REV_TAG=corregido python scripts/revision/e2e_numctx.py 5
Salida: scripts/revision/out/e2e_numctx_<REV_TAG>.jsonl  (retoma si se interrumpe)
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
CTXS = [None, 8192]          # None = contexto por defecto de Ollama (4096 en 0.40.21)
if os.environ.get("E2E_CTXS"):   # p. ej. E2E_CTXS=8192 (solo la ventana corregida)
    CTXS = [None if c == "default" else int(c) for c in os.environ["E2E_CTXS"].split(",")]
DEFAULT_CTX = 4096
OUTF = OUT / out_name("e2e_numctx.jsonl")
ABST = ["no se encontró información", "no se encuentra información", "no hay información",
        "evidencia suficiente", "no puedo responder", "no tengo información"]

tk = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
STATE = {"ctx": None, "seed": None, "calls": []}
_post_raw = requests.post


def _post(url, *a, **k):
    """reintentos ante caídas o esperas de Ollama/Qdrant compartidos con otros experimentos"""
    k["timeout"] = max(k.get("timeout") or 0, 900)
    for i in range(4):
        try:
            return _post_raw(url, *a, **k)
        except requests.exceptions.RequestException as e:
            print(f"  reintento {i + 1}: {e}", flush=True)
            time.sleep(60)
    return _post_raw(url, *a, **k)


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
import functools  # noqa: E402
rag.QdrantClient = functools.partial(rag.QdrantClient, timeout=300)

golden = load_golden()
# E2E_PILOT=1 (revisión, piloto): restringe la recuperación a las 20 ediciones del corpus piloto (enero 2026), con un
# filtro de Qdrant sobre el índice completo, para medir si la ventana por defecto también truncaba en el piloto.
# Diferencia con el piloto real: los pesos TF-IDF de la rama dispersa del sistema original son los del índice completo.
FILTRO = None
if os.environ.get("E2E_PILOT") == "1":
    from qdrant_client.models import FieldCondition, MatchAny  # noqa: E402
    from qdrant_client.models import Filter as QFilter  # noqa: E402
    docs = set()
    for line in open(OUT.parent / "cache/corpus.jsonl", encoding="utf-8"):
        d = json.loads(line)["document"]
        if " - 2026-01-" in d:
            docs.add(d)
    assert len(docs) == 20, len(docs)
    assert all(it["doc"] in docs for it in golden if it["expect"] == "answer"), "consulta con documento fuera del piloto"
    FILTRO = QFilter(must=[FieldCondition(key="document_name", match=MatchAny(any=sorted(docs)))])
    print("piloto: 20 ediciones", flush=True)
# La recuperación es determinista: se calcula una vez por consulta y se reutiliza.
_search = rag.search
retr = {}
for it in golden:
    t0 = time.perf_counter()
    full = _search(it["question"], top_k=rag.CANDIDATE_K, min_score=0.0, filtro=FILTRO)
    retr[it["id"]] = (full, time.perf_counter() - t0)
    print(f"retrieval q{it['id']} {retr[it['id']][1]:.1f}s", flush=True)

hecho = set()
if OUTF.exists():
    for line in OUTF.open(encoding="utf-8"):
        r = json.loads(line)
        hecho.add((r["ctx"], r["rep"], r["id"]))

with OUTF.open("a", encoding="utf-8") as out:
    for ctx in CTXS:                      # contexto en el bucle externo: evita recargar el modelo en cada llamada
        for rep in range(1, REPS + 1):
            for item in golden:
                key = (ctx or "default", rep, item["id"])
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
                       "cite_repair": rag.CITE_REPAIR, "ctx": ctx or "default", "rep": rep, "seed": rep,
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
                print(f"ctx={ctx or 'default'} rep{rep} q{item['id']} calls={rec['n_gen_calls']} "
                      f"trunc={rec['any_truncated']} ok={rec['answer_ok']} abst={rec['abstained']} {t_ask:.0f}s", flush=True)
print("FIN")
