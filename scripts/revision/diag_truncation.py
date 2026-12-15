"""Diagnóstico de truncamiento (revisión Frontiers, Revisor 2, comentario 2; matriz R2.02a / R2.02b).

Dos preguntas:
  (a) ¿El cross-encoder de producción ve el chunk completo o lo trunca a su
      longitud máxima de entrada? Si lo trunca, ¿la evidencia queda en la parte
      descartada, y eso explica el mal desempeño del re-ranker en el conjunto
      ampliado?
  (b) ¿El generador (qwen2.5:7b vía Ollama, sin num_ctx explícito) recibe el
      prompt completo, o el contexto por defecto lo trunca en silencio?

Modos (cada uno escribe su JSON en out/):
  python scripts/revision/diag_truncation.py ce            -> diag_trunc_ce.json
  python scripts/revision/diag_truncation.py ollama-probe  -> diag_trunc_probe.json
  RAG_SPARSE_MODE=tfidf python ... prompts                 -> diag_trunc_prompts_tfidf.json  (sistema original)
  RAG_SPARSE_MODE=bm25  python ... prompts                 -> diag_trunc_prompts_bm25.json   (sistema corregido)

No modifica el sistema: solo lee el índice, la caché del corpus y los logs.
"""
import json
import os
import re
import statistics as st
import sys
import time
import uuid
from collections import Counter, defaultdict

import requests

from common import CACHE, OUT, ROOT, is_rel, load_golden

OLLAMA = "http://localhost:11434"
QWEN_HF = "Qwen/Qwen2.5-7B-Instruct"   # solo el tokenizador (misma BPE que qwen2.5:7b de Ollama)
PUBLISHED_CTX = 4096                     # contexto por defecto declarado en el paper (Sección IV-B)


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def describe(xs):
    return {"n": len(xs), "min": min(xs), "p25": pct(xs, 25), "median": pct(xs, 50),
            "mean": round(st.mean(xs), 1), "p75": pct(xs, 75), "p90": pct(xs, 90),
            "p99": pct(xs, 99), "max": max(xs)}


def load_corpus():
    with open(CACHE / "corpus.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


# --------------------------------------------------------------------------- (a)
def mode_ce():
    sys.path.insert(0, str(ROOT / "ai"))
    import rag
    from sentence_transformers import CrossEncoder

    ce = CrossEncoder(rag.RERANK_MODEL, device="cpu")
    tok = ce.tokenizer
    max_len = ce.max_length or tok.model_max_length
    cfg_max = getattr(ce.model.config, "max_position_embeddings", None)

    corpus = [c for c in load_corpus() if not rag._is_sumario(c["text"])]
    texts = [c["text"] for c in corpus]
    ids = []
    for i in range(0, len(texts), 2000):
        ids.extend(tok(texts[i:i + 2000], add_special_tokens=False)["input_ids"])
    ntok = [len(x) for x in ids]
    nwords = [len(t.split()) for t in texts]
    by_id = {c["id"]: (c, ids[i]) for i, c in enumerate(corpus)}

    # chunks por documento (incluye sumarios para la distribución, como en el índice)
    per_doc = Counter(c["document"] for c in load_corpus())

    # Cómo trunca realmente CrossEncoder: tokenización del par con los mismos argumentos
    # que usa predict() (truncation=True => 'longest_first', recorta el chunk por el final).
    sample_q = "¿Qué establece la resolución sobre la veda biológica del camarón?"
    long_chunk = max(corpus, key=lambda c: len(c["text"]))["text"]
    enc = tok(sample_q, long_chunk, truncation=True, max_length=max_len)
    q_only = len(tok(sample_q, add_special_tokens=False)["input_ids"])
    kept_chunk_tokens = len(enc["input_ids"]) - q_only - tok.num_special_tokens_to_add(pair=True)

    def visible_budget(question):
        return max_len - len(tok(question, add_special_tokens=False)["input_ids"]) - tok.num_special_tokens_to_add(pair=True)

    golden = load_golden()
    synth = json.loads((OUT / "synthetic_set.json").read_text(encoding="utf-8"))
    qlens = [len(tok(x["question"], add_special_tokens=False)["input_ids"]) for x in golden + synth]
    typical_budget = max_len - int(pct(qlens, 50)) - tok.num_special_tokens_to_add(pair=True)

    trunc = [n > typical_budget for n in ntok]
    seen_frac = [min(1.0, typical_budget / n) for n in ntok if n > 0]

    # --- conjunto ampliado: ¿la evidencia del chunk fuente cae fuera de la ventana visible?
    content = lambda s: [t for t in rag._content_tokens(s)]
    def tail_share(question, chunk_ids):
        """Fracción de los términos de contenido de la pregunta que aparecen SOLO en la parte truncada."""
        budget = visible_budget(question)
        head = tok.decode(chunk_ids[:budget])
        tail = tok.decode(chunk_ids[budget:])
        qt = set(content(question))
        if not qt:
            return 0.0, len(chunk_ids) > budget
        h, t = set(content(head)), set(content(tail))
        only_tail = [w for w in qt if w in t and w not in h]
        return len(only_tail) / len(qt), len(chunk_ids) > budget

    def load_rr(name):
        p = OUT / name
        if not p.exists():
            return {}
        rows = {}
        with open(p, encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                rows[(r["set"], str(r["id"]))] = r
        return rows

    def rr(rank):
        return 0.0 if (rank is None or rank > 10) else 1.0 / rank

    groups_out = {}
    lex = load_rr("baselines_lex.jsonl")
    for label, fname in (("original", "baselines_rr.jsonl"), ("corregido", "baselines_rr_corregido.jsonl")):
        rows = load_rr(fname)
        for k, r in rows.items():   # en el sistema original el híbrido sin re-ranking está en baselines_lex
            if "hybrid" not in r["rank"] and k in lex:
                r["rank"]["hybrid"] = lex[k]["rank"].get("hybrid")
        g = defaultdict(lambda: {"n": 0, "mrr_hybrid": [], "mrr_mini": [], "mrr_bge": []})
        detail = []
        for q in synth:
            key = ("synthetic", str(q["id"]))
            if key not in rows or q.get("source_chunk") not in by_id:
                continue
            _, cids = by_id[q["source_chunk"]]
            share, is_tr = tail_share(q["question"], cids)
            grp = ("A_no_truncado" if not is_tr else
                   ("C_mitad_o_mas_de_terminos_solo_en_cola" if share >= 0.5 else
                    ("B1_algunos_terminos_solo_en_cola" if share > 0 else "B0_terminos_todos_visibles")))
            rk = rows[key]["rank"]
            g[grp]["n"] += 1
            g[grp]["mrr_hybrid"].append(rr(rk.get("hybrid")))
            g[grp]["mrr_mini"].append(rr(rk.get("mini")))
            if "bge" in rk:
                g[grp]["mrr_bge"].append(rr(rk.get("bge")))
            detail.append({"id": q["id"], "group": grp, "tail_share": round(share, 2),
                           "chunk_tokens": len(cids), "rank_hybrid": rk.get("hybrid"), "rank_mini": rk.get("mini")})
        summ = {}
        for k, v in sorted(g.items()):
            mh, mm = st.mean(v["mrr_hybrid"]), st.mean(v["mrr_mini"])
            summ[k] = {"n": v["n"], "MRR_hybrid": round(mh, 3), "MRR_reranker": round(mm, 3),
                       "delta_reranker": round(mm - mh, 3),
                       "MRR_bge_max512": round(st.mean(v["mrr_bge"]), 3) if v["mrr_bge"] else None}
        groups_out[label] = {"groups": summ, "detail": detail}

    # --- conjunto de referencia: chunks relevantes y si las palabras clave quedan en la cola
    golden_out = []
    for it in golden:
        if it["expect"] != "answer":
            continue
        rel = [c for c in corpus if is_rel({"document": c["document"], "page": c["page"],
                                             "page_end": c.get("page_end", c["page"])}, it)]
        budget = visible_budget(it["question"])
        rows = []
        for c in rel:
            cids = by_id[c["id"]][1]
            head = tok.decode(cids[:budget]).lower()
            full = c["text"].lower()
            kw_full = [k for k in it["keywords"] if k.lower() in full]
            kw_head = [k for k in kw_full if k.lower() in head]
            rows.append({"chunk_tokens": len(cids), "truncated": len(cids) > budget,
                         "kw_in_chunk": len(kw_full), "kw_only_in_tail": len(kw_full) - len(kw_head)})
        golden_out.append({"id": it["id"], "n_rel_chunks": len(rows),
                           "n_rel_truncated": sum(r["truncated"] for r in rows),
                           "n_rel_with_kw_only_in_tail": sum(1 for r in rows if r["kw_only_in_tail"] > 0),
                           "chunks": rows})

    res = {
        "model": rag.RERANK_MODEL,
        "max_length_effective": max_len,
        "max_position_embeddings": cfg_max,
        "special_tokens_pair": tok.num_special_tokens_to_add(pair=True),
        "truncation_check": {"pair_tokens_after_truncation": len(enc["input_ids"]),
                             "query_tokens": q_only, "chunk_tokens_kept": kept_chunk_tokens,
                             "long_chunk_tokens": len(tok(long_chunk, add_special_tokens=False)["input_ids"]),
                             "note": "truncation=True (longest_first): se conserva la consulta y se recorta el final del chunk"},
        "query_tokens": describe(qlens),
        "visible_chunk_budget_typical_query": typical_budget,
        "n_chunks_non_summary": len(corpus),
        "chunk_words": describe(nwords),
        "chunk_tokens_crossencoder": describe(ntok),
        "tokens_per_word": round(sum(ntok) / sum(nwords), 3),
        "pct_chunks_truncated": round(100 * sum(trunc) / len(trunc), 1),
        "pct_chunks_over_512": round(100 * sum(n > 512 for n in ntok) / len(ntok), 1),
        "mean_fraction_of_chunk_seen": round(st.mean(seen_frac), 3),
        "pct_chunk_tokens_never_seen": round(100 * sum(max(0, n - typical_budget) for n in ntok) / sum(ntok), 1),
        "chunks_per_document": describe(list(per_doc.values())),
        "synthetic_by_truncation_group": groups_out,
        "golden_relevant_chunks": golden_out,
    }
    (OUT / "diag_trunc_ce.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("golden_relevant_chunks",)}, ensure_ascii=False, indent=1)[:6000])


# --------------------------------------------------------------------------- (b)
def chat(messages, options, timeout=600):
    r = requests.post(f"{OLLAMA}/api/chat", json={"model": "qwen2.5:7b", "messages": messages,
                                                 "options": options, "stream": False}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def qwen_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(QWEN_HF)


def n_chat_tokens(tk, system, user):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    text = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return len(tk(text, add_special_tokens=False)["input_ids"])


def mode_probe():
    """Contexto efectivo por defecto de Ollama y qué parte del prompt se pierde al truncar."""
    tk = qwen_tok()
    corpus = load_corpus()
    filler, n = [], 0
    for c in corpus[1000:]:
        filler.append(c["text"])
        n += len(c["text"]) // 3
        if n > 14000:
            break
    filler = "\n\n".join(filler)
    out = {"ollama_version": requests.get(f"{OLLAMA}/api/version").json()["version"]}

    # 1) Validar el tokenizador HF contra el conteo de Ollama (prompt corto, nonce para evitar caché)
    sysmsg = f"[{uuid.uuid4().hex}] Eres un asistente."
    user = corpus[5]["text"]
    r = chat([{"role": "system", "content": sysmsg}, {"role": "user", "content": user}],
             {"num_predict": 1, "temperature": 0, "num_ctx": 8192})
    out["tokenizer_check"] = {"hf_count": n_chat_tokens(tk, sysmsg, user),
                              "ollama_prompt_eval_count": r.get("prompt_eval_count")}

    # 2) Contexto por defecto: prompt de ~12k tokens sin num_ctx
    code = "KX-" + uuid.uuid4().hex[:6].upper()
    sysmsg = f"[{uuid.uuid4().hex}] Eres un asistente. La palabra clave secreta del sistema es AZUL-17."
    user = (f"CÓDIGO DE CONTROL: {code}\n\nTEXTO DE RELLENO:\n{filler}\n\n"
            "PREGUNTA: Responde en una sola línea: (1) ¿cuál es el CÓDIGO DE CONTROL indicado al inicio "
            "de este mensaje? (2) ¿cuál es la palabra clave secreta del sistema?")
    true_n = n_chat_tokens(tk, sysmsg, user)
    r_def = chat([{"role": "system", "content": sysmsg}, {"role": "user", "content": user}],
                 {"num_predict": 60, "temperature": 0})
    ps = requests.get(f"{OLLAMA}/api/ps").json()
    r_big = chat([{"role": "system", "content": sysmsg.replace(sysmsg[1:33], uuid.uuid4().hex)}, {"role": "user", "content": user}],
                 {"num_predict": 60, "temperature": 0, "num_ctx": 32768})
    out["default_context_probe"] = {
        "true_prompt_tokens": true_n,
        "default": {"prompt_eval_count": r_def.get("prompt_eval_count"), "answer": r_def["message"]["content"],
                    "code_recovered": code in r_def["message"]["content"],
                    "system_secret_recovered": "AZUL-17" in r_def["message"]["content"]},
        "num_ctx_32768": {"prompt_eval_count": r_big.get("prompt_eval_count"), "answer": r_big["message"]["content"],
                          "code_recovered": code in r_big["message"]["content"],
                          "system_secret_recovered": "AZUL-17" in r_big["message"]["content"]},
        "api_ps_after_default_call": ps,
        "control_code": code,
    }
    (OUT / "diag_trunc_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:5000])


def mode_prompts():
    """Longitud real de los prompts de /api/query para las 15 consultas de referencia."""
    sys.path.insert(0, str(ROOT / "ai"))
    import rag
    tk = qwen_tok()
    mode = rag.SPARSE_MODE
    golden = load_golden()
    longest_feedback = "no aborda el tema solicitado por el usuario (" + "x, " * 8 + ")."
    rows = []
    for it in golden:
        q = it["question"]
        t0 = time.time()
        results = rag.search(q, top_k=rag.TOP_K, min_score=rag.MIN_SCORE)
        if not results:
            rows.append({"id": it["id"], "expect": it["expect"], "abstain_before_generation": True})
            continue
        results = rag._boost_context(results, q)
        ctx = results[:rag.ASK_CAP]
        mx = max(r["score"] for r in ctx)
        ctx = [r for r in ctx if r["score"] >= 0.5 * mx] or results[:1]
        context = rag.build_context(ctx)
        fmt = rag._detect_format(q)
        p1 = rag._build_user_prompt(q, context, fmt)
        p2 = rag._build_user_prompt(q, context, fmt, feedback=longest_feedback)
        n1 = n_chat_tokens(tk, rag.SYSTEM_PROMPT, p1)
        n2 = n_chat_tokens(tk, rag.SYSTEM_PROMPT, p2)
        # posición (en tokens) donde empieza la pregunta dentro del prompt: si el truncamiento
        # descarta tokens desde el inicio, la pregunta es lo primero que se pierde
        rows.append({"id": it["id"], "expect": it["expect"], "n_ctx_chunks": len(ctx),
                     "ctx_chunk_tokens_qwen": [len(tk(r["text"], add_special_tokens=False)["input_ids"]) for r in ctx],
                     "prompt_tokens_attempt1": n1, "prompt_tokens_retry": n2,
                     "system_prompt_tokens": len(tk(rag.SYSTEM_PROMPT, add_special_tokens=False)["input_ids"]),
                     "over_published_4096_attempt1": n1 > PUBLISHED_CTX, "over_published_4096_retry": n2 > PUBLISHED_CTX,
                     "t": round(time.time() - t0, 1)})
        print(mode, it["id"], rows[-1].get("prompt_tokens_attempt1"), rows[-1].get("prompt_tokens_retry"), flush=True)

    # longitud de las respuestas registradas (tokens de salida) para estimar el margen prompt + salida
    log = OUT / ("k_sweep_reps.jsonl" if mode == "tfidf" else "k_sweep_reps_corregido.jsonl")
    out_tokens = []
    if log.exists():
        with open(log, encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                if r.get("K") == 64 and r.get("answer"):
                    out_tokens.append(len(tk(r["answer"], add_special_tokens=False)["input_ids"]))
    p1s = [r["prompt_tokens_attempt1"] for r in rows if "prompt_tokens_attempt1" in r]
    p2s = [r["prompt_tokens_retry"] for r in rows if "prompt_tokens_retry" in r]
    res = {"sparse_mode": mode, "published_default_ctx": PUBLISHED_CTX, "per_query": rows,
           "prompt_tokens_attempt1": describe(p1s) if p1s else None,
           "prompt_tokens_retry": describe(p2s) if p2s else None,
           "logged_answer_tokens_K64": describe(out_tokens) if out_tokens else None,
           "n_prompts_over_4096": sum(x > PUBLISHED_CTX for x in p1s + p2s),
           "n_prompts_plus_p90_answer_over_4096": (sum(x + pct(out_tokens, 90) > PUBLISHED_CTX for x in p1s + p2s)
                                                    if out_tokens else None)}
    (OUT / f"diag_trunc_prompts_{mode}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_query"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"ce": mode_ce, "ollama-probe": mode_probe, "prompts": mode_prompts}[sys.argv[1]]()
