"""Re-ranking max-passage frente al cross-encoder truncado (Frontiers R2 comentario 2(a); matriz R2.02a, R1.11).

El cross-encoder de producción (mmarco-mMiniLMv2) lee como máximo 512 tokens (pregunta + chunk + 4 especiales) y
corta el FINAL del chunk; el 98,5 % de los chunks queda truncado. Aquí cada chunk del pool se divide en ventanas que
caben en esa longitud (50 % de solape) y su puntaje es el máximo entre ventanas ("max-passage", MaxP).

Para cada consulta y para cada sistema (original: TF-IDF; corregido: BM25) se usa el mismo pool híbrido de K=128 que
en baselines.py, sin fragmentos de sumario, y se calcula el rango del primer fragmento relevante (top-10) con:
  hybrid           RRF sin re-ranking
  mini / mini-E    cross-encoder truncado (como producción), sin / con filtro de entidad
  maxp / maxp-E    cross-encoder max-passage, sin / con filtro de entidad
  first            solo la primera ventana (control: debe coincidir casi siempre con mini)
Los puntajes se guardan en caché por (pregunta, texto) para no recalcular entre sistemas.

Uso (desde la raíz):  python scripts/revision/maxpassage.py [base|para] [n_max]
  base -> conjunto de referencia (13) + ampliado (120)   -> out/maxpassage.jsonl
  para -> ampliado parafraseado (114)                     -> out/maxpassage_para.jsonl
Retoma donde quedó.
"""
import hashlib
import json
import re
import sys
import time

sys.path.insert(0, "scripts/revision")
sys.path.insert(0, "ai")
from common import OUT, first_rel_rank, load_golden  # noqa: E402
import rag  # noqa: E402
import functools  # noqa: E402
from qdrant_client import QdrantClient as _QC  # noqa: E402
# rag.hybrid_search usa el timeout por defecto de QdrantClient; con la CPU saturada no basta.
rag.QdrantClient = functools.partial(_QC, timeout=120)

WHICH = sys.argv[1] if len(sys.argv) > 1 else "base"
NMAX = int(sys.argv[2]) if len(sys.argv) > 2 else None
K, DEPTH, MAXLEN, SPECIALS = 128, 10, 512, 4
OUTF = OUT / ("maxpassage.jsonl" if WHICH == "base" else "maxpassage_para.jsonl")
SYSTEMS = {"original": ("tfidf", "registros_oficiales"), "corregido": ("bm25", "registros_oficiales_v2")}

if WHICH == "base":
    golden = [g for g in load_golden() if g["expect"] == "answer"]
    for g in golden:
        g["set"], g["stratum"] = "golden", "golden"
    synth = json.loads((OUT / "synthetic_set.json").read_text(encoding="utf-8"))
else:
    golden = []
    synth = [s for s in json.loads((OUT / "synthetic_paraphrased.json").read_text(encoding="utf-8")) if s["usable"]]
for s in synth:
    s["set"] = "synthetic"
queries = (golden + synth)[:NMAX] if NMAX else golden + synth

done = set()
if OUTF.exists():
    for line in OUTF.open(encoding="utf-8"):
        done.add(str(json.loads(line)["id"]))

mini = rag._get_reranker()
tok = mini.tokenizer


def windows(q, text):
    """Ventanas de texto (cortes en límites de token) que caben con la pregunta en MAXLEN."""
    qlen = len(tok(q, add_special_tokens=False)["input_ids"])
    w = MAXLEN - SPECIALS - qlen
    stride = max(1, w // 2)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    n = len(offs)
    if n <= w:
        return [text]
    out, start = [], 0
    while True:
        end = min(start + w, n)
        out.append(text[offs[start][0]:offs[end - 1][1]])
        if end == n:
            return out
        start += stride


cache = {}


def scores_for(q, texts):
    """(puntaje truncado, puntaje max-passage, puntaje 1a ventana, nº ventanas) por texto, con caché."""
    todo = []
    for t in texts:
        key = hashlib.sha1((q + "\x00" + t).encode("utf-8")).hexdigest()
        if key not in cache:
            todo.append((key, t))
    if todo:
        wins = [windows(q, t) for _, t in todo]
        pairs = [[q, t] for _, t in todo] + [[q, w] for ws in wins for w in ws]
        s = list(mini.predict(pairs, batch_size=32))
        trunc, rest = s[:len(todo)], s[len(todo):]
        i = 0
        for (key, _), ws, st in zip(todo, wins, trunc):
            sw = rest[i:i + len(ws)]
            i += len(ws)
            cache[key] = (float(st), float(max(sw)), float(sw[0]), len(ws))
    return [cache[hashlib.sha1((q + "\x00" + t).encode("utf-8")).hexdigest()] for t in texts]


def chunk(p):
    pl = p.payload
    return {"text": pl["text"], "document": pl["document_name"], "page": pl["page"],
            "page_start": pl["page"], "page_end": pl.get("page_end", pl["page"])}


def entity_keep(pool, q):
    nums = rag._resolution_numbers(q)
    if not nums:
        return None
    w = [i for i, p in enumerate(pool) if any(re.search(r"\b%d\b" % n, p["text"]) for n in nums)]
    return set(w or range(len(pool)))


def rank_by(pool, sc, keep=None):
    order = sorted(range(len(pool)), key=lambda i: -sc[i])
    if keep is not None:
        order = [i for i in order if i in keep]
    return [pool[i] for i in order[:DEPTH]]


with OUTF.open("a", encoding="utf-8") as out:
    for item in queries:
        if str(item["id"]) in done:
            continue
        q = item["question"]
        rec = {"id": item["id"], "set": item["set"], "stratum": item["stratum"],
               "has_entity": bool(rag._resolution_numbers(q)), "rank": {}, "in_pool": {}, "windows": {}}
        t0 = time.perf_counter()
        cache.clear()
        for sysname, (mode, coll) in SYSTEMS.items():
            rag.SPARSE_MODE, rag.COLLECTION = mode, coll
            pool = [chunk(p) for p in rag.hybrid_search(q, candidate_k=K, top_k=K)
                    if not rag._is_sumario(p.payload["text"])]
            S = scores_for(q, [p["text"] for p in pool]) if pool else []
            keep = entity_keep(pool, q)
            lists = {"hybrid": pool[:DEPTH],
                     "mini": rank_by(pool, [s[0] for s in S]), "mini-E": rank_by(pool, [s[0] for s in S], keep),
                     "maxp": rank_by(pool, [s[1] for s in S]), "maxp-E": rank_by(pool, [s[1] for s in S], keep),
                     "first": rank_by(pool, [s[2] for s in S])}
            rec["rank"][sysname] = {k: first_rel_rank(v, item) for k, v in lists.items()}
            rec["in_pool"][sysname] = first_rel_rank(pool, item)
            rec["windows"][sysname] = sum(s[3] for s in S) / len(S) if S else 0
        rec["seconds"] = time.perf_counter() - t0
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        print(WHICH, item["id"], rec["rank"]["original"], rec["rank"]["corregido"], round(rec["seconds"]), flush=True)
print("FIN")
