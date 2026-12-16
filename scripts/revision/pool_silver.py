"""R1.07/R2.03d: criterio automático (plata) sobre el pool del conjunto de prueba, sin juicio humano.
Un chunk del pool es 'candidato' si contiene TODAS las palabras clave esperadas de la consulta (normalizadas).
Se cuenta cuántos candidatos caen dentro de las páginas citadas por los abogados (criterio oficial, is_rel) y cuántos
fuera (otras ubicaciones posiblemente válidas). Escribe out/pool_silver.json. No reemplaza el juicio humano."""
import json, re, unicodedata
from collections import defaultdict
from common import OUT, is_rel
ROOT = OUT.parent.parent.parent
TS = {q["id"]: q for q in json.load(open(ROOT / "ai/eval/test_set.json", encoding="utf-8")) if q["expect"] == "answer"}
def nz(s): return re.sub(r"\s+", " ", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())
pool = defaultdict(set)
for l in open(OUT / "pool_runs.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r["id"] in TS:
        pool[r["id"]].update(r["chunks"])
need = set().union(*pool.values())
C = {}
for l in open(OUT.parent / "cache/corpus.jsonl", encoding="utf-8"):
    if l[8:44] in need or json.loads(l)["id"] in need:
        c = json.loads(l); C[c["id"]] = c
res = {"queries": len(pool), "pool_pairs": sum(len(v) for v in pool.values()), "per_query": {}}
inside = outside = q_out = q_in = q_any = 0
for qid, ids in pool.items():
    q = TS[qid]; kws = [nz(k) for k in q["keywords"]]
    cand = [C[i] for i in ids if i in C and all(k in nz(C[i]["text"]) for k in kws)]
    rel = [c for c in cand if is_rel({"document": c["document"], "page": c["page"], "page_end": c.get("page_end", c["page"])}, q)]
    n_in, n_out = len(rel), len(cand) - len(rel)
    inside += n_in; outside += n_out; q_in += n_in > 0; q_out += n_out > 0; q_any += bool(cand)
    res["per_query"][qid] = {"pool": len(ids), "cand_in": n_in, "cand_out": n_out}
res.update(cand_inside=inside, cand_outside=outside, queries_with_cand=q_any, queries_cand_inside=q_in,
           queries_cand_only_outside=sum(1 for v in res["per_query"].values() if v["cand_out"] and not v["cand_in"]),
           queries_cand_outside=q_out)
json.dump(res, open(OUT / "pool_silver.json", "w", encoding="utf-8"), indent=1)
print({k: v for k, v in res.items() if k != "per_query"})
