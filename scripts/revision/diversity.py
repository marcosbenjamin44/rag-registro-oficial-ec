"""Diversidad del conjunto ampliado sintético vs su versión parafraseada (Frontiers R2 comentario 3, último punto; matriz R2.03e).

El revisor: generar cada estrato con un prompt fijo a temperatura 0 probablemente produce preguntas poco variadas.
Métricas (sobre las mismas 114 preguntas con paráfrasis utilizable; además el conjunto original completo de 120):
  - distinct-1 / distinct-2: n-gramas distintos / n-gramas totales (palabras en minúscula). Dependen de la longitud,
    por eso se reporta también la longitud media y una versión normalizada (media de distinct-2 en muestras de 2000 bigramas).
  - Aperturas: número de trigramas iniciales distintos / n y proporción de la apertura más frecuente.
  - Similitud semántica media entre pares de preguntas (coseno bge-m3, todas contra todas); menor = más diverso.
    Con IC 95 % bootstrap sobre preguntas para la diferencia (original − parafraseado).
  - Sesgo de posición del prompt: proporción de chunks fuente de más de 2500 caracteres (gen_synthetic.py solo
    mostraba al generador los primeros 2500).
Salida: out/diversity.json y out/diversity_resumen.md
Uso: python scripts/revision/diversity.py   (desde la raíz del proyecto; requiere Ollama con bge-m3)
"""
import json
import math
import random
import re
import sys
from collections import Counter

sys.path.insert(0, "scripts/revision")
sys.path.insert(0, "ai")
from common import CACHE, OUT, mean  # noqa: E402
import rag  # noqa: E402

TOK = re.compile(r"\w+", re.UNICODE)


def toks(q):
    return TOK.findall(q.lower())


def distinct(qs, n):
    grams = [tuple(t[i:i + n]) for q in qs for t in [toks(q)] for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams) if grams else float("nan"), grams


def distinct_norm(qs, n=2, size=2000, reps=200, seed=5):
    _, grams = distinct(qs, n)
    rng = random.Random(seed)
    if len(grams) < size:
        return float("nan")
    return mean([len(set(rng.sample(grams, size))) / size for _ in range(reps)])


def openings(qs):
    c = Counter(" ".join(toks(q)[:3]) for q in qs)
    top = c.most_common(5)
    return {"distinct_ratio": len(c) / len(qs), "top_share": top[0][1] / len(qs), "top5": top}


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def pair_sims(E):
    """Similitud media de cada pregunta con todas las demás (para bootstrap por pregunta)."""
    k = len(E)
    per = []
    for i in range(k):
        s = [sum(a * b for a, b in zip(E[i], E[j])) for j in range(k) if j != i]
        per.append(mean(s))
    return per


def boot_diff(a, b, n=5000, seed=13):
    rng = random.Random(seed)
    k = len(a)
    d = [x - y for x, y in zip(a, b)]
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return mean(d), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


synth = json.loads((OUT / "synthetic_set.json").read_text(encoding="utf-8"))
para = [r for r in json.loads((OUT / "synthetic_paraphrased.json").read_text(encoding="utf-8")) if r["usable"]]
by_id = {str(q["id"]): q for q in synth}
orig_m = [by_id[str(r["orig_id"])]["question"] for r in para]
para_m = [r["question"] for r in para]
strata = [r["stratum"] for r in para]

need = {q["source_chunk"] for q in synth}
clen = {}
with open(CACHE / "corpus.jsonl", encoding="utf-8") as f:
    for l in f:
        c = json.loads(l)
        if c["id"] in need:
            clen[c["id"]] = len(c["text"])

print("embebiendo...", flush=True)
emb = {}
for q in set(orig_m + para_m + [q["question"] for q in synth]):
    emb[q] = unit(rag.embed(q))

res = {"n_matched": len(para), "sets": {}}


def describe(name, qs, sts=None):
    d1, _ = distinct(qs, 1)
    d2, _ = distinct(qs, 2)
    per = pair_sims([emb[q] for q in qs])
    r = {"n": len(qs), "mean_len_words": mean([len(toks(q)) for q in qs]), "distinct1": d1, "distinct2": d2,
         "distinct2_norm2000": distinct_norm(qs), "openings": openings(qs), "mean_pairwise_cos": mean(per),
         "_per": per}
    if sts:
        r["by_stratum"] = {}
        for s in sorted(set(sts)):
            sub = [q for q, t in zip(qs, sts) if t == s]
            r["by_stratum"][s] = {"n": len(sub), "distinct2": distinct(sub, 2)[0], "openings": openings(sub),
                                  "mean_pairwise_cos": mean(pair_sims([emb[q] for q in sub]))}
    res["sets"][name] = r
    return r


A = describe("original_full_120", [q["question"] for q in synth], [q["stratum"] for q in synth])
O = describe("original_matched_114", orig_m, strata)
P = describe("paraphrased_114", para_m, strata)
diff = boot_diff(O["_per"], P["_per"])
res["cos_diff_orig_minus_para"] = {"diff": diff[0], "ci95": [diff[1], diff[2]]}
long = [clen[q["source_chunk"]] > 2500 for q in synth if q["source_chunk"] in clen]
res["prompt_truncation"] = {"chunks_over_2500_chars": sum(long), "n": len(long),
                            "mean_chunk_chars": mean(list(clen.values()))}
for s in res["sets"].values():
    s.pop("_per")
(OUT / "diversity.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def row(name, r):
    o = r["openings"]
    return (f"| {name} | {r['n']} | {r['mean_len_words']:.1f} | {r['distinct1']:.3f} | {r['distinct2']:.3f} | "
            f"{r['distinct2_norm2000']:.3f} | {o['distinct_ratio']:.2f} | {o['top_share']:.2f} (\"{o['top5'][0][0]}\") | "
            f"{r['mean_pairwise_cos']:.3f} |")


md = ["# Diversidad del conjunto sintético (R2.03e)", "",
      "| Conjunto | n | Palabras | distinct-1 | distinct-2 | distinct-2 (2000 bigramas) | Aperturas distintas / n | "
      "Apertura más frecuente | Coseno medio entre pares |", "|---|---|---|---|---|---|---|---|---|",
      row("Original (120)", A), row("Original (114 emparejadas)", O), row("Parafraseado (114)", P), "",
      f"Diferencia de coseno medio original − parafraseado: {diff[0]:+.3f} [IC95 {diff[1]:+.3f}; {diff[2]:+.3f}]", "",
      "Por estrato (114 emparejadas): distinct-2 / aperturas distintas / coseno medio"]
for s in O["by_stratum"]:
    a, b = O["by_stratum"][s], P["by_stratum"][s]
    md.append(f"- {s}: original {a['distinct2']:.3f} / {a['openings']['distinct_ratio']:.2f} / {a['mean_pairwise_cos']:.3f}"
              f" -> parafraseado {b['distinct2']:.3f} / {b['openings']['distinct_ratio']:.2f} / {b['mean_pairwise_cos']:.3f}"
              f"; aperturas top original {a['openings']['top5'][:3]}, parafraseado {b['openings']['top5'][:3]}")
pt = res["prompt_truncation"]
md += ["", f"Chunks fuente > 2500 caracteres (truncados en el prompt de generación): {pt['chunks_over_2500_chars']}/{pt['n']}"
       f" (longitud media {pt['mean_chunk_chars']:.0f} caracteres)"]
(OUT / "diversity_resumen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
