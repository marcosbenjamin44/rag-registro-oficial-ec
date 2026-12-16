"""R1.18 / R2.05b: métricas AUTOMÁTICAS de citas sobre las corridas e2e que guardan las fuentes del contexto.

No sustituyen la anotación humana (build_citation_sheet.py): miden lo que se puede comprobar sin juicio humano.
Por respuesta no abstenida a una consulta respondible:
  - cobertura: fracción de oraciones con al menos una cita reconocida;
  - resolución: fracción de citas que apuntan a una fuente presente en el contexto (no inventadas);
  - cita a la evidencia esperada: fracción de citas resueltas cuyo chunk es relevante según el criterio de
    Sección III-A (edición esperada y rango de páginas que se solapa con las páginas esperadas);
  - soporte léxico: fracción de las palabras de contenido de la oración (≥ 4 letras, sin stopwords) que aparecen en
    el chunk citado. Es un indicador burdo de consistencia factual: no detecta negaciones, cambios de entidad
    ni extrapolaciones (p. ej. «en Francia» añadido a un texto copiado obtiene un soporte alto).
Uso (desde la raíz): python scripts/revision/analyze_citations_auto.py [archivo.jsonl ...]
Por defecto: e2e_models.jsonl (sistema corregido, ventana 8192, 4 generadores, 5 semillas).
Salida: out/citations_auto.json y out/citations_auto_resumen.md. IC bootstrap por consulta (10 000, semilla 13).
"""
import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_citation_sheet import CIT, FUENTE, RO, sentences  # noqa: E402

ROOT = Path(".")
OUTD = ROOT / "scripts/revision/out"
CORPUS = ROOT / "scripts/revision/cache/corpus.jsonl"
files = sys.argv[1:] or ["e2e_models.jsonl"]

STOP = set("""para como este esta estos estas sobre entre desde hasta según segun donde cuando también tambien
que los las del una por con sus ser será sera son está debe deben cada otro otra otros otras dicho dicha
contexto proporcionado información informacion establece establecen menciona indica artículo articulo
registro oficial página pagina fuente""".split())


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def content_words(s):
    return {w for w in re.findall(r"[a-zñ]{4,}", norm(CIT.sub(" ", s))) if w not in STOP}


gold = {str(g["id"]): g for g in json.load(open(ROOT / "ai/eval/golden_set.json", encoding="utf-8"))}
runs = []
for f in files:
    p = Path(f) if Path(f).exists() else OUTD / f
    last = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        last[(r.get("model", r.get("config")), r.get("rep"), r.get("seed"), str(r["id"]))] = r   # última fila
    runs += [r for r in last.values() if r.get("sources") is not None]
need = {s["chunk_id"] for r in runs for s in r["sources"]}
chunk = {}
for line in open(CORPUS, encoding="utf-8"):
    c = json.loads(line)
    if c["id"] in need:
        chunk[c["id"]] = c


def relevant(src, g):
    c = chunk.get(src["chunk_id"], {})
    lo = c.get("page", src["page"])
    hi = c.get("page_end", lo)
    pages = json.loads(g["pages"]) if isinstance(g["pages"], str) else g["pages"]
    return src["document"] == g["doc"] and lo <= pages[-1] and hi >= pages[0]


per = defaultdict(lambda: defaultdict(list))     # system -> query -> list of per-answer dicts
for r in runs:
    g = gold.get(str(r["id"]))
    if not g or g.get("expect") != "answer" or str(r.get("abstained")) == "True":
        continue
    srcs = r["sources"]
    n_s = n_cited = n_cit = n_res = n_gold = 0
    sup = []
    for s in sentences(r["answer"]):
        n_s += 1
        found = False
        for c in CIT.findall(s):
            tgt = None
            m = RO.search(c)
            if m:
                tgt = next((x for x in srcs if re.search(rf"No\.\s*{m.group(1)}\b", x["document"])
                            and str(x["page"]) == m.group(2)), None)
            else:
                m = FUENTE.match(c)
                if not m:
                    continue                      # corchete que no es cita
                k = int(m.group(1))
                tgt = srcs[k - 1] if 1 <= k <= len(srcs) else None
            found = True
            n_cit += 1
            if tgt:
                n_res += 1
                n_gold += relevant(tgt, g)
                cw = content_words(s)
                txt = norm(chunk.get(tgt["chunk_id"], {}).get("text", tgt.get("fragment", "")))
                if cw:
                    sup.append(sum(w in txt for w in cw) / len(cw))
        n_cited += found
    sysname = r.get("model") or f"{r.get('config')}/{r.get('ctx')}"
    per[sysname][str(r["id"])].append({
        "coverage": n_cited / n_s if n_s else 0.0,
        "resolved": n_res / n_cit if n_cit else None,
        "gold": n_gold / n_res if n_res else None,
        "support": sum(sup) / len(sup) if sup else None,
        "no_citation": n_cit == 0})


def qmean(qd, key):
    """media por consulta (promediando repeticiones) y luego entre consultas; None si no hay datos"""
    vals = {}
    for q, lst in qd.items():
        v = [d[key] for d in lst if d[key] is not None]
        if v:
            vals[q] = sum(v) / len(v)
    return vals


def boot(vals, n=10000, seed=13):
    ks = list(vals)
    if not ks:
        return None, None, None
    rng = random.Random(seed)
    m = sum(vals.values()) / len(ks)
    bs = sorted(sum(vals[rng.choice(ks)] for _ in ks) / len(ks) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


summ = {}
lines = ["# Métricas automáticas de citas (R1.18)", "",
         f"Archivos: {', '.join(files)}. Solo respuestas no abstenidas a las 13 consultas respondibles; media por "
         "consulta (promediando semillas) y luego entre consultas; IC 95 % bootstrap por consulta.", "",
         "| Sistema | Respuestas | Oraciones con cita | Citas resueltas en el contexto | Citas a la evidencia esperada "
         "| Soporte léxico | Respuestas sin cita |", "|---|---|---|---|---|---|---|"]
for sname in sorted(per):
    qd = per[sname]
    n_ans = sum(len(v) for v in qd.values())
    row = {"answers": n_ans, "queries": len(qd)}
    cells = []
    for key in ("coverage", "resolved", "gold", "support"):
        m, lo, hi = boot(qmean(qd, key))
        row[key] = [m, lo, hi]
        cells.append("—" if m is None else f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
    nc = sum(d["no_citation"] for v in qd.values() for d in v)
    row["no_citation"] = nc
    summ[sname] = row
    lines.append(f"| {sname} | {n_ans} | " + " | ".join(cells) + f" | {nc}/{n_ans} |")
lines += ["", "El soporte léxico es un indicador burdo: una oración copiada del chunk con una entidad cambiada "
          "(p. ej. «en Francia») obtiene un soporte alto. La exactitud de las citas y la consistencia factual se "
          "miden con la anotación humana (anotacion/citas_por_oracion.xlsx, R1.09)."]
json.dump(summ, open(OUTD / "citations_auto.json", "w", encoding="utf-8"), indent=1)
(OUTD / "citations_auto_resumen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
