"""Acuerdo entre anotadores (Frontiers R1.06): kappa de Cohen y alfa de Krippendorff (nominal u ordinal).

Uso:  python scripts/revision/agreement.py <archivo.csv|.xlsx> <columna_A1> <columna_A2> [--ordinal] [--hoja NOMBRE]
Se ignoran las filas en que falta alguna de las dos etiquetas. Imprime n, acuerdo observado, kappa y alfa, la matriz de
confusión y un IC 95 % bootstrap de kappa (2000 remuestreos, semilla 13).
"""
import csv
import random
import sys
from collections import Counter


def read(path, sheet=None):
    if path.lower().endswith(".xlsx"):
        from openpyxl import load_workbook
        ws = load_workbook(path, data_only=True)[sheet] if sheet else load_workbook(path, data_only=True).active
        rows = list(ws.iter_rows(values_only=True))
        hdr = [str(h) for h in rows[0]]
        return [dict(zip(hdr, r)) for r in rows[1:]]
    with open(path, encoding="utf-8-sig") as f:
        sample = f.read(2048)
        f.seek(0)
        return list(csv.DictReader(f, delimiter=";" if sample.count(";") > sample.count(",") else ","))


def norm(v):
    return None if v is None or str(v).strip() == "" else str(v).strip().lower()


def cohen(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def kripp(pairs, ordinal=False):
    vals = sorted({v for p in pairs for v in p}, key=lambda x: float(x) if ordinal else x)
    if len(vals) < 2:
        return 1.0
    nc = Counter(v for p in pairs for v in p)
    if ordinal:
        rank = {v: i for i, v in enumerate(vals)}

        def d(a, b):
            lo, hi = sorted((rank[a], rank[b]))
            s = sum(nc[vals[k]] for k in range(lo, hi + 1)) - (nc[vals[lo]] + nc[vals[hi]]) / 2
            return s ** 2
    else:
        def d(a, b):
            return 0.0 if a == b else 1.0
    o = Counter()
    for a, b in pairs:
        o[(a, b)] += 1
        o[(b, a)] += 1
    n = 2 * len(pairs)
    do = sum(c * d(a, b) for (a, b), c in o.items()) / n
    de = sum(nc[a] * nc[b] * d(a, b) for a in vals for b in vals) / (n * (n - 1))
    return 1 - do / de if de else 1.0


if __name__ == "__main__":
    args = sys.argv[1:]
    ordinal = "--ordinal" in args
    sheet = args[args.index("--hoja") + 1] if "--hoja" in args else None
    path, ca, cb = [a for a in args if not a.startswith("--") and a != sheet][:3]
    rows = read(path, sheet)
    pairs = [(norm(r.get(ca)), norm(r.get(cb))) for r in rows]
    pairs = [p for p in pairs if p[0] is not None and p[1] is not None]
    if not pairs:
        sys.exit("sin pares completos")
    po, k = cohen(pairs)
    a = kripp(pairs, ordinal)
    rng = random.Random(13)
    bs = sorted(cohen([rng.choice(pairs) for _ in pairs])[1] for _ in range(2000))
    print(f"n = {len(pairs)}  acuerdo observado = {po:.3f}  kappa de Cohen = {k:.3f} "
          f"[{bs[49]:.3f}, {bs[1949]:.3f}]  alfa de Krippendorff ({'ordinal' if ordinal else 'nominal'}) = {a:.3f}")
    labels = sorted({v for p in pairs for v in p})
    print("matriz (filas A1, columnas A2):", labels)
    for x in labels:
        print(f"  {x:>12}", [sum(1 for p in pairs if p == (x, y)) for y in labels])
