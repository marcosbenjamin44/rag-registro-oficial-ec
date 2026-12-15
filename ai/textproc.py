import json
import math
import re
import unicodedata

STOPWORDS = {
    "de", "la", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un",
    "una", "con", "para", "que", "al", "su", "es", "lo", "como", "más", "mas",
    "o", "no", "sus", "les", "sin", "sobre", "entre", "cual", "cuál", "esta",
    "este", "estos", "estas", "ha", "han", "ya", "era", "ser", "fue", "son",
    "también", "tambien", "podrá", "puede", "del", "ante", "bajo", "hasta",
    "contra", "desde", "según", "segun", "todo", "toda", "todos", "todas",
    "quien", "quienes", "cuando", "donde", "dónde", "cómo", "porque", "para",
    "tener", "hacer", "hecho", "dicho", "artículo", "articulo", "art", "nro",
    "nº", "num", "inciso", "literal", "literalmente", "pág", "pag", "págs",
    "pags", "será", "seran", "está", "estan", "son", "fue", "fueron", "sido",
    "mediante", "acuerdo", "acuerdos", "resolución", "resolucion", "del",
}

ACCENTS = {
    "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u",
    "ñ": "n", "Á": "a", "É": "e", "Í": "i", "Ó": "o", "Ú": "u", "Ü": "u", "Ñ": "n",
}


def strip_accents(text):
    text = text.translate(str.maketrans(ACCENTS))
    return text


def tokenize(text):
    text = strip_accents(text.lower())
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text)
    result = []
    for t in tokens:
        for part in t.split("-"):
            if part.isdigit() or (len(part) >= 3 and part not in STOPWORDS):
                result.append(part)
    return result


def build_vocab(docs):
    vocab = {}
    for doc in docs:
        for token in tokenize(doc):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def compute_idf(docs, vocab):
    n_docs = max(len(docs), 1)
    df = {token: 0 for token in vocab}
    for doc in docs:
        seen = set(tokenize(doc))
        for token in seen:
            if token in df:
                df[token] += 1
    return {
        token: math.log((n_docs + 1) / (freq + 1)) + 1.0
        for token, freq in df.items()
    }


def tokens_to_sparse(tokens, vocab, idf=None):
    counts = {}
    for token in tokens:
        tid = vocab.get(token)
        if tid is not None:
            counts[tid] = counts.get(tid, 0) + 1
    if not counts:
        return [], []
    if idf is not None:
        rev = {v: k for k, v in vocab.items()}
        items = [(tid, count * idf.get(rev[tid], 1.0)) for tid, count in counts.items()]
    else:
        items = list(counts.items())
    items.sort()
    return [i for i, _ in items], [float(v) for _, v in items]


def save_vocab(vocab, idf, path, df=None, n_docs=None):
    data = {
        "vocab": vocab,
        "idf": idf,
    }
    if df is not None:
        data["df"] = df
        data["n_docs"] = n_docs
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "vocab" in data:
        return data["vocab"], data.get("idf", {})
    return data, None


def load_vocab_full(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "vocab" in data:
        return data["vocab"], data.get("idf", {}), data.get("df", {}), data.get("n_docs", 0)
    return data, None, {}, 0


def compute_idf_from_df(df, n_docs):
    n = max(n_docs, 1)
    return {
        token: math.log((n + 1) / (freq + 1)) + 1.0
        for token, freq in df.items()
    }


# --- Rama dispersa BM25 (IDF aplicada por Qdrant en tiempo de consulta) -------

def bm25_doc_vector(tokens, vocab, avgdl, k1=1.2, b=0.75):
    """Componente de frecuencia de BM25 por término; la IDF la aplica Qdrant (Modifier.IDF)."""
    counts = {}
    for token in tokens:
        tid = vocab.get(token)
        if tid is not None:
            counts[tid] = counts.get(tid, 0) + 1
    if not counts:
        return [], []
    norm = k1 * (1 - b + b * len(tokens) / avgdl)
    items = sorted((tid, tf * (k1 + 1) / (tf + norm)) for tid, tf in counts.items())
    return [i for i, _ in items], [float(v) for _, v in items]


def bm25_query_vector(tokens, vocab):
    """Un peso 1.0 por término distinto de la consulta presente en el vocabulario."""
    ids = sorted({vocab[t] for t in tokens if t in vocab})
    return ids, [1.0] * len(ids)


def save_bm25_params(path, params):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f)


def load_bm25_params(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
