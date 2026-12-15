import json
import math
import os
import re
import sys
import time

import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, Fusion, FusionQuery, Prefetch, SparseVector

from textproc import bm25_query_vector, load_vocab, strip_accents, tokenize, tokens_to_sparse

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
LLM_MODEL = "qwen2.5:7b"
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
# Rama dispersa. "bm25" (corrección de la revisión, oct. 2026): colección v2 con
# componente de frecuencia BM25 almacenado e IDF aplicada por Qdrant en tiempo de
# consulta (Modifier.IDF). "tfidf": diseño original, TF x IDF propio horneado en
# los vectores al ingerir; se conserva para reproducir las mediciones previas.
SPARSE_MODE = os.environ.get("RAG_SPARSE_MODE", "bm25")
COLLECTION = "registros_oficiales_v2" if SPARSE_MODE == "bm25" else "registros_oficiales"
VOCAB_PATH = "ai/data/vocab.json"
_vocab_cache = {"mtime": None, "vocab": None, "idf": None}


def _vocab():
    mtime = os.path.getmtime(VOCAB_PATH)
    if _vocab_cache["mtime"] != mtime:
        vocab, idf = load_vocab(VOCAB_PATH)
        _vocab_cache.update({"mtime": mtime, "vocab": vocab, "idf": idf})
    return _vocab_cache["vocab"], _vocab_cache["idf"]


def sparse_query(text):
    vocab, idf = _vocab()
    if SPARSE_MODE == "bm25":
        return bm25_query_vector(tokenize(text), vocab)
    return tokens_to_sparse(tokenize(text), vocab, idf)

TOP_K = 5
CANDIDATE_K = 64  # revisión oct. 2026: con el filtro de entidad y la rama BM25, 128/256 no mejoran Recall@5 sobre 64 y cuestan más latencia (scripts/revision/out/compare.json)
MIN_SCORE = 0.2
ASK_CAP = 3
USE_RERANK = True
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
LLM_TEMPERATURE = 0.1
# Revisión Frontiers (R2.02b, dic. 2026): sin num_ctx, Ollama usa 4096 tokens y descarta el INICIO de los
# prompts largos (system prompt + pregunta); con 8192 la exactitud sube de 21,5% a 58,5%
# (scripts/revision/out/e2e_numctx_summary.json). RAG_NUM_CTX=0 reproduce el comportamiento anterior.
NUM_CTX = int(os.environ.get("RAG_NUM_CTX", "8192"))


def _llm_options(**opts):
    if NUM_CTX > 0:
        opts["num_ctx"] = NUM_CTX
    return opts

EXHAUSTIVE_K = 500
EXHAUSTIVE_POOL = 150
MAX_PER_DOC = 10
SCROLL_BATCH = 200
EXHAUSTIVE_MIN_SCORE = 0.10
EXHAUSTIVE_REL_SCORE = 0.40
EXHAUSTIVE_MIN_DISTINCTIVE = 2
SEARCH_CACHE_TTL = 300

# Filtro de relevancia por LLM: solo se activa cuando la lista post-umbral es
# larga Y multi-documento (el cross-encoder y los filtros léxicos no separan
# vocabulario legal compartido entre temas distintos). El top del ranking
# (LLM_TRUSTED) siempre se conserva: es fiable en todas las consultas probadas;
# el juez decide sobre la cola (posiciones posteriores), que es donde aparece
# el ruido. No afecta consultas precisas (veda, cupos).
LLM_FILTER_MIN = 6
# Juez J: "off" por defecto tras la revisión (oct. 2026). A ~58.000 fragmentos la
# regla calibrada en el piloto se activaba en 10 de 13 consultas puntuales y
# reducía la exhaustividad de la evidencia; "rule" restaura el comportamiento previo.
JUDGE_MODE = os.environ.get("RAG_JUDGE", "off")
# Reparación determinista de citas: si la respuesta no trae citas entre corchetes,
# se asigna a cada oración la fuente del contexto que la respalda, en vez de
# regenerar con una nota que inducía la abstención. "0" restaura el comportamiento previo.
CITE_REPAIR = os.environ.get("RAG_CITE_REPAIR", "1") == "1"
LLM_FILTER_MAX = 12
LLM_FILTER_TRUNCATE = 320
LLM_TRUSTED = 3

MONTH_DAY_TOKENS = {
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
    "septiembre", "octubre", "noviembre", "diciembre",
    "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo",
}

SUMARIO_RE = re.compile(r"SUMARIO:", re.IGNORECASE)
SPECIFIC_TOKENS_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b|\b[A-ZÁÉÍÓÚÑ][a-záéíóúñü]{2,}\b")
IGNORED_CAPS = {"Qué", "Cuál", "Cual", "Cómo", "Como", "Por", "Para", "Con", "Del", "Los", "Las", "El", "La", "Una", "Un", "Que"}


def _is_sumario(text):
    return bool(SUMARIO_RE.search(text))


def _specific_tokens(question):
    toks = {w for w in SPECIFIC_TOKENS_RE.findall(question) if w not in IGNORED_CAPS}
    return {w for w in toks if not w.isdigit() or len(w) < 4}


def _boost_context(results, question):
    tokens = _specific_tokens(question)
    if not tokens:
        return results
    scored = []
    for r in results:
        hits = sum(1 for tok in tokens if tok in r["text"])
        scored.append((r, r["score"] + 0.25 * hits))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [r for r, _ in scored]


FORMAT_PATTERNS = [
    (re.compile(r"guion|exposici", re.IGNORECASE), ["Introducción", "Desarrollo", "Cierre"]),
    (re.compile(r"\binforme\b|informe ejecutivo", re.IGNORECASE), ["Antecedentes", "Detalle", "Conclusión"]),
    (re.compile(r"\bcorreo\b|\bcarta\b", re.IGNORECASE), ["Asunto", "Saludo", "Cuerpo", "Despedida"]),
    (re.compile(r"\bagenda\b|\breunión\b|\breunion\b|\bminuta\b", re.IGNORECASE), ["Asunto", "Agenda", "Desarrollo", "Acuerdos y compromisos"]),
    (re.compile(r"\bclase\b|\bclases\b", re.IGNORECASE), ["Tema", "Objetivos de aprendizaje", "Contenido", "Actividades"]),
]


def _detect_format(question):
    for pat, headers in FORMAT_PATTERNS:
        if pat.search(question):
            return headers
    return None


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


SYSTEM_PROMPT = """Eres un analista de normativa ecuatoriana que responde consultas sobre documentos oficiales.

Reglas:
- Responde la pregunta ÚNICAMENTE con la información presente en el CONTEXTO DOCUMENTAL.
- Si el contexto contiene la información solicitada, respóndela directamente. Nunca te niegues a responder si el contexto tiene los datos.
- No uses conocimiento externo ni inventes datos.
- Si el contexto NO contiene la información solicitada, indica claramente que no hay evidencia suficiente.
- Si la pregunta menciona un número de resolución, una persona o una entidad específica, responde SOBRE ESE número, persona o entidad. Ignora otras resoluciones, personas o entidades similares que aparezcan en el contexto.
- Si la pregunta es "¿Qué aprueba/establece/reforma la resolución X?", transcribe el texto operativo (el verbo RESUELVE o su Artículo 1) de ESA resolución y responde con él, no con sus anexos ni con el preámbulo.
- Termina cada afirmación importante con su cita entre corchetes, por ejemplo: [Registro Oficial No. 213, pág. 4].
- Usa SIEMPRE la página real indicada en el encabezado de cada fuente del CONTEXTO ("Documento: ... | Página: N"). NUNCA uses la paginación interna del documento (p. ej. "Página 3 de 24") como cita.
- NUNCA inventes números de memorando, resolución o acuerdo que no aparezcan literalmente en el CONTEXTO.
- Responde en español, de forma clara y estructurada."""


# Ventana de contexto explícita para bge-m3: sin ella Ollama trunca la entrada a 2048 tokens en silencio
# (0,6 % de los chunks del corpus la superan). Debe coincidir con la usada al indexar (ingest.py).
EMBED_NUM_CTX = int(os.environ.get("RAG_EMBED_NUM_CTX", "8192"))


def embed(text):
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": [text], "options": {"num_ctx": EMBED_NUM_CTX}},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"][0]


def hybrid_search(question, candidate_k=CANDIDATE_K, top_k=TOP_K, filtro=None):
    dense = embed(question)
    indices, values = sparse_query(question)

    prefetch = [Prefetch(query=dense, using="dense", limit=candidate_k, filter=filtro)]
    if indices:
        prefetch.append(
            Prefetch(
                query=SparseVector(indices=indices, values=values),
                using="sparse",
                limit=candidate_k,
                filter=filtro,
            )
        )

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    resp = client.query_points(
        collection_name=COLLECTION,
        prefetch=prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    return resp.points


def rerank_results(candidates, question, top_k=TOP_K):
    if not candidates:
        return []
    reranker = _get_reranker()
    pairs = [[question, p.payload["text"]] for p in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def search(question, top_k=TOP_K, min_score=MIN_SCORE, filtro=None, rerank=USE_RERANK):
    hits = hybrid_search(question, candidate_k=CANDIDATE_K, top_k=(CANDIDATE_K if rerank else top_k), filtro=filtro)
    hits = [p for p in hits if not _is_sumario(p.payload["text"])]
    # Si la pregunta cita un numero de resolucion/acuerdo/oficio/articulo (p. ej.
    # "C.D. 698"), exigirlo en el fragmento antes de re-rankear: a escala de
    # ~1000 documentos es comun que varias resoluciones del mismo tipo
    # ("Consejo Directivo... resuelve reformar...") compartan vocabulario
    # generico y el cross-encoder no las distinga (ver Bitacora_Cambios.md,
    # prueba end-to-end tras el escalamiento). Mismo criterio que
    # _require_resolution_numbers(), aplicado aqui sobre el pool completo
    # (antes del rerank) para no perder el documento correcto si el
    # cross-encoder lo saca del top_k.
    nums = _resolution_numbers(question)
    if nums:
        with_number = [p for p in hits if any(re.search(r"\b%d\b" % n, p.payload["text"]) for n in nums)]
        if with_number:
            hits = with_number
    if rerank:
        ranked = rerank_results(hits, question, top_k=top_k)
        results = []
        for point, score in ranked:
            p = point.payload
            results.append(
                {
                    "chunk_id": point.id,
                    "text": p["text"],
                    "document": p["document_name"],
                    "page": p["page"],
                    "page_start": p["page"],
                    "page_end": p.get("page_end", p["page"]),
                    "score": sigmoid(score),
                    "raw": score,
                    "fused": point.score,
                }
            )
    else:
        results = []
        for point in hits:
            p = point.payload
            results.append(
                {
                    "chunk_id": point.id,
                    "text": p["text"],
                    "document": p["document_name"],
                    "page": p["page"],
                    "page_start": p["page"],
                    "page_end": p.get("page_end", p["page"]),
                    "score": point.score,
                    "fused": point.score,
                }
            )
    if min_score > 0:
        results = [r for r in results if r["score"] >= min_score]
    return results


_search_cache = {"key": None, "ts": 0, "items": None, "kept": None}


def _filter_key(filtro):
    if not filtro or not filtro.must:
        return ()
    parts = []
    for cond in filtro.must:
        match = getattr(cond, "match", None)
        if match is not None and getattr(match, "value", None) is not None:
            parts.append((cond.key, str(match.value)))
    return tuple(sorted(parts))


def _exhaustive_candidates(question, filtro):
    dense = embed(question)
    indices, values = sparse_query(question)

    prefetch = [Prefetch(query=dense, using="dense", limit=EXHAUSTIVE_K, filter=filtro)]
    if indices:
        prefetch.append(
            Prefetch(
                query=SparseVector(indices=indices, values=values),
                using="sparse",
                limit=EXHAUSTIVE_K,
                filter=filtro,
            )
        )

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    resp = client.query_points(
        collection_name=COLLECTION,
        prefetch=prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=EXHAUSTIVE_K,
        with_payload=True,
    )

    candidates = [
        p for p in resp.points if not _is_sumario(p.payload["text"])
    ][:EXHAUSTIVE_POOL]

    if not candidates:
        return []

    # El puntaje RRF de la fusión refleja la posición en el ranking, no la
    # relevancia semántica: fragmentos irrelevantes pueden colarse arriba.
    # El cross-encoder es el juez de relevancia fiable (el pipeline principal
    # lo usa con Recall@5 = 100 %).
    ranked = rerank_results(candidates, question, top_k=len(candidates))

    items = []
    for point, score in ranked:
        p = point.payload
        items.append(
            {
                "chunk_id": point.id,
                "text": p["text"],
                "document": p["document_name"],
                "page": p["page"],
                "page_start": p["page"],
                "page_end": p.get("page_end", p["page"]),
                "score": sigmoid(score),
                "raw": score,
            }
        )
    return items


def _distinctive_tokens(text):
    toks = _content_tokens(text)
    return {
        t for t in toks
        if not t.isdigit() and t not in MONTH_DAY_TOKENS
    }


RES_CODE_RE = re.compile(r"([A-Z]{1,3})(?:\.)?\s*(?:\.)?\s*(\d{3,})\b")
RES_WORD_RE = re.compile(
    r"\b(?:resoluci[oó]n|acuerdo|oficio|art[íi]culo)\b\s*(?:nro\.?|num\.?|n\.)?\s*(\d+)\b",
    re.IGNORECASE,
)
RES_ART_RE = re.compile(r"\bart\.\s*(\d+)\b", re.IGNORECASE)


def _resolution_numbers(question):
    nums = [int(m.group(2)) for m in RES_CODE_RE.finditer(question)]
    nums += [int(m.group(1)) for m in RES_WORD_RE.finditer(question)]
    nums += [int(m.group(1)) for m in RES_ART_RE.finditer(question)]
    return nums


def _require_resolution_numbers(question, kept):
    nums = _resolution_numbers(question)
    if not nums:
        return kept
    filtered = [
        r for r in kept
        if any(re.search(r"\b%d\b" % n, r["text"]) for n in nums)
    ]
    return filtered or kept


def _llm_relevant_indexes(question, items):
    frags = [
        (i + 1, f"{r['document']} pág {r['page']}: {r['text'][:LLM_FILTER_TRUNCATE]}")
        for i, r in enumerate(items[:LLM_FILTER_MAX])
    ]
    block = "\n".join(f"{n}. {t}" for n, t in frags)
    prompt = (
        "Eres un experto en normativa ecuatoriana. Indica qué fragmentos guardan "
        "relación DIRECTA con el tema de esta pregunta:\n\n"
        "Pregunta: {question}\n\n"
        "Criterio:\n"
        "- CONSERVAR si el fragmento habla del MISMO tema de la pregunta "
        "(requisitos, condiciones, disposiciones o contexto normativo del tema), "
        "aun si cubre solo una parte.\n"
        "- DESCARTAR si trata de un tema ajeno aunque use palabras parecidas "
        "(\"requisitos\", \"servicio\", \"operadora\", \"público\", \"contrato\"): "
        "por ejemplo telecomunicaciones, contratación/compras públicas, "
        "presupuesto, turismo, otra institución o materia.\n\n"
        "Fragmentos:\n"
        "{block}\n\n"
        "Responde ÚNICAMENTE con un JSON válido de la forma "
        '{{"relevantes": [números de los fragmentos relevantes]}}. Si ninguno '
        'es relevante, responde {{"relevantes": []}}.'
    ).format(question=question, block=block)
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "options": _llm_options(temperature=0.0, seed=42, num_predict=256),
                "stream": False,
            },
            timeout=300,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
    except Exception:
        return None
    m = re.search(r"\[\s*\d[\d,\s]*\]", content)
    if m:
        return {int(x) for x in re.findall(r"\d+", m.group(0))}
    if re.search(r'"relevantes"\s*:\s*\[\s*\]', content):
        return set()
    return None


def _keep_relevant(question, items, min_score, max_per_document):
    top = items[0]["score"] if items else 0
    # Umbral relativo: se adapta a la distribución de puntajes de cada consulta
    thr = max(min_score, EXHAUSTIVE_REL_SCORE * top)
    kept = [r for r in items if r["score"] >= thr]

    # Entidad específica: si la pregunta cita un número de resolución, acuerdo,
    # oficio o artículo (p. ej. "C.D. 698"), se exige ese número en el fragmento.
    # Descarta páginas de OTRAS resoluciones del mismo Registro Oficial.
    kept = _require_resolution_numbers(question, kept)

    # Verificación de relevancia por LLM: cuando la lista post-umbral es larga Y
    # abarca varios documentos (temas mezclados), ni el cross-encoder ni los
    # filtros léxicos bastan (vocabulario legal compartido entre temas:
    # "operadora"/"requisitos" existen en telecomunicaciones, contratación
    # pública, etc.). El LLM juzga qué fragmentos de la COLA responden la
    # pregunta. El top del ranking (LLM_TRUSTED) siempre se conserva: el
    # cross-encoder lo ordena correctamente y en todas las consultas probadas
    # fue relevante; su debilidad es solo la cola larga (p. ej. el fragmento de
    # requisitos del Plan Nuevo Transporte queda en la posición 3, que un juez
    # estricto descarta por el truncamiento del preview).
    distinct_docs = len({r["document"] for r in kept})
    if JUDGE_MODE == "rule" and len(kept) > LLM_FILTER_MIN and distinct_docs > 2:
        relevant = _llm_relevant_indexes(question, kept)
        if relevant is not None:
            trusted = [r for i, r in enumerate(kept) if i < LLM_TRUSTED]
            judged = [r for i, r in enumerate(kept) if (i + 1) in relevant]
            kept = trusted + [r for r in judged if r not in trusted]

    # Verificación léxica de entidades: el fragmento debe contener al menos una
    # palabra distintiva de la pregunta. Descarta ruido que el cross-encoder
    # puntúa alto por compartir "lenguaje legal" genérico (cabeceras, fechas).
    q_toks = _distinctive_tokens(question)
    if len(q_toks) >= EXHAUSTIVE_MIN_DISTINCTIVE:
        kept = [r for r in kept if _distinctive_tokens(r["text"]) & q_toks]

    # Cap de diversidad: solo aplica cuando hay varios documentos (evita que una
    # misma fuente monopolice los resultados). En consultas de un solo documento
    # (una única resolución) se muestran todas sus páginas relevantes.
    final_docs = len({r["document"] for r in kept})
    if max_per_document and final_docs > 1:
        per_doc = {}
        filtered = []
        for r in kept:
            if per_doc.get(r["document"], 0) >= max_per_document:
                continue
            per_doc[r["document"]] = per_doc.get(r["document"], 0) + 1
            filtered.append(r)
        kept = filtered
    return kept


def search_exhaustive(
    question,
    limit=50,
    offset=0,
    min_score=EXHAUSTIVE_MIN_SCORE,
    filtro=None,
    max_per_document=MAX_PER_DOC,
):
    key = (question, _filter_key(filtro), min_score, max_per_document)
    now = time.time()
    if _search_cache["key"] != key or now - _search_cache["ts"] > SEARCH_CACHE_TTL:
        items = _exhaustive_candidates(question, filtro)
        kept = _keep_relevant(question, items, min_score, max_per_document)
        _search_cache.update({"key": key, "ts": now, "items": items, "kept": kept})

    kept = _search_cache["kept"]
    total = len(kept)
    page = kept[offset : offset + limit]
    return page, total


def build_context(results):
    lines = []
    for i, r in enumerate(results, start=1):
        lines.append(
            f"[Fuente {i}] Documento: {r['document']} | Página: {r['page']} | Relevancia: {r['score']:.2f}\n{r['text']}"
        )
    return "\n\n".join(lines)


LIST_INTENT_RE = re.compile(
    r"lista|listado|listar|enumer|inventario|relación de|censo|catálogo|todas las|todos los|todas y cada",
    re.IGNORECASE,
)
DEROG_DOMAIN_RE = re.compile(
    r"derogad|deroga|derogatori|déjese sin efecto|dejar sin efecto|deja sin efecto|quedan sin efecto|"
    r"dejados? sin efecto",
    re.IGNORECASE,
)
DEROG_TRIGGER_RE = re.compile(
    r"(Deróguense|Deróguese|Derogar|Derógase|Deróganse|Se deroga|Se derogan|se deroga|se derogan|"
    r"quedan derogadas|quedan derogados|quedando derogadas?|quedará derogad[oa]|"
    r"déjese sin efecto|deja sin efecto|dejando sin efecto|quedan sin efecto|"
    r"queda sin efecto)",
    re.IGNORECASE,
)
GENERIC_DEROG_SKIP = re.compile(r"extintas Junta|contrapongan|contraponer|igual o menor jerarquía")
GENERIC_DEROG_TAIL = re.compile(
    r"(?i)(?:[;,]?\s*y\s*,?\s*)\s*(?:cualquier otro|todo acuerdo ministerial|toda disposición|"
    r"todo instrumento legal|cualquier otra|demás normativa|demás disposiciones|"
    r"todas las resoluciones, disposiciones|los demás|las demás).*$"
)
DEROG_ABBR = [
    ("Nro.", "NRO_PT"), ("No.", "NO_PT"), ("N°", "NO_PT"), ("N.°", "NO_PT"),
    ("N.º", "NO_PT"), ("N.*", "NO_PT"), ("Art.", "ART_PT"), ("N.", "NO_PT"),
]
CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ])")
DEROG_CACHE_TTL = 300
_derog_cache = {"ts": 0, "items": None}


def _detect_list_request(question):
    if not LIST_INTENT_RE.search(question):
        return None
    if DEROG_DOMAIN_RE.search(question):
        return "derogaciones"
    return None


def _inside_quote(text, pos):
    before = text[:pos]
    return before.count("“") > before.count("”") or before.count('"') % 2 == 1


def _extract_derogaciones():
    now = time.time()
    if _derog_cache["items"] is not None and now - _derog_cache["ts"] < DEROG_CACHE_TTL:
        return _derog_cache["items"]

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    points = []
    offset = None
    while True:
        batch, offset = client.scroll(
            COLLECTION,
            limit=SCROLL_BATCH,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            break

    items = []
    for pt in points:
        p = pt.payload
        text = re.sub(r"\s*\n\s*", " ", p["text"])
        for a, b in DEROG_ABBR:
            text = text.replace(a, b)
        doc = re.search(r"Registro Oficial No\.\s*(\d+)", p.get("document_name", ""))
        doc_label = f"Registro Oficial No. {doc.group(1)}" if doc else p.get("document_name", "sin documento")
        for m in DEROG_TRIGGER_RE.finditer(text):
            if _inside_quote(text, m.start()):
                continue
            clause = text[m.start(): m.start() + 300]
            clause = CLAUSE_SPLIT_RE.split(clause)[0]
            clause = re.sub(r"\s+", " ", clause).strip(" .,;")
            obj = clause[len(m.group(0)):].strip(" .,;:–—-“”\"")
            obj = GENERIC_DEROG_TAIL.sub("", obj).strip(" .,;:–—-")
            if len(obj) < 8 or GENERIC_DEROG_SKIP.search(obj):
                continue
            for b, a in [(v, k) for k, v in DEROG_ABBR]:
                clause = clause.replace(b, a)
                obj = obj.replace(b, a)
            items.append({
                "document": doc_label,
                "page": p["page"],
                "clause": clause[:220],
                "object": obj[:180],
            })

    items.sort(key=lambda x: (x["document"], x["page"]))
    _derog_cache["ts"] = now
    _derog_cache["items"] = items
    return items


def _format_derogaciones(items):
    lines = [
        "Listado de disposiciones derogatorias encontradas en el corpus (extracción automática literal, sin interpretación del modelo):",
        "",
    ]
    for i, it in enumerate(items, 1):
        lines.append(
            f"{i}. **{it['document']}, pág. {it['page']}** — Se deroga: *{it['object']}*"
        )
        lines.append(f"   Cláusula: “{it['clause']}”")
        lines.append("")
    lines.append(f"Total: **{len(items)}** cláusulas derogatorias identificadas.")
    return "\n".join(lines)


ABSTENTION_MSG = "No hay evidencia suficiente en los documentos disponibles para responder esta consulta con confianza."
_STOP = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a", "e", "o",
    "y", "ni", "u", "que", "quien", "quienes", "para", "por", "con", "en", "sobre", "entre",
    "hasta", "desde", "todos", "todas", "cada", "muy", "sin", "mas", "más", "este", "esta",
    "estos", "estas", "su", "sus", "nos", "se", "ha", "han", "ser", "como", "cual", "cuales",
    "es", "son", "era", "eran", "fue", "fueron", "dado", "medio", "cuanto", "mediante",
    "establece", "establecen", "dispone", "disponen", "segun", "conforme", "respecto", "tambien",
}
_CIT_RE = re.compile(r"\[[^\[\]]+\]")
_SENT_SPLIT_RE = re.compile(r"\n|(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ\"„])")
_ABBR = [("Nro.", "NRO_PT"), ("No.", "NO_PT"), ("N°", "NO_PT"), ("N.°", "NO_PT"), ("N.º", "NO_PT"), ("N.*", "NO_PT"), ("Art.", "ART_PT"),
         ("Ing.", "ING_PT"), ("Dr.", "DR_PT"), ("Dra.", "DRA_PT"), ("Sr.", "SR_PT"), ("Sra.", "SRA_PT"), ("Mgs.", "MGS_PT"),
         ("Ab.", "ABG_PT"), ("Lic.", "LIC_PT")]
_ABBR_REV = [(b, a) for a, b in _ABBR]
_HEADER_RE = re.compile(r"^[\*\s]*[A-ZÁÉÍÓÚÑ][^.:\n]{1,45}:\s*$")
_BOILERPLATE_RE = re.compile(
    r"^(?:Que,?|RESUELVE|Dado en|Registro Oficial|Página\s*N?[º°]?\s*\d+|Disposici[oó]n|"
    r"Art[íi]culo\s*\d|Lunes|Martes|Mi[eé]rcoles|Jueves|Viernes|S[aá]bado|Domingo)\b",
    re.IGNORECASE,
)


def _content_tokens(text):
    toks = re.findall(r"[A-Za-zÁÉÍÓÚÑáéíóúñü0-9]{4,}", text)
    return {strip_accents(t).lower() for t in toks} - _STOP


def _ro_number(doc):
    m = re.search(r"Registro Oficial No\.\s*(\d+)", doc or "")
    return m.group(1) if m else None


def _is_abstention(text):
    head = text[:400].lower()
    return any(p in head for p in ("no hay evidencia", "no se encontró", "no se encontro", "información suficiente"))


def _citation_info(inner):
    info = {"kind": "other", "ro": None, "page": None, "ident": None}
    rm = re.search(r"Registro Oficial No\.\s*(\d+)", inner, re.IGNORECASE)
    if rm:
        info["ro"] = rm.group(1)
        pm = re.search(r"pág\.?\s*(\d+)|Página\s*[:\-]?\s*(\d+)", inner, re.IGNORECASE)
        info["page"] = pm.group(1) if pm and pm.group(1) else (pm.group(2) if pm else None)
        info["kind"] = "ropage" if info["page"] else "ro"
        return info
    im = re.search(r"\b(?:No\.|Nro\.|N°|N\.°|N\.º|N\.\*)\s*", inner, re.IGNORECASE)
    if im:
        info["ident"] = inner.strip().strip("[]").strip()
        info["kind"] = "id"
        return info
    return info


def _attach_citations(answer, sources, min_overlap=2):
    """Añade [Registro Oficial No. X, pág. Y] a cada oración sin cita, usando la fuente
    del contexto con mayor solape de términos (al menos min_overlap). No inventa
    fuentes: solo cita fragmentos efectivamente entregados al generador."""
    texts = [_content_tokens(s.get("text") or s.get("fragment") or "") for s in sources]
    protected = answer
    for a, b in _ABBR:
        protected = protected.replace(a, b)
    out = []
    for raw in _SENT_SPLIT_RE.split(protected):
        sent = raw.strip()
        for b, a in _ABBR_REV:
            sent = sent.replace(b, a)
        if not sent:
            continue
        if _HEADER_RE.match(sent) or _CIT_RE.search(sent):
            out.append(sent)
            continue
        toks = _content_tokens(sent)
        best_i, best_n = None, 0
        for i, tset in enumerate(texts):
            n = len(toks & tset)
            if n > best_n:
                best_i, best_n = i, n
        if best_i is not None and best_n >= min_overlap:
            src = sources[best_i]
            ro = _ro_number(src.get("document", ""))
            if ro:
                sent = f"{sent} [Registro Oficial No. {ro}, pág. {src.get('page')}]"
        out.append(sent)
    return "\n".join(out).strip()


def _ground_answer(answer, sources):
    ro_pages = []
    ro_best = {}
    texts = []
    for s in sources:
        ro = _ro_number(s.get("document", ""))
        if ro:
            ro_pages.append((ro, s.get("page")))
            if ro not in ro_best or (s.get("score") or 0) > ro_best[ro][0]:
                ro_best[ro] = (s.get("score") or 0, s.get("page"))
        texts.append(_content_tokens(s.get("text") or s.get("fragment") or ""))
    all_text = " ".join(s.get("text") or s.get("fragment") or "" for s in sources)
    all_text = strip_accents(re.sub(r"\s*\n\s*", " ", all_text)).lower()
    known_ros = {r for r, _ in ro_pages}

    def best_source(tokens):
        best_i, best_n = None, 0
        for i, tset in enumerate(texts):
            n = len(tokens & tset)
            if n > best_n:
                best_i, best_n = i, n
        return best_i, best_n

    def rewrite_cit(m, toks):
        info = _citation_info(m.group(0))
        if info["kind"] in ("ropage", "ro"):
            ro = info["ro"]
            bi, bn = best_source(toks)
            if bi is not None and bn >= 2:
                best = sources[bi]
                bro = _ro_number(best.get("document", ""))
                if bro != ro or (info["kind"] == "ropage" and info["page"] != str(best.get("page"))):
                    return f"[Registro Oficial No. {bro}, pág. {best.get('page')}]"
            if info["kind"] == "ropage" and ro in known_ros:
                pages = {str(p) for r, p in ro_pages if r == ro}
                if info["page"] in pages:
                    return m.group(0)
                if ro in ro_best:
                    return f"[Registro Oficial No. {ro}, pág. {ro_best[ro][1]}]"
            if ro in known_ros:
                return m.group(0)
            return ""
        if info["kind"] == "id":
            ident = strip_accents(info["ident"].lower())
            if ident in all_text:
                return m.group(0)
            bi, bn = best_source(toks)
            if bi is not None and bn >= 2:
                return f"[Registro Oficial No. {_ro_number(sources[bi]['document'])}, pág. {sources[bi]['page']}]"
            return ""
        return m.group(0)

    out_lines = []
    protected = answer
    for a, b in _ABBR:
        protected = protected.replace(a, b)
    for raw in _SENT_SPLIT_RE.split(protected):
        sent = raw.strip()
        for b, a in _ABBR_REV:
            sent = sent.replace(b, a)
        if not sent:
            continue
        if _HEADER_RE.match(sent):
            out_lines.append(sent)
            continue
        bare = _CIT_RE.sub(" ", sent)
        toks = _content_tokens(bare)
        bi, bn = best_source(toks)
        new = _CIT_RE.sub(lambda m: rewrite_cit(m, toks), sent)
        if not _CIT_RE.search(new):
            if _is_abstention(sent):
                out_lines.append(sent)
            elif bi is not None and bn >= 1:
                out_lines.append(new)
        else:
            out_lines.append(new)
    return "\n".join(out_lines).strip()


def _strip_source_boilerplate(answer):
    lines = []
    for ln in answer.split("\n"):
        if _BOILERPLATE_RE.match(ln.strip()):
            continue
        lines.append(ln)
    return "\n".join(lines)


def _key_terms(question):
    return sorted(_content_tokens(question))


def _topic_ok(question, answer):
    terms = _key_terms(question)
    if len(terms) < 4:
        return True
    flat = strip_accents(answer.lower())
    covered = sum(1 for t in terms if re.search(r"(?<![a-záéíóúñ0-9])" + re.escape(t) + r"(?![a-záéíóúñ0-9])", flat))
    return covered >= max(1, int(len(terms) * 0.35))


def _build_user_prompt(question, context, fmt_headers, feedback=None):
    if fmt_headers:
        headers = ", ".join(f'"{h}"' for h in fmt_headers)
        prompt = f"""SOLICITUD:
{question}

CONTEXTO DOCUMENTAL:
{context}

Responde la solicitud basándote únicamente en el contexto anterior, citando las fuentes.

FORMATO DE SALIDA:
El usuario pidió un documento con formato. Entrega SOLO ese documento, en español, con EXACTAMENTE estos encabezados, en este orden: {headers}. Usa únicamente el contenido del CONTEXTO documental; no transcribas ni copies el formato del documento fuente, ni inventes números de documento ni fechas. Cita cada afirmación importante con la página REAL del contexto: [Registro Oficial No. X, pág. Y]."""
    else:
        prompt = f"""PREGUNTA:
{question}

CONTEXTO DOCUMENTAL:
{context}

Responde la pregunta basándote únicamente en el contexto anterior, citando las fuentes."""
    if feedback:
        prompt += (
            "\n\nNOTA DE CALIDAD (intento fallido): La respuesta anterior NO es aceptable: " + feedback +
            " Vuelve a generarla de cero. Responde SOLO con el contenido del CONTEXTO, "
            "citando [Registro Oficial No. X, pág. Y] al final de cada afirmación y usando la página REAL "
            "del encabezado de la fuente. Si el contexto no contiene la información solicitada, responde: \""
            + ABSTENTION_MSG + "\"."
        )
    return prompt


def ask(question, top_k=TOP_K, min_score=MIN_SCORE, filtro=None, rerank=USE_RERANK):
    list_mode = _detect_list_request(question)
    if list_mode == "derogaciones":
        items = _extract_derogaciones()
        if items:
            return {
                "answer": _format_derogaciones(items),
                "hasEvidence": True,
                "sources": [
                    {
                        "chunk_id": f"derog-{i}",
                        "document": it["document"],
                        "page": it["page"],
                        "score": 1.0,
                        "fragment": it["clause"],
                    }
                    for i, it in enumerate(items)
                ],
            }

    results = search(question, top_k=top_k, min_score=min_score, filtro=filtro, rerank=rerank)

    if not results:
        return {
            "answer": "No se encontró información suficiente en los documentos disponibles para responder esta consulta con confianza.",
            "hasEvidence": False,
            "sources": [],
        }

    results = _boost_context(results, question)
    context_results = results[:ASK_CAP]
    if not context_results:
        context_results = results[:1]
    else:
        max_score = max(r["score"] for r in context_results)
        context_results = [r for r in context_results if r["score"] >= 0.5 * max_score]
        if not context_results:
            context_results = results[:1]

    context = build_context(context_results)
    fmt_headers = _detect_format(question)

    final_answer = None
    reason = ""
    for attempt in range(3):
        user_prompt = _build_user_prompt(question, context, fmt_headers, feedback=(reason if attempt > 0 else None))
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "options": _llm_options(temperature=LLM_TEMPERATURE),
                "stream": False,
            },
            timeout=300,
        )
        resp.raise_for_status()
        answer = resp.json()["message"]["content"]

        if fmt_headers:
            answer = _strip_source_boilerplate(answer)
        grounded = _ground_answer(answer, context_results)
        if CITE_REPAIR and grounded and not _is_abstention(grounded) and not _CIT_RE.search(grounded):
            grounded = _attach_citations(grounded, context_results)
        if not grounded:
            grounded = ABSTENTION_MSG

        if _is_abstention(grounded):
            final_answer = grounded
            break

        if not _topic_ok(question, grounded):
            reason = "no aborda el tema solicitado por el usuario (" + ", ".join(_key_terms(question)[:8]) + ")."
            continue
        if not _CIT_RE.search(grounded):
            reason = "no incluye ninguna cita [Registro Oficial No. X, pág. Y] respaldada por el contexto."
            continue
        final_answer = grounded
        break

    if final_answer is None:
        final_answer = ABSTENTION_MSG

    return {
        "answer": final_answer,
        "hasEvidence": not _is_abstention(final_answer),
        "sources": [
            {
                "chunk_id": r["chunk_id"],
                "document": r["document"],
                "page": r["page"],
                "score": r["score"],
                "fragment": r["text"],
            }
            for r in context_results
        ],
    }


TOPIC_KEYWORDS = {
    "medio ambiente": [
        "ambiente", "ambiental", "ecosistema", "conservación", "capa de ozono",
        "ozono", "sustancias que agotan", "hidroclorofluorocarbonadas", "emisiones",
        "contaminación", "recursos naturales", "biodiversidad", "desarrollo sostenible",
        "residuos", "aguas", "bosques", "flora", "fauna",
    ],
    "salud": [
        "salud", "sanitaria", "medicamentos", "hospital", "médica", "enfermedades",
        "vacunación", "farmacéutica", "atención médica", "bienestar",
    ],
    "transporte": [
        "transporte", "tránsito", "tránsito", "vehículos", "rutas", "cupos",
        "vial", "peatonal", "seguridad vial", "terrestre",
    ],
}


def expand_topic_keywords(topic):
    base = [t for t in tokenize(topic) if len(t) >= 3]
    extra = TOPIC_KEYWORDS.get(strip_accents(topic.strip().lower()), [])
    return list(dict.fromkeys(base + extra))


def topic_search(topic, keywords=None, top_k=10, min_score=0.0, filtro=None):
    queries = [topic] + (keywords or expand_topic_keywords(topic))

    prefetch = []
    for q in queries:
        prefetch.append(
            Prefetch(query=embed(q), using="dense", limit=16, filter=filtro)
        )
        idx, vals = sparse_query(q)
        if idx:
            prefetch.append(
                Prefetch(
                    query=SparseVector(indices=idx, values=vals),
                    using="sparse",
                    limit=16,
                    filter=filtro,
                )
            )

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    resp = client.query_points(
        collection_name=COLLECTION,
        prefetch=prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )

    results = []
    for point in resp.points:
        p = point.payload
        if _is_sumario(p["text"]):
            continue
        results.append(
            {
                "chunk_id": point.id,
                "text": p["text"],
                "document": p["document_name"],
                "page": p["page"],
                "page_start": p["page"],
                "page_end": p.get("page_end", p["page"]),
                "fused": point.score,
                "score": point.score,
            }
        )
    if min_score > 0:
        results = [r for r in results if r["score"] >= min_score]
    return results


def synthesize(topic, results, purpose=""):
    context = build_context(results)
    propósito = purpose.strip() or "ser presentado en una reunión"
    user_prompt = f"""TEMA:
{topic}

PROPÓSITO:
{propósito}

CONTEXTO DOCUMENTAL (normativa ecuatoriana, enero 2026):
{context}

Escribe un texto bien estructurado en español que incluya:
1. Un título breve y descriptivo.
2. Una introducción de 2 a 3 frases sobre el tema en el marco de la normativa de enero de 2026.
3. Un desarrollo organizado en secciones por subtema, citando la fuente y la página de cada afirmación, por ejemplo: [Registro Oficial No. 213, pág. 4].
4. Un cierre con las ideas principales.

Reglas:
- Usa ÚNICAMENTE la información del CONTEXTO DOCUMENTAL. No inventes normas, fechas ni datos.
- Céntrate estrictamente en el TEMA solicitado. Si algún fragmento del contexto solo guarda relación tangencial o periférica con el tema, no lo incluyas.
- Cada cita debe usar el nombre completo del documento indicado en "Documento:" de cada fuente, con el formato [Registro Oficial No. X, pág. Y]. No uses abreviaciones como "Acuerdo Ministerial" sin el número de Registro Oficial.
- Si el contexto no contiene información sobre algún aspecto importante del tema, indícalo brevemente.
- Estilo formal, claro y adecuado para exponerlo en voz alta."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "options": _llm_options(temperature=LLM_TEMPERATURE),
            "stream": False,
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def topic_text(topic, keywords=None, top_k=10, min_score=0.0, filtro=None, purpose=""):
    results = topic_search(topic, keywords=keywords, top_k=top_k, min_score=min_score, filtro=filtro)
    if not results:
        return {
            "texto": "No se encontró suficiente información sobre este tema en la normativa de enero de 2026.",
            "hasEvidence": False,
            "fuentes": [],
        }
    texto = synthesize(topic, results, purpose)
    return {
        "texto": texto,
        "hasEvidence": True,
        "fuentes": [
            {
                "document": r["document"],
                "page": r["page"],
                "score": r["score"],
                "chunk_id": r["chunk_id"],
            }
            for r in results
        ],
    }


def main():
    if len(sys.argv) < 2:
        print("Uso: python rag.py \"tu pregunta\" [--top N] [--min-score X] [--rerank]")
        sys.exit(1)

    question = sys.argv[1]
    top_k = TOP_K
    min_score = MIN_SCORE
    rerank = USE_RERANK
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        if args[i] == "--top" and i + 1 < len(args):
            top_k = int(args[i + 1])
            i += 2
        elif args[i] == "--min-score" and i + 1 < len(args):
            min_score = float(args[i + 1])
            i += 2
        elif args[i] == "--rerank":
            rerank = True
            i += 1
        else:
            i += 1

    print(f"\nPREGUNTA: {question}\n")
    result = ask(question, top_k=top_k, min_score=min_score, rerank=rerank)
    print("RESPUESTA:")
    print(result["answer"])
    if result["hasEvidence"]:
        print("\nFUENTES:")
        for s in result["sources"]:
            print(
                f"  - {s['document']} | Página {s['page']} | Relevancia {s['score']:.2f}"
            )
    else:
        print("\n(El sistema se abstuvo de responder: no hay evidencia suficiente.)")


if __name__ == "__main__":
    main()
