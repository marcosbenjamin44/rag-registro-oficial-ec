import glob
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import requests
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    SparseIndexParams,
    VectorParams,
)

from textproc import (
    bm25_doc_vector,
    compute_idf_from_df,
    load_bm25_params,
    load_vocab_full,
    save_vocab,
    tokenize,
    tokens_to_sparse,
)

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
# Misma convención que rag.py: "bm25" usa la colección v2 (frecuencia BM25 + IDF de Qdrant).
SPARSE_MODE = os.environ.get("RAG_SPARSE_MODE", "bm25")
COLLECTION = "registros_oficiales_v2" if SPARSE_MODE == "bm25" else "registros_oficiales"
BM25_PATH = "ai/data/bm25.json"
VECTOR_SIZE = 1024
VOCAB_PATH = "ai/data/vocab.json"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

# Páginas con menos de este texto extraíble se consideran escaneadas/imagen → OCR
OCR_MIN_TEXT = 100

MESES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "octubre": 10, "noviembre": 11,
    "diciembre": 12,
}
DIAS = {
    "lunes": 1, "martes": 2, "miércoles": 3, "miercoles": 3, "jueves": 4,
    "viernes": 5, "sábado": 6, "sabado": 6, "domingo": 7,
}


EMBED_BATCH = 32
UPSERT_BATCH = 100  # mantiene cada request de Qdrant bien por debajo del límite de 32 MB


# Ventana de contexto explícita para bge-m3 (ver rag.EMBED_NUM_CTX): sin ella Ollama trunca a 2048 tokens.
EMBED_NUM_CTX = int(os.environ.get("RAG_EMBED_NUM_CTX", "8192"))

def embed_once(texts):
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts, "options": {"num_ctx": EMBED_NUM_CTX}},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def embed_retry(texts):
    try:
        return embed_once(texts)
    except requests.HTTPError:
        if len(texts) == 1:
            raise
        mid = len(texts) // 2
        return embed_retry(texts[:mid]) + embed_retry(texts[mid:])


def embed(texts):
    results = []
    for i in range(0, len(texts), EMBED_BATCH):
        group = texts[i : i + EMBED_BATCH]
        results.extend(embed_retry(group))
    return results


HEADER_DATE_RE = re.compile(
    r"^\s*(?:lunes|martes|mi[ée]rcoles|jueves|viernes|s[aá]bado|domingo)\s+\d{1,2}\s+de\s+\w+\s+de\s+\d{4}\s*$",
    re.IGNORECASE,
)
HEADER_GAZETTE_RE = re.compile(
    r"^\s*Registro\s+Oficial\s+N\s*(?:[º°o”\"»]\s*)?\d+\s+\d+\s*$", re.IGNORECASE
)
HEADER_ANO_RE = re.compile(r"^\s*A[nñ]o\s+I\s*-\s*N[º°o]\s*\d+\s*-\s*\d+\s*p[aá]ginas\s*$", re.IGNORECASE)
JOINED_HEADER_RE = re.compile(
    r"^(?:[A-Za-zÁÉÍÓÚÑáéíóúñü]+\s+\d{1,2}\s+de\s+\w+(?:\s+de\s+\d{4})?\s*)?"
    r"Registro\s+Oficial\s*N\s*(?:[º°o”\"»]\s*)?\d+(?:\s*\d+)?\s*",
    re.IGNORECASE,
)


# Caracteres seguros: ASCII imprimible + Latin-1 (acentos españoles) + puntuación tipográfica común
SAFE_CHARS_RE = re.compile(r"[^\x09\x0A\x0D\x20-\x7E\u00A0-\u00FF\u2010-\u2027\u2030-\u203E]")


def sanitize_text(text):
    text = SAFE_CHARS_RE.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def clean_page(text):
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if HEADER_DATE_RE.match(s) or HEADER_GAZETTE_RE.match(s) or HEADER_ANO_RE.match(s):
            continue
        cleaned.append(s)
    text = "\n".join(cleaned)
    text = JOINED_HEADER_RE.sub("", text, count=1)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = sanitize_text(text)
    return text


def is_garbled(text):
    bad = sum(1 for c in text if ord(c) >= 0x100 and not (0x00A0 <= ord(c) <= 0x00FF))
    ctrl = sum(1 for c in text if ord(c) < 0x20 and c not in "\t\n\r")
    return bad > 15 or ctrl > 15


def extract_pages(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if (not text.strip()) or is_garbled(text) or len(text.strip()) < OCR_MIN_TEXT:
            from ocr import ocr_page

            text = ocr_page(pdf_path, i)
        pages.append({"page": i + 1, "text": clean_page(text)})
    return pages


def document_sentences(pages):
    sentences = []
    for page in pages:
        text = page["text"]
        if not text:
            continue
        for s in re.split(r"(?<=[.!?])\s+", text):
            s = s.strip()
            if s:
                sentences.append({"page": page["page"], "text": s})
    return sentences


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return []

    def words(s):
        return s.split()

    chunks = []
    current = []
    current_len = 0
    for sentence in sentences:
        n = len(words(sentence))
        if current and current_len + n > size:
            chunks.append(" ".join(current))
            kept = []
            kept_len = 0
            for prev in reversed(current):
                wn = len(words(prev))
                if kept_len + wn > overlap:
                    break
                kept.insert(0, prev)
                kept_len += wn
            current = kept
            current_len = kept_len
        current.append(sentence)
        current_len += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    sentences = document_sentences(pages)
    if not sentences:
        return []

    def words(s):
        return s["text"].split()

    chunks = []
    current = []
    current_len = 0
    for sentence in sentences:
        n = len(words(sentence))
        if current and current_len + n > size:
            chunks.append(current)
            kept = []
            kept_len = 0
            for prev in reversed(current):
                wn = len(words(prev))
                if kept_len + wn > overlap:
                    break
                kept.insert(0, prev)
                kept_len += wn
            current = kept
            current_len = kept_len
        current.append(sentence)
        current_len += n
    if current:
        chunks.append(current)
    return chunks


def parse_metadata(first_page_text):
    num_match = re.search(r"N[º°o]\s*(\d+)", first_page_text)
    fecha_match = re.search(
        r"Quito,\s*(\w+)\s+(\d+)[ºo]?\s+(?:de\s+)?(\w+)\s+de\s+(\d\s?\d{3})", first_page_text
    )
    fecha = None
    if fecha_match:
        _, day, mes, year = fecha_match.groups()
        if mes.lower() in MESES:
            fecha = datetime(int(year.replace(" ", "")), MESES[mes.lower()], int(day))
    return {
        "numero": num_match.group(1) if num_match else None,
        "fecha": fecha,
    }


def init_collection(client):
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config={
                "dense": VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(on_disk=True),
                    modifier=Modifier.IDF if SPARSE_MODE == "bm25" else None,
                ),
            },
        )
        print(f"Colección '{COLLECTION}' creada (dense + sparse)")
    else:
        print(f"Colección '{COLLECTION}' ya existe")


def build_points_for_file(pdf_path, document_id=None):
    reader = PdfReader(pdf_path)
    raw_first = reader.pages[0].extract_text() or ""
    pages = extract_pages(pdf_path)
    meta = parse_metadata(raw_first)
    numero = meta["numero"] or Path(pdf_path).stem
    fecha = meta["fecha"]

    year = str(fecha.year) if fecha else "desconocido"
    month = str(fecha.month) if fecha else "desconocido"
    doc_name = f"Registro Oficial No. {numero} - {fecha.date() if fecha else Path(pdf_path).stem}"
    category = "normativa"

    points = []
    document_id = document_id or str(uuid4())
    for idx, chunk in enumerate(chunk_document(pages)):
        pid = str(uuid4())
        pages_list = [s["page"] for s in chunk]
        points.append(
            PointStruct(
                id=pid,
                vector={},
                payload={
                    "document_id": document_id,
                    "document_name": doc_name,
                    "page": pages_list[0],
                    "page_end": pages_list[-1],
                    "chunk_index": idx,
                    "content_type": "pdf",
                    "category": category,
                    "year": year,
                    "month": month,
                    "source_path": str(pdf_path),
                    "text": " ".join(s["text"] for s in chunk),
                    "created_at": datetime.now().isoformat(),
                },
            )
        )
    return document_id, doc_name, points


def all_indexed_texts(client):
    texts = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=200,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            texts.append(p.payload["text"])
        if offset is None:
            break
    return texts


def rebuild_df_from_texts(vocab, texts):
    df = {token: 0 for token in vocab}
    for doc in texts:
        for token in set(tokenize(doc)):
            if token in df:
                df[token] += 1
    return df, len(texts)


def index_points(client, points):
    if Path(VOCAB_PATH).exists():
        vocab, _, df, n_docs = load_vocab_full(VOCAB_PATH)
    else:
        vocab, df, n_docs = {}, {}, 0

    # Migración: si el vocabulario previo no tiene df/n_docs, reconstruir con un único escaneo
    if vocab and (not df or n_docs == 0):
        df, n_docs = rebuild_df_from_texts(vocab, all_indexed_texts(client))

    for p in points:
        for token in tokenize(p.payload["text"]):
            if token not in vocab:
                vocab[token] = len(vocab)
                df[token] = 0

    # Frecuencia documental: cada documento cuenta una sola vez por token
    docs = {}
    for p in points:
        doc_tokens = docs.setdefault(p.payload["document_id"], set())
        for token in tokenize(p.payload["text"]):
            doc_tokens.add(token)
    for doc_id, tokens in docs.items():
        n_docs += 1
        for token in tokens:
            df[token] = df.get(token, 0) + 1

    idf = compute_idf_from_df(df, n_docs)
    save_vocab(vocab, idf, VOCAB_PATH, df=df, n_docs=n_docs)
    if SPARSE_MODE == "bm25":
        # avgdl fijado al construir la colección; la IDF la calcula Qdrant en la consulta,
        # por lo que df/n_docs ya no intervienen en el ranking.
        bm25 = load_bm25_params(BM25_PATH)

    print(f"Generando embeddings (dense) para {len(points)} chunks...")
    vectors = embed([p.payload["text"] for p in points])
    ready = []
    for point, vector in zip(points, vectors):
        if SPARSE_MODE == "bm25":
            indices, values = bm25_doc_vector(tokenize(point.payload["text"]), vocab, bm25["avgdl"], bm25["k1"], bm25["b"])
        else:
            indices, values = tokens_to_sparse(tokenize(point.payload["text"]), vocab, idf)
        point.vector = {
            "dense": vector,
            "sparse": SparseVector(indices=indices, values=values),
        }
        ready.append(point)

    print(f"Almacenando {len(ready)} vectores en Qdrant...")
    for i in range(0, len(ready), UPSERT_BATCH):
        client.upsert(collection_name=COLLECTION, points=ready[i : i + UPSERT_BATCH], wait=True)


def ingest_files(files):
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    init_collection(client)

    existing_names = {d["document_name"] for d in list_documents()}

    all_points = []
    summaries = []
    skipped = []
    for pdf_path in files:
        document_id, doc_name, points = build_points_for_file(pdf_path)
        if doc_name in existing_names:
            skipped.append((pdf_path, doc_name))
            continue
        all_points.extend(points)
        summaries.append((pdf_path, doc_name, len(points), document_id))

    if not all_points:
        print("Todos los documentos ya están indexados.")
        return summaries

    for pdf_path, doc_name, count, document_id in summaries:
        print(f"[{pdf_path}] → {doc_name} | {count} chunks")
    for pdf_path, doc_name in skipped:
        print(f"[{pdf_path}] → {doc_name} | ya indexado, omitido")

    index_points(client, all_points)
    return summaries


def ingest_single(pdf_path, document_id):
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    init_collection(client)
    _, doc_name, points = build_points_for_file(pdf_path, document_id=document_id)
    index_points(client, points)
    return document_id, doc_name, len(points)


def _find_pdf_for_ro(ro_num):
    candidates = []
    for f in sorted(glob.glob("pdfs/**/*.pdf", recursive=True)):
        try:
            reader = PdfReader(f)
            meta = parse_metadata(reader.pages[0].extract_text() or "")
        except Exception:
            continue
        if meta["numero"] == ro_num:
            candidates.append(str(f))
    plain = [c for c in candidates if " (1)" not in c]
    if plain:
        return plain[0]
    return candidates[0] if candidates else None


def reindex_document(document_id):
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    old, _ = client.scroll(
        collection_name=COLLECTION,
        limit=1,
        with_payload=True,
        with_vectors=False,
        scroll_filter=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        ),
    )
    if not old:
        return None

    pay = old[0].payload
    source = pay.get("source_path")
    if not source or not Path(source).exists():
        num_match = re.search(r"No\.?\s*(\d+)", pay.get("document_name", ""))
        source = _find_pdf_for_ro(num_match.group(1)) if num_match else None
    if not source:
        raise FileNotFoundError("No se pudo localizar el PDF de origen para reindexar")

    new_id, doc_name, points = build_points_for_file(source, document_id=document_id)
    delete_document(document_id)
    index_points(client, points)
    return {"document_id": new_id, "document_name": doc_name, "chunks": len(points)}


def delete_document(document_id):
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    from qdrant_client.models import FilterSelector

    client.delete(
        collection_name=COLLECTION,
        points_selector=FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(
                        key="document_id", match=MatchValue(value=document_id)
                    )
                ]
            )
        ),
    )


def list_documents():
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    docs = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=200,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            pay = p.payload
            did = pay["document_id"]
            if did not in docs:
                docs[did] = {
                    "document_id": did,
                    "document_name": pay["document_name"],
                    "year": pay["year"],
                    "month": pay["month"],
                    "category": pay["category"],
                    "chunks": 0,
                }
            docs[did]["chunks"] += 1
        if offset is None:
            break
    return list(docs.values())


def main():
    files = sorted(glob.glob("pdfs/**/*.pdf", recursive=True))
    if not files:
        print("No se encontraron PDFs en pdfs/")
        sys.exit(1)
    summaries = ingest_files(files)
    count = list_documents()
    print(f"Documentos indexados: {len(count)}")
    print("Ingestión completada.")


if __name__ == "__main__":
    main()
