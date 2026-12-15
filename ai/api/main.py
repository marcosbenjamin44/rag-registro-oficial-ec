import json
import os
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ingest import (
    COLLECTION,
    delete_document,
    ingest_files,
    ingest_single,
    list_documents,
    reindex_document,
)
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from rag import LLM_MODEL, MIN_SCORE, ask, search_exhaustive, topic_text

API_KEY = os.environ.get("API_KEY", "")
PDFS_DIR = Path("pdfs")
HISTORY_PATH = Path("ai/data/history.json")
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Plataforma IA Local RAG",
    description="API de consulta sobre normativa ecuatoriana (Registros Oficiales) con RAG local.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def require_auth(x_api_key: str):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="API key inválida")


def append_history(entry):
    entries = []
    if HISTORY_PATH.exists():
        entries = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    entries.append(entry)
    HISTORY_PATH.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def build_filter(year="", month="", category=""):
    must = []
    if year:
        must.append(FieldCondition(key="year", match=MatchValue(value=str(year))))
    if month:
        must.append(FieldCondition(key="month", match=MatchValue(value=str(month))))
    if category:
        must.append(FieldCondition(key="category", match=MatchValue(value=str(category))))
    return Filter(must=must) if must else None


class QueryRequest(BaseModel):
    question: str
    collection: str = COLLECTION
    topK: int = 5
    minScore: float = MIN_SCORE
    year: str = ""
    month: str = ""
    category: str = ""


class SearchRequest(BaseModel):
    question: str
    limit: int = 50
    offset: int = 0
    minScore: float = 0.1
    maxPerDocument: int = 10
    year: str = ""
    month: str = ""
    category: str = ""


class ReportRequest(BaseModel):
    question: str
    type: str = "informe"
    topK: int = 5
    format: str = "json"


class TopicRequest(BaseModel):
    tema: str
    keywords: list = []
    year: str = ""
    month: str = ""
    topK: int = 10
    purpose: str = ""


class Report:
    TYPES = ["respuesta breve", "resumen ejecutivo", "informe detallado", "conclusiones"]


def build_report_markdown(result, report_type, question):
    lines = [
        f"# {report_type.capitalize()}",
        "",
        f"**Pregunta:** {question}",
        "",
        "## Resumen",
        "",
        result["answer"],
        "",
        "## Evidencia",
        "",
    ]
    for s in result["sources"]:
        lines.append(f"- **{s['document']}**, pág. {s['page']} (relevancia {s['score']:.2f})")
    lines.append("")
    lines.append("## Fuentes")
    lines.append("")
    for i, s in enumerate(result["sources"], start=1):
        lines.append(f"{i}. {s['document']} — Página {s['page']}")
    return "\n".join(lines)


@app.middleware("http")
async def log_requests(request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = (time.time() - start) * 1000
    if request.url.path == "/api/query":
        print(f"[API] {request.method} {request.url.path} → {response.status_code} ({duration:.0f} ms)")
    return response


@app.get("/api/health")
def health():
    status = {"api": "ok", "ollama": False, "qdrant": False, "documents": 0}
    try:
        r = requests.get("http://localhost:11434/api/version", timeout=3)
        status["ollama"] = r.status_code == 200
    except Exception:
        pass
    try:
        client = QdrantClient(host="localhost", port=6333, timeout=3)
        status["qdrant"] = True
        status["documents"] = client.count(COLLECTION).count
    except Exception:
        pass
    return status


@app.get("/api/models")
def models(x_api_key: str = ""):
    require_auth(x_api_key)
    r = requests.get("http://localhost:11434/api/tags", timeout=5)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


@app.get("/api/documents")
def documents(x_api_key: str = ""):
    require_auth(x_api_key)
    return list_documents()


@app.post("/api/documents", status_code=201)
async def upload_document(file: UploadFile = File(...), x_api_key: str = ""):
    require_auth(x_api_key)
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Solo se aceptan archivos PDF")

    year = str(datetime.now().year)
    month = str(datetime.now().month)
    target_dir = PDFS_DIR / year / month
    target_dir.mkdir(parents=True, exist_ok=True)

    document_id = str(uuid.uuid4())
    dest = target_dir / f"{document_id}.pdf"
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        doc_id, doc_name, chunk_count = ingest_single(str(dest), document_id)
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Error al indexar: {e}")

    return {
        "document_id": doc_id,
        "document_name": doc_name,
        "chunks": chunk_count,
        "path": str(dest),
    }


@app.delete("/api/documents/{document_id}")
def delete_document_endpoint(document_id: str, x_api_key: str = ""):
    require_auth(x_api_key)
    delete_document(document_id)
    return {"status": "deleted", "document_id": document_id}


@app.post("/api/documents/{document_id}/reindex")
def reindex_document_endpoint(document_id: str, x_api_key: str = ""):
    require_auth(x_api_key)
    try:
        result = reindex_document(document_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    if result is None:
        raise HTTPException(status_code=404, detail="Documento no encontrado")
    return {"status": "reindexed", **result}


@app.post("/api/query")
def query(req: QueryRequest, x_api_key: str = ""):
    require_auth(x_api_key)
    start = time.time()
    filtro = build_filter(req.year, req.month, req.category)
    result = ask(req.question, top_k=req.topK, min_score=req.minScore, filtro=filtro)
    duration_ms = int((time.time() - start) * 1000)

    sources = [
        {
            "document": s["document"],
            "page": s["page"],
            "chunkId": s["chunk_id"],
            "score": s["score"],
            "fragment": s["fragment"],
        }
        for s in result["sources"]
    ]
    response = {
        "answer": result["answer"],
        "hasEvidence": result["hasEvidence"],
        "sources": sources,
        "model": LLM_MODEL,
        "durationMs": duration_ms,
    }
    append_history(
        {
            "timestamp": datetime.now().isoformat(),
            "question": req.question,
            "answer": result["answer"],
            "hasEvidence": result["hasEvidence"],
            "sources": sources,
            "model": LLM_MODEL,
            "durationMs": duration_ms,
        }
    )
    return response


@app.post("/api/search")
def search(req: SearchRequest, x_api_key: str = ""):
    require_auth(x_api_key)
    start = time.time()
    filtro = build_filter(req.year, req.month, req.category)
    page, total = search_exhaustive(
        req.question,
        limit=req.limit,
        offset=req.offset,
        min_score=req.minScore,
        filtro=filtro,
        max_per_document=req.maxPerDocument,
    )
    duration_ms = int((time.time() - start) * 1000)
    return {
        "question": req.question,
        "total": total,
        "offset": req.offset,
        "limit": req.limit,
        "durationMs": duration_ms,
        "results": [
            {
                "chunkId": r["chunk_id"],
                "document": r["document"],
                "page": r["page"],
                "pageStart": r["page_start"],
                "pageEnd": r["page_end"],
                "score": r["score"],
                "fragment": r["text"],
            }
            for r in page
        ],
    }


@app.post("/api/reports")
def reports(req: ReportRequest, x_api_key: str = ""):
    require_auth(x_api_key)
    result = ask(req.question, top_k=req.topK)
    report_type = req.type if req.type in Report.TYPES else "informe"
    markdown = build_report_markdown(result, report_type, req.question)
    if req.format == "markdown":
        return {"type": report_type, "format": "markdown", "content": markdown}
    return {
        "type": report_type,
        "title": report_type.capitalize(),
        "summary": result["answer"],
        "findings": [s["text"] for s in result["sources"]],
        "sources": [
            {"document": s["document"], "page": s["page"], "score": s["score"]}
            for s in result["sources"]
        ],
    }


@app.post("/api/topic")
def topic(req: TopicRequest, x_api_key: str = ""):
    require_auth(x_api_key)
    filtro = build_filter(req.year, req.month)

    start = time.time()
    result = topic_text(
        req.tema,
        keywords=req.keywords,
        top_k=req.topK,
        filtro=filtro,
        purpose=req.purpose,
    )
    duration_ms = int((time.time() - start) * 1000)
    return {
        "texto": result["texto"],
        "hasEvidence": result["hasEvidence"],
        "fuentes": result["fuentes"],
        "model": LLM_MODEL,
        "durationMs": duration_ms,
    }


@app.get("/api/history")
def history(x_api_key: str = ""):
    require_auth(x_api_key)
    if not HISTORY_PATH.exists():
        return []
    return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
