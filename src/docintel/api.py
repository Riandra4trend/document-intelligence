"""HTTP API and the single-page web UI.

Endpoints are synchronous on purpose: model calls block, and FastAPI runs sync endpoints in a thread
pool, so one slow answer never stalls the event loop.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from docintel.config import Settings
from docintel.errors import (
    ConfigurationError,
    DocIntelError,
    DocumentNotFoundError,
    IngestionError,
    InvalidRequestError,
    LLMError,
)
from docintel.models import Answer, ConversationTurn, DocumentRecord
from docintel.service import PAGE_RENDER_DPI, DocIntel

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_INDEX_HTML = Path(__file__).parent / "web" / "index.html"
# Only expected failures get a status of their own; anything else is a bug and stays a logged 500.
_ERROR_STATUS: dict[type[DocIntelError], int] = {
    DocumentNotFoundError: 404,
    InvalidRequestError: 400,
    IngestionError: 422,
    ConfigurationError: 503,
    LLMError: 502,
}


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1_000)
    history: list[ConversationTurn] = Field(default_factory=list, max_length=20)
    doc_ids: list[str] | None = None


def create_app(service: DocIntel | None = None) -> FastAPI:
    docintel = service or DocIntel(Settings())
    app = FastAPI(title="docintel", summary="Grounded Q&A over PDF reports", version="0.1.0")

    for error, status in _ERROR_STATUS.items():
        _register_error(app, error, status)

    @app.get("/", include_in_schema=False)
    def index() -> HTMLResponse:
        html = _INDEX_HTML.read_text(encoding="utf-8")
        return HTMLResponse(html.replace("__PAGE_RENDER_DPI__", str(PAGE_RENDER_DPI)))

    @app.get("/healthz")
    def health() -> dict[str, object]:
        return {"status": "ok", "documents": len(docintel.documents())}

    @app.post("/api/ask")
    def ask(request: AskRequest) -> Answer:
        return docintel.ask(request.question, history=request.history, doc_ids=request.doc_ids)

    @app.get("/api/documents")
    def documents() -> list[DocumentRecord]:
        return docintel.documents()

    @app.post("/api/documents", status_code=201)
    def upload(file: UploadFile = File(...)) -> DocumentRecord:  # noqa: B008 (FastAPI idiom)
        data = file.file.read(_MAX_UPLOAD_BYTES + 1)
        if len(data) > _MAX_UPLOAD_BYTES:
            raise HTTPException(413, "PDF is larger than 50 MB.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(415, "Only PDF files are supported.")
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file.filename or "upload.pdf").name)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / (name if name.lower().endswith(".pdf") else f"{name}.pdf")
            path.write_bytes(data)
            return docintel.ingest(path)

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete(doc_id: str) -> Response:
        docintel.delete(doc_id)
        return Response(status_code=204)

    @app.get("/api/documents/{doc_id}/pages/{page}.png")
    def page_image(doc_id: str, page: int) -> Response:
        png = docintel.page_png(doc_id, page)
        return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    return app


def _register_error(app: FastAPI, error: type[DocIntelError], status: int) -> None:
    async def handler(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    app.add_exception_handler(error, handler)
