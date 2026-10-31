"""Filesystem persistence under ``DOCINTEL_HOME``.

Everything is human-readable JSON/JSONL so any extraction or chunk can be inspected by hand:

    documents/<doc_id>/record.json      ingestion record (profile, counts, warnings, model spend)
    documents/<doc_id>/elements.jsonl   extracted elements with page, bbox and method
    documents/<doc_id>/chunks.jsonl     retrieval chunks
    documents/<doc_id>/source.pdf       the original file (for rendering cited pages)
    documents/<doc_id>/embeddings/      cached vectors per embedding model
    audit.jsonl                         one line per answered question (what was asked, retrieved,
                                        cited and verified, which model answered, cost, latency)
    cache/vision/                       vision transcriptions keyed by image hash
"""

from __future__ import annotations

import json
import re
import shutil
import threading
from collections.abc import Collection, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import numpy as np
from pydantic import BaseModel

from docintel.errors import DocumentNotFoundError
from docintel.models import Answer, Chunk, DocumentRecord, Element

ModelT = TypeVar("ModelT", bound=BaseModel)


class DocumentStore:
    def __init__(self, home: Path) -> None:
        self.home = home
        self._documents = home / "documents"
        self._audit_lock = threading.Lock()

    @property
    def vision_cache_dir(self) -> Path:
        return self.home / "cache" / "vision"

    def save(
        self, record: DocumentRecord, elements: list[Element], chunks: list[Chunk], pdf: Path
    ) -> None:
        folder = self._documents / record.doc_id
        if folder.exists():
            shutil.rmtree(folder)  # re-ingestion replaces everything, including stale embeddings
        folder.mkdir(parents=True)
        shutil.copyfile(pdf, folder / "source.pdf")
        _write_jsonl(folder / "elements.jsonl", elements)
        _write_jsonl(folder / "chunks.jsonl", chunks)
        _atomic_write(folder / "record.json", record.model_dump_json(indent=2))

    def documents(self) -> list[DocumentRecord]:
        if not self._documents.exists():
            return []
        records = [
            DocumentRecord.model_validate_json((folder / "record.json").read_text(encoding="utf-8"))
            for folder in sorted(self._documents.iterdir())
            if (folder / "record.json").exists()
        ]
        return sorted(records, key=lambda record: record.ingested_at)

    def record(self, doc_id: str) -> DocumentRecord:
        path = self._folder(doc_id) / "record.json"
        return DocumentRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def elements(self, doc_id: str) -> list[Element]:
        return _read_jsonl(self._folder(doc_id) / "elements.jsonl", Element)

    def chunks(self, doc_ids: Collection[str] | None = None) -> list[Chunk]:
        selected = [record.doc_id for record in self.documents()]
        if doc_ids is not None:
            selected = [doc_id for doc_id in selected if doc_id in doc_ids]
        return [
            chunk
            for doc_id in selected
            for chunk in _read_jsonl(self._folder(doc_id) / "chunks.jsonl", Chunk)
        ]

    def append_audit(self, answer: Answer, *, mode: str) -> None:
        """Append-only answer log for review and compliance; one JSON object per line."""
        record = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "question": answer.question,
            "search_query": answer.search_query,
            "retrieval_mode": mode,
            "status": answer.status.value,
            "grounded": answer.grounded,
            "answer": answer.text,
            "citations": [
                {"source": c.source_id, "doc": c.doc_id, "page": c.page, "verified": c.verified}
                for c in answer.citations
            ],
            "context": [
                {"source": s.source_id, "chunk": s.chunk.chunk_id, "score": round(s.score, 4)}
                for s in answer.sources
            ],
            "conflicts": [conflict.summary for conflict in answer.conflicts],
            "warnings": answer.warnings,
            "model": answer.model,
            "usage": answer.usage.model_dump(),
            "timings_ms": {key: round(value) for key, value in answer.timings_ms.items()},
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._audit_lock:
            self.home.mkdir(parents=True, exist_ok=True)
            with (self.home / "audit.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(line)

    def pdf_path(self, doc_id: str) -> Path:
        return self._folder(doc_id) / "source.pdf"

    def delete(self, doc_id: str) -> None:
        shutil.rmtree(self._folder(doc_id))

    def load_embeddings(self, doc_id: str, model: str, expected_rows: int) -> np.ndarray | None:
        path = self._embedding_path(doc_id, model)
        if not path.exists():
            return None
        vectors: np.ndarray = np.load(path)
        return vectors if vectors.shape[0] == expected_rows else None

    def save_embeddings(self, doc_id: str, model: str, vectors: np.ndarray) -> None:
        path = self._embedding_path(doc_id, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)

    def _embedding_path(self, doc_id: str, model: str) -> Path:
        slug = re.sub(r"[^A-Za-z0-9.-]+", "_", model)
        return self._folder(doc_id) / "embeddings" / f"{slug}.npy"

    def _folder(self, doc_id: str) -> Path:
        folder = self._documents / doc_id
        if not re.fullmatch(r"[a-z0-9-]+", doc_id) or not folder.is_dir():
            raise DocumentNotFoundError(f"No document with id '{doc_id}' (see `docintel docs`).")
        return folder


def _write_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    _atomic_write(path, "".join(item.model_dump_json() + "\n" for item in items))


def _read_jsonl(path: Path, model: type[ModelT]) -> list[ModelT]:
    with path.open(encoding="utf-8") as handle:
        return [model.model_validate_json(line) for line in handle if line.strip()]


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
