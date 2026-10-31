"""PDF ingestion: per-content-type extraction with page-level provenance."""

from docintel.errors import IngestionError
from docintel.ingestion.pipeline import IngestedDocument, IngestionPipeline

__all__ = ["IngestedDocument", "IngestionError", "IngestionPipeline"]
