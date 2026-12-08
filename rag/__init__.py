"""Independent retrieval core; it does not depend on the Agent runtime."""

from .schemas import DocumentChunk, IndexManifest, SearchHit, SourceDocument

__all__ = ["DocumentChunk", "IndexManifest", "SearchHit", "SourceDocument"]
