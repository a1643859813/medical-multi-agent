import json
import tempfile
import unittest
from pathlib import Path

from rag.build_precomputed_index import (
    build_precomputed_index,
    load_precomputed_chunks,
)


def _chunk(chunk_id: str, doc_id: str = "doc-1", index: int = 0) -> dict:
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "text": f"evidence text {chunk_id}",
        "title": "Test guideline",
        "section_path": ["Section"],
        "chunk_index": index,
        "char_start": index * 20,
        "char_end": index * 20 + 10,
        "metadata": {"source_url": "https://example.invalid/guideline"},
    }


class RecordingEmbedder:
    model_name = "embedding-test"
    dimension = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[1.0, float(index + 1), 0.5] for index, _ in enumerate(texts)]


class RecordingStore:
    backend_name = "recording-faiss"

    def __init__(self) -> None:
        self.chunks = []
        self.vectors = []
        self.manifest = None

    @property
    def count(self):
        return len(self.chunks)

    @property
    def dimension(self):
        return len(self.vectors[0]) if self.vectors else None

    def add(self, chunks, embeddings):
        self.chunks.extend(chunks)
        self.vectors.extend(embeddings)

    def set_manifest(self, manifest):
        self.manifest = manifest

    def save(self, index_dir):
        Path(index_dir, "store.saved").write_text("ok", encoding="utf-8")


class PrecomputedChunkLoaderTests(unittest.TestCase):
    def test_loads_exact_chunk_schema_in_file_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "chunks.jsonl")
            rows = [_chunk("chunk-b", "doc-b", 0), _chunk("chunk-a", "doc-a", 1)]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            chunks = load_precomputed_chunks(path)

            self.assertEqual([item.chunk_id for item in chunks], ["chunk-b", "chunk-a"])
            self.assertEqual(chunks[0].metadata["source_url"], rows[0]["metadata"]["source_url"])

    def test_rejects_duplicate_chunk_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "chunks.jsonl")
            path.write_text(
                json.dumps(_chunk("duplicate")) + "\n" + json.dumps(_chunk("duplicate")) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "duplicate chunk_id"):
                load_precomputed_chunks(path)


class PrecomputedIndexBuildTests(unittest.TestCase):
    def test_builds_in_groups_and_preserves_chunks(self):
        chunks = []
        from rag.schemas import DocumentChunk

        for index in range(5):
            chunks.append(DocumentChunk.from_dict(_chunk(f"chunk-{index}", f"doc-{index % 2}", index)))
        embedder = RecordingEmbedder()
        store = RecordingStore()

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp, "new-index")
            manifest = build_precomputed_index(
                chunks,
                embedder,
                store,
                output,
                group_size=2,
            )

            self.assertEqual([len(call) for call in embedder.calls], [2, 2, 1])
            self.assertEqual([item.chunk_id for item in store.chunks], [f"chunk-{i}" for i in range(5)])
            self.assertEqual(manifest.chunk_count, 5)
            self.assertEqual(manifest.document_count, 2)
            self.assertEqual(manifest.embedding_dimension, 3)
            self.assertEqual(manifest.chunker_name, "precomputed-semantic")
            self.assertEqual(store.manifest, manifest)
            self.assertTrue((output / "store.saved").is_file())

    def test_existing_output_is_rejected_before_embedding(self):
        from rag.schemas import DocumentChunk

        chunks = [DocumentChunk.from_dict(_chunk("chunk-1"))]
        embedder = RecordingEmbedder()

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp, "existing")
            output.mkdir()

            with self.assertRaises(FileExistsError):
                build_precomputed_index(
                    chunks,
                    embedder,
                    RecordingStore(),
                    output,
                )

        self.assertEqual(embedder.calls, [])

    def test_rejects_duplicate_chunk_objects(self):
        from rag.schemas import DocumentChunk

        chunk = DocumentChunk.from_dict(_chunk("chunk-1"))
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "duplicate chunk_id"):
                build_precomputed_index(
                    [chunk, chunk],
                    RecordingEmbedder(),
                    RecordingStore(),
                    Path(temp, "index"),
                )


if __name__ == "__main__":
    unittest.main()
