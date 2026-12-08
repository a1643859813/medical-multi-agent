import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path


class CliEmbedder:
    model_name = "embedding-test"
    dimension = 3

    def __init__(self, **kwargs) -> None:
        self.options = kwargs

    def embed_documents(self, texts):
        return [[1.0, 0.5, 0.25] for _ in texts]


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


class PrecomputedIndexCliTests(unittest.TestCase):
    def test_cli_builds_new_index_from_jsonl_without_rechunking(self):
        from rag.build_precomputed_index import main

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            chunks = root / "chunks.jsonl"
            chunks.write_text(
                json.dumps({
                    "chunk_id": "chunk-1",
                    "doc_id": "doc-1",
                    "text": "evidence text",
                    "title": "Test guideline",
                    "section_path": ["Section"],
                    "chunk_index": 0,
                    "char_start": 0,
                    "char_end": 13,
                    "metadata": {"source_url": "https://example.invalid"},
                }) + "\n",
                encoding="utf-8",
            )
            output = root / "index"
            stdout = io.StringIO()

            with redirect_stdout(stdout):
                result = main(
                    [
                        "--chunks", str(chunks),
                        "--index-dir", str(output),
                        "--cache", str(root / "cache.sqlite3"),
                        "--base-url", "https://embedding.invalid/v1",
                        "--model", "embedding-test",
                        "--dimensions", "3",
                    ],
                    embedder_cls=CliEmbedder,
                    store_cls=RecordingStore,
                )

            self.assertEqual(result, 0)
            self.assertTrue((output / "store.saved").is_file())
            self.assertIn('"chunk_count": 1', stdout.getvalue())
            self.assertIn("[progress] chunks=1/1", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
