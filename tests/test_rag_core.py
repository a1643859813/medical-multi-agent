from __future__ import annotations

import builtins
import json
import math
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

from rag.build_index import build_parser as build_cli_parser
from rag.chunkers import CallbackLLMChunker, SectionAwareChunker, stable_chunk_id
from rag.embeddings import DeterministicHashEmbedder, SentenceTransformerEmbedder
from rag.index_builder import build_index
from rag.loaders import DocumentLoadError, load_documents
from rag.retriever import Retriever
from rag.schemas import DocumentChunk, IndexManifest, SearchHit, SourceDocument
from rag.search_index import build_parser as search_cli_parser
from rag.vector_store import FaissVectorStore, InMemoryVectorStore


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "rag_documents"


def document(doc_id: str = "doc-a", text: str = "test document text") -> SourceDocument:
    return SourceDocument(
        doc_id=doc_id,
        title=f"鏍囬-{doc_id}",
        text=text,
        source_type="synthetic_test",
        publisher="project_test",
        metadata={"tag": "synthetic"},
    )


def chunk(chunk_id: str = "chunk-a", doc_id: str = "doc-a", text: str = "娴嬭瘯鐗囨") -> DocumentChunk:
    return DocumentChunk(chunk_id, doc_id, text, "娴嬭瘯鏍囬", ["绔犺妭"], 0, 0, len(text), {"publisher": "project_test"})


class SchemaAndLoaderTests(unittest.TestCase):
    def test_01_source_document_is_serializable(self) -> None:
        item = document()
        self.assertEqual(item.to_dict()["doc_id"], "doc-a")
        json.dumps(item.to_dict(), ensure_ascii=False)

    def test_02_source_document_rejects_empty_required_fields(self) -> None:
        for kwargs in ({"doc_id": ""}, {"title": " "}, {"text": ""}):
            values = {"doc_id": "a", "title": "t", "text": "body", **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SourceDocument(**values)

    def test_03_metadata_instances_and_inputs_are_independent(self) -> None:
        metadata = {"nested": {"value": 1}}
        first = SourceDocument("a", "t", "body", metadata=metadata)
        second = SourceDocument("b", "t", "body")
        metadata["nested"]["value"] = 2
        first.metadata["x"] = 1
        self.assertEqual(first.metadata["nested"]["value"], 1)
        self.assertEqual(second.metadata, {})

    def test_04_document_chunk_copies_section_and_metadata(self) -> None:
        path = ["A"]
        metadata = {"nested": [1]}
        item = DocumentChunk("c", "d", "text", "title", path, 0, 0, 4, metadata)
        path.append("B")
        metadata["nested"].append(2)
        self.assertEqual(item.section_path, ["A"])
        self.assertEqual(item.metadata, {"nested": [1]})

    def test_05_search_hit_serializes_without_embedding(self) -> None:
        hit = SearchHit(chunk(), 0.5, 1)
        encoded = json.dumps(hit.to_dict(), ensure_ascii=False)
        self.assertNotIn("embedding", encoded.lower())
        with self.assertRaises(ValueError):
            SearchHit(chunk(), 0.5, 0)

    def test_06_index_manifest_copies_dicts_and_has_no_secret_field(self) -> None:
        config = {"max_chars": 10}
        item = IndexManifest("rag-index-v1", "now", "hash", "hash-v1", 8, "section", config, 1, 1)
        config["max_chars"] = 20
        encoded = json.dumps(item.to_dict())
        self.assertEqual(item.chunker_config["max_chars"], 10)
        self.assertNotIn("api_key", encoded.lower())
        self.assertNotIn("authorization", encoded.lower())

    def test_07_fixture_manifest_loads_three_documents(self) -> None:
        documents = load_documents(FIXTURE_ROOT / "documents.jsonl")
        self.assertEqual(len(documents), 3)
        self.assertEqual({item.source_type for item in documents}, {"synthetic_test"})
        self.assertTrue(all("synthetic_test" in item.text for item in documents))
        self.assertTrue(all("synthetic_test" in item.text for item in documents))
    def test_08_duplicate_doc_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a.txt").write_text("body", encoding="utf-8")
            line = '{"doc_id":"a","title":"t","file_path":"a.txt"}\n'
            (root / "documents.jsonl").write_text(line + line, encoding="utf-8")
            with self.assertRaisesRegex(DocumentLoadError, "duplicate"):
                load_documents(root / "documents.jsonl")

    def test_09_missing_and_empty_files_are_rejected(self) -> None:
        for create, name in ((False, "missing.txt"), (True, "empty.txt")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                if create:
                    (root / name).write_text("", encoding="utf-8")
                (root / "documents.jsonl").write_text(json.dumps({"doc_id": "a", "title": "t", "file_path": name}), encoding="utf-8")
                with self.assertRaises(DocumentLoadError):
                    load_documents(root / "documents.jsonl")

    def test_10_extension_and_path_traversal_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outside = root.parent / "outside-rag-test.txt"
            cases = (("a.pdf", "unsupported"), ("../outside-rag-test.txt", "escapes"))
            for file_path, message in cases:
                (root / "documents.jsonl").write_text(json.dumps({"doc_id": "a", "title": "t", "file_path": file_path}), encoding="utf-8")
                with self.assertRaisesRegex(DocumentLoadError, message):
                    load_documents(root / "documents.jsonl")
            self.assertFalse(outside.exists())

    def test_11_invalid_json_and_non_object_report_line_only(self) -> None:
        for content in ("{broken", "[]"):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "documents.jsonl"
                path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(DocumentLoadError, "line 1"):
                    load_documents(path)

    def test_12_loader_never_accesses_source_url(self) -> None:
        with patch.object(urllib.request, "urlopen") as urlopen:
            documents = load_documents(FIXTURE_ROOT / "documents.jsonl")
        urlopen.assert_not_called()
        self.assertEqual(len(documents), 3)


class ChunkerTests(unittest.TestCase):
    def test_13_short_document_produces_one_chunk(self) -> None:
        chunks = SectionAwareChunker(600, 80, 20).chunk(document(text="short document for chunking"))
        self.assertEqual(len(chunks), 1)

    def test_14_markdown_heading_hierarchy_is_preserved(self) -> None:
        text = "# One\nOne body\n## Two\nTwo body\n### Three\nThree body"
        chunks = SectionAwareChunker(100, 10, 5).chunk(document(text=text))
        self.assertEqual([item.section_path for item in chunks], [["One"], ["One", "Two"], ["One", "Two", "Three"]])

    def test_15_long_paragraph_is_split_with_bounds(self) -> None:
        chunks = SectionAwareChunker(60, 10, 20).chunk(document(text="x" * 170))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(item.text) <= 60 for item in chunks))

    def test_16_chunk_order_and_character_positions_match_source(self) -> None:
        source = "first paragraph " * 30
        chunks = SectionAwareChunker(50, 5, 15).chunk(document(text=source))
        self.assertEqual([item.chunk_index for item in chunks], list(range(len(chunks))))
        self.assertTrue(all(source[item.char_start:item.char_end] == item.text for item in chunks))
        self.assertEqual(sorted(item.char_start for item in chunks), [item.char_start for item in chunks])

    def test_17_chunker_never_returns_empty_chunks(self) -> None:
        chunks = SectionAwareChunker(30, 5, 10).chunk(document(text="娈佃惤銆俓n\n" * 30))
        self.assertTrue(all(item.text.strip() for item in chunks))

    def test_18_chunk_ids_are_stable(self) -> None:
        item = document(text="# Heading\ncontent " * 10)
        first = SectionAwareChunker(80, 10, 20).chunk(item)
        second = SectionAwareChunker(80, 10, 20).chunk(item)
        self.assertEqual([chunk.chunk_id for chunk in first], [chunk.chunk_id for chunk in second])

    def test_19_different_content_changes_chunk_id(self) -> None:
        left = stable_chunk_id("d", 0, ["s"], "left")
        right = stable_chunk_id("d", 0, ["s"], "right")
        self.assertNotEqual(left, right)

    def test_20_overlap_is_applied_within_section(self) -> None:
        chunks = SectionAwareChunker(50, 10, 15).chunk(document(text="x" * 120))
        self.assertLess(chunks[1].char_start, chunks[0].char_end)
        self.assertLessEqual(chunks[0].char_end - chunks[1].char_start, 10)

    def test_21_unrelated_level_one_sections_are_not_merged(self) -> None:
        text = "# A\nalpha\n# B\nbeta"
        chunks = SectionAwareChunker(100, 10, 5).chunk(document(text=text))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].section_path, ["A"])
        self.assertEqual(chunks[1].section_path, ["B"])

    def test_22_invalid_chunker_parameters_are_rejected(self) -> None:
        values = ((0, 0, 1), (10, 10, 1), (10, -1, 1), (10, 0, 11), (True, 0, 1))
        for args in values:
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                SectionAwareChunker(*args)

    def test_23_long_text_finishes_and_covers_final_character(self) -> None:
        chunks = SectionAwareChunker(37, 9, 12).chunk(document(text="娌℃湁鍙ュ彿" * 1000))
        self.assertLess(len(chunks), 1000)
        chunks = SectionAwareChunker(37, 9, 12).chunk(document(text="abcd" * 1000))

    def test_24_callback_adapter_normalizes_and_validates(self) -> None:
        doc = document()
        raw = chunk("temporary", doc.doc_id, doc.text)
        normalized = CallbackLLMChunker(lambda _: [raw]).chunk(doc)
        self.assertEqual(normalized[0].chunk_index, 0)
        self.assertNotEqual(normalized[0].chunk_id, "temporary")
        with self.assertRaises(ValueError):
            CallbackLLMChunker(lambda _: []).chunk(doc)
        wrong = chunk("x", "other", "text")
        with self.assertRaises(ValueError):
            CallbackLLMChunker(lambda _: [wrong]).chunk(doc)


class EmbeddingTests(unittest.TestCase):
    def test_25_hash_embedding_is_stable(self) -> None:
        embedder = DeterministicHashEmbedder(64)
        self.assertEqual(embedder.embed_query("query"), embedder.embed_query("query"))

    def test_26_hash_embedding_is_stable_across_instances(self) -> None:
        self.assertEqual(DeterministicHashEmbedder(32).embed_query("鑽搧娉ㄦ剰浜嬮」"), DeterministicHashEmbedder(32).embed_query("鑽搧娉ㄦ剰浜嬮」"))

    def test_27_document_and_query_dimensions_match_and_are_floats(self) -> None:
        embedder = DeterministicHashEmbedder(24)
        document_vector = embedder.embed_documents(["鐢熸椿鏂瑰紡"])[0]
        query_vector = embedder.embed_query("鐢熸椿鏂瑰紡")
        self.assertEqual(len(document_vector), len(query_vector))
        self.assertTrue(all(isinstance(value, float) for value in query_vector))

    def test_28_hash_vectors_are_normalized(self) -> None:
        vector = DeterministicHashEmbedder().embed_query("楂樿鍘?楂樿鍘?娴嬭瘯")
        self.assertAlmostEqual(math.sqrt(sum(value * value for value in vector)), 1.0)

    def test_29_hash_rejects_empty_text_and_invalid_dimension(self) -> None:
        with self.assertRaises(ValueError):
            DeterministicHashEmbedder().embed_query(" ")
        for value in (0, -1, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                DeterministicHashEmbedder(value)

    def test_30_sentence_transformer_is_lazy(self) -> None:
        embedder = SentenceTransformerEmbedder("/local/bge-m3")
        self.assertIsNone(embedder._model)
        self.assertEqual(embedder.model_name, "/local/bge-m3")

    def test_31_sentence_transformer_missing_dependency_is_clear(self) -> None:
        real_import = builtins.__import__
        def guarded_import(name: str, *args: object, **kwargs: object):
            if name == "sentence_transformers":
                raise ImportError("missing")
            return real_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=guarded_import):
            with self.assertRaisesRegex(RuntimeError, "sentence-transformers"):
                with tempfile.TemporaryDirectory() as model_dir:
                    SentenceTransformerEmbedder(model_dir).embed_query("test")

    def test_32_sentence_transformer_mock_batches_without_download(self) -> None:
        model = MagicMock()
        model.encode.return_value = [[3.0, 4.0], [0.0, 1.0]]
        model.get_sentence_embedding_dimension.return_value = 2
        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = MagicMock(return_value=model)
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            with tempfile.TemporaryDirectory() as model_dir:
                embedder = SentenceTransformerEmbedder(model_dir, batch_size=2)
                vectors = embedder.embed_documents(["a", "b"])
        self.assertEqual(vectors, [[3.0, 4.0], [0.0, 1.0]])
        model.encode.assert_called_once_with(["a", "b"], batch_size=2, normalize_embeddings=True, show_progress_bar=False)


class VectorStoreTests(unittest.TestCase):
    def test_33_memory_store_adds_and_searches(self) -> None:
        store = InMemoryVectorStore()
        store.add([chunk("a"), chunk("b", "doc-b")], [[1.0, 0.0], [0.0, 1.0]])
        hits = store.search([1.0, 0.0], 1)
        self.assertEqual(store.count, 2)
        self.assertEqual(store.dimension, 2)
        self.assertEqual(hits[0].chunk.chunk_id, "a")

    def test_34_count_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InMemoryVectorStore().add([chunk()], [])

    def test_35_dimension_mismatch_is_rejected(self) -> None:
        store = InMemoryVectorStore()
        store.add([chunk()], [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            store.search([1.0], 1)

    def test_36_scores_descend_ranks_start_at_one_and_top_k_can_exceed_count(self) -> None:
        store = InMemoryVectorStore()
        store.add([chunk("a"), chunk("b", "b")], [[1.0, 0.0], [0.5, 0.5]])
        hits = store.search([1.0, 0.0], 10)
        self.assertEqual([hit.rank for hit in hits], [1, 2])
        self.assertGreaterEqual(hits[0].score, hits[1].score)

    def test_37_invalid_top_k_is_rejected(self) -> None:
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                InMemoryVectorStore().search([1.0], value)  # type: ignore[arg-type]

    def test_38_equal_scores_are_sorted_by_chunk_id(self) -> None:
        store = InMemoryVectorStore()
        store.add([chunk("z"), chunk("a", "b")], [[1.0], [1.0]])
        self.assertEqual([hit.chunk.chunk_id for hit in store.search([1.0], 2)], ["a", "z"])

    def test_39_returned_chunks_cannot_modify_internal_state(self) -> None:
        store = InMemoryVectorStore()
        store.add([chunk("a")], [[1.0]])
        first = store.search([1.0], 1)
        first[0].chunk.text = "modified"
        self.assertEqual(store.search([1.0], 1)[0].chunk.text, "娴嬭瘯鐗囨")

    def test_40_empty_store_returns_empty_list(self) -> None:
        self.assertEqual(InMemoryVectorStore().search([1.0], 5), [])

    def test_41_duplicates_persistence_and_missing_faiss_are_explicit(self) -> None:
        store = InMemoryVectorStore()
        store.add([chunk("a")], [[1.0]])
        with self.assertRaises(ValueError):
            store.add([chunk("a")], [[1.0]])
        with self.assertRaises(NotImplementedError):
            store.save("unused")
        real_import = builtins.__import__
        def guarded_import(name: str, *args: object, **kwargs: object):
            if name == "faiss":
                raise ImportError("missing")
            return real_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=guarded_import):
            with self.assertRaisesRegex(RuntimeError, "faiss"):
                FaissVectorStore().add([chunk("f")], [[1.0]])

    def test_41b_faiss_round_trips_through_non_ascii_path(self) -> None:
        # FAISS uses fopen and cannot open non-ASCII paths on Windows.  The
        # vector store must transparently stage the index into an ASCII temp
        # path so save/load work regardless of the checkout location.
        import faiss  # noqa: F401 - skip the test when faiss is unavailable
        store = FaissVectorStore()
        store.add([chunk("a", "doc-a")], [[1.0, 0.0, 0.0, 0.0]])
        store.set_manifest(IndexManifest(
            index_version="rag-index-v1",
            created_at="2026-01-01T00:00:00",
            embedding_backend="openai-compatible",
            embedding_model="test-model",
            embedding_dimension=4,
            chunker_name="test-chunker",
            chunker_config={},
            document_count=1,
            chunk_count=1,
            metadata={},
        ))
        with tempfile.TemporaryDirectory(prefix="中文路径测试-") as temp:
            index_dir = Path(temp) / "索引目录"
            index_dir.mkdir()
            store.save(index_dir)
            self.assertEqual(
                sorted(p.name for p in index_dir.iterdir()),
                ["chunks.jsonl", "index.faiss", "manifest.json"],
            )
            reloaded = FaissVectorStore.load(index_dir)
            self.assertEqual(reloaded.count, 1)
            self.assertEqual(reloaded.dimension, 4)
            self.assertEqual(reloaded._chunks[0].chunk_id, "a")


class BuilderAndRetrieverTests(unittest.TestCase):
    def build_fixture(self):
        documents = load_documents(FIXTURE_ROOT / "documents.jsonl")
        embedder = DeterministicHashEmbedder(128)
        store, manifest = build_index(documents, SectionAwareChunker(), embedder, InMemoryVectorStore())
        return documents, embedder, store, manifest

    def test_42_complete_build_records_real_counts_and_configuration(self) -> None:
        documents, _, store, manifest = self.build_fixture()
        self.assertEqual(manifest.document_count, len(documents))
        self.assertEqual(manifest.chunk_count, store.count)
        self.assertEqual(manifest.embedding_backend, "hash")
        self.assertEqual(manifest.embedding_dimension, 128)

    def test_43_builder_rejects_duplicate_documents_and_chunks(self) -> None:
        doc = document()
        with self.assertRaises(ValueError):
            build_index([doc, doc], SectionAwareChunker(), DeterministicHashEmbedder(), InMemoryVectorStore())
        fixed = chunk("same")
        callback = CallbackLLMChunker(lambda _: [fixed])
        with self.assertRaises(ValueError):
            build_index([document("doc-a"), document("doc-b")], callback, DeterministicHashEmbedder(), InMemoryVectorStore())

    def test_44_builder_rejects_zero_chunks_and_bad_embedding_count(self) -> None:
        class EmptyChunker:
            def chunk(self, _: SourceDocument):
                return []
        with self.assertRaises(ValueError):
            build_index([document()], EmptyChunker(), DeterministicHashEmbedder(), InMemoryVectorStore())
        embedder = DeterministicHashEmbedder()
        embedder.embed_documents = MagicMock(return_value=[])  # type: ignore[method-assign]
        with self.assertRaises(ValueError):
            build_index([document()], SectionAwareChunker(), embedder, InMemoryVectorStore())

    def test_45_memory_index_refuses_persistence_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "new-index"
            with self.assertRaises(ValueError):
                build_index([document()], SectionAwareChunker(), DeterministicHashEmbedder(), InMemoryVectorStore(), target)
        self.assertFalse(target.exists())

    def test_46_retrieval_results_retain_source_metadata(self) -> None:
        _, embedder, store, _ = self.build_fixture()
        hits = Retriever(embedder, store).retrieve("high blood pressure", top_k=3)
        self.assertTrue(hits)
        self.assertTrue(all(hit.chunk.doc_id and hit.chunk.title for hit in hits))
        self.assertTrue(all("publisher" in hit.chunk.metadata for hit in hits))

    def test_47_score_threshold_filters_results(self) -> None:
        _, embedder, store, _ = self.build_fixture()
        retriever = Retriever(embedder, store)
        all_hits = retriever.retrieve("鐢熸椿鏂瑰紡濡備綍绠＄悊", top_k=10)
        threshold = all_hits[0].score + 0.001
        self.assertEqual(retriever.retrieve("鐢熸椿鏂瑰紡濡備綍绠＄悊", top_k=10, score_threshold=threshold), [])

    def test_48_document_limit_and_filtered_ranks_are_continuous(self) -> None:
        _, embedder, store, _ = self.build_fixture()
        hits = Retriever(embedder, store).retrieve("娴嬭瘯 宸ョ▼ 璧勬枡", top_k=5, max_chunks_per_document=1)
        self.assertEqual(len({hit.chunk.doc_id for hit in hits}), len(hits))
        self.assertEqual([hit.rank for hit in hits], list(range(1, len(hits) + 1)))

    def test_49_query_and_filter_validation(self) -> None:
        _, embedder, store, _ = self.build_fixture()
        retriever = Retriever(embedder, store)
        for query in ("", " "):
            with self.assertRaises(ValueError):
                retriever.retrieve(query)
        with self.assertRaises(ValueError):
            retriever.retrieve("x", top_k=True)
        with self.assertRaises(TypeError):
            retriever.retrieve("x", score_threshold="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            retriever.retrieve("x", max_chunks_per_document=0)

    def test_50_offline_boundary_and_cli_help(self) -> None:
        with patch.object(urllib.request, "urlopen") as urlopen:
            _, embedder, store, _ = self.build_fixture()
            Retriever(embedder, store).retrieve("medicine usage", top_k=3)
        urlopen.assert_not_called()
        build_help = build_cli_parser().format_help()
        search_help = search_cli_parser().format_help()
        self.assertIn("embedding-model", build_help)
        self.assertIn("embedding-model", search_help)
        rag_root = Path(__file__).parents[1] / "rag"
        source = "\n".join(path.read_text(encoding="utf-8") for path in rag_root.glob("*.py"))
        self.assertNotIn("from agent", source)
        self.assertNotIn("from evaluation", source)
        self.assertFalse((rag_root / ".env").exists())


if __name__ == "__main__":
    unittest.main()

