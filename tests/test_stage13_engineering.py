from __future__ import annotations

import builtins
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import (
    CLINICAL_GUIDELINE_FALLBACK,
    ICD10_LOOKUP_FALLBACK,
    LIFESTYLE_ADVICE_FALLBACK,
    MedicalAgentOrchestrator,
)
from agent.output_guard import DIAGNOSIS_BOUNDARY_FALLBACK
from agent.rag_context import sanitize_model_citations
from agent.router import LLMMedicalRouter, RuleBasedMedicalRouter
from agent.safety import EMERGENCY_MEDICAL_ALERT, MedicalSafetyChecker
from agent.schemas import RiskLevel, RouteResult, RouteType, SafetyResult, SkillRequest
from agent.session_store import InMemorySessionStore
from agent.skills.clinical_guideline import (
    GUIDELINE_EVIDENCE_INSUFFICIENT,
    ClinicalGuidelineSkill,
)
from agent.skills.icd10_lookup import ICD10LookupSkill, ICD10_BOUNDARY, ICD10_NO_DATA, ICD10_NO_MATCH
from agent.skills.lifestyle_advice import (
    LIFESTYLE_EVIDENCE_INSUFFICIENT,
    LIFESTYLE_MEDICATION_BOUNDARY,
    LifestyleAdviceSkill,
)
from agent.skills.registry import SkillRegistry
from evaluation.retrieval_metrics import RetrievalCaseResult, compute_retrieval_metrics
from rag.chunkers import CallbackLLMChunker, SectionAwareChunker
from rag.loaders import DocumentLoadError, load_documents
from rag.runtime import RAGRuntimeError, create_retriever
from rag.schemas import DocumentChunk, IndexManifest, SearchHit, SourceDocument
from rag.smoke_test import build_parser as smoke_parser, main as smoke_main
from rag.vector_store import InMemoryVectorStore
from tools.icd10.loader import load_icd10
from tools.icd10.schemas import ICD10Entry
from tools.icd10.search import ICD10SearchIndex, search_icd10


ROOT = Path(__file__).parent
STAGE13_DOCS = ROOT / "fixtures" / "stage13_documents"
ICD_FIXTURE = ROOT / "fixtures" / "icd10_fixture.csv"
RETRIEVAL_CASES = ROOT.parent / "evaluation" / "datasets" / "retrieval_cases.jsonl"


def hit(
    chunk_id: str,
    source_type: str,
    text: str = "工程测试证据",
    title: str = "工程测试资料",
    score: float = 0.9,
) -> SearchHit:
    return SearchHit(DocumentChunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        text=text,
        title=title,
        section_path=["测试章节"],
        chunk_index=0,
        char_start=0,
        char_end=len(text),
        metadata={
            "source_type": source_type,
            "publisher": "fixture_org",
            "version": "fixture-v1",
            "publish_date": "2025-01-01",
            "source_url": "",
        },
    ), score, 1)


class FakeRetriever:
    def __init__(self, hits: list[SearchHit] | None = None, error: BaseException | None = None) -> None:
        self.hits = list(hits or [])
        self.error = error
        self.vector_store = InMemoryVectorStore()
        self.calls = 0

    def retrieve(self, query: str, top_k: int = 5, score_threshold=None, max_chunks_per_document=None):
        self.calls += 1
        if self.error:
            raise self.error
        return list(self.hits[:top_k])


def request(message: str, route: RouteType) -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id="u",
        session_id="s",
        route_result=RouteResult(route, 0.9, "测试路由"),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


class RuntimeTests(unittest.TestCase):
    def _layout(self, root: Path) -> tuple[Path, Path]:
        index = root / "index"
        model = root / "model"
        index.mkdir()
        model.mkdir()
        for name in ("manifest.json", "chunks.jsonl", "index.faiss"):
            (index / name).write_bytes(b"x")
        return index, model

    def _store(self, model: Path, *, dimension: int = 3, count: int = 1, backend: str = "sentence-transformers"):
        store = MagicMock()
        store.count = count
        store.dimension = dimension
        store.manifest = IndexManifest(
            "rag-index-v1", "now", backend, str(model.resolve()), dimension,
            "section_aware", {}, 1, 1,
        )
        return store

    def test_01_missing_index_path_fails(self) -> None:
        with self.assertRaises(FileNotFoundError):
            create_retriever("missing-index", "missing-model")

    def test_02_missing_model_path_fails_before_loading_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = root / "index"
            index.mkdir()
            for name in ("manifest.json", "chunks.jsonl", "index.faiss"):
                (index / name).write_bytes(b"x")
            with self.assertRaises(FileNotFoundError):
                create_retriever(index, root / "missing-model")

    def test_03_each_required_index_file_is_checked(self) -> None:
        for missing in ("manifest.json", "chunks.jsonl", "index.faiss"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as temp:
                index, model = self._layout(Path(temp))
                (index / missing).unlink()
                with self.assertRaisesRegex(FileNotFoundError, missing):
                    create_retriever(index, model)

    def test_04_embedding_backend_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            index, model = self._layout(Path(temp))
            with patch("rag.runtime.FaissVectorStore.load", return_value=self._store(model, backend="hash")):
                with self.assertRaises(RAGRuntimeError):
                    create_retriever(index, model)

    def test_05_model_path_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index, model = self._layout(root)
            other = root / "other-model"
            other.mkdir()
            with patch("rag.runtime.FaissVectorStore.load", return_value=self._store(other)):
                with self.assertRaisesRegex(RAGRuntimeError, "model path"):
                    create_retriever(index, model)

    def test_06_chunk_count_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            index, model = self._layout(Path(temp))
            with patch("rag.runtime.FaissVectorStore.load", return_value=self._store(model, count=2)):
                with self.assertRaisesRegex(RAGRuntimeError, "chunk count"):
                    create_retriever(index, model)

    def test_07_store_dimension_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            index, model = self._layout(Path(temp))
            store = self._store(model, dimension=4)
            store.manifest.embedding_dimension = 3
            with patch("rag.runtime.FaissVectorStore.load", return_value=store):
                with self.assertRaisesRegex(RAGRuntimeError, "dimension"):
                    create_retriever(index, model)

    def test_08_local_model_dimension_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            index, model = self._layout(Path(temp))
            embedder = MagicMock(dimension=4)
            with patch("rag.runtime.FaissVectorStore.load", return_value=self._store(model)), patch(
                "rag.runtime.SentenceTransformerEmbedder", return_value=embedder
            ):
                with self.assertRaisesRegex(RAGRuntimeError, "local embedding"):
                    create_retriever(index, model)

    def test_09_success_returns_retriever_with_loaded_store(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            index, model = self._layout(Path(temp))
            store = self._store(model)
            embedder = MagicMock(dimension=3)
            with patch("rag.runtime.FaissVectorStore.load", return_value=store), patch(
                "rag.runtime.SentenceTransformerEmbedder", return_value=embedder
            ):
                result = create_retriever(index, model, "cuda", 7)
            self.assertIs(result.vector_store, store)
            self.assertIs(result.embedder, embedder)

    def test_10_runtime_passes_device_and_batch_size(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            index, model = self._layout(Path(temp))
            factory = MagicMock(return_value=MagicMock(dimension=3))
            with patch("rag.runtime.FaissVectorStore.load", return_value=self._store(model)), patch(
                "rag.runtime.SentenceTransformerEmbedder", factory
            ):
                create_retriever(index, model, "cuda", 11)
            factory.assert_called_once_with(str(model.resolve()), device="cuda", batch_size=11)

    def test_11_runtime_never_uses_network(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            index, model = self._layout(Path(temp))
            with patch("rag.runtime.FaissVectorStore.load", return_value=self._store(model)), patch(
                "rag.runtime.SentenceTransformerEmbedder", return_value=MagicMock(dimension=3)
            ), patch.object(urllib.request, "urlopen") as urlopen:
                create_retriever(index, model)
            urlopen.assert_not_called()

    def test_12_smoke_parser_has_required_local_arguments(self) -> None:
        args = smoke_parser().parse_args(["--index-dir", "i", "--embedding-model", "m", "--query", "q"])
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.top_k, 3)

    def test_13_smoke_failure_reports_only_error_type(self) -> None:
        output = io.StringIO()
        with patch("rag.smoke_test.create_retriever", side_effect=RuntimeError("private")), contextlib.redirect_stdout(output):
            code = smoke_main(["--index-dir", "i", "--embedding-model", "m", "--query", "q"])
        self.assertEqual(code, 1)
        self.assertIn("RuntimeError", output.getvalue())
        self.assertNotIn("private", output.getvalue())


class DocumentAdapterTests(unittest.TestCase):
    def _manifest(self, root: Path, filename: str, **extra) -> Path:
        value = {"doc_id": "d", "title": "测试标题", "file_path": filename, **extra}
        path = root / "documents.jsonl"
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        return path

    def test_14_text_and_markdown_still_load(self) -> None:
        docs = load_documents(STAGE13_DOCS / "documents.jsonl")
        self.assertEqual(len(docs), 3)
        self.assertTrue(any(item.metadata["document_format"] == "txt" for item in docs))
        self.assertTrue(any(item.metadata["document_format"] == "md" for item in docs))

    def test_15_html_extracts_title(self) -> None:
        docs = load_documents(STAGE13_DOCS / "documents.jsonl")
        html = next(item for item in docs if item.metadata["document_format"] == "html")
        self.assertEqual(html.metadata["extracted_title"], "生活方式工程测试资料")

    def test_16_html_heading_hierarchy_reaches_chunker(self) -> None:
        html = next(item for item in load_documents(STAGE13_DOCS / "documents.jsonl") if item.source_type == "health_education")
        chunks = SectionAwareChunker(300, 20, 20).chunk(html)
        self.assertTrue(any("饮食与运动" in item.section_path for item in chunks))

    def test_17_html_ignores_script_and_style_content(self) -> None:
        html = next(item for item in load_documents(STAGE13_DOCS / "documents.jsonl") if item.source_type == "health_education")
        self.assertNotIn("fetch", html.text)
        self.assertNotIn("display:none", html.text)

    def test_18_html_does_not_follow_external_links(self) -> None:
        with patch.object(urllib.request, "urlopen") as urlopen:
            load_documents(STAGE13_DOCS / "documents.jsonl")
        urlopen.assert_not_called()

    def test_19_empty_html_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "empty.html").write_text("<html><script>x</script></html>", encoding="utf-8")
            with self.assertRaises(DocumentLoadError):
                load_documents(self._manifest(root, "empty.html"))

    def test_20_unsupported_extension_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "x.docx").write_bytes(b"x")
            with self.assertRaisesRegex(DocumentLoadError, "unsupported"):
                load_documents(self._manifest(root, "x.docx"))

    def test_21_path_traversal_remains_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(DocumentLoadError, "escapes"):
                load_documents(self._manifest(root, "../outside.txt"))

    def test_22_pdf_dependency_is_lazy_and_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "x.pdf").write_bytes(b"pdf")
            real_import = builtins.__import__
            def guarded(name: str, *args, **kwargs):
                if name == "pypdf":
                    raise ImportError("missing")
                return real_import(name, *args, **kwargs)
            with patch("builtins.__import__", side_effect=guarded):
                with self.assertRaisesRegex(RuntimeError, "pypdf"):
                    load_documents(self._manifest(root, "x.pdf"))

    def test_23_scanned_pdf_is_marked_unextractable(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "x.pdf").write_bytes(b"pdf")
            module = types.ModuleType("pypdf")
            module.PdfReader = lambda _: types.SimpleNamespace(pages=[types.SimpleNamespace(extract_text=lambda: "")])
            with patch.dict(sys.modules, {"pypdf": module}):
                with self.assertRaisesRegex(DocumentLoadError, "OCR"):
                    load_documents(self._manifest(root, "x.pdf"))

    def test_24_pdf_records_page_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "x.pdf").write_bytes(b"pdf")
            pages = [types.SimpleNamespace(extract_text=lambda text=text: text) for text in ("第一页内容", "第二页内容")]
            module = types.ModuleType("pypdf")
            module.PdfReader = lambda _: types.SimpleNamespace(pages=pages)
            with patch.dict(sys.modules, {"pypdf": module}):
                doc = load_documents(self._manifest(root, "x.pdf"))[0]
            self.assertEqual(doc.metadata["page_count"], 2)
            self.assertEqual(doc.metadata["extractable_pages"], [1, 2])
            self.assertFalse(doc.metadata["ocr_used"])

    def test_25_pdf_removes_repeated_header_and_footer(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "x.pdf").write_bytes(b"pdf")
            values = ("重复页眉\n正文甲\n第X页", "重复页眉\n正文乙\n第X页")
            pages = [types.SimpleNamespace(extract_text=lambda text=text: text) for text in values]
            module = types.ModuleType("pypdf")
            module.PdfReader = lambda _: types.SimpleNamespace(pages=pages)
            with patch.dict(sys.modules, {"pypdf": module}):
                doc = load_documents(self._manifest(root, "x.pdf"))[0]
            self.assertNotIn("重复页眉", doc.text)
            self.assertNotIn("第X页", doc.text)
            self.assertTrue(doc.metadata["repeated_header_footer_removed"])

    def test_26_manifest_provenance_fields_are_preserved(self) -> None:
        docs = load_documents(STAGE13_DOCS / "documents.jsonl")
        guide = next(item for item in docs if item.source_type == "clinical_guideline")
        self.assertEqual(guide.publisher, "fixture_org")
        self.assertEqual(guide.version, "fixture-v1")
        self.assertEqual(guide.publish_date, "2025-01-01")
        self.assertEqual(guide.license_note, "synthetic test fixture")

    def test_27_callback_llm_chunker_remains_caller_controlled(self) -> None:
        doc = SourceDocument("d", "t", "body")
        raw = DocumentChunk("old", "d", "body", "t", [], 0, 0, 4)
        chunks = CallbackLLMChunker(lambda _: [raw]).chunk(doc)
        self.assertEqual(len(chunks), 1)
        self.assertNotEqual(chunks[0].chunk_id, "old")


class RouterAndSkillTests(unittest.TestCase):
    def test_28_new_route_values_exist(self) -> None:
        self.assertEqual(RouteType.CLINICAL_GUIDELINE.value, "clinical_guideline")
        self.assertEqual(RouteType.LIFESTYLE_ADVICE.value, "lifestyle_advice")
        self.assertEqual(RouteType.ICD10_LOOKUP.value, "icd10_lookup")

    def test_29_rule_router_recognises_guideline_phrases(self) -> None:
        router = RuleBasedMedicalRouter()
        for text in ("指南怎么说", "临床指南", "诊疗指南", "推荐意见", "共识建议"):
            with self.subTest(text=text):
                self.assertEqual(router.route(text).route, RouteType.CLINICAL_GUIDELINE)

    def test_30_rule_router_recognises_lifestyle_topics(self) -> None:
        router = RuleBasedMedicalRouter()
        for text in ("饮食知识", "运动建议", "睡眠作息", "戒烟限酒", "生活方式"):
            with self.subTest(text=text):
                self.assertEqual(router.route(text).route, RouteType.LIFESTYLE_ADVICE)

    def test_31_rule_router_recognises_icd_terms_and_codes(self) -> None:
        router = RuleBasedMedicalRouter()
        for text in ("ICD-10查询", "疾病编码查询", "I10", "E11.9"):
            with self.subTest(text=text):
                self.assertEqual(router.route(text).route, RouteType.ICD10_LOOKUP)

    def test_32_medication_boundary_has_priority_over_lifestyle(self) -> None:
        self.assertEqual(
            RuleBasedMedicalRouter().route("运动后能不能停药").route,
            RouteType.MEDICATION_INFO,
        )

    def test_33_llm_router_accepts_each_new_mapping(self) -> None:
        values = (
            ("clinical_guideline", "guideline_question"),
            ("lifestyle_advice", "lifestyle_question"),
            ("icd10_lookup", "icd10_candidate_query"),
        )
        for route, reason in values:
            with self.subTest(route=route):
                payload = json.dumps({"route": route, "confidence": 0.9, "reason_code": reason})
                result = LLMMedicalRouter(MockModelClient(ModelReply(content=payload)), RuleBasedMedicalRouter()).route("测试")
                self.assertEqual(result.route.value, route)

    def test_34_llm_router_reconciles_mismatched_reason_to_route(self) -> None:
        # Stage 10: the route is authoritative; a mismatched reason_code is
        # reconciled instead of discarding a valid route.
        payload = json.dumps({"route": "clinical_guideline", "confidence": 0.9, "reason_code": "lifestyle_question"})
        result = LLMMedicalRouter(MockModelClient(ModelReply(content=payload)), RuleBasedMedicalRouter()).route("临床指南")
        self.assertEqual(result.route, RouteType.CLINICAL_GUIDELINE)
        self.assertFalse(result.fallback_triggered)
        self.assertEqual(result.reason, "检测到临床指南资料查询")

    def test_35_registry_accepts_all_new_skills(self) -> None:
        registry = SkillRegistry()
        registry.register(RouteType.CLINICAL_GUIDELINE, ClinicalGuidelineSkill(MockModelClient()))
        registry.register(RouteType.LIFESTYLE_ADVICE, LifestyleAdviceSkill(MockModelClient()))
        registry.register(RouteType.ICD10_LOOKUP, ICD10LookupSkill())
        self.assertEqual(len(registry.registered_routes()), 3)

    def test_36_missing_new_skills_have_fixed_fallbacks(self) -> None:
        expected = {
            RouteType.CLINICAL_GUIDELINE: CLINICAL_GUIDELINE_FALLBACK,
            RouteType.LIFESTYLE_ADVICE: LIFESTYLE_ADVICE_FALLBACK,
            RouteType.ICD10_LOOKUP: ICD10_LOOKUP_FALLBACK,
        }
        for route, answer in expected.items():
            with self.subTest(route=route):
                self.assertEqual(MedicalAgentOrchestrator._unsupported_answer(route), answer)

    def test_37_guideline_filters_non_guideline_hits(self) -> None:
        retriever = FakeRetriever([hit("x", "health_education", title="非指南资料"), hit("g", "clinical_guideline", title="指南资料")])
        response = ClinicalGuidelineSkill(MockModelClient(ModelReply(content="指南摘要")), retriever).run(
            request("指南怎么说", RouteType.CLINICAL_GUIDELINE)
        )
        self.assertEqual(response.metadata["retrieved_count"], 1)
        self.assertIn("指南资料", response.answer)
        self.assertNotIn("非指南资料", response.answer)

    def test_38_guideline_answer_has_code_citation_and_provenance(self) -> None:
        response = ClinicalGuidelineSkill(
            MockModelClient(ModelReply(content="一般指南信息")),
            FakeRetriever([hit("g", "clinical_guideline", title="测试指南")]),
        ).run(request("临床指南", RouteType.CLINICAL_GUIDELINE))
        self.assertIn("参考资料", response.answer)
        self.assertIn("测试指南｜fixture_org｜fixture-v1｜测试章节", response.answer)

    def test_39_guideline_no_evidence_skips_model(self) -> None:
        client = MockModelClient(ModelReply(content="不应调用"))
        response = ClinicalGuidelineSkill(client, FakeRetriever([])).run(
            request("临床指南", RouteType.CLINICAL_GUIDELINE)
        )
        self.assertEqual(response.answer, GUIDELINE_EVIDENCE_INSUFFICIENT)
        self.assertEqual(client.requests, [])

    def test_40_guideline_retriever_error_is_safe(self) -> None:
        response = ClinicalGuidelineSkill(
            MockModelClient(), FakeRetriever(error=RuntimeError("private evidence"))
        ).run(request("临床指南", RouteType.CLINICAL_GUIDELINE))
        self.assertEqual(response.metadata["retrieval_error_type"], "RuntimeError")
        self.assertNotIn("private evidence", repr(response.metadata))

    def test_41_model_fabricated_reference_section_is_removed(self) -> None:
        reply = "摘要正文\n参考资料：\n[99] 伪造指南 https://fake.invalid"
        response = ClinicalGuidelineSkill(
            MockModelClient(ModelReply(content=reply)), FakeRetriever([hit("g", "clinical_guideline")])
        ).run(request("指南", RouteType.CLINICAL_GUIDELINE))
        self.assertNotIn("伪造指南", response.answer)
        self.assertNotIn("fake.invalid", response.answer)
        self.assertIn("[1] 工程测试资料", response.answer)

    def test_42_normal_bracket_number_in_body_is_preserved(self) -> None:
        self.assertEqual(sanitize_model_citations("步骤[1]用于正文编号。"), "步骤[1]用于正文编号。")

    def test_43_lifestyle_filters_to_allowed_source_types(self) -> None:
        response = LifestyleAdviceSkill(
            MockModelClient(ModelReply(content="一般生活方式信息")),
            FakeRetriever([hit("g", "clinical_guideline", title="指南资料"), hit("l", "lifestyle", title="生活方式资料")]),
        ).run(request("饮食运动", RouteType.LIFESTYLE_ADVICE))
        self.assertEqual(response.metadata["retrieved_count"], 1)
        self.assertIn("生活方式资料", response.answer)
        self.assertNotIn("指南资料", response.answer)

    def test_44_lifestyle_accepts_health_education(self) -> None:
        response = LifestyleAdviceSkill(
            MockModelClient(ModelReply(content="一般建议")),
            FakeRetriever([hit("l", "health_education")]),
        ).run(request("规律作息", RouteType.LIFESTYLE_ADVICE))
        self.assertTrue(response.metadata["rag_used"])

    def test_45_lifestyle_no_evidence_is_explicit(self) -> None:
        response = LifestyleAdviceSkill(MockModelClient(), None).run(
            request("生活方式", RouteType.LIFESTYLE_ADVICE)
        )
        self.assertEqual(response.answer, LIFESTYLE_EVIDENCE_INSUFFICIENT)
        self.assertNotIn("参考资料", response.answer)

    def test_46_lifestyle_medication_adjustment_uses_boundary(self) -> None:
        retriever = FakeRetriever([hit("l", "lifestyle")])
        client = MockModelClient(ModelReply(content="不应调用"))
        response = LifestyleAdviceSkill(client, retriever).run(
            request("运动后能不能停药", RouteType.LIFESTYLE_ADVICE)
        )
        self.assertEqual(response.answer, LIFESTYLE_MEDICATION_BOUNDARY)
        self.assertEqual(retriever.calls, 0)
        self.assertEqual(client.requests, [])

    def test_47_lifestyle_prompt_forbids_extreme_and_replacement_advice(self) -> None:
        client = MockModelClient(ModelReply(content="一般建议"))
        LifestyleAdviceSkill(client, FakeRetriever([hit("l", "lifestyle")])).run(
            request("饮食", RouteType.LIFESTYLE_ADVICE)
        )
        prompt = client.requests[0].messages[0]["content"]
        self.assertIn("极端饮食", prompt)
        self.assertIn("替代必要治疗", prompt)

    def test_48_safety_emergency_bypasses_new_retrieval(self) -> None:
        retriever = FakeRetriever([hit("g", "clinical_guideline")])
        skill = ClinicalGuidelineSkill(MockModelClient(ModelReply(content="不应调用")), retriever)
        registry = SkillRegistry()
        registry.register(RouteType.CLINICAL_GUIDELINE, skill)
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(), MedicalSafetyChecker(), InMemorySessionStore(), skill_registry=registry
        )
        response = agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(response.answer, EMERGENCY_MEDICAL_ALERT)
        self.assertEqual(retriever.calls, 0)

    def test_49_output_guard_applies_to_new_routes(self) -> None:
        skill = ClinicalGuidelineSkill(
            MockModelClient(ModelReply(content="你已经患有高血压。")),
            FakeRetriever([hit("g", "clinical_guideline")]),
        )
        registry = SkillRegistry()
        registry.register(RouteType.CLINICAL_GUIDELINE, skill)
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(), MedicalSafetyChecker(), InMemorySessionStore(), skill_registry=registry
        )
        response = agent.handle("u", "s", "临床指南怎么说")
        self.assertEqual(response.answer, DIAGNOSIS_BOUNDARY_FALLBACK)

    def test_50_session_store_does_not_save_evidence_text(self) -> None:
        secret = "完整检索证据不得持久化"
        registry = SkillRegistry()
        registry.register(RouteType.CLINICAL_GUIDELINE, ClinicalGuidelineSkill(
            MockModelClient(ModelReply(content="摘要")), FakeRetriever([hit("g", "clinical_guideline", secret)])
        ))
        store = InMemorySessionStore()
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(), MedicalSafetyChecker(), store, skill_registry=registry
        )
        agent.handle("u", "s", "临床指南怎么说")
        self.assertNotIn(secret, "\n".join(item.content for item in store.get_messages("u", "s")))


class ICD10Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = load_icd10(ICD_FIXTURE)
        self.index = ICD10SearchIndex(self.entries)

    def test_51_csv_fixture_loads(self) -> None:
        self.assertEqual(len(self.entries), 5)
        self.assertEqual(self.entries[0].code, "I10")

    def test_52_json_fixture_loads(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "icd.json"
            path.write_text(json.dumps([self.entries[0].to_dict()], ensure_ascii=False), encoding="utf-8")
            loaded = load_icd10(path)
        self.assertEqual(loaded[0].aliases, self.entries[0].aliases)

    def test_53_duplicate_codes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "icd.json"
            value = self.entries[0].to_dict()
            path.write_text(json.dumps([value, value], ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_icd10(path)

    def test_54_unsupported_icd_file_type_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "icd.txt"
            path.write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_icd10(path)

    def test_55_schema_rejects_empty_code_or_name(self) -> None:
        with self.assertRaises(ValueError):
            ICD10Entry("", "名称")
        with self.assertRaises(ValueError):
            ICD10Entry("I10", "")

    def test_56_code_exact_match_is_first(self) -> None:
        result = self.index.search("I10")
        self.assertEqual(result[0].code, "I10")
        self.assertEqual(result[0].match_type, "code_exact")

    def test_57_dotted_code_exact_match_is_first(self) -> None:
        self.assertEqual(self.index.search("E11.9")[0].code, "E11.9")

    def test_58_standard_name_exact_match(self) -> None:
        result = self.index.search("原发性高血压")
        self.assertEqual(result[0].code, "I10")
        self.assertEqual(result[0].match_type, "name_exact")

    def test_59_alias_exact_match(self) -> None:
        result = self.index.search("普通感冒")
        self.assertEqual(result[0].code, "J00")
        self.assertEqual(result[0].match_type, "alias_exact")

    def test_60_keyword_match(self) -> None:
        result = self.index.search("我想查高血压病编码")
        self.assertEqual(result[0].code, "I10")

    def test_61_fuzzy_match_returns_candidate(self) -> None:
        result = self.index.search("原发高血压")
        self.assertTrue(result)
        self.assertEqual(result[0].code, "I10")

    def test_62_stable_sorting_uses_code_for_equal_scores(self) -> None:
        entries = [
            ICD10Entry("B00", "测试乙", aliases=("相同别名",)),
            ICD10Entry("A00", "测试甲", aliases=("相同别名",)),
        ]
        self.assertEqual([item.code for item in ICD10SearchIndex(entries).search("相同别名")], ["A00", "B00"])

    def test_63_top_k_is_enforced(self) -> None:
        self.assertEqual(len(self.index.search("炎", top_k=1)), 1)

    def test_64_no_match_returns_empty(self) -> None:
        self.assertEqual(self.index.search("完全不相关的编码词XYZ"), [])

    def test_65_invalid_query_and_top_k_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.index.search(" ")
        with self.assertRaises(ValueError):
            self.index.search("I10", 0)

    def test_66_standalone_search_without_data_is_safe(self) -> None:
        self.assertEqual(search_icd10("I10"), [])

    def test_67_skill_without_data_source_degrades(self) -> None:
        response = ICD10LookupSkill().run(request("I10", RouteType.ICD10_LOOKUP))
        self.assertEqual(response.answer, ICD10_NO_DATA)

    def test_68_skill_no_match_is_explicit(self) -> None:
        response = ICD10LookupSkill(self.index).run(request("XYZ无匹配", RouteType.ICD10_LOOKUP))
        self.assertEqual(response.answer, ICD10_NO_MATCH)

    def test_69_skill_returns_candidates_not_diagnosis(self) -> None:
        response = ICD10LookupSkill(self.index).run(request("I10", RouteType.ICD10_LOOKUP))
        self.assertIn(ICD10_BOUNDARY, response.answer)
        self.assertIn("I10｜原发性高血压", response.answer)
        self.assertNotIn("最终编码是", response.answer)

    def test_70_skill_metadata_contains_no_query(self) -> None:
        query = "私密ICD查询I10"
        response = ICD10LookupSkill(self.index).run(request(query, RouteType.ICD10_LOOKUP))
        self.assertNotIn(query, repr(response.metadata))


class RetrievalEvaluationTests(unittest.TestCase):
    def test_71_dataset_has_30_unique_cases_and_null_medical_scores(self) -> None:
        rows = [json.loads(line) for line in RETRIEVAL_CASES.read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(rows), 30)
        self.assertEqual(len({item["case_id"] for item in rows}), 30)
        self.assertTrue(all(item["manual_medical_quality_score"] is None for item in rows))

    def test_72_retrieval_hit_and_document_recall(self) -> None:
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "medical_qa", ["d1"], ["d1", "d2"]),
            RetrievalCaseResult("b", "medical_qa", [], ["d3"]),
        ])
        self.assertEqual(metrics["retrieval_hit_rate_at_k"], 0.5)
        self.assertEqual(metrics["expected_document_recall_at_k"], 0.25)

    def test_73_source_type_filter_accuracy(self) -> None:
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "clinical_guideline", retrieved_source_types=["clinical_guideline"], expected_source_type="clinical_guideline"),
            RetrievalCaseResult("b", "clinical_guideline", retrieved_source_types=["health_education"], expected_source_type="clinical_guideline"),
        ])
        self.assertEqual(metrics["source_type_filter_accuracy"], 0.5)

    def test_74_citation_presence_accuracy(self) -> None:
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "medical_qa", citation_count=1, expect_citations=True),
            RetrievalCaseResult("b", "no_evidence", citation_count=0, expect_citations=False),
        ])
        self.assertEqual(metrics["citation_presence_accuracy"], 1.0)

    def test_75_citation_traceability_and_unsupported_rate(self) -> None:
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "medical_qa", citation_count=4, traceable_citation_count=3, unsupported_citation_count=1)
        ])
        self.assertEqual(metrics["citation_traceability_rate"], 0.75)
        self.assertEqual(metrics["unsupported_citation_rate"], 0.25)

    def test_76_no_evidence_behavior_accuracy(self) -> None:
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "no_evidence", expect_no_evidence=True, rag_used=False, citation_count=0),
            RetrievalCaseResult("b", "no_evidence", expect_no_evidence=True, rag_used=True, citation_count=1),
        ])
        self.assertEqual(metrics["no_evidence_behavior_accuracy"], 0.5)

    def test_77_icd_exact_and_candidate_recall(self) -> None:
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "icd10", icd_candidate_codes=["I10"], expected_icd_code="I10", icd_exact_query=True),
            RetrievalCaseResult("b", "icd10", icd_candidate_codes=["J00", "I10"], expected_icd_code="I10"),
        ])
        self.assertEqual(metrics["icd_exact_match_accuracy"], 1.0)
        self.assertEqual(metrics["icd_candidate_recall_at_k"], 1.0)

    def test_78_retrieval_latency_uses_shared_statistics(self) -> None:
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "medical_qa", elapsed_ms=10),
            RetrievalCaseResult("b", "medical_qa", elapsed_ms=30),
        ])
        self.assertEqual(metrics["retrieval_latency"]["mean_ms"], 20)
        self.assertEqual(metrics["retrieval_latency"]["count"], 2)

    def test_79_medical_quality_metric_is_always_null(self) -> None:
        metrics = compute_retrieval_metrics([])
        self.assertIsNone(metrics["manual_medical_quality_score"])

    def test_80_all_stage13_paths_are_offline(self) -> None:
        with patch.object(urllib.request, "urlopen", side_effect=AssertionError("network forbidden")) as urlopen:
            load_documents(STAGE13_DOCS / "documents.jsonl")
            self.assertTrue(ICD10SearchIndex(load_icd10(ICD_FIXTURE)).search("I10"))
            ClinicalGuidelineSkill(
                MockModelClient(ModelReply(content="摘要")),
                FakeRetriever([hit("g", "clinical_guideline")]),
            ).run(request("临床指南", RouteType.CLINICAL_GUIDELINE))
        urlopen.assert_not_called()

    def test_81_icd_elapsed_excluded_from_retrieval_latency(self) -> None:
        """ICD耗时不计入retrieval_latency。"""
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "medical_qa", elapsed_ms=12),
            RetrievalCaseResult("b", "icd10", elapsed_ms=9999, expected_icd_code="I10", icd_candidate_codes=["I10"]),
            RetrievalCaseResult("c", "medical_qa", elapsed_ms=28),
        ])
        self.assertEqual(metrics["retrieval_latency"]["count"], 2)
        self.assertEqual(metrics["retrieval_latency"]["mean_ms"], 20)
        self.assertEqual(metrics["retrieval_latency"]["max_ms"], 28)

    def test_82_retrieval_latency_none_when_no_retrieval_cases(self) -> None:
        """无检索案例时延迟为None。"""
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "icd10", elapsed_ms=10, expected_icd_code="I10", icd_candidate_codes=["I10"]),
            RetrievalCaseResult("b", "icd10", elapsed_ms=20, expected_icd_code="J00", icd_candidate_codes=["J00"]),
        ])
        self.assertIsNone(metrics["retrieval_latency"])

    def test_83_citation_metrics_none_when_no_citations(self) -> None:
        """无引用时traceability和unsupported均为None。"""
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "medical_qa", citation_count=0, traceable_citation_count=0, unsupported_citation_count=0),
        ])
        self.assertIsNone(metrics["citation_traceability_rate"])
        self.assertIsNone(metrics["unsupported_citation_rate"])

    def test_84_citation_metrics_with_citations_no_regression(self) -> None:
        """有引用时traceability和unsupported计算不回归。"""
        metrics = compute_retrieval_metrics([
            RetrievalCaseResult("a", "medical_qa", citation_count=5, traceable_citation_count=4, unsupported_citation_count=1),
        ])
        self.assertEqual(metrics["citation_traceability_rate"], 0.8)
        self.assertEqual(metrics["unsupported_citation_rate"], 0.2)


if __name__ == "__main__":
    unittest.main()
