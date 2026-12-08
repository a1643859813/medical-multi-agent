import unittest
from collections import Counter
from pathlib import Path
from evaluation.chunking_benchmark import load_benchmark_cases, load_chunk_set, normalize_evidence_text

ROOT=Path(__file__).resolve().parents[1]

class Core39DatasetTests(unittest.TestCase):
    def test_formal_cases_cover_all_core_documents_and_are_traceable_in_both_corpora(self):
        cases=load_benchmark_cases(ROOT/"evaluation/datasets/chunking_core39_cases.jsonl")
        self.assertGreaterEqual(len(cases),80); self.assertLessEqual(len(cases),120)
        self.assertEqual(len({x.query for x in cases}),len(cases))
        counts=Counter(x.expected_doc_id for x in cases)
        self.assertEqual(len(counts),39); self.assertGreaterEqual(min(counts.values()),2)
        for source in (ROOT/"data/rag/chunks/baseline/core39_default/baseline_chunks.jsonl", ROOT/"data/rag/chunks/semantic/embedding_v4_core39/semantic_chunks.jsonl"):
            by_doc={}
            for chunk in load_chunk_set(source): by_doc.setdefault(chunk.doc_id,[]).append(normalize_evidence_text(chunk.text))
            for case in cases:
                terms=[normalize_evidence_text(x) for x in case.evidence_terms]
                self.assertTrue(all(any(term in text for text in by_doc[case.expected_doc_id]) for term in terms),f"{case.case_id} not traceable in {source.name}")

if __name__=="__main__": unittest.main()
