import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from rag.embeddings import DeterministicHashEmbedder
from rag.schemas import DocumentChunk

class _FakeApiEmbedder(DeterministicHashEmbedder):
    evidence_label="REAL API EMBEDDING"; api_calls=2; cache_hits=3; cache_writes=4
    def __init__(self, **kwargs): super().__init__(16)

class ApiBenchmarkCliTests(unittest.TestCase):
    def test_writes_real_secret_free_report(self):
        from evaluation.run_api_chunking_benchmark import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); chunk=DocumentChunk("c","d","医学证据","T",[],0,0,4)
            row=json.dumps(chunk.to_dict(),ensure_ascii=False)+"\n"
            (root/"a.jsonl").write_text(row,encoding="utf-8"); (root/"b.jsonl").write_text(row,encoding="utf-8")
            (root/"cases.jsonl").write_text('{"case_id":"x","query":"医学证据","expected_doc_id":"d","evidence_terms":["医学证据"]}\n',encoding="utf-8")
            (root/"config.json").write_text(json.dumps({"base_url":"https://api.example/v1","model":"embedding-v1","api_key_env":"SECRET","embedding_dimensions":16,"embedding_batch_size":10,"timeout_seconds":60,"max_retries":1}),encoding="utf-8")
            with patch("evaluation.run_api_chunking_benchmark.OpenAICompatibleEmbedder",_FakeApiEmbedder):
                self.assertEqual(main(["--baseline","a.jsonl","--semantic","b.jsonl","--cases","cases.jsonl","--api-config","config.json","--cache","cache.sqlite3","--output","report.json"],project_root=root),0)
            report=json.loads((root/"report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["evidence_label"],"REAL API EMBEDDING")
            self.assertNotIn("SECRET",json.dumps(report))

if __name__=="__main__": unittest.main()
