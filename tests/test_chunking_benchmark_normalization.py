import unittest


class ChunkingBenchmarkNormalizationTests(unittest.TestCase):
    def test_pdf_fullwidth_letters_and_hyphen_variants_match_plain_query_terms(self):
        from evaluation.chunking_benchmark import normalize_evidence_text

        self.assertEqual(normalize_evidence_text("Ｈ Ｂ Ｖ Ｄ Ｎ Ａ"), "hbvdna")
        self.assertEqual(normalize_evidence_text("LDL⁃C"), "ldl-c")
        self.assertEqual(
            normalize_evidence_text("低 密 度 脂 蛋 白 胆 固 醇"),
            "低密度脂蛋白胆固醇",
        )


if __name__ == "__main__":
    unittest.main()
