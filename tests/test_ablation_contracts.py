import unittest


class AblationContractTests(unittest.TestCase):
    def test_matrix_has_eight_unique_stable_configurations(self):
        from evaluation.ablation.contracts import build_configuration_matrix

        matrix = build_configuration_matrix()
        self.assertEqual(len(matrix), 8)
        self.assertEqual(len({item.configuration_id for item in matrix}), 8)
        self.assertEqual(
            [item.configuration_id for item in matrix],
            [
                "base__rag_off__single",
                "base__rag_off__multi",
                "base__rag_on__single",
                "base__rag_on__multi",
                "lora__rag_off__single",
                "lora__rag_off__multi",
                "lora__rag_on__single",
                "lora__rag_on__multi",
            ],
        )

    def test_configuration_rejects_blank_model_name(self):
        from evaluation.ablation.contracts import AblationConfiguration

        with self.assertRaises(ValueError):
            AblationConfiguration("base", "", False, False)


if __name__ == "__main__":
    unittest.main()
