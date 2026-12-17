"""Tests for Track A: VLM QLoRA dataset builder and A/B comparison report tool."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from training.vlm_qlora.build_sft_dataset import build_sft_dataset
from training.vlm_qlora.compare_base_vs_qlora import render_comparison_markdown


class VLMQLoRAKitTests(unittest.TestCase):
    def test_build_sft_dataset_generates_swift_and_llamafactory_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sft_out"
            manifest = build_sft_dataset(out_dir=out)
            self.assertEqual(manifest["base_cases"], 100)
            self.assertEqual(manifest["augmented_decoupling_cases"], 6)
            self.assertEqual(manifest["total_samples"], 106)

            swift_lines = (out / "train_swift.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(swift_lines), 106)
            first = json.loads(swift_lines[0])
            self.assertIn("messages", first)
            self.assertIn("images", first)
            self.assertTrue((out / first["images"][0]).is_file())
            # Assistant target is guaranteed valid JSON.
            parsed_target = json.loads(first["messages"][-1]["content"])
            self.assertIn("image_type", parsed_target)

            # Augmented optical/value decoupling sample enforces quality="clear".
            aug = json.loads(swift_lines[-1])
            aug_target = json.loads(aug["messages"][-1]["content"])
            self.assertEqual(aug_target["quality"], "clear")

            lf_data = json.loads((out / "train_llamafactory.json").read_text(encoding="utf-8"))
            self.assertEqual(len(lf_data), 106)

    def test_compare_base_vs_qlora_renders_markdown_table(self) -> None:
        sample = {
            "total_cases": 100,
            "badcase_count": 1,
            "badcase_taxonomy": {"unit_anomaly_missed": 1},
            "metrics": {
                "json_valid_rate": 1.0,
                "field_accuracy": 1.0,
                "critical_fnr": 0.0,
                "critical_fpr": 0.0,
                "conflict_recall": 1.0,
                "conflict_false_positives": 0,
                "unit_anomaly_recall": 0.8333,
                "low_quality_reject_rate": 1.0,
                "avg_latency_ms": 2220.0,
            },
        }
        md = render_comparison_markdown([("qwen3-omni-flash", sample)])
        self.assertIn("| qwen3-omni-flash | 100 |", md)
        self.assertIn("`unit_anomaly_missed`=1", md)


if __name__ == "__main__":
    unittest.main()
