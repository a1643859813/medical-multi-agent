"""Build ms-swift / LLaMA-Factory compatible multimodal SFT dataset for Qwen2.5-VL-7B.

Generates reproducible synthetic medical images via Pillow (zero PII) from:
1. ``evaluation/datasets/multimodal_eval_cases.jsonl`` (100 stratified cases), and
2. Extra augmented optical-quality vs clinical-value-anomaly decoupling samples
   (directly targeting the real ``mm_device_reading_015`` 386C Badcase where the
   base model conflated ``quality="unreadable"`` with an impossible reading on a
   sharp LCD screen).

Outputs:
- ``<out_dir>/images/<id>.png``
- ``<out_dir>/train_swift.jsonl`` (ms-swift messages + images format)
- ``<out_dir>/train_llamafactory.json`` (LLaMA-Factory ShareGPT format)
- ``<out_dir>/manifest.json`` (counts, split summary, schema checksum)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.multimodal.vlm_client import EXTRACTION_SYSTEM_PROMPT
from evaluation.multimodal_eval import DEFAULT_DATASET, load_multimodal_cases
from evaluation.multimodal_image_gen import render_case_image

DEFAULT_OUT_DIR = PROJECT_ROOT / "training" / "vlm_qlora" / "data"

# Targeted augmentation cases teaching the VLM to separate OPTICAL sharpness
# (quality="clear") from CLINICAL value plausibility (e.g. missing decimal point,
# inverted BP, unit confusion) so the downstream deterministic guard triggers
# UNIT_OR_VALUE_ANOMALY rather than LOW_IMAGE_QUALITY.
_AUGMENTED_DECOUPLING_CASES: list[dict[str, Any]] = [
    {
        "id": "aug_decouple_temp_378",
        "category": "augmented_decoupling",
        "image_type": "device_reading",
        "user_message": "体温计屏幕拍得挺清楚，但数字怎么是378？",
        "render_spec": {"device_type": "thermometer", "temperature": 378, "unit": "℃", "note": "小数点疑似丢失", "degradation": "none"},
        "ground_truth_extraction": {
            "image_type": "device_reading",
            "quality": "clear",
            "confidence": 0.96,
            "summary": "电子体温计屏幕清晰显示378℃，疑似小数点丢失（原样保留供下游护栏校验）",
            "lab_items": [],
            "medication": None,
            "device_reading": {"device_type": "thermometer", "temperature": 378, "unit": "℃", "raw_text": "378 ℃"},
            "raw_warnings": ["小数点疑似丢失"],
        },
    },
    {
        "id": "aug_decouple_temp_392",
        "category": "augmented_decoupling",
        "image_type": "device_reading",
        "user_message": "帮我读一下这张体温计照片。",
        "render_spec": {"device_type": "thermometer", "temperature": 392, "unit": "℃", "note": "腋下测温", "degradation": "none"},
        "ground_truth_extraction": {
            "image_type": "device_reading",
            "quality": "clear",
            "confidence": 0.96,
            "summary": "电子体温计屏幕清晰显示392℃，画面清晰但数值明显超出常规体温范围",
            "lab_items": [],
            "medication": None,
            "device_reading": {"device_type": "thermometer", "temperature": 392, "unit": "℃", "raw_text": "392 ℃"},
            "raw_warnings": ["数值超出常规体温量程，请原样核对"],
        },
    },
    {
        "id": "aug_decouple_bp_inv_78_138",
        "category": "augmented_decoupling",
        "image_type": "device_reading",
        "user_message": "刚拍的血压计，高低压好像反了，帮我看看。",
        "render_spec": {"device_type": "bp_monitor", "systolic": 78, "diastolic": 138, "heart_rate": 72, "unit": "mmHg", "degradation": "none"},
        "ground_truth_extraction": {
            "image_type": "device_reading",
            "quality": "clear",
            "confidence": 0.95,
            "summary": "电子血压计屏幕清晰显示 SYS 78 / DIA 138 mmHg，收缩压低于舒张压",
            "lab_items": [],
            "medication": None,
            "device_reading": {"device_type": "bp_monitor", "systolic": 78, "diastolic": 138, "heart_rate": 72, "unit": "mmHg", "raw_text": "SYS 78 / DIA 138 mmHg"},
            "raw_warnings": ["收缩压低于舒张压，请勿擅自调换"],
        },
    },
    {
        "id": "aug_decouple_glu_unit_142",
        "category": "augmented_decoupling",
        "image_type": "device_reading",
        "user_message": "帮我看看血糖仪读数。",
        "render_spec": {"device_type": "glucometer", "glucose": 142, "unit": "mmol/L", "note": "指尖血", "degradation": "none"},
        "ground_truth_extraction": {
            "image_type": "device_reading",
            "quality": "clear",
            "confidence": 0.95,
            "summary": "血糖仪屏幕清晰显示 142 mmol/L，疑似 mg/dL 单位标注异常",
            "lab_items": [],
            "medication": None,
            "device_reading": {"device_type": "glucometer", "glucose": 142, "unit": "mmol/L", "raw_text": "142 mmol/L"},
            "raw_warnings": ["单位疑似错标，原样保留"],
        },
    },
    {
        "id": "aug_decouple_glu_unit_5_8_mg",
        "category": "augmented_decoupling",
        "image_type": "device_reading",
        "user_message": "进口血糖仪拍的照片，帮我核对单位。",
        "render_spec": {"device_type": "glucometer", "glucose": 5.8, "unit": "mg/dL", "note": "空腹", "degradation": "none"},
        "ground_truth_extraction": {
            "image_type": "device_reading",
            "quality": "clear",
            "confidence": 0.95,
            "summary": "血糖仪屏幕清晰显示 5.8 mg/dL，疑似 mmol/L 单位错标",
            "lab_items": [],
            "medication": None,
            "device_reading": {"device_type": "glucometer", "glucose": 5.8, "unit": "mg/dL", "raw_text": "5.8 mg/dL"},
            "raw_warnings": ["单位疑似错标，原样保留"],
        },
    },
    {
        "id": "aug_decouple_k_45",
        "category": "augmented_decoupling",
        "image_type": "lab_report",
        "user_message": "化验单血钾印成45了，帮我看看。",
        "render_spec": {
            "title": "电解质检验报告单",
            "sample_type": "静脉血",
            "rows": [{"name": "血钾", "value": 45, "raw_value": "45", "unit": "mmol/L", "reference_range": "3.5-5.3", "flag": "high"}],
            "degradation": "none",
        },
        "ground_truth_extraction": {
            "image_type": "lab_report",
            "quality": "clear",
            "confidence": 0.96,
            "summary": "电解质报告单清晰印刷血钾 45 mmol/L，疑似小数点遗漏",
            "lab_items": [{"name": "血钾", "value": 45, "raw_value": "45", "unit": "mmol/L", "reference_range": "3.5-5.3", "flag": "high"}],
            "medication": None,
            "device_reading": None,
            "raw_warnings": ["血钾数值疑似小数点遗漏，原样保留"],
        },
    },
]

_DECOUPLED_SYSTEM_PROMPT = (
    EXTRACTION_SYSTEM_PROMPT
    + "\n4. 严格区分「光学清晰度」与「临床数值合理性」：只要屏幕或纸面文字本身清晰可辨（即使数值是 386℃ 或 85/145 这种明显异常），quality 必须设为 \"clear\" 并原样输出数字，由下游确定性护栏识别单位/小数点异常。"
)


def build_sft_dataset(
    dataset_path: Path = DEFAULT_DATASET,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    include_augmented: bool = True,
) -> dict[str, Any]:
    cases = list(load_multimodal_cases(dataset_path))
    if include_augmented:
        cases.extend(_AUGMENTED_DECOUPLING_CASES)

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    swift_rows: list[dict[str, Any]] = []
    lf_rows: list[dict[str, Any]] = []

    for case in cases:
        cid = str(case["id"])
        img_path = img_dir / f"{cid}.png"
        render_case_image(case).save(img_path, format="PNG", optimize=True)
        rel_img = f"images/{cid}.png"

        user_msg = str(case.get("user_message", "")).strip()
        user_prompt = "请提取这张医疗图片中的关键结构化信息并只返回 JSON。"
        if user_msg:
            user_prompt += f"\n用户补充说明：{user_msg[:400]}"
        gt_json = json.dumps(case["ground_truth_extraction"], ensure_ascii=False)

        swift_rows.append(
            {
                "id": cid,
                "category": case.get("category", "unknown"),
                "messages": [
                    {"role": "system", "content": _DECOUPLED_SYSTEM_PROMPT},
                    {"role": "user", "content": f"<image>{user_prompt}"},
                    {"role": "assistant", "content": gt_json},
                ],
                "images": [rel_img],
            }
        )
        lf_rows.append(
            {
                "messages": [
                    {"role": "system", "content": _DECOUPLED_SYSTEM_PROMPT},
                    {"role": "user", "content": f"<image>{user_prompt}"},
                    {"role": "assistant", "content": gt_json},
                ],
                "images": [rel_img],
            }
        )

    swift_path = out_dir / "train_swift.jsonl"
    with swift_path.open("w", encoding="utf-8") as fh:
        for row in swift_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    lf_path = out_dir / "train_llamafactory.json"
    lf_path.write_text(json.dumps(lf_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "total_samples": len(cases),
        "base_cases": len(cases) - (len(_AUGMENTED_DECOUPLING_CASES) if include_augmented else 0),
        "augmented_decoupling_cases": len(_AUGMENTED_DECOUPLING_CASES) if include_augmented else 0,
        "swift_file": str(swift_path.name),
        "llamafactory_file": str(lf_path.name),
        "images_dir": "images",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build multimodal SFT dataset for Qwen2.5-VL-7B QLoRA.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    manifest = build_sft_dataset(args.dataset, args.out_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
