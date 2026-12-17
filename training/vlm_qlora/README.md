# Qwen2.5-VL-7B 单卡 24G QLoRA 微调与 A/B 对比套件

本目录提供一套**零患者隐私、可一键复现**的医疗多模态结构化抽取微调套件，目标是在单张 24GB 显存 GPU（RTX 3090 / 4090，**RTX 4090 实测峰值显存 `23,176 MiB ≈ 22.6 GiB`**）上对 `Qwen2.5-VL-7B-Instruct` 进行 4-bit QLoRA 微调，并与 Base 模型及 `Qwen2.5-Omni-7B` 做可量化 A/B 对比。

## 为什么做这轮微调？
在 `evaluation/results/multimodal_qwen3_omni_flash_100.json` 的 100 例全量真实评测中，我们捕捉到 **1 例典型 Badcase（`mm_device_reading_015`）**：清晰印刷的 `386℃`（小数点丢失）体温计图被模型混标为 `quality="unreadable"`，导致护栏命中 `LOW_IMAGE_QUALITY` 而非 `UNIT_OR_VALUE_ANOMALY`。`build_sft_dataset.py` 专门补充了「**光学清晰度 vs 临床数值合理性解耦**」增强样本，教会模型保持 `quality="clear"` 并原样输出数字，把数值异常判定交给下游确定性护栏。

## 1. 生成微调数据集（本机 0 GPU 即可运行）

```bash
python training/vlm_qlora/build_sft_dataset.py --out-dir training/vlm_qlora/data
```

将生成：
- `images/`：106 张 Pillow 合成医疗图（100 例分层基线 + 6 例光学/数值解耦增强样本）
- `train_swift.jsonl`（`ms-swift` 格式）
- `train_llamafactory.json`（`LLaMA-Factory` ShareGPT 格式）

> 提示：`training/vlm_qlora/data/` 体积较大且可随时由脚本复现，默认不随 Git 分发（已加入 `.gitignore`）。

## 2. 启动单卡 24G 4-bit QLoRA 训练（需 Linux + 24G GPU）

```bash
# 实验室 RTX 4090 已验证兼容版本（建议独立 conda/venv 环境，勿覆盖共享环境）：
# torch 2.6.0+cu124, vllm 0.8.5, ms-swift 3.5.3, transformers 4.51.3,
# bitsandbytes 0.51.0, qwen-vl-utils==0.0.10, pyarrow==19.0.1
pip install ms-swift==3.5.3 bitsandbytes qwen-vl-utils==0.0.10 pyarrow==19.0.1

# 注意：ms-swift 3.5.3 按当前工作目录解析 train_swift.jsonl 中的相对图片路径，
# 请在 training/vlm_qlora/data/ 目录下运行，或将 --dataset / images 转为绝对路径。
bash training/vlm_qlora/train_qwen25_vl_7b_qlora.sh
```

如需合并权重或使用 vLLM 启动本地评测端点（Base 与 LoRA 同端口对比）：

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --port 8001 --max-model-len 4096 --enable-lora \
  --lora-modules qwen25-vl-med=output/qwen25-vl-7b-med-qlora/checkpoint-last
```

## 3. 跑 Base vs QLoRA vs Omni A/B 对比

```bash
# 评测 Base
python evaluation/multimodal_eval.py --mode live \
  --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-VL-7B-Instruct \
  --output evaluation/results/ab_base_100.json

# 评测 QLoRA
python evaluation/multimodal_eval.py --mode live \
  --base-url http://127.0.0.1:8001/v1 --model qwen25-vl-med \
  --output evaluation/results/ab_qlora_100.json

# 一键汇总为 Markdown 对比表
python training/vlm_qlora/compare_base_vs_qlora.py \
  "qwen3-vl-plus (30)=evaluation/results/multimodal_qwen3_vl_plus_30.json" \
  "qwen3-omni-flash (100)=evaluation/results/multimodal_qwen3_omni_flash_100.json"
```
