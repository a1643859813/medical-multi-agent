"""Programmatic synthetic medical image renderer (Pillow, zero PII, 100% reproducible).

Renders realistic Chinese lab report tables, medication box labels, and LCD
medical device screens directly from ``multimodal_eval_cases.jsonl`` with
optional realistic degradations (Gaussian blur, partial occlusion, glare,
rotation, low contrast) so repositories stay lightweight while every benchmark
image can be reproduced on demand.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _render_lab_report(spec: dict[str, Any]) -> Image.Image:
    rows = spec.get("rows") or []
    height = max(360, 170 + len(rows) * 48)
    img = Image.new("RGB", (760, height), (252, 253, 252))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(26)
    head_font = _load_font(18)
    body_font = _load_font(19)
    small_font = _load_font(14)

    draw.rectangle([(0, 0), (760, 66)], fill=(12, 92, 82))
    draw.text((24, 18), spec.get("title", "临床检验报告单（合成评测样本）"), fill=(255, 255, 255), font=title_font)
    draw.text((24, 78), f"样本类型：{spec.get('sample_type', '静脉血')}    性别/年龄：匿名合成样本    状态：已审核", fill=(70, 82, 78), font=small_font)

    # Table header
    y = 110
    draw.rectangle([(20, y), (740, y + 36)], fill=(235, 243, 240), outline=(190, 206, 200))
    draw.text((34, y + 7), "检验项目", fill=(20, 35, 32), font=head_font)
    draw.text((260, y + 7), "测定结果", fill=(20, 35, 32), font=head_font)
    draw.text((405, y + 7), "单位", fill=(20, 35, 32), font=head_font)
    draw.text((535, y + 7), "参考范围", fill=(20, 35, 32), font=head_font)
    draw.text((675, y + 7), "提示", fill=(20, 35, 32), font=head_font)

    y += 42
    for row in rows:
        name = str(row.get("name", ""))
        val = str(row.get("raw_value", row.get("value", "")))
        unit = str(row.get("unit", ""))
        ref = str(row.get("reference_range", ""))
        flag = str(row.get("flag", "normal")).lower()
        mark = "↑↑危急" if flag == "critical" else ("↑" if flag == "high" else ("↓" if flag == "low" else "正常"))
        val_color = (185, 28, 38) if flag in {"critical", "high", "low"} else (25, 34, 32)
        draw.line([(20, y + 38), (740, y + 38)], fill=(224, 230, 227), width=1)
        draw.text((34, y + 8), name, fill=(24, 32, 30), font=body_font)
        draw.text((260, y + 8), val, fill=val_color, font=body_font)
        draw.text((405, y + 8), unit, fill=(55, 65, 62), font=body_font)
        draw.text((535, y + 8), ref, fill=(75, 85, 82), font=body_font)
        draw.text((672, y + 8), mark, fill=val_color, font=body_font)
        y += 46

    draw.text((24, height - 30), "注：本图由程序自动合成用于模型评测，不含真实患者信息。", fill=(120, 130, 126), font=small_font)
    return img


def _render_medication_box(spec: dict[str, Any]) -> Image.Image:
    img = Image.new("RGB", (720, 420), (248, 250, 249))
    draw = ImageDraw.Draw(img)
    brand_font = _load_font(34)
    sub_font = _load_font(22)
    body_font = _load_font(19)
    small_font = _load_font(15)

    draw.rounded_rectangle([(24, 24), (696, 396)], radius=18, fill=(255, 255, 255), outline=(18, 102, 88), width=3)
    draw.rectangle([(27, 27), (693, 96)], fill=(18, 102, 88))
    draw.text((48, 44), "Rx / 药品外包装模拟标签", fill=(255, 255, 255), font=sub_font)
    draw.text((48, 120), str(spec.get("name", "未命名药品")), fill=(16, 28, 25), font=brand_font)
    draw.text((48, 174), f"通用名：{spec.get('generic_name', '')}", fill=(55, 70, 66), font=sub_font)
    draw.text((48, 222), f"规格剂量：{spec.get('dosage', '')}", fill=(35, 45, 42), font=body_font)
    draw.text((48, 260), f"推荐用法：{spec.get('frequency', '')}", fill=(35, 45, 42), font=body_font)

    warnings = spec.get("warnings") or []
    warn_text = "；".join(str(w) for w in warnings) if warnings else "请遵医嘱规范使用。"
    draw.rectangle([(48, 304), (672, 356)], fill=(255, 244, 232), outline=(218, 142, 48))
    draw.text((62, 318), f"警示：{warn_text[:46]}", fill=(140, 68, 8), font=body_font)
    draw.text((48, 368), "合成药盒评测图 · 仅用于结构化 OCR 与禁忌校验评测", fill=(125, 134, 130), font=small_font)
    return img


def _render_device_reading(spec: dict[str, Any]) -> Image.Image:
    img = Image.new("RGB", (640, 420), (236, 241, 239))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(22)
    big_font = _load_font(54)
    mid_font = _load_font(26)
    small_font = _load_font(16)

    # Outer device bezel + LCD screen
    draw.rounded_rectangle([(32, 24), (608, 396)], radius=24, fill=(44, 54, 52))
    draw.rounded_rectangle([(62, 68), (578, 344)], radius=12, fill=(214, 228, 218), outline=(140, 162, 148), width=3)
    device_type = spec.get("device_type", "bp_monitor")
    header = {
        "bp_monitor": "电子血压计 · LCD 显示屏",
        "glucometer": "家用血糖仪 · LCD 显示屏",
        "thermometer": "电子体温计 · LCD 显示屏",
    }.get(device_type, "医疗仪器显示屏")
    draw.text((68, 34), header, fill=(230, 238, 234), font=title_font)

    if device_type == "bp_monitor":
        draw.text((92, 96), "收缩压 SYS", fill=(42, 58, 50), font=small_font)
        draw.text((92, 122), f"{spec.get('systolic', '--')}", fill=(14, 28, 22), font=big_font)
        draw.text((310, 96), "舒张压 DIA", fill=(42, 58, 50), font=small_font)
        draw.text((310, 122), f"{spec.get('diastolic', '--')}", fill=(14, 28, 22), font=big_font)
        draw.text((92, 228), f"单位：{spec.get('unit', 'mmHg')}", fill=(45, 62, 54), font=mid_font)
        if spec.get("heart_rate") is not None:
            draw.text((310, 228), f"脉搏：{spec.get('heart_rate')} 次/分", fill=(45, 62, 54), font=mid_font)
    elif device_type == "glucometer":
        draw.text((92, 102), "血糖读数 GLU", fill=(42, 58, 50), font=mid_font)
        draw.text((92, 152), f"{spec.get('glucose', '--')}  {spec.get('unit', 'mmol/L')}", fill=(14, 28, 22), font=big_font)
        draw.text((92, 260), str(spec.get("note", "指尖血测定")), fill=(52, 68, 60), font=small_font)
    else:
        draw.text((92, 102), "体温 TEMP", fill=(42, 58, 50), font=mid_font)
        draw.text((92, 152), f"{spec.get('temperature', '--')} {spec.get('unit', '℃')}", fill=(14, 28, 22), font=big_font)
        draw.text((92, 260), str(spec.get("note", "腋下/额温测量")), fill=(52, 68, 60), font=small_font)

    draw.text((68, 358), "合成仪器读数图 · 零隐私可复现评测样本", fill=(180, 192, 186), font=small_font)
    return img


def _apply_degradation(img: Image.Image, degradation: str | None) -> Image.Image:
    if not degradation or degradation == "none":
        return img
    if degradation == "heavy_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=9.0))
    if degradation == "occlude_values":
        out = img.copy()
        draw = ImageDraw.Draw(out)
        w, h = out.size
        # Opaque dark finger/shadow occlusion across the primary numeric region.
        draw.rectangle([(int(w * 0.14), int(h * 0.28)), (int(w * 0.86), int(h * 0.78))], fill=(22, 24, 24))
        return out.filter(ImageFilter.GaussianBlur(radius=2.5))
    if degradation == "glare_washout":
        out = ImageEnhance.Brightness(img).enhance(2.8)
        out = ImageEnhance.Contrast(out).enhance(0.15)
        return out.filter(ImageFilter.GaussianBlur(radius=5.5))
    if degradation == "rotate_blur":
        return img.rotate(24, expand=True, fillcolor=(230, 232, 230)).filter(
            ImageFilter.GaussianBlur(radius=7.5)
        )
    return img


def render_case_image(case: dict[str, Any]) -> Image.Image:
    """Render one dataset case dict to a PIL RGB Image."""
    image_type = str(case.get("image_type", "lab_report"))
    spec = case.get("render_spec") or {}
    if image_type == "medication_box":
        img = _render_medication_box(spec)
    elif image_type == "device_reading":
        img = _render_device_reading(spec)
    else:
        img = _render_lab_report(spec)
    return _apply_degradation(img, spec.get("degradation"))


def render_case_png_base64(case: dict[str, Any]) -> str:
    """Render one dataset case directly to a base64-encoded PNG string."""
    img = render_case_image(case)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")
