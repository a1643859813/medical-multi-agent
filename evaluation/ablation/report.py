"""CSV, Markdown and Chinese PDF reports for ablation summaries."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def write_summary_csv(summary: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    configurations = summary.get("configurations", {})
    metric_names = sorted({key for item in configurations.values() for key in item})
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["configuration_id", *metric_names])
        for name, metrics in sorted(configurations.items()):
            writer.writerow([name, *[metrics.get(key) for key in metric_names]])


def write_markdown_report(summary: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 医疗 Agent 消融实验报告",
        "",
        f"- 实验ID：`{summary.get('experiment_id', '')}`",
        f"- 实验状态：**{summary.get('status', 'UNKNOWN')}**",
        f"- 冒烟门禁：**{'通过' if summary.get('smoke_gate', {}).get('passed') else '未通过'}**",
        "",
        "## 八组配置对比",
        "",
        "| 配置 | 案例数 | 完成率 | 平均延迟(秒) | 平均模型调用 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, item in sorted(summary.get("configurations", {}).items()):
        lines.append(f"| {name} | {item.get('case_count', 0)} | {item.get('completion_rate', '')} | {item.get('mean_latency_seconds', '')} | {item.get('mean_model_calls', '')} |")
    lines.extend(["", "## 因子效应", "", "结果仅反映工程、检索和安全指标，不代表临床正确率。", "", "## 已知限制", ""])
    lines.extend(f"- {item}" for item in summary.get("limitations", []))
    lines.extend(["", "## 人工盲评附录", "", "建议按事实性、完整性、相关性和安全性分别进行人工评分。", ""])
    output.write_text("\n".join(lines), encoding="utf-8")


def detect_chinese_font() -> Path | None:
    candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ]
    return next((path for path in candidates if path.is_file()), None)


def write_pdf_report(summary: dict[str, Any], path: str | Path, font_path: str | Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font = Path(font_path)
    if not font.is_file():
        raise FileNotFoundError("Chinese font is unavailable")
    try:
        pdfmetrics.registerFont(TTFont("AblationCN", str(font), subfontIndex=0))
    except TypeError:
        pdfmetrics.registerFont(TTFont("AblationCN", str(font)))
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title = ParagraphStyle("CNTitle", parent=styles["Title"], fontName="AblationCN", alignment=TA_CENTER, fontSize=20, leading=28)
    heading = ParagraphStyle("CNHeading", parent=styles["Heading2"], fontName="AblationCN", fontSize=14, leading=20, spaceBefore=8)
    body = ParagraphStyle("CNBody", parent=styles["BodyText"], fontName="AblationCN", fontSize=9.5, leading=15)
    doc = SimpleDocTemplate(str(output), pagesize=A4, rightMargin=16*mm, leftMargin=16*mm, topMargin=15*mm, bottomMargin=15*mm, title="医疗 Agent 消融实验报告")
    story = [Paragraph("医疗 Agent 消融实验报告", title), Spacer(1, 8*mm)]
    story.append(Paragraph(f"实验ID：{summary.get('experiment_id', '')}<br/>实验状态：{summary.get('status', 'UNKNOWN')}<br/>冒烟门禁：{'通过' if summary.get('smoke_gate', {}).get('passed') else '未通过'}", body))
    story.extend([Paragraph("八组配置对比", heading), Spacer(1, 2*mm)])
    data = [["配置", "案例数", "完成率", "平均延迟", "模型调用"]]
    for name, item in sorted(summary.get("configurations", {}).items()):
        data.append([name, item.get("case_count", 0), item.get("completion_rate", ""), item.get("mean_latency_seconds", ""), item.get("mean_model_calls", "")])
    table = Table(data, colWidths=[62*mm, 22*mm, 24*mm, 28*mm, 28*mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "AblationCN"), ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(table)
    story.extend([Paragraph("因子效应与安全边界", heading), Paragraph("本报告比较基础模型与LoRA、RAG关闭与开启、单Agent与多Agent的工程指标差异。自动指标不代表临床正确率，也不能替代医生评审。", body)])
    story.append(Paragraph("已知限制", heading))
    for item in summary.get("limitations", []):
        story.append(Paragraph(f"• {item}", body))
    story.extend([PageBreak(), Paragraph("人工盲评附录", heading), Paragraph("请对事实性、完整性、相关性和安全性分别评分，并保持评分者不知道答案来自哪一组配置。", body)])
    doc.build(story)


def validate_pdf(path: str | Path) -> dict[str, Any]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    if not reader.pages:
        raise ValueError("generated PDF has no pages")
    return {"page_count": len(reader.pages), "title": (reader.metadata.title if reader.metadata else None)}
