"""从开源 ICD-10 中文三码表构建本项目可加载的 CSV 子集。

数据来源：https://github.com/chaseliu/ICD-10-CN （MIT License）
上游说明：ICD-10 中文版疾病编码表，三码级条目（A00–T98）。

本脚本只做格式转换与章节标注，不新增、不改写、不补造任何编码或名称：
  1. 剥离剑号 `+` / 星号 `*` 标记，仅保留主编码
  2. 按 ICD-10 标准章节补 category（章节划分是公开的分类结构，非逐条编造）
  3. parent_code / aliases / description 一律留空
     —— description 参与模糊匹配，若填入来源文本会污染检索结果

用法：
    python -B data/icd10/build_subset.py <源文件.tsv> <输出.csv>
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

# ICD-10 标准章节。区间按编码数字划分，公开分类结构。
CHAPTERS: tuple[tuple[str, int, int, str], ...] = (
    ("A", 0, 99, "某些传染病和寄生虫病"),
    ("B", 0, 99, "某些传染病和寄生虫病"),
    ("C", 0, 97, "肿瘤"),
    ("D", 0, 48, "肿瘤"),
    ("D", 50, 89, "血液及造血器官疾病和某些涉及免疫机制的疾患"),
    ("E", 0, 90, "内分泌、营养和代谢疾病"),
    ("F", 0, 99, "精神和行为障碍"),
    ("G", 0, 99, "神经系统疾病"),
    ("H", 0, 59, "眼和附器疾病"),
    ("H", 60, 95, "耳和乳突疾病"),
    ("I", 0, 99, "循环系统疾病"),
    ("J", 0, 99, "呼吸系统疾病"),
    ("K", 0, 93, "消化系统疾病"),
    ("L", 0, 99, "皮肤和皮下组织疾病"),
    ("M", 0, 99, "肌肉骨骼系统和结缔组织疾病"),
    ("N", 0, 99, "泌尿生殖系统疾病"),
    ("O", 0, 99, "妊娠、分娩和产褥期"),
    ("P", 0, 96, "起源于围生期的某些情况"),
    ("Q", 0, 99, "先天性畸形、变形和染色体异常"),
    ("R", 0, 99, "症状、体征和临床与实验室异常所见，不可归类在他处者"),
    ("S", 0, 99, "损伤、中毒和外因的某些其他后果"),
    ("T", 0, 98, "损伤、中毒和外因的某些其他后果"),
    ("V", 1, 99, "疾病和死亡的外因"),
    ("W", 0, 99, "疾病和死亡的外因"),
    ("X", 0, 99, "疾病和死亡的外因"),
    ("Y", 0, 98, "疾病和死亡的外因"),
    ("Z", 0, 99, "影响健康状态和与保健机构接触的因素"),
    ("U", 0, 99, "特殊用途编码"),
)

CODE_RE = re.compile(r"^[A-Z]\d{2}$")

# 名称里的 [..] 与 (..) 是数据源自带的同义标注（如「急性鼻咽炎[感冒]」），
# 抽取为别名属于信息还原，不是新增知识。
#
# 两类括号语义不同，处理方式必须分开：
#   [感冒]            —— 独立同义词，直接作为别名
#   (原发性)高血压    —— 对前一个修饰词的替换，必须拼成完整词再作为别名，
#                        否则会抽出「原发性」这种半截词，污染 keyword 匹配
_SQUARE = re.compile(r"\[([^\[\]]{1,30})\]")
_ROUND = re.compile(r"[\(（]([^()（）]{1,30})[\)）]")


def _split_multi(value: str) -> list[str]:
    return [p.strip() for p in re.split(r"[、,，;；/]", value) if p.strip()]


def aliases_of(name: str) -> tuple[str, ...]:
    """提取名称中括号内的同义标注，去重并剔除与主名相同的项。"""
    found: list[str] = []

    for match in _SQUARE.finditer(name):
        found.extend(_split_multi(match.group(1)))

    for match in _ROUND.finditer(name):
        for part in _split_multi(match.group(1)):
            replaced = (name[: match.start()] + part + name[match.end() :]).strip()
            replaced = _ROUND.sub("", replaced)
            if replaced:
                found.append(replaced)

    # 去掉括号后的完整写法也常被用户直接使用
    stripped = _ROUND.sub("", _SQUARE.sub("", name)).strip()
    if stripped and stripped != name:
        found.append(stripped)

    unique: list[str] = []
    for item in found:
        item = item.strip()
        if item and item != name and item not in unique:
            unique.append(item)
    return tuple(unique)


def chapter_of(code: str) -> str:
    letter = code[0]
    number = int(code[1:3])
    for ch_letter, low, high, name in CHAPTERS:
        if ch_letter == letter and low <= number <= high:
            return name
    return ""


def normalise(code: str) -> str:
    """去掉剑号/星号与分隔符，统一大写。"""
    return re.sub(r"[^A-Z0-9]", "", code.upper())


def main(src: Path, dst: Path) -> None:
    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames or "code" not in reader.fieldnames:
            raise SystemExit(f"源文件表头不符: {reader.fieldnames}")
        rows = list(reader)

    out: list[dict[str, str]] = []
    seen: set[str] = set()
    dropped_marks = 0
    duplicates = 0
    malformed: list[str] = []

    for row in rows:
        raw_code = (row.get("code") or "").strip()
        name = (row.get("disease") or row.get("name") or "").strip()
        if not raw_code or not name:
            continue
        if "+" in raw_code or "*" in raw_code:
            dropped_marks += 1
        code = normalise(raw_code)
        if not CODE_RE.match(code):
            malformed.append(raw_code)
            continue
        if code in seen:
            duplicates += 1
            continue
        seen.add(code)
        out.append({
            "code": code,
            "name": name,
            "category": chapter_of(code),
            "parent_code": "",
            "aliases": "|".join(aliases_of(name)),
            "description": "",
        })

    out.sort(key=lambda r: r["code"])

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["code", "name", "category", "parent_code", "aliases", "description"],
        )
        writer.writeheader()
        writer.writerows(out)

    print(f"源条目      : {len(rows)}")
    print(f"输出条目    : {len(out)}")
    print(f"剥离剑号/星号: {dropped_marks}")
    print(f"重复丢弃    : {duplicates}")
    print(f"格式异常丢弃: {len(malformed)}" + (f" -> {malformed[:5]}" if malformed else ""))
    missing_cat = sum(1 for r in out if not r["category"])
    print(f"未匹配章节  : {missing_cat}")
    print(f"输出        : {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
