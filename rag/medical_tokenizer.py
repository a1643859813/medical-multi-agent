"""Medical-domain Chinese + English + numeric/unit tokenizer for sparse BM25 retrieval.

Zero external dependencies: combines a curated medical term/drug lexicon with
regex extraction for English clinical acronyms (LDL-C, HBV DNA, DILI, RUCAM,
HbA1c, eGFR, ICD-10), numeric+unit pairs (140/90mmHg, 6.1mmol/L, 5mg/d), and
Chinese character bigrams for out-of-vocabulary clinical phrases.
"""

from __future__ import annotations

import re

# Numeric + medical unit compounds (e.g., 140/90mmHg, 6.1mmol/L, 5mg/d, 7.0%, 38.5℃)
_NUM_UNIT_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\s*"
    r"(?:mmhg|mmol/l|mg/dl|mg/d|mg/kg|ug/l|μg/l|μmol/l|umol/l|iu/ml|u/l|ml/min|g/l|g/d|kg/m2|mg|ug|μg|ml|kg|cm|mm|g|%|℃|°c)(?![A-Za-z0-9])"
)

# Multi-word clinical acronyms (e.g., HBV DNA, HCV RNA, NYHA III)
_MULTI_ACRONYM_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:hbv\s+dna|hcv\s+rna|hbsag|hbeag|nyha\s+[iv]+|child[\s-]pugh|wagner\s*\d)(?![A-Za-z0-9])"
)

# English words, clinical acronyms, hyphenated codes (LDL-C, ICD-10, GLP-1RA, SGLT2i)
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-/+_.]{0,31}|[0-9]+(?:\.[0-9]+)?")

# Contiguous CJK spans
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")

# Stopwords filtered from standalone CJK tokens/bigrams
_STOPWORDS: frozenset[str] = frozenset({
    "的", "了", "吗", "呢", "啊", "吧", "呀", "是", "在", "有", "和", "与", "或",
    "及", "等", "对", "于", "把", "被", "从", "向", "到", "为", "以", "之", "中",
    "上", "下", "这", "那", "其", "什么", "如何", "怎么", "怎样", "哪些", "为什么",
    "可以", "能否", "是否", "应该", "需要", "一般", "通常", "相关", "内容", "问题",
    "包括", "代表", "意义", "作用", "目的", "说明", "使用", "进行", "考虑", "同时",
})

# High-value single CJK medical characters preserved when appearing alone
_MEDICAL_SINGLE_CHARS: frozenset[str] = frozenset({
    "钠", "钾", "钙", "铁", "碘", "锌", "磷", "镁",
    "糖", "盐", "脂", "酸", "碱", "水", "酒", "烟",
    "肝", "肾", "肺", "心", "脑", "胃", "肠", "脾", "胰", "胆", "骨", "血", "尿", "痰",
    "孕", "产", "童", "老", "痛", "热", "咳", "喘", "晕", "肿", "痒", "疹",
})

# Curated medical lexicon (diseases, drugs, exams, clinical concepts)
MEDICAL_LEXICON: tuple[str, ...] = tuple(
    sorted(
        {
            # Cardiovascular & metabolic
            "高血压", "原发性高血压", "继发性高血压", "血压", "收缩压", "舒张压",
            "脑卒中", "缺血性脑卒中", "出血性脑卒中", "二级预防", "一级预防", "康复评定",
            "血脂异常", "血脂", "危险分层", "低密度脂蛋白胆固醇", "高密度脂蛋白胆固醇",
            "甘油三酯", "总胆固醇", "动脉粥样硬化", "冠心病", "急性冠脉综合征", "心房颤动",
            "抗栓治疗", "抗凝治疗", "心力衰竭", "糖尿病", "2型糖尿病", "1型糖尿病",
            "糖尿病足", "糖尿病肾脏病", "糖化血红蛋白", "空腹血糖", "餐后血糖", "低血糖",
            "高尿酸血症", "痛风", "肥胖症", "骨质疏松症", "骨质疏松", "破骨细胞",
            # Respiratory & infectious
            "流感", "流行性感冒", "抗病毒治疗", "药物预防", "肺炎支原体肺炎", "肺炎支原体",
            "支原体肺炎", "慢性阻塞性肺疾病", "慢阻肺", "支气管哮喘", "哮喘", "气流受限",
            "慢性乙型肝炎", "乙型肝炎", "乙肝", "丙型肝炎", "丙肝", "病毒性肝炎", "肝硬化",
            "药物性肝损伤", "肝损伤", "适应证", "禁忌证", "绝对禁忌证",
            # Renal & others
            "慢性肾脏病", "肾功能", "蛋白尿", "肌酐", "尿酸", "转氨酶",
            "新生儿", "家庭访视", "孕产妇", "妊娠期", "哺乳期", "老年人", "儿童",
            # Drugs & classes
            "奥司他韦", "玛巴洛沙韦", "阿司匹林", "氯吡格雷", "替格瑞洛", "华法林",
            "利伐沙班", "达比加群", "氨氯地平", "硝苯地平", "缬沙坦", "厄贝沙坦",
            "氯沙坦", "依那普利", "培哚普利", "美托洛尔", "氢氯噻嗪", "吲达帕胺",
            "阿托伐他汀", "瑞舒伐他汀", "依折麦布", "二甲双胍", "格列美脲", "阿卡波糖",
            "达格列净", "恩格列净", "司美格鲁肽", "胰岛素", "大环内酯类", "大环内酯",
            "阿奇霉素", "红霉素", "头孢", "青霉素", "阿莫西林", "左氧氟沙星",
            "布洛芬", "对乙酰氨基酚", "塞来昔布", "奥美拉唑", "雷贝拉唑",
            "恩替卡韦", "替诺福韦", "别嘌醇", "非布司他", "苯溴马隆", "秋水仙碱",
            "左甲状腺素", "布地奈德", "沙丁胺醇", "碳酸钙", "维生素D", "叶酸",
            # Clinical management & nutrition
            "生活方式干预", "食养指南", "膳食纤维", "碳水化合物", "蛋白质", "钠摄入",
            "能量摄入", "低盐饮食", "戒烟限酒", "规律运动", "体重管理", "足部筛查",
            "高危人群", "重症", "因果关系", "分级诊疗", "不良反应", "药物相互作用",
            "用法用量", "停药", "过敏", "过敏史", "青霉素过敏", "头孢过敏",
            "危险因素", "诊断标准", "临床指南", "专家共识", "诊疗规范", "分级", "评分",
        },
        key=len,
        reverse=True,
    )
)

_LEXICON_SET: frozenset[str] = frozenset(MEDICAL_LEXICON)
_MAX_LEXICON_LEN: int = max((len(w) for w in MEDICAL_LEXICON), default=6)


def _segment_cjk_span(span: str) -> list[str]:
    """Forward max-match against medical lexicon + overlapping CJK bigrams."""
    tokens: list[str] = []
    n = len(span)
    i = 0
    matched_lexicon: list[str] = []
    while i < n:
        hit = None
        max_len = min(_MAX_LEXICON_LEN, n - i)
        for length in range(max_len, 1, -1):
            cand = span[i : i + length]
            if cand in _LEXICON_SET:
                hit = cand
                break
        if hit is not None:
            matched_lexicon.append(hit)
            i += len(hit)
        else:
            ch = span[i]
            if ch in _MEDICAL_SINGLE_CHARS:
                tokens.append(ch)
            i += 1

    # Add matched medical terms (and emit sub-bigrams for long >=4 char compounds)
    for term in matched_lexicon:
        tokens.append(term)
        if len(term) >= 4:
            for k in range(len(term) - 1):
                bg = term[k : k + 2]
                if bg not in _STOPWORDS:
                    tokens.append(bg)

    # Also add overlapping CJK bigrams over the full span for OOV recall
    if n == 1:
        if span in _MEDICAL_SINGLE_CHARS:
            tokens.append(span)
    else:
        for k in range(n - 1):
            bg = span[k : k + 2]
            if bg not in _STOPWORDS:
                tokens.append(bg)
    return tokens


def tokenize_medical(text: str) -> list[str]:
    """Tokenize Chinese/English medical text while preserving acronyms & numeric units."""
    if not isinstance(text, str) or not text.strip():
        return []

    tokens: list[str] = []

    # 1. Preserve numeric + unit compounds (normalized without internal spaces)
    for m in _NUM_UNIT_RE.finditer(text):
        compact = re.sub(r"\s+", "", m.group(0)).lower()
        tokens.append(compact)

    # 2. Preserve multi-word clinical acronyms (e.g., "HBV DNA" -> "hbv_dna")
    for m in _MULTI_ACRONYM_RE.finditer(text):
        norm = re.sub(r"[\s\-]+", "_", m.group(0).strip().lower())
        tokens.append(norm)

    # 3. Extract ASCII tokens (acronyms, drug codes, numbers, hyphenated terms)
    for m in _ASCII_TOKEN_RE.finditer(text):
        tok = m.group(0).strip("._/+-").lower()
        if not tok:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.append(tok)
        # Also split hyphen/slash compounds (e.g., ldl-c -> ldl, icd-10 -> icd, 10)
        if "-" in tok or "/" in tok:
            for part in re.split(r"[-/]", tok):
                if len(part) >= 2:
                    tokens.append(part)

    # 4. Segment CJK spans with medical lexicon + character bigrams
    for m in _CJK_SPAN_RE.finditer(text):
        tokens.extend(_segment_cjk_span(m.group(0)))

    return tokens
