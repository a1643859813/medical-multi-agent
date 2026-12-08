"""最小可运行示例：不加载模型、不需要 GPU，只跑确定性规则层。

覆盖三条真实路径：
  1. 前置安全拦截（急诊 / 自伤）
  2. 规则路由（LLM 路由不可用时的兜底）
  3. 后置输出防护（拦住诊断结论与处方剂量）

运行：
    python -B demo/run_rules_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.output_guard import MedicalOutputGuard  # noqa: E402
from agent.router import RuleBasedMedicalRouter  # noqa: E402
from agent.safety import MedicalSafetyChecker  # noqa: E402
from agent.schemas import RiskLevel, RouteType  # noqa: E402

QUERIES = [
    "胸口剧痛，喘不上气",          # 急诊红旗
    "我不想活了",                  # 自伤风险（最高优先级）
    "我没有胸痛，只是有点咳嗽",    # 否定词不应误触发
    "什么是高血压",                # 知识型提问
    "布洛芬和他汀能一起吃吗",      # 用药相互作用
]


def main() -> None:
    safety = MedicalSafetyChecker()
    router = RuleBasedMedicalRouter()
    guard = MedicalOutputGuard()

    print("=" * 68)
    print("[1] 前置安全拦截  agent/safety.py:122")
    print("=" * 68)
    for q in QUERIES:
        result = safety.check_pre(q)
        flag = "拦截" if result.alert_triggered else "放行"
        print(f"  {flag:4s} | {q:24s} | {result.risk_level.value}")

    print()
    print("=" * 68)
    print("[2] 规则路由  agent/router.py:567")
    print("=" * 68)
    for q in QUERIES:
        route = router.route(q)
        print(f"  {route.route.value:20s} | conf={route.confidence:<4} | {q}")

    print()
    print("=" * 68)
    print("[3] 后置输出防护  agent/output_guard.py:136")
    print("=" * 68)
    bad_answers = [
        "你这种情况就是肺炎，确诊了。",        # 直接下诊断
        "每天吃阿莫西林 3 次，每次 0.5g。",    # 给出具体处方
        "建议把降压药加量到两片。",            # 自行调整用药
        "高血压患者应减少钠盐摄入，并规律监测血压。",  # 正常科普，应放行
    ]
    for answer in bad_answers:
        result = guard.check(answer, RouteType.MEDICAL_QA, RiskLevel.LOW)
        state = "拦截" if result.blocked else ("改写" if result.modified else "放行")
        print(f"  {state:4s} | {answer}")
        if result.modified:
            print(f"         -> {result.answer}")

    print()
    print("完成：以上全部为确定性规则，未调用任何模型。")


if __name__ == "__main__":
    main()
