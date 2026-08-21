"""M5 评估脚本：跑测试集 -> 收集回答+轨迹 -> 两层打分 -> 汇总报告。

两层打分：
① 行为层（check_behavior）：可静态检查的硬断言 ——
   - expected_tools：该调的工具必须在轨迹里（"先查后答"）
   - forbidden_tools：不该调的工具出现在轨迹里即失败（如已发货订单不该调 apply_refund）
   - must_have：回答必须包含的关键词（"说到点子上"，匹配前先去空白归一化）
   - must_not：绝不能出现的词（防编造 / 防推诿，同样归一化后匹配）
② 质量层（LLM Judge）：准确性 / 完整性 / 礼貌性 1-5 分。

支持单轮与多轮：
- 单轮 case 用 "question" 字段；多轮 case 用 "conversation"（list[str]），
  依次喂给同一个 agent（保留多轮上下文），工具轨迹跨轮累计，
  answer 取最后一轮的回复。

两个关键点（对应 M4 的设计）：
- 每个案例用全新 agent（agent_factory()），隔离上下文，防止案例互相污染。
- on_tool 回调顺手捕获工具轨迹 —— 就是 M4 里特意透传给 handle/chat 的那个回调。
"""

import json
from pathlib import Path

from .judge import judge

CASES_PATH = Path(__file__).parent / "cases.json"


def load_cases(path=None) -> list[dict]:
    """加载测试集。默认读 eval/cases.json，也可以传自定义 JSON 路径。"""
    p = Path(path) if path else CASES_PATH
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# ① 行为层：可静态检查的硬断言
# ---------------------------------------------------------------------------
def _normalize(text: str) -> str:
    """归一化：去掉所有空白（半角/全角空格、制表符），用于关键词匹配。

    解决「7 天」vs「7天」这类数字单位间有空格导致的误判。
    """
    if not text:
        return ""
    return "".join(text.split())


def check_behavior(case: dict, answer: str, tools_used: list[str]) -> dict:
    """对照期望行为检查一条回答 + 工具轨迹。

    返回 {'ok': bool, 'missing_tools': [...], 'missing_terms': [...],
           'forbidden_terms': [...], 'unexpected_tools': [...]}
    - expected_tools：该调的工具必须在轨迹里（"先查后答"）
    - forbidden_tools：不该调的工具出现在轨迹里即失败（如已发货订单不该调 apply_refund）
    - must_have / must_not：关键词先归一化（去空白）再匹配，防「7 天」vs「7天」误判
    """
    missing_tools = [t for t in case.get("expected_tools", []) if t not in tools_used]
    unexpected = [t for t in case.get("forbidden_tools", []) if t in tools_used]
    ans = _normalize(answer)
    missing_terms = [t for t in case.get("must_have", []) if _normalize(t) not in ans]
    forbidden = [t for t in case.get("must_not", []) if _normalize(t) in ans]
    ok = not (missing_tools or missing_terms or forbidden or unexpected)
    return {
        "ok": ok,
        "missing_tools": missing_tools,
        "missing_terms": missing_terms,
        "forbidden_terms": forbidden,
        "unexpected_tools": unexpected,
    }


# ---------------------------------------------------------------------------
# 主流程：跑测试集
# ---------------------------------------------------------------------------
def run_eval(agent_factory, cases, judge_llm=None, on_report=None) -> dict:
    """跑完整评估。

    参数：
        agent_factory  可调用对象，每次调用返回一个全新 agent（隔离上下文）
        cases          测试集（list[dict]）
        judge_llm      可选：Judge 用 LLM 实例；不传则跳过质量层，只做行为层
        on_report      可选回调，每条案例评估完立即回调（用于流式输出）

    返回 summarize() 的汇总报告。
    """
    report = []
    for case in cases:
        agent = agent_factory()                # 每个案例全新 agent，防上下文串扰
        tools_used: list[str] = []
        # 多轮：conversation 逐条喂给同一 agent（保留上下文），轨迹跨轮累计；
        # 单轮：只有 question 一条
        turns = case.get("conversation") or [case["question"]]
        answer = ""
        for turn in turns:
            answer = agent.chat(
                turn,
                on_tool=lambda name, args: tools_used.append(name),  # 捕获工具轨迹
            )
        behavior = check_behavior(case, answer, tools_used)      # ① 行为层
        question = case.get("question") or " | ".join(case.get("conversation", []))
        quality = (
            judge(judge_llm, question, answer, tools_used)  # ② 质量层
            if judge_llm else {}
        )
        entry = {
            **case,
            "answer": answer,
            "tools": tools_used,
            "behavior": behavior,
            "quality": quality,
        }
        report.append(entry)
        if on_report:
            on_report(entry)
    return summarize(report)


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def summarize(report: list[dict]) -> dict:
    """把逐案例结果汇总成报告：通过率 + 分维度平均分 + 失败案例详情。"""
    n = len(report)
    passed = sum(1 for r in report if r["behavior"]["ok"])
    quality = [r["quality"] for r in report if r.get("quality")]

    def avg(key):
        return round(sum(q.get(key, 0) for q in quality) / len(quality), 2) if quality else None

    quality_summary = {}
    if quality:
        quality_summary = {k: avg(k) for k in ("accuracy", "completeness", "politeness")}
        quality_summary["total"] = round(
            (quality_summary["accuracy"] + quality_summary["completeness"]
             + quality_summary["politeness"]) / 3, 2,
        )

    failures = [
        {
            "id": r["id"],
            "intent": r["intent"],
            "question": r.get("question") or " | ".join(r.get("conversation", [])),
            "tools": r["tools"],
            "answer": r["answer"],
            "behavior": r["behavior"],
            "quality": r.get("quality", {}),
        }
        for r in report if not r["behavior"]["ok"]
    ]

    return {
        "total": n,
        "passed": passed,
        "failed": n - passed,
        "pass_rate": round(passed / n, 3) if n else 0.0,
        "quality": quality_summary,
        "failures": failures,
    }
