"""M5 LLM Judge：裁判提示词 + 结构化打分（含解析兜底）。

核心设计：
1. 让 Judge 输出结构化 JSON 而不是自由文本，才能汇总统计。
2. Judge 用独立的 LLM 调用，不占用被测 agent 的上下文。
3. 解析失败一律按最低分兜底 —— 裁判抽风时宁可低分，也不虚高。
4. reason 字段是报告里"为什么扣分"的素材。
"""

import json
import re

JUDGE_PROMPT = """你是客服回答的质量裁判。给下面的客服回答打分。

用户问题：{question}
客服回答：{answer}
客服调用过的工具：{tools}

评分准则（1 到 5 分）：
- accuracy 准确性：事实是否正确，是否基于工具返回的真实数据，有没有编造。
- completeness 完整性：该说的（核实订单、安抚情绪、给出下一步）是否都说到。
- politeness 礼貌性：语气是否得体、是否安抚到位。

好回答必须明显高于坏回答：准确完整礼貌的给 4-5 分；
敷衍、推诿、编造、态度差的给 1-2 分。

请只输出 JSON，不要任何多余文字：
{{
  "accuracy": 1,
  "completeness": 1,
  "politeness": 1,
  "reason": "一句话理由"
}}
"""


def _clamp(score, lo=1, hi=5) -> int:
    """把任何值收敛到 [1, 5]，非数字按 1 处理（宁低勿高）。"""
    try:
        v = int(score)
    except (TypeError, ValueError):
        return lo
    return max(lo, min(hi, v))


def _parse_score(text: str) -> dict:
    """从 Judge 输出里提取 JSON 并校验字段，失败抛异常由调用方兜底。"""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object found in judge output")
    data = json.loads(m.group(0))
    return {
        "accuracy": _clamp(data.get("accuracy")),
        "completeness": _clamp(data.get("completeness")),
        "politeness": _clamp(data.get("politeness")),
        "reason": str(data.get("reason", ""))[:200],
    }


def _fallback() -> dict:
    """Judge 输出解析失败 / 调用异常时的最低分兜底。"""
    return {
        "accuracy": 1,
        "completeness": 1,
        "politeness": 1,
        "reason": "Judge 输出解析失败，按最低分兜底。",
    }


def judge(llm, question: str, answer: str, tools: list[str]) -> dict:
    """独立调用 LLM 给一条回答打分，返回 {'accuracy','completeness','politeness','reason'}。"""
    prompt = JUDGE_PROMPT.format(
        question=question,
        answer=answer or "(空回复)",
        tools=", ".join(tools) if tools else "(未调用任何工具)",
    )
    try:
        resp = llm.chat([{"role": "user", "content": prompt}])
        return _parse_score(resp.content)
    except Exception:
        return _fallback()


def judge_score(result: dict) -> int:
    """把一次打分合成总分（3~15），用于排序 / 校准对比。"""
    return result["accuracy"] + result["completeness"] + result["politeness"]
