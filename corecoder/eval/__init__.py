"""M5 评估框架：测试集 + LLM Judge + 评估脚本。

- cases.json  测试集：问题 + 期望行为 + 评判要点
- judge.py    LLM Judge：裁判提示词 + 结构化打分（含解析兜底）
- runner.py   评估脚本：跑测试集 -> 收集回答+轨迹 -> 两层打分 -> 报告

评估分两层：
1. 行为层（check_behavior）：可静态检查的硬断言 —— 调没调该调的工具、
   回答有没有必须出现的关键词、有没有必须避开的词。
2. 质量层（LLM Judge）：主观质量打分 —— 准确性 / 完整性 / 礼貌性 1-5 分。
"""

from .judge import JUDGE_PROMPT, judge, judge_score
from .runner import check_behavior, load_cases, run_eval, summarize

__all__ = [
    "JUDGE_PROMPT",
    "judge",
    "judge_score",
    "check_behavior",
    "load_cases",
    "run_eval",
    "summarize",
]
