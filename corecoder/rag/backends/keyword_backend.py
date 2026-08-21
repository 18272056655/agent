"""中文关键词检索后端（M2）：2-gram 重叠打分，零依赖。

难点：中文没有空格分词，「退货政策是什么」无法按空格拆词。
解法：把 query 和 chunk 都切成「连续两个字符」的集合（bigram），
统计重叠——重叠越多越相关。本质上是最朴素的词袋模型。
"""


def to_bigrams(text: str) -> set:
    """把文本切成连续两个字符的集合（忽略空白）。"""
    compact = "".join(ch for ch in text if not ch.isspace())
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def overlap_rate(query: str, target: str) -> float:
    """query 的 2-gram 被 target 覆盖的比例，取值 0.0 ~ 1.0。

    例：query「退货政策」→ {退货, 货政, 政策}
        target「支持7天无理由退货政策」包含其中 3 个 → 得分 3/3 = 1.0
    """
    q = to_bigrams(query)
    if not q:
        return 0.0
    t = to_bigrams(target)
    return len(q & t) / len(q)


def score_chunk(query: str, chunk: dict) -> float:
    """对单个 chunk 打分：标题命中权重高于正文。

    标题通常更精准（如「七天无理由退货」），
    所以标题覆盖率乘以 1.5 加权。
    """
    title_score = overlap_rate(query, chunk.get("title", ""))
    content_score = overlap_rate(query, chunk.get("content", ""))
    return title_score * 1.5 + content_score
