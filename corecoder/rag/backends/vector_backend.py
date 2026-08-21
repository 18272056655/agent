"""向量语义检索后端（M2.2）：余弦相似度。

与 keyword 的 2-gram 重叠不同，这里比较的是「语义」：
含义相近的文字即使字面完全不同，向量也很接近。
"""

import math


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """两个向量的余弦相似度，取值 [-1, 1]，越大越相似。

    空向量或维度不一致时返回 0.0（视为不相关）。
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
