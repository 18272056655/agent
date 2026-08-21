"""RAG 检索器（M2 + M2.2 + M2.3）。

加载 knowledge/ 下所有 md → 切片 → 打分排序取 top_k → 拼成带标题的文本返回。

三 backend：
- keyword（默认）：中文 2-gram 重叠打分，零依赖
- vector：BGE 语义向量 + 余弦相似度（需 SILICONFLOW_API_KEY）
- hybrid：双路同时检索 → RRF（1/(k+rank)）融合去重；
  向量路不可用时自动降级为纯关键词
"""

from pathlib import Path

from .backends.keyword_backend import score_chunk
from .backends.vector_backend import cosine_similarity
from .chunker import chunk_markdown

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"
VECTOR_THRESHOLD = 0.3  # 余弦相似度阈值，低于它视为不相关
RRF_K = 60  # RRF 平滑常数：score = 1 / (RRF_K + rank)，经典取值 60

_chunks_cache: list[dict] | None = None
# 向量索引缓存：[(chunk向量, chunk), ...]，chunk 向量只计算一次
_vector_index: list[tuple[list[float], dict]] | None = None


def _load_all_chunks() -> list[dict]:
    """加载并切片全部知识库文档（带缓存）。"""
    global _chunks_cache
    if _chunks_cache is None:
        chunks: list[dict] = []
        for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            for c in chunk_markdown(text):
                c["source"] = path.stem
                chunks.append(c)
        _chunks_cache = chunks
    return _chunks_cache


def _keyword_search(query: str, top_k: int) -> list[dict]:
    """2-gram 关键词检索（M2）。"""
    scored = [(score_chunk(query, c), c) for c in _load_all_chunks()]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for s, c in scored if s > 0][:top_k]


def _vector_search(query: str, top_k: int) -> list[dict]:
    """向量语义检索（M2.2）。

    首次调用：把全部 chunk 向量化（离线做一次，走索引缓存）；
    之后每次查询：只向量化 query，与缓存向量算余弦。
    """
    # 函数内导入：便于测试替换，且未配 key 时不拖累模块 import
    from .embedder import embed

    global _vector_index
    if _vector_index is None:
        _vector_index = [
            (embed(f"{c['title']}\n{c['content']}"), c) for c in _load_all_chunks()
        ]
    qv = embed(query)
    scored = [(cosine_similarity(qv, v), c) for v, c in _vector_index]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for s, c in scored if s > VECTOR_THRESHOLD][:top_k]


def _hybrid_search(query: str, top_k: int) -> list[dict]:
    """双路检索 + RRF 融合（M2.3）。

    关键词与向量各自排序后，用 Reciprocal Rank Fusion 合并：
    每路对同一 chunk 累加 1/(RRF_K + rank)，rank 从 1 开始，
    两路都命中的 chunk 分数叠加自然上浮，再按总分去重取 top_k。
    向量路抛异常（未配 key / 网络失败）时降级为纯关键词结果。
    """
    kw_hits = _keyword_search(query, top_k * 2)
    try:
        vec_hits = _vector_search(query, top_k * 2)
    except Exception:
        vec_hits = []
    if not vec_hits:
        return kw_hits[:top_k]
    if not kw_hits:
        return vec_hits[:top_k]

    fused: dict[tuple[str, str], tuple[float, dict]] = {}
    for hits in (kw_hits, vec_hits):
        for rank, chunk in enumerate(hits, start=1):
            key = (chunk.get("source", ""), chunk.get("title", ""))
            score, _ = fused.get(key, (0.0, chunk))
            fused[key] = (score + 1.0 / (RRF_K + rank), chunk)
    ranked = sorted(fused.values(), key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in ranked[:top_k]]


def _format_hits(query: str, hits: list[dict]) -> str:
    if not hits:
        return (
            f"知识库中未检索到与「{query}」相关的内容，"
            "请礼貌告知用户该问题暂未收录，并建议换一种问法或联系人工客服。"
        )
    blocks = [
        f"【来源：{c['source']}｜{c['title']}】\n{c['content']}" for c in hits
    ]
    return "\n\n".join(blocks)


def retrieve(query: str, top_k: int = 3, backend: str = "keyword") -> str:
    """检索知识库，返回 top_k 个相关片段的拼接文本。

    backend:
    - "keyword"（默认，零依赖）：中文 2-gram 关键词
    - "vector"（BGE 语义，需 SILICONFLOW_API_KEY）
    - "hybrid"：双路检索 → RRF（1/(k+rank)）融合去重，
      向量路不可用时自动降级为纯关键词。
    LLM 应基于返回内容回答，不要凭记忆编造政策。
    """
    if backend == "hybrid":
        hits = _hybrid_search(query, top_k)
    elif backend == "vector":
        hits = _vector_search(query, top_k)
    else:
        hits = _keyword_search(query, top_k)
    return _format_hits(query, hits)


def reset_cache() -> None:
    """清空 chunks / 向量索引缓存（配置变更或测试用）。"""
    global _chunks_cache, _vector_index
    _chunks_cache = None
    _vector_index = None
