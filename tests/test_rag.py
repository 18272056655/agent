"""Tests for the RAG module (M2)."""

from corecoder.rag.backends.keyword_backend import overlap_rate, score_chunk, to_bigrams
from corecoder.rag.chunker import chunk_markdown
from corecoder.rag.retriever import retrieve


# --- chunker ---

def test_chunk_markdown_splits_by_h2():
    text = (
        "# 政策\n"
        "导语：不属于任何 chunk。\n"
        "## 七天无理由退货\n"
        "支持 7 天内退货。\n"
        "## 退款流程\n"
        "1. 提交申请\n"
        "2. 审核退款\n"
    )
    chunks = chunk_markdown(text)
    assert len(chunks) == 2
    assert chunks[0]["title"] == "七天无理由退货"
    assert "支持 7 天内退货" in chunks[0]["content"]
    assert chunks[1]["title"] == "退款流程"
    assert "审核退款" in chunks[1]["content"]


def test_chunk_markdown_keeps_h3_inside():
    chunks = chunk_markdown("## 退货条件\n### 质量问题\n支持退换。\n")
    assert len(chunks) == 1
    assert "### 质量问题" in chunks[0]["content"]


def test_chunk_markdown_empty_text():
    assert chunk_markdown("") == []


# --- keyword backend ---

def test_to_bigrams_ignores_whitespace():
    assert to_bigrams("退货 政策") == to_bigrams("退货政策")


def test_overlap_rate_full_match():
    # 「退货政策」的三个 2-gram 都在 target 里
    assert overlap_rate("退货政策", "支持7天无理由退货政策") == 1.0


def test_overlap_rate_partial_match():
    assert 0.0 < overlap_rate("退货政策", "七天无理由退货") < 1.0


def test_overlap_rate_no_match():
    assert overlap_rate("退货政策", "今天天气很好") == 0.0


def test_score_chunk_title_weighed():
    chunk = {"title": "七天无理由退货", "content": "签收后 7 天内可退货"}
    # 标题命中权重更高：score > 仅正文命中
    assert score_chunk("退货", chunk) > overlap_rate("退货", chunk["content"])


# --- retriever ---

def test_retrieve_policy_hit():
    r = retrieve("退货政策是什么")
    assert "七天无理由退货" in r
    assert "来源" in r


def test_retrieve_delivery_hit():
    r = retrieve("运费怎么算")
    assert "运费" in r


def test_retrieve_faq_hit():
    r = retrieve("可以开发票吗")
    assert "发票" in r


def test_retrieve_top_k_limits():
    r = retrieve("退货", top_k=1)
    # 只返回一个片段（拼接文本里只有一个「来源」块）
    assert r.count("【来源") == 1


def test_retrieve_no_hit():
    r = retrieve("哗啦哗啦哗啦xyz")
    assert "未检索到" in r


# --- vector backend (M2.2) ---

def test_cosine_similarity():
    from corecoder.rag.backends.vector_backend import cosine_similarity

    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0])) < 1e-9
    assert cosine_similarity([], []) == 0.0
    # 维度不一致视为不相关
    assert cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0]) == 0.0


def test_retrieve_vector_backend_hit(monkeypatch):
    """预置向量索引 + mock embed，验证 vector 分支返回命中片段。"""
    import corecoder.rag.embedder as embedder_mod
    import corecoder.rag.retriever as retriever_mod

    retriever_mod.reset_cache()
    retriever_mod._vector_index = [
        (
            [1.0, 0.0],
            {"title": "七天无理由退货", "content": "支持7天退货", "source": "退换货政策"},
        )
    ]
    monkeypatch.setattr(embedder_mod, "embed", lambda text: [1.0, 0.0])
    r = retrieve("我想退钱", backend="vector", top_k=1)
    assert "七天无理由退货" in r
    assert "【来源" in r


def test_retrieve_vector_backend_no_hit(monkeypatch):
    """query 与所有 chunk 向量正交 → 低于阈值 → 未检索到。"""
    import corecoder.rag.embedder as embedder_mod
    import corecoder.rag.retriever as retriever_mod

    retriever_mod.reset_cache()
    retriever_mod._vector_index = [
        ([1.0, 0.0], {"title": "t", "content": "c", "source": "s"})
    ]
    monkeypatch.setattr(embedder_mod, "embed", lambda text: [0.0, 1.0])
    r = retrieve("完全无关内容", backend="vector")
    assert "未检索到" in r


def test_retrieve_backend_default_is_keyword():
    """不传 backend 时走 keyword（向后兼容，不要求 API key）。"""
    r = retrieve("退货政策是什么", top_k=1)
    assert "【来源" in r


# --- hybrid backend (M2.3) ---

def test_hybrid_rrf_fuses_and_dedups(monkeypatch):
    """双路排名经 RRF 融合：两路都命中的 chunk 分更高排最前，且不重复。"""
    import corecoder.rag.retriever as m

    def fake_kw(q, k):
        return [
            {"title": "A", "content": "a", "source": "s"},
            {"title": "B", "content": "b", "source": "s"},
        ]

    def fake_vec(q, k):
        return [
            {"title": "B", "content": "b", "source": "s"},  # B 在两路都命中
            {"title": "C", "content": "c", "source": "s"},
        ]

    monkeypatch.setattr(m, "_keyword_search", fake_kw)
    monkeypatch.setattr(m, "_vector_search", fake_vec)
    hits = m._hybrid_search("q", top_k=3)
    titles = [h["title"] for h in hits]
    # B: 1/61 + 1/61 ≈ 0.0328 > A: 1/61 > C: 1/62
    assert titles == ["B", "A", "C"]
    # 去重：B 只出现一次
    assert titles.count("B") == 1


def test_retrieve_hybrid_includes_vector_only_hit(monkeypatch):
    """keyword 不命中的内容，只要向量路命中就会被融合进结果。"""
    import corecoder.rag.embedder as embedder_mod
    import corecoder.rag.retriever as retriever_mod

    retriever_mod.reset_cache()
    # 纯标记 chunk：中文 2-gram 不会与 query 重叠 → keyword 不命中
    retriever_mod._vector_index = [
        ([1.0, 0.0], {"title": "XYZ", "content": "ABCDEFG", "source": "s"})
    ]
    monkeypatch.setattr(embedder_mod, "embed", lambda text: [1.0, 0.0])
    r = retrieve("人工客服几点上班", backend="hybrid", top_k=2)
    assert "XYZ" in r


def test_retrieve_hybrid_falls_back_to_keyword_when_vector_fails(monkeypatch):
    """向量路抛异常（如未配 key）时 hybrid 自动降级为纯关键词。"""
    import corecoder.rag.embedder as embedder_mod
    import corecoder.rag.retriever as retriever_mod

    retriever_mod.reset_cache()
    retriever_mod._vector_index = [
        ([1.0, 0.0], {"title": "XYZ", "content": "ABCDEFG", "source": "s"})
    ]

    def broken_embed(text):
        raise RuntimeError("缺少 SILICONFLOW_API_KEY")

    monkeypatch.setattr(embedder_mod, "embed", broken_embed)
    r = retrieve("退货政策是什么", backend="hybrid", top_k=2)
    assert "七天无理由退货" in r  # 关键词结果仍然返回


def test_retrieve_hybrid_no_hit():
    """两路都无命中时同样走「未检索到」分支。"""
    r = retrieve("哗啦哗啦哗啦xyz", backend="hybrid")
    assert "未检索到" in r
