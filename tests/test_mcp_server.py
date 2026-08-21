"""MCP Server 测试（P1-6）：fastmcp 未安装时整组跳过。"""

import asyncio

import pytest

fastmcp = pytest.importorskip("fastmcp")  # noqa: F841

from corecoder import mcp_server  # noqa: E402
from corecoder.memory_store import MemoryStore  # noqa: E402


def _extract_text(result) -> str:
    """兼容不同 fastmcp 版本 call_tool 的返回形态：
    旧版返回 (content, is_error) 元组，新版返回 CallToolResult 对象。
    """
    if isinstance(result, tuple):
        content = result[0]
        if isinstance(content, str):
            return content
        return "".join(getattr(c, "text", str(c)) for c in content)
    content = getattr(result, "content", None) or []
    return "".join(getattr(c, "text", str(c)) for c in content)


def test_core_tools_are_exposed():
    """8 个核心工具全部被声明暴露。"""
    assert mcp_server.CORE_TOOL_NAMES == [
        "query_order", "track_logistics", "apply_refund", "search_product",
        "rag_search", "memory_lookup", "save_memory", "create_ticket",
    ]


def test_call_query_order_through_mcp():
    """通过 MCP 协议层调用 query_order，返回真实订单数据。"""
    result = asyncio.run(
        mcp_server.mcp.call_tool("query_order", {"order_id": "ORD20260815001"})
    )
    text = _extract_text(result)
    assert "ORD20260815001" in text
    assert "订单" in text


def test_call_search_product_through_mcp():
    result = asyncio.run(
        mcp_server.mcp.call_tool("search_product", {"keyword": "耳机"})
    )
    text = _extract_text(result)
    assert "商品" in text


def test_call_save_memory_through_mcp(tmp_path, monkeypatch):
    """写类工具也可通过 MCP 调用（落盘到隔离目录，不污染真实数据）。"""
    from corecoder import ticket_store as ts
    from corecoder.tools import memory_lookup as ml
    from corecoder.tools import save_memory as sm

    mem_dir = tmp_path / "memory"
    # 工具构造时默认 MemoryStore() → 指向隔离目录
    monkeypatch.setattr(sm, "MemoryStore", lambda: MemoryStore(mem_dir))
    monkeypatch.setattr(ml, "MemoryStore", lambda: MemoryStore(mem_dir))

    result = asyncio.run(
        mcp_server.mcp.call_tool("save_memory", {"user": "李四", "fact": "MCP 测试事实"})
    )
    text = _extract_text(result)
    assert "已保存" in text
    assert MemoryStore(mem_dir).lookup("李四")["facts"] == ["MCP 测试事实"]
