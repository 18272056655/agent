"""MCP Server（P1-6）：把 query_order 等核心电商客服工具发布成标准 MCP Server。

外部任意 MCP Client（Claude Desktop / Cursor / IDE / 自研 client）可通过
`tools/list` 发现工具、`tools/call` 调用它们，复用 tools/registry 的
@register 注册表（单一事实源），薄封装只做参数透传。

运行（默认 stdio 传输，MCP 标准接入方式）：

    python -m corecoder.mcp_server
    python -m corecoder.mcp_server --transport sse   # fastmcp>=0.2
    python -m corecoder.mcp_server --transport http  # fastmcp>=0.4

依赖未装时：pip install "corecoder[mcp]"（即 fastmcp）。
"""

import argparse

from .tools import get_tool_class

try:
    from fastmcp import FastMCP
except ImportError:  # pragma: no cover
    raise ImportError(
        "MCP Server 需要 fastmcp：pip install \"corecoder[mcp]\" 或 pip install fastmcp"
    ) from None

mcp = FastMCP("ecom-customer-service", instructions="电商客服业务工具：订单、物流、退款、商品、政策、记忆、工单")

# 暴露到 MCP 的核心工具名（与 ECOM_TOOL_NAMES 一致，保持单一事实源）
CORE_TOOL_NAMES = [
    "query_order", "track_logistics", "apply_refund", "search_product",
    "rag_search", "memory_lookup", "save_memory", "create_ticket",
]


def _run(name: str, **kwargs) -> str:
    """从注册表实例化工具并执行（每次新建实例，行为与 Agent 内一致）。"""
    return get_tool_class(name)().execute(**kwargs)


@mcp.tool()
def query_order(order_id: str) -> str:
    """根据订单号查询订单详情（状态、金额、商品、收货人、物流单号）"""
    return _run("query_order", order_id=order_id)


@mcp.tool()
def track_logistics(tracking_no: str) -> str:
    """根据物流单号查询物流轨迹（承运商、最新状态、时间线）"""
    return _run("track_logistics", tracking_no=tracking_no)


@mcp.tool()
def apply_refund(order_id: str, reason: str = "") -> str:
    """为订单提交退款申请（仅支持可退订单，1-3 个工作日原路退回）"""
    return _run("apply_refund", order_id=order_id, reason=reason)


@mcp.tool()
def search_product(keyword: str) -> str:
    """按关键词搜索在售商品（匹配名称与分类），返回商品列表"""
    return _run("search_product", keyword=keyword)


@mcp.tool()
def rag_search(query: str) -> str:
    """检索退换货政策、配送说明、FAQ 等知识库，回答知识型问题"""
    return _run("rag_search", query=query)


@mcp.tool()
def memory_lookup(user: str) -> str:
    """查询某用户长期记忆（历史订单、偏好、投诉、联系方式），用于跨会话记住用户"""
    return _run("memory_lookup", user=user)


@mcp.tool()
def save_memory(user: str, fact: str) -> str:
    """把用户重要事实保存到长期记忆（偏好、投诉、退货退款、联系方式），一条事实一句话"""
    return _run("save_memory", user=user, fact=fact)


@mcp.tool()
def create_ticket(user: str, summary: str, request: str) -> str:
    """无法当场解决用户诉求时创建工单转人工跟进（未知用户写「未知」）"""
    return _run("create_ticket", user=user, summary=summary, request=request)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CoreCoder 电商客服 MCP Server")
    parser.add_argument("--transport", choices=("stdio", "sse", "http"), default="stdio")
    args = parser.parse_args(argv)
    if args.transport == "stdio":
        mcp.run()  # 全版本兼容
    else:
        mcp.run(transport=args.transport)  # fastmcp>=0.2 支持 sse；>=0.4 支持 http


if __name__ == "__main__":
    main()
