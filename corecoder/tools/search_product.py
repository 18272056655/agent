"""电商客服工具：按关键词搜索商品。"""

from .base import Tool
from .registry import register
from ..data_store import load_products


@register
class SearchProductTool(Tool):
    name = "search_product"
    description = "按关键词搜索在售商品（匹配商品名称与分类），返回商品列表"
    parameters = {
        "type": "object",
        "properties": {
            "keyword": {"type": "string", "description": "搜索关键词，如'耳机'或'数码'"},
        },
        "required": ["keyword"],
    }

    def execute(self, keyword: str) -> str:
        kw = keyword.strip().lower()
        if not kw:
            return "请输入搜索关键词"
        hits = [
            p
            for p in load_products()
            if kw in p["name"].lower() or kw in p["category"].lower()
        ]
        if not hits:
            return f"没有找到与「{keyword}」相关的商品，换个关键词试试？"
        lines = [f"为您找到 {len(hits)} 件相关商品："]
        for p in hits:
            lines.append(
                f"- {p['name']}（{p['category']}）¥{p['price']}，"
                f"库存 {p['stock']} 件，{p['description']}"
            )
        lines.append("如需了解详情或下单，请告诉我商品名称。")
        return "\n".join(lines)
