"""电商客服工具：查询订单详情。"""

from .base import Tool
from .registry import register
from ..data_store import load_orders


@register
class QueryOrderTool(Tool):
    name = "query_order"
    description = "根据订单号查询订单详情（状态、金额、商品、收货人、物流单号）"
    parameters = {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "订单号，如 ORD20260815001"},
        },
        "required": ["order_id"],
    }

    def execute(self, order_id: str) -> str:
        order = load_orders().get(order_id.strip())
        if not order:
            return f"未找到订单 {order_id}，请核对订单号后重试"
        lines = [
            f"订单 {order['order_id']} 详情：",
            f"- 用户：{order.get('user', order['receiver'])}",
            f"- 状态：{order['status_cn']}",
            f"- 金额：¥{order['amount']}",
            f"- 商品：{'、'.join(order['items'])}",
            f"- 下单时间：{order['created_at']}",
            f"- 收货人：{order['receiver']}（{order['phone']}）",
        ]
        if order.get("logistics_no"):
            lines.append(f"- 物流单号：{order['logistics_no']}（可用 track_logistics 查询轨迹）")
        return "\n".join(lines)
