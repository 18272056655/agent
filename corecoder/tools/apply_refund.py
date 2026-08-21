"""电商客服工具：提交退款申请。

退款记录保存在内存中（演示用）；接入真实项目时替换为数据库/工单系统。
"""

import datetime

from .base import Tool
from .registry import register
from ..data_store import load_orders

_REFUNDS: dict[str, dict] = {}


@register
class ApplyRefundTool(Tool):
    name = "apply_refund"
    access = "write"  # 提交退款 = 变更订单售后状态
    description = "为订单提交退款申请（仅支持可退订单，退款金额 1-3 个工作日原路退回）"
    parameters = {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "订单号，如 ORD20260814002"},
            "reason": {"type": "string", "description": "退款原因，如'不想要了'（可选）"},
        },
        "required": ["order_id"],
    }

    def execute(self, order_id: str, reason: str = "") -> str:
        order_id = order_id.strip()
        order = load_orders().get(order_id)
        if not order:
            return f"未找到订单 {order_id}，请核对订单号后重试"
        if not order.get("refundable"):
            return (
                f"抱歉，订单 {order_id} 当前状态为「{order['status_cn']}」，"
                f"暂不支持退款。如有其他问题欢迎继续咨询。"
            )
        if order_id in _REFUNDS:
            r = _REFUNDS[order_id]
            return (
                f"订单 {order_id} 的退款申请已于 {r['applied_at']} 提交"
                f"（原因：{r['reason'] or '未填写'}），请耐心等待处理结果。"
            )
        _REFUNDS[order_id] = {
            "reason": reason,
            "applied_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        reason_txt = f"（原因：{reason}）" if reason else ""
        return (
            f"已为订单 {order_id} 提交退款申请{reason_txt}，"
            f"退款金额 ¥{order['amount']} 将在 1-3 个工作日内原路退回您的支付账户。"
        )
