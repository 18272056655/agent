"""电商客服工具：无法解决时转工单（M6.2）。

用户诉求无法当场解决（需人工审核 / 线下处理 / 超出政策范围 / 用户坚持升级）时，
把对话摘要 + 用户 + 诉求落成工单 JSON，交给人工跟进。
"""

from .base import Tool
from .registry import register
from ..ticket_store import TicketStore


@register
class CreateTicketTool(Tool):
    name = "create_ticket"
    access = "write"  # 落盘工单
    description = "无法当场解决用户诉求时创建工单转人工跟进（需人工审核/线下处理/超出政策范围/用户坚持升级）"
    parameters = {
        "type": "object",
        "properties": {
            "user": {"type": "string", "description": "用户名，如：张三；未知时写「未知」"},
            "summary": {"type": "string", "description": "对话摘要：用户身份 + 发生了什么，一句话"},
            "request": {"type": "string", "description": "用户诉求，一句话"},
        },
        "required": ["user", "summary", "request"],
    }

    def __init__(self, store: TicketStore | None = None):
        self._store = store or TicketStore()

    def execute(self, user: str, summary: str, request: str) -> str:
        ticket = self._store.create(user, summary, request)
        return f"工单已创建：{ticket['ticket_id']}（{ticket['request']}），已转人工跟进"
