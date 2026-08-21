"""电商客服工具：保存用户长期记忆（M3）。"""

from .base import Tool
from .registry import register
from ..memory_store import MemoryStore


@register
class SaveMemoryTool(Tool):
    name = "save_memory"
    access = "write"  # 写入长期记忆 = 状态变更
    description = (
        "把用户的重要事实保存到长期记忆（偏好、历史订单、质量投诉、退货退款申请、联系方式等），"
        "供以后跨会话使用。以下情况必须调用：出现质量投诉/退货退款申请、流程中断需用户回头续接"
        "（如已发货暂不能退款，等签收后再办）、用户透露偏好或个人信息。一条事实一句话，带上日期与商品名"
    )
    parameters = {
        "type": "object",
        "properties": {
            "user": {"type": "string", "description": "用户名，如：张三"},
            "fact": {
                "type": "string",
                "description": "要记住的事实，一句话，如：2026-08-16 购买无线蓝牙耳机 Pro，已申请退货",
            },
        },
        "required": ["user", "fact"],
    }

    def __init__(self, store: MemoryStore | None = None):
        self._store = store or MemoryStore()

    def execute(self, user: str, fact: str) -> str:
        user = user.strip()
        data = self._store.save_fact(user, fact)
        return f"已保存用户「{user}」的记忆（当前共 {len(data['facts'])} 条）"
