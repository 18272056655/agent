"""电商客服工具：查询用户长期记忆（M3）。"""

from .base import Tool
from .registry import register
from ..memory_store import MemoryStore


@register
class MemoryLookupTool(Tool):
    name = "memory_lookup"
    description = (
        "查询某个用户的长期记忆（历史订单、偏好、投诉记录、联系方式等），"
        "用于跨会话记住用户。用户名可从 query_order 返回的「用户」字段获得"
    )
    parameters = {
        "type": "object",
        "properties": {
            "user": {"type": "string", "description": "用户名，如：张三"},
        },
        "required": ["user"],
    }

    def __init__(self, store: MemoryStore | None = None):
        self._store = store or MemoryStore()

    def execute(self, user: str) -> str:
        user = user.strip()
        data = self._store.lookup(user)
        facts = data.get("facts", [])
        if not facts:
            return f"用户「{user}」暂无历史记忆记录"
        lines = [f"用户「{user}」的历史记忆（共 {len(facts)} 条）："]
        for i, fact in enumerate(facts, 1):
            lines.append(f"{i}. {fact}")
        if data.get("last_seen"):
            lines.append(f"（最近会话：{data['last_seen']}）")
        return "\n".join(lines)
