"""电商客服工具：查询物流轨迹。"""

from .base import Tool
from .registry import register
from ..data_store import load_logistics


@register
class TrackLogisticsTool(Tool):
    name = "track_logistics"
    description = "根据物流单号查询物流轨迹（承运商、最新状态、时间线）"
    parameters = {
        "type": "object",
        "properties": {
            "tracking_no": {"type": "string", "description": "物流单号，如 SF1234567890"},
        },
        "required": ["tracking_no"],
    }

    def execute(self, tracking_no: str) -> str:
        info = load_logistics().get(tracking_no.strip())
        if not info:
            return f"未找到物流单号 {tracking_no}，请核对单号后重试"
        lines = [
            f"物流单号 {info['tracking_no']}（{info['carrier']}）",
            f"最新状态：{info['status_cn']}",
            "物流轨迹：",
        ]
        for i, trace in enumerate(info["traces"], 1):
            lines.append(f"{i}. [{trace['time']}] {trace['desc']}")
        return "\n".join(lines)
