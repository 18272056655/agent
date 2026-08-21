"""工单存储层（M6.2）：把无法当场解决的诉求落成工单 JSON。

工单追加到 `data/tickets.json`（数组），每条含 ticket_id / created_at /
user / summary / request / status。人工跟进后可从外部改 status 关闭。
"""

import json
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
TICKETS_FILE = "tickets.json"


class TicketStore:
    """把对话摘要 + 用户 + 诉求落成工单 JSON（追加写盘）。"""

    def __init__(self, dir: Path | None = None):
        self.dir = dir or DATA_DIR

    @property
    def path(self) -> Path:
        return self.dir / TICKETS_FILE

    def load(self) -> list[dict]:
        """读取现有工单；文件缺失或损坏时返回空列表。"""
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        return raw if isinstance(raw, list) else []

    def create(self, user: str, summary: str, request: str) -> dict:
        """创建并落盘一条工单，返回完整工单记录。"""
        tickets = self.load()
        ticket = {
            "ticket_id": f"TK{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "user": (user or "未知").strip(),
            "summary": (summary or "").strip(),
            "request": (request or "").strip(),
            "status": "open",
        }
        tickets.append(ticket)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return ticket
