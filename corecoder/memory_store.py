"""长期记忆存储层（M3 + M8）：一个用户一个 JSON 文件。

结构：
    memory/<user>.json
    {
      "user": "张三",
      "facts": [
        {"text": "2026-08-16 购买无线蓝牙耳机 Pro，已申请退货", "last_seen": "2026-08-16"}
      ],
      "last_seen": "2026-08-21"
    }

设计要点：
- 存"事实"而非"对话"，由 Agent 的 LLM 在会话中判断什么值得记（提取环节）。
- 文件级持久化，跨进程/跨会话可用，改造成数据库时只动这里。
- 每条事实带 last_seen（最近一次被确认/保存的日期），支撑：
    * TTL 淘汰（M8）：超过 ttl_days 天未被再次提及的事实自动过期删除；
    * 摘要压缩（M8）：facts 超过 max_facts 条时，用 LLM 把最旧的一批
      合并成一条摘要事实，控制记忆无界膨胀。
- 对外 API（load/lookup）返回的 facts 仍是纯字符串列表，与 memory_lookup
  工具、历史测试保持兼容；带时间的内部结构只体现在落盘文件里。
"""

import difflib
import json
import re
from datetime import date, timedelta
from pathlib import Path

MEMORY_DIR = Path(__file__).resolve().parent / "memory"

# 记忆去重的近义词表：LLM 每次生成的事实措辞略异
# （"再次询问" vs "再次跟进" vs "再次咨询"），字符串精确匹配永远判定为"新事实"，
# 导致同一事实反复膨胀。规范到同一词形后再比较，去重才真正有效。
_SYNONYM_MAP = {
    "询问": ["咨询", "追问", "跟进", "催", "问"],
    "记住": ["记下", "记录", "留存"],
    "想要": ["想买", "需要"],
    "喜欢": ["偏好", "偏爱"],
    "投诉": ["举报", "反映"],
    "退款": ["退货", "退钱"],
}
_DUPLICATE_RATIO = 0.9   # 归一化后字符相似度 ≥ 此阈值视为同一事实（保守值，防误删）

# 记忆生命周期默认值（M8）：超过 20 条触发 LLM 摘要压缩；90 天未被提及则淘汰
DEFAULT_MAX_FACTS = 20
DEFAULT_TTL_DAYS = 90


def _normalize_fact(fact: str) -> str:
    """事实归一化：去空白/标点 + 近义词规范，供去重比较。"""
    text = re.sub(r"[\s，。！？；：、（）【】《》“”‘’·…—,.!?;:()\[\]<>\"'\-]+", "", fact.strip())
    for canon, variants in _SYNONYM_MAP.items():
        for v in variants:
            text = text.replace(v, canon)
    return text


def _fact_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _normalize_fact(a), _normalize_fact(b)).ratio()


def _sanitize_user(user: str) -> str:
    """清洗用户名，只保留安全的文件名字符，防止路径穿越。"""
    safe = re.sub(r"[^\w\u4e00-\u9fff-]", "_", user)
    return safe or "anonymous"


def _clean_summary_line(line: str) -> str:
    """清理 LLM 摘要输出：去首尾空白、项目符号前缀与编号前缀。"""
    line = line.strip()
    if not line:
        return ""
    if line[:2] in ("- ", "• ", "* ", "· "):
        line = line[2:].strip()
    m = re.match(r"^\d+[.、)．]\s*", line)
    if m:
        line = line[m.end():].strip()
    return line


class MemoryStore:
    """按用户 ID 读写 JSON 记忆文件。

    llm 可为 None（默认）：只做 TTL 淘汰，不做摘要压缩（无 LLM 时保守不丢数据）；
    传入 LLM 后启用超限摘要合并，LLM 调用失败自动降级为不合并。
    """

    def __init__(
        self,
        memory_dir: Path | None = None,
        llm=None,
        max_facts: int = DEFAULT_MAX_FACTS,
        ttl_days: int = DEFAULT_TTL_DAYS,
    ):
        self.dir = memory_dir or MEMORY_DIR
        self.llm = llm
        self.max_facts = max_facts
        self.ttl_days = ttl_days

    def _path_for(self, user: str) -> Path:
        return self.dir / f"{_sanitize_user(user)}.json"

    # ---------------- 读取 ----------------

    def _load_meta(self, user: str) -> dict:
        """内部读取：facts 为 [{"text", "last_seen"}]，兼容旧版纯字符串格式。"""
        path = self._path_for(user)
        data = {"user": user, "facts": [], "last_seen": ""}
        if not path.exists():
            return data
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return data
        if not isinstance(raw, dict):
            return data
        data["user"] = str(raw.get("user", user))
        data["last_seen"] = str(raw.get("last_seen", ""))
        facts: list = raw.get("facts", [])
        if isinstance(facts, list):
            meta = []
            for f in facts:
                if isinstance(f, dict):
                    text = str(f.get("text", "")).strip()
                    seen = str(f.get("last_seen") or "")
                else:  # 旧版纯字符串：时间戳回溯到用户级 last_seen
                    text = str(f).strip()
                    seen = data["last_seen"]
                if text:
                    meta.append({"text": text, "last_seen": seen})
            data["facts"] = meta
        else:
            data["facts"] = []
        return data

    def load(self, user: str) -> dict:
        """读取某用户记忆（对外 API）：facts 投影为纯字符串列表；文件损坏返回空结构。"""
        data = self._load_meta(user)
        return {
            "user": data["user"],
            "facts": [f["text"] for f in data["facts"]],
            "last_seen": data["last_seen"],
        }

    def lookup(self, user: str) -> dict:
        """检索：回答前调用，返回该用户全部记忆。"""
        return self.load(user)

    # ---------------- 写入 ----------------

    def _write(self, user: str, data: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path_for(user).write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def save_fact(self, user: str, fact: str) -> dict:
        """存储：追加/刷新一条事实并更新 last_seen。

        生命周期处理（M8）：
        1. 语义去重（归一化 + 相似度兜底），重复则刷新该条 last_seen；
        2. TTL 淘汰：超过 ttl_days 天未被再次提及的事实删除；
        3. 摘要压缩：facts 超过 max_facts 条时，LLM 把最旧一批合并成摘要。
        """
        data = self._load_meta(user)
        today = date.today().isoformat()
        fact = fact.strip()
        if fact:
            idx = self._find_duplicate_index(fact, data["facts"])
            if idx is not None:
                data["facts"][idx]["last_seen"] = today  # 再次提及 = 确认仍有效
            else:
                data["facts"].append({"text": fact, "last_seen": today})
            data["facts"] = self._expire_facts(data["facts"], today)
            data["facts"] = self._condense_facts(data["facts"], today)
        data["last_seen"] = today
        self._write(user, data)
        return self.load(user)

    def _find_duplicate_index(self, fact: str, facts_meta: list[dict]) -> int | None:
        """返回与 fact 重复的事实下标；无重复返回 None。"""
        norm = _normalize_fact(fact)
        for i, f in enumerate(facts_meta):
            old_norm = _normalize_fact(f["text"])
            if norm == old_norm:
                return i
            if difflib.SequenceMatcher(None, norm, old_norm).ratio() >= _DUPLICATE_RATIO:
                return i
        return None

    def _expire_facts(self, facts: list[dict], today: str) -> list[dict]:
        """TTL 淘汰：超过 ttl_days 天未被再次确认的事实删除；无时间戳的保守保留。"""
        if self.ttl_days is None:
            return facts
        cutoff = date.fromisoformat(today) - timedelta(days=self.ttl_days)
        kept = []
        for f in facts:
            seen = f.get("last_seen", "")
            try:
                seen_date = date.fromisoformat(seen) if seen else None
            except ValueError:
                seen_date = None
            if seen_date is None or seen_date >= cutoff:
                kept.append(f)
        return kept

    def _condense_facts(self, facts: list[dict], today: str) -> list[dict]:
        """LLM 摘要压缩：facts 超过 max_facts 时，把最旧的一批合并成一条摘要。

        - 保留最新 max_facts // 2 条 + 无时间戳（保守）的事实；
        - 其余最旧事实交给 LLM 合并成一条摘要，摘要的 last_seen 取被合并
          事实中最新者，避免刚生成就被 TTL 淘汰；
        - 未注入 llm 或 LLM 调用失败时降级：返回原列表，保守不丢数据。
        """
        if self.llm is None or len(facts) <= self.max_facts:
            return facts
        keep_n = max(1, self.max_facts // 2)
        with_time = sorted(
            [f for f in facts if f.get("last_seen")],
            key=lambda f: f["last_seen"],
        )
        no_time = [f for f in facts if not f.get("last_seen")]
        newest = with_time[-keep_n:] if with_time else []
        oldest = with_time[:-keep_n] if keep_n < len(with_time) else []
        if not oldest:
            return facts
        summary = self._summarize_with_llm([f["text"] for f in oldest])
        if not summary:
            return facts  # LLM 不可用/失败：保守不合并
        summary_seen = max(f["last_seen"] for f in oldest)
        return [{"text": summary, "last_seen": summary_seen}] + newest + no_time

    def _summarize_with_llm(self, texts: list[str]) -> str | None:
        """调用 LLM 把多条事实合并成一条摘要文本；失败返回 None。"""
        messages = [
            {
                "role": "system",
                "content": (
                    "你是记忆压缩助手。把用户给出的多条相关历史记忆事实合并成一条简洁摘要，"
                    "保留关键信息（时间、商品、事件、诉求、联系方式），不编造、不遗漏重要细节。"
                    "只输出一行中文摘要，不要编号、不要解释。"
                ),
            },
            {
                "role": "user",
                "content": "请合并以下 %d 条事实：\n%s"
                % (len(texts), "\n".join(f"- {t}" for t in texts)),
            },
        ]
        try:
            resp = self.llm.chat(messages)
            summary = (resp.content or "").strip()
        except Exception:
            return None
        if not summary:
            return None
        lines = [_clean_summary_line(ln) for ln in summary.splitlines()]
        lines = [ln for ln in lines if ln]
        return " ".join(lines) if lines else None
