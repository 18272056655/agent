"""Tests for the long-term memory store (M3)."""

from corecoder.memory_store import MemoryStore, _sanitize_user


def test_save_and_lookup_roundtrip(tmp_path):
    store = MemoryStore(tmp_path)
    store.save_fact("张三", "2026-08-16 购买无线蓝牙耳机 Pro，已申请退货")
    data = store.lookup("张三")
    assert data["user"] == "张三"
    assert data["facts"] == ["2026-08-16 购买无线蓝牙耳机 Pro，已申请退货"]
    assert data["last_seen"]  # today's date


def test_save_fact_dedup(tmp_path):
    store = MemoryStore(tmp_path)
    store.save_fact("张三", "偏好无理由退货")
    store.save_fact("张三", "偏好无理由退货")  # duplicate must be ignored
    assert store.lookup("张三")["facts"] == ["偏好无理由退货"]


def test_save_fact_semantic_dedup(tmp_path):
    """LLM 措辞略异的同义事实必须合并：再次询问/再次跟进/再次咨询 只留 1 条。"""
    store = MemoryStore(tmp_path)
    store.save_fact("张三", "用户说再次询问退款进度")
    store.save_fact("张三", "用户说再次跟进退款进度")
    store.save_fact("张三", "用户说再次咨询退款进度")
    assert store.lookup("张三")["facts"] == ["用户说再次询问退款进度"]


def test_save_fact_punctuation_whitespace_dedup(tmp_path):
    """归一化去空白/标点后重复必须合并。"""
    store = MemoryStore(tmp_path)
    store.save_fact("张三", "偏好无理由退货。")
    store.save_fact("张三", " 偏好 无理由退货 ")
    assert len(store.lookup("张三")["facts"]) == 1


def test_save_fact_distinct_facts_kept(tmp_path):
    """不同事实不能误合并（防过度去重删掉真实记忆）。"""
    store = MemoryStore(tmp_path)
    store.save_fact("张三", "2026-08-16 购买无线蓝牙耳机 Pro，已申请退货")
    store.save_fact("张三", "2026-08-20 购买机械键盘，已收货")
    assert len(store.lookup("张三")["facts"]) == 2


def test_multiple_facts_keep_order(tmp_path):
    store = MemoryStore(tmp_path)
    store.save_fact("张三", "第一条")
    store.save_fact("张三", "第二条")
    assert store.lookup("张三")["facts"] == ["第一条", "第二条"]


def test_lookup_missing_user(tmp_path):
    store = MemoryStore(tmp_path)
    data = store.lookup("不存在的人")
    assert data["facts"] == []
    assert data["last_seen"] == ""


def test_one_user_one_file(tmp_path):
    store = MemoryStore(tmp_path)
    store.save_fact("张三", "a")
    store.save_fact("李四", "b")
    assert (tmp_path / "张三.json").exists()
    assert (tmp_path / "李四.json").exists()
    assert store.lookup("张三")["facts"] == ["a"]
    assert store.lookup("李四")["facts"] == ["b"]


def test_file_content_shape(tmp_path):
    import json

    store = MemoryStore(tmp_path)
    store.save_fact("张三", "收货地址在深圳")
    raw = json.loads((tmp_path / "张三.json").read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"user", "facts", "last_seen"}
    # M8：落盘为带时间戳的 dict 结构
    assert raw["facts"] == [{"text": "收货地址在深圳", "last_seen": raw["last_seen"]}]


def test_sanitize_user_prevents_path_traversal():
    assert ".." not in _sanitize_user("../../etc/passwd")
    assert _sanitize_user("") == "anonymous"
    # 中文与常规字符保留
    assert _sanitize_user("张三-abc") == "张三-abc"


def test_load_corrupt_file_returns_empty(tmp_path):
    (tmp_path / "张三.json").write_text("{broken json", encoding="utf-8")
    store = MemoryStore(tmp_path)
    assert store.lookup("张三")["facts"] == []


# --- M8: TTL 淘汰 + LLM 摘要压缩 ---


class _FakeLLM:
    """假 LLM：按预设内容返回摘要；fail=True 时模拟调用失败。"""

    def __init__(self, content="合并摘要：早期购买与售后记录", fail=False):
        self.content = content
        self.fail = fail
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        if self.fail:
            raise RuntimeError("llm down")
        return type("R", (), {"content": self.content})()


def test_ttl_expires_stale_facts(tmp_path):
    """超过 TTL 未被再次提及的事实被淘汰。"""
    from datetime import date, timedelta

    store = MemoryStore(tmp_path, ttl_days=30)
    old = (date.today() - timedelta(days=60)).isoformat()
    now = date.today().isoformat()
    store.save_fact("张三", "新鲜事实A")
    store.save_fact("张三", "过期事实B")
    # 手动把 B 的时间戳改旧，模拟 60 天未再提及
    data = store._load_meta("张三")
    for f in data["facts"]:
        if f["text"] == "过期事实B":
            f["last_seen"] = old
    store._write("张三", data)

    store.save_fact("张三", "新事实C")
    out = store.lookup("张三")["facts"]
    assert "新鲜事实A" in out
    assert "过期事实B" not in out
    assert "新事实C" in out


def test_ttl_disabled_keeps_old_facts(tmp_path):
    """ttl_days=None 时不做淘汰。"""
    from datetime import date, timedelta

    store = MemoryStore(tmp_path, ttl_days=None)
    old = (date.today() - timedelta(days=500)).isoformat()
    data = {"user": "张三", "facts": [{"text": "古早事实", "last_seen": old}], "last_seen": old}
    store._write("张三", data)
    store.save_fact("张三", "新事实")
    out = store.lookup("张三")["facts"]
    assert "古早事实" in out and "新事实" in out


def test_duplicate_refreshes_last_seen(tmp_path):
    """重复事实只刷新 last_seen，不重复追加。"""
    store = MemoryStore(tmp_path, ttl_days=30)
    store.save_fact("张三", "偏好无理由退货")
    data = store._load_meta("张三")
    assert data["facts"][0]["text"] == "偏好无理由退货"
    assert data["facts"][0]["last_seen"] == data["last_seen"]
    assert len(data["facts"]) == 1


def test_condense_when_over_max(tmp_path):
    """facts 超 max_facts 时，LLM 把最旧一批合并成摘要，保留最新一批。"""
    llm = _FakeLLM(content="合并摘要：早期购买与售后记录")
    store = MemoryStore(tmp_path, llm=llm, max_facts=5, ttl_days=None)
    for i in range(8):
        store.save_fact("张三", f"事实{i}号")
    out = store.lookup("张三")["facts"]
    assert llm.calls == 1
    # 合并后：1 条摘要 + 保留最新 max_facts//2 条
    assert len(out) <= 5
    assert any("合并摘要" in f for f in out)
    # 最新的事实保留
    assert any("事实7号" in f for f in out)


def test_condense_llm_failure_keeps_facts(tmp_path):
    """LLM 调用失败时降级：不合并，保守保留全部事实。"""
    llm = _FakeLLM(fail=True)
    store = MemoryStore(tmp_path, llm=llm, max_facts=5, ttl_days=None)
    for i in range(8):
        store.save_fact("张三", f"事实{i}号")
    assert len(store.lookup("张三")["facts"]) == 8


def test_no_llm_no_condense(tmp_path):
    """未注入 LLM 时不压缩（保守不丢数据），仅 TTL 生效。"""
    store = MemoryStore(tmp_path, max_facts=5, ttl_days=None)
    for i in range(8):
        store.save_fact("张三", f"事实{i}号")
    assert len(store.lookup("张三")["facts"]) == 8


def test_load_legacy_string_format(tmp_path):
    """旧版纯字符串 facts 文件可正常加载并继续写入。"""
    import json

    (tmp_path / "张三.json").write_text(
        json.dumps(
            {"user": "张三", "facts": ["旧事实A", "旧事实B"], "last_seen": "2026-01-01"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store = MemoryStore(tmp_path, ttl_days=None)
    assert store.lookup("张三")["facts"] == ["旧事实A", "旧事实B"]
    store.save_fact("张三", "新事实C")
    out = store.lookup("张三")["facts"]
    assert out == ["旧事实A", "旧事实B", "新事实C"]
