"""Tests for core modules: config, context, session, imports."""

import pytest
from openai import BadRequestError, RateLimitError

from corecoder import Agent, LLM, Config, ALL_TOOLS, __version__
from corecoder import session as session_module
from corecoder.context import ContextManager, estimate_tokens
from corecoder.session import save_session, load_session, list_sessions
from corecoder.tools import get_tool


def test_version():
    assert __version__ == "0.4.0"


def test_public_api_exports():
    """Users should be able to import key classes from the top-level package."""
    assert Agent is not None
    assert LLM is not None
    assert Config is not None
    assert len(ALL_TOOLS) == 8  # M1 ecom + M2 rag_search + M3 memory tools + M6.2 create_ticket


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("CORECODER_MODEL", "test-model")
    c = Config.from_env()
    assert c.model == "test-model"


def test_config_defaults(monkeypatch):
    # clear relevant env vars without leaking the change into other tests
    monkeypatch.delenv("CORECODER_MODEL", raising=False)
    monkeypatch.delenv("CORECODER_MAX_TOKENS", raising=False)
    # the repo's .env (if present) must not leak into the test
    import corecoder.config as config_module
    monkeypatch.setattr(config_module, "_load_dotenv", lambda: None)

    c = Config.from_env()
    assert c.model == "gpt-5.5"
    assert c.max_tokens == 4096
    assert c.temperature == 0.0


# --- Context ---

def test_estimate_tokens():
    msgs = [{"role": "user", "content": "hello world"}]
    t = estimate_tokens(msgs)
    assert t > 0
    assert t < 100


def test_context_snip():
    ctx = ContextManager(max_tokens=3000)
    msgs = [
        {"role": "tool", "tool_call_id": "t1", "content": "x\n" * 1000},
    ]
    before = estimate_tokens(msgs)
    ctx._snip_tool_outputs(msgs)
    after = estimate_tokens(msgs)
    assert after < before


def test_context_compress():
    ctx = ContextManager(max_tokens=2000)
    msgs = []
    for i in range(20):
        msgs.append({"role": "user", "content": f"msg {i} " + "a" * 200})
        msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": "b" * 2000})
    before = estimate_tokens(msgs)
    ctx.maybe_compress(msgs, None)
    after = estimate_tokens(msgs)
    assert after < before
    assert len(msgs) < 40  # should be compressed


def test_safe_split_never_orphans_a_tool_message():
    """The kept tail must not begin with a 'tool' message - it would be severed
    from the assistant tool_calls that produced it, which the API rejects."""
    ctx = ContextManager(max_tokens=1000)
    messages = [
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "tool", "tool_call_id": "c2", "content": "result2"},
    ]
    split = ctx._safe_split(messages, keep_recent=1)
    assert messages[split].get("role") != "tool"


def test_compress_never_leaves_an_orphan_tool_reply():
    """After summarisation every tool reply must still follow its tool_calls."""
    ctx = ContextManager(max_tokens=2000)
    msgs = []
    for i in range(20):
        msgs.append({"role": "user", "content": f"msg {i} " + "a" * 200})
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}"}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "b" * 800})
    ctx.maybe_compress(msgs, None)
    for i, m in enumerate(msgs):
        if m.get("role") == "tool":
            prev = msgs[i - 1]
            assert prev.get("role") == "tool" or prev.get("tool_calls"), f"orphan tool at {i}"


# --- Session ---

def test_session_save_load(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    msgs = [{"role": "user", "content": "test message"}]
    save_session(msgs, "test-model", "pytest_test_session")
    loaded = load_session("pytest_test_session")
    assert loaded is not None
    assert loaded[0] == msgs
    assert loaded[1] == "test-model"


def test_session_name_is_sanitized(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    msgs = [{"role": "user", "content": "test message"}]
    sid = save_session(msgs, "test-model", "../Research Notes!")

    assert sid == "Research-Notes"
    assert (tmp_path / "Research-Notes.json").exists()
    assert load_session("../Research Notes!") is not None


def test_session_not_found():
    assert load_session("nonexistent_session_id") is None


def test_list_sessions():
    sessions = list_sessions()
    assert isinstance(sessions, list)


# --- Cost estimation ---

def test_cost_estimation_known_model():
    from corecoder.llm import LLM
    llm = LLM.__new__(LLM)
    llm.model = "gpt-5.4"
    llm.total_prompt_tokens = 1_000_000
    llm.total_completion_tokens = 500_000
    cost = llm.estimated_cost
    assert cost is not None
    assert cost == 2.5 + 7.5  # $2.5/M in + $15/M out * 0.5M

def test_cost_estimation_unknown_model():
    from corecoder.llm import LLM
    llm = LLM.__new__(LLM)
    llm.model = "some-custom-model"
    llm.total_prompt_tokens = 1000
    llm.total_completion_tokens = 500
    assert llm.estimated_cost is None


# --- Budget guard (CORECODER_BUDGET) ---

def test_check_budget_no_limit():
    """未设置预算时永不抛异常（默认行为，不破坏现有用户）。"""
    from corecoder.llm import LLM
    llm = LLM.__new__(LLM)
    llm.model = "gpt-5.4"
    llm.total_prompt_tokens = 100_000_000
    llm.total_completion_tokens = 0
    llm.budget = None
    llm.check_budget()


def test_check_budget_exceeds():
    """累计费用超过预算必须抛 BudgetExceeded，且携带 current/budget 数字。"""
    from corecoder.llm import LLM, BudgetExceeded
    llm = LLM.__new__(LLM)
    llm.model = "gpt-5.4"              # 输入 $2.5/M
    llm.total_prompt_tokens = 1_000_000  # 已花 $2.50
    llm.total_completion_tokens = 0
    llm.budget = 2.0
    try:
        llm.check_budget()
    except BudgetExceeded as e:
        assert e.current == 2.5
        assert e.budget == 2.0
        assert "2.50" in str(e)
    else:
        raise AssertionError("超预算必须抛 BudgetExceeded")


def test_check_budget_within():
    """未超预算时静默通过。"""
    from corecoder.llm import LLM
    llm = LLM.__new__(LLM)
    llm.model = "gpt-5.4"
    llm.total_prompt_tokens = 100_000   # 已花 $0.25
    llm.total_completion_tokens = 0
    llm.budget = 2.0
    llm.check_budget()


def test_config_budget_env(monkeypatch):
    monkeypatch.setenv("CORECODER_BUDGET", "5.5")
    assert Config.from_env().budget == 5.5
    monkeypatch.delenv("CORECODER_BUDGET")
    assert Config.from_env().budget is None


def test_agent_budget_graceful_reply():
    """预算超限时 Agent.chat 返回兜底文本而非抛异常，且不再发请求。"""
    from corecoder.llm import LLM, BudgetExceeded

    class _BudgetLLM(LLM):
        def check_budget(self):
            raise BudgetExceeded(9.9, 5.0)

        def chat(self, messages, tools=None, on_token=None):
            raise AssertionError("预算已超，不应再发起任何请求")

    agent = Agent(llm=_BudgetLLM.__new__(_BudgetLLM), tools=[])
    reply = agent.chat("你好")
    assert "预算已耗尽" in reply
    assert "$9.90" in reply and "$5.00" in reply


# --- Model fallback (fallback_models) ---

def _retry_llm(behavior, fallback_models=None):
    """Build an LLM whose fake client raises/returns per-model, recording calls."""
    import types
    from corecoder.llm import LLM

    llm = LLM.__new__(LLM)
    llm.model = "primary"
    llm.fallback_models = list(fallback_models) if fallback_models else []
    calls: list[str] = []

    class _Completions:
        def create(self, **params):
            calls.append(params["model"])
            err = behavior[params["model"]]
            if err is None:
                return "OK"
            raise err

    llm.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_Completions())
    )
    llm.calls = calls
    return llm


def _rate_limit_error():
    import httpx
    req = httpx.Request("POST", "https://api.test")
    return RateLimitError("rate limited", response=httpx.Response(429, request=req), body={})


def _bad_request_error():
    import httpx
    req = httpx.Request("POST", "https://api.test")
    return BadRequestError("bad request", response=httpx.Response(400, request=req), body={})


def _server_error():
    import httpx
    from openai import InternalServerError
    req = httpx.Request("POST", "https://api.test")
    return InternalServerError("boom", response=httpx.Response(500, request=req), body={})


def test_init_stores_fallback_models():
    from corecoder.llm import LLM
    llm = LLM(model="primary", api_key="sk-test", fallback_models=["a", "b"])
    assert llm.fallback_models == ["a", "b"]
    llm2 = LLM(model="primary", api_key="sk-test")
    assert llm2.fallback_models == []


def test_call_with_retry_fails_over_after_exhaustion(monkeypatch):
    """主模型重试耗尽后切到备选模型，复用同一 client 只换 model 名。"""
    monkeypatch.setattr("corecoder.llm.time.sleep", lambda s: None)
    llm = _retry_llm(
        {"primary": _rate_limit_error(), "backup": None},
        fallback_models=["backup"],
    )
    result = llm._call_with_retry({"model": "primary", "messages": []})
    assert result == "OK"
    assert llm.calls == ["primary", "primary", "primary", "backup"]


def test_call_with_retry_all_models_exhausted_raises(monkeypatch):
    """所有模型都失败时抛最后一个错误，而不是静默吞掉。"""
    monkeypatch.setattr("corecoder.llm.time.sleep", lambda s: None)
    llm = _retry_llm(
        {"primary": _rate_limit_error(), "backup": _rate_limit_error()},
        fallback_models=["backup"],
    )
    with pytest.raises(RateLimitError):
        llm._call_with_retry({"model": "primary", "messages": []})
    assert llm.calls == ["primary"] * 3 + ["backup"] * 3


def test_call_with_retry_no_fallback_preserves_old_behavior(monkeypatch):
    """不配置 fallback 时行为不变：重试耗尽后直接抛原始异常。"""
    monkeypatch.setattr("corecoder.llm.time.sleep", lambda s: None)
    llm = _retry_llm({"primary": _rate_limit_error()})
    with pytest.raises(RateLimitError):
        llm._call_with_retry({"model": "primary", "messages": []})
    assert llm.calls == ["primary"] * 3


def test_call_with_retry_success_uses_only_primary(monkeypatch):
    """主模型一次成功时不触发任何重试或 fallback。"""
    monkeypatch.setattr("corecoder.llm.time.sleep", lambda s: None)
    llm = _retry_llm({"primary": None, "backup": None}, fallback_models=["backup"])
    assert llm._call_with_retry({"model": "primary", "messages": []}) == "OK"
    assert llm.calls == ["primary"]


def test_call_with_retry_4xx_does_not_fallback(monkeypatch):
    """4xx 是请求本身的问题：不重试、不切模型，直接抛（chat() 做参数回退）。"""
    monkeypatch.setattr("corecoder.llm.time.sleep", lambda s: None)
    llm = _retry_llm(
        {"primary": _bad_request_error(), "backup": None},
        fallback_models=["backup"],
    )
    with pytest.raises(BadRequestError):
        llm._call_with_retry({"model": "primary", "messages": []})
    assert llm.calls == ["primary"]  # 一次都没重试，更没切到 backup


def test_call_with_retry_5xx_fails_over(monkeypatch):
    """5xx 在当前模型重试耗尽后同样切换备选模型。"""
    monkeypatch.setattr("corecoder.llm.time.sleep", lambda s: None)
    llm = _retry_llm(
        {"primary": _server_error(), "backup": None},
        fallback_models=["backup"],
    )
    assert llm._call_with_retry({"model": "primary", "messages": []}) == "OK"
    assert llm.calls == ["primary"] * 3 + ["backup"]


# --- Changed files tracking ---

def test_edit_tracks_changed_files(tmp_path):
    from corecoder.tools.edit import _changed_files
    _changed_files.clear()
    edit = get_tool("edit_file")
    path = tmp_path / "sample.py"
    path.write_text("aaa\nbbb\n")
    edit.execute(file_path=str(path), old_string="aaa", new_string="zzz")
    assert any(str(path) in p for p in _changed_files)
    _changed_files.clear()


def test_write_tracks_changed_files(tmp_path):
    from corecoder.tools.edit import _changed_files
    _changed_files.clear()
    write = get_tool("write_file")
    path = tmp_path / "tracked.txt"
    write.execute(file_path=str(path), content="tracked\n")
    assert any(path.name in p for p in _changed_files)
    _changed_files.clear()


# --- Agent tool execution ---

def test_agent_tool_scope_is_per_instance():
    """An Agent restricted to a subset of tools must not resolve tools outside it."""
    only_read = [get_tool("read_file")]
    agent = Agent(llm=LLM.__new__(LLM), tools=only_read)
    assert set(agent._tool_by_name) == {"read_file"}

    class _TC:
        name = "bash"  # a real, registered tool - but not in this agent's set
        id = "x"
        arguments = {"command": "echo hi"}

    assert "unknown tool 'bash'" in agent._exec_tool(_TC())


def test_exec_tool_distinguishes_bad_args_from_internal_error():
    """A TypeError raised inside a tool must not be reported as bad arguments."""
    from corecoder.tools.base import Tool

    class _Boom(Tool):
        name = "boom"
        description = "raises TypeError internally"
        parameters = {"type": "object", "properties": {}, "required": []}

        def execute(self):
            raise TypeError("internal explosion")

    agent = Agent(llm=LLM.__new__(LLM), tools=[_Boom()])

    class _BadArgs:
        name, id, arguments = "boom", "1", {"unexpected": 1}

    class _Good:
        name, id, arguments = "boom", "2", {}

    assert "bad arguments" in agent._exec_tool(_BadArgs())
    assert "Error executing boom" in agent._exec_tool(_Good())
    assert "bad arguments" not in agent._exec_tool(_Good())


def test_interrupt_backfills_missing_tool_replies():
    """A half-finished tool round must be repaired so history stays valid."""
    agent = Agent(llm=LLM.__new__(LLM), tools=[])
    agent.messages = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "tool", "tool_call_id": "a", "content": "done"},
    ]

    class _TC:
        def __init__(self, i):
            self.id = i

    agent._answer_pending_tool_calls([_TC("a"), _TC("b")])
    replies = [m for m in agent.messages if m.get("role") == "tool"]
    ids = [m["tool_call_id"] for m in replies]
    assert sorted(ids) == ["a", "b"]
    assert ids.count("a") == 1  # the already-answered call wasn't duplicated
