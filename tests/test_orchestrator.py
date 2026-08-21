"""M4 多角色编排测试：路由、工具裁剪、懒加载缓存、自定义系统提示词。"""

from corecoder.agent import Agent
from corecoder.llm import LLM
from corecoder.router import route
from corecoder.personas import PERSONAS, DEFAULT_INTENT, build_personas
from corecoder.orchestrator import Orchestrator
import corecoder.orchestrator as orch_module


# ---------------------------------------------------------------------------
# 1. 路由（顺序是命门：投诉必须优先）
# ---------------------------------------------------------------------------
def test_route_complaint_priority():
    # 「投诉退款慢」同时含投诉词和退款词，必须路由到 complaint 而不是 aftersale
    assert route("我要投诉退款慢") == "complaint"
    assert route("物流太慢我要投诉") == "complaint"
    assert route("客服态度差，气死我了") == "complaint"
    assert route("我要举报你们店铺") == "complaint"
    assert route("差评") == "complaint"


def test_route_memory_before_sales():
    # 「帮我记一下…下次推荐…」同时含记忆词和"推荐"，必须去 aftersale（有 save_memory），
    # 不能被"推荐"劫持到没有 save_memory 的售前 —— 否则"记偏好"物理上永远无法完成
    assert route("帮我记一下，我喜欢白色，下次推荐优先白色") == "aftersale"
    assert route("记住我不吃辣") == "aftersale"
    assert route("记下我家地址") == "aftersale"
    assert route("帮我记个地址") == "aftersale"
    assert route("我的偏好是黑色") == "aftersale"


def test_route_complaint_still_priority_over_memory():
    # 记忆词不能反超投诉词：投诉仍必须最先命中
    assert route("记住我要投诉客服") == "complaint"
    assert route("帮我记一下，我要举报") == "complaint"


def test_route_aftersale():
    assert route("查一下我的订单 ORD20260815001") == "aftersale"
    assert route("物流到哪了") == "aftersale"
    assert route("什么时候发货") == "aftersale"
    assert route("我要退货") == "aftersale"
    assert route("申请退款") == "aftersale"
    assert route("签收后怎么处理") == "aftersale"


def test_route_sales():
    assert route("推荐一款耳机") == "sales"
    assert route("有没有 100 以内的手机") == "sales"
    assert route("这个多少钱") == "sales"
    assert route("我想买一台笔记本") == "sales"
    assert route("介绍一下新品") == "sales"


def test_route_default_is_aftersale():
    assert route("你好") == "aftersale"
    assert route("") == "aftersale"
    assert route("随便聊聊") == "aftersale"
    assert DEFAULT_INTENT == "aftersale"


def test_route_complaint_keyword_fraud():
    # 「骗子」也是投诉信号（信任/服务问题），不能被漏掉
    assert route("你们都是骗子") == "complaint"


# --- route LLM 兜底（M6.4：关键词未命中时一次 chat 分类） ---

class _ClassifyLLM:
    """返回固定 label 的假 LLM，记录被调用次数。"""

    def __init__(self, label, raise_on_call=False):
        self.label = label
        self.raise_on_call = raise_on_call
        self.calls = 0

    def chat(self, messages, tools=None, on_token=None):
        self.calls += 1
        if self.raise_on_call:
            raise RuntimeError("boom")
        from corecoder.llm import LLMResponse
        return LLMResponse(content=self.label)


def test_route_llm_fallback_when_no_keyword():
    """关键词全部未命中时，用一次 chat 分类兜底（覆盖错别字/口语化）。"""
    llm = _ClassifyLLM("sales")
    assert route("推贱一款手感好的手机呗", llm=llm) == "sales"
    assert llm.calls == 1


def test_route_keyword_hit_skips_llm():
    """快路径：关键词命中时完全不调用 LLM（不白白烧一次 chat）。"""
    llm = _ClassifyLLM("complaint")
    assert route("推荐一款耳机", llm=llm) == "sales"
    assert llm.calls == 0


def test_route_llm_garbage_falls_back_to_default():
    """LLM 分类输出不可解析时回落默认售后，路由永不崩溃。"""
    llm = _ClassifyLLM("？？？随便")
    assert route("随便说点什么", llm=llm) == "aftersale"
    assert llm.calls == 1


def test_route_llm_error_falls_back_to_default():
    """LLM 抛异常（网络/预算）时同样回落默认售后。"""
    llm = _ClassifyLLM("", raise_on_call=True)
    assert route("随便说点什么", llm=llm) == "aftersale"
    assert llm.calls == 1


# ---------------------------------------------------------------------------
# 2. 人设的工具裁剪（实例级工具字典的实战）
# ---------------------------------------------------------------------------
def test_persona_tool_cut():
    sales = {t.name for t in PERSONAS["sales"]["tools"]}
    aftersale = {t.name for t in PERSONAS["aftersale"]["tools"]}
    complaint = {t.name for t in PERSONAS["complaint"]["tools"]}

    # 售前：只有商品 + 知识，拿不到售后权限
    assert sales == {"search_product", "rag_search"}
    assert "apply_refund" not in sales
    assert "query_order" not in sales

    # 售后：订单/物流/退款 + 记忆 + 政策检索 + 工单，没有商品推荐
    assert aftersale == {
        "query_order", "track_logistics", "apply_refund",
        "memory_lookup", "save_memory", "rag_search", "create_ticket",
    }
    assert "search_product" not in aftersale

    # 投诉专员：能查订单/物流核实真相 + 记录/查政策 + 转工单，但没有退款权限
    assert complaint == {
        "save_memory", "rag_search",
        "query_order", "track_logistics", "create_ticket",
    }
    assert "apply_refund" not in complaint


def test_persona_prompts_are_text():
    """三个角色的人设都是纯文本，能直接作为 system prompt 传入。"""
    for intent, p in PERSONAS.items():
        assert isinstance(p["prompt"], str) and len(p["prompt"]) > 20


# ---------------------------------------------------------------------------
# 3. Agent 自定义系统提示词（M4 地基改动）
# ---------------------------------------------------------------------------
def test_agent_custom_system_prompt():
    fake = LLM.__new__(LLM)  # 免 API 构造，仅测构造逻辑
    agent = Agent(llm=fake, tools=[], system_prompt_text="你是售前客服")
    assert agent._system == "你是售前客服"

    # 不传则仍是默认自动生成的全量提示词
    agent2 = Agent(llm=fake, tools=[])
    assert agent2._system != "你是售前客服"
    assert "客服" in agent2._system


# ---------------------------------------------------------------------------
# 4. Orchestrator：路由 + 懒加载缓存 + 回调透传
# ---------------------------------------------------------------------------
class _FakeAgent:
    """最小替身：记录创建与调用，不碰真实 LLM。"""

    def __init__(self, llm, tools=None, system_prompt_text=None, max_context_tokens=128_000):
        self.llm = llm
        self.tools = tools or []
        self._system = system_prompt_text or ""
        self.max_context_tokens = max_context_tokens
        self.messages = []
        _FakeAgent.created.append(self._system)

    def chat(self, user_input, on_token=None, on_tool=None):
        _FakeAgent.calls.append((self._system, user_input, on_token, on_tool))
        return "ok"

    def reset(self):
        self.messages = []


def _fake_orchestrator(monkeypatch):
    """用 FakeAgent 替换真实 Agent，返回干净的 Orchestrator。"""
    _FakeAgent.created = []
    _FakeAgent.calls = []
    monkeypatch.setattr(orch_module, "Agent", _FakeAgent)
    return Orchestrator(llm=object())


def test_orchestrator_routes_to_persona(monkeypatch):
    orch = _fake_orchestrator(monkeypatch)

    orch.handle("推荐一款耳机")
    system = _FakeAgent.calls[-1][0]
    assert "售前" in system  # 路由到了 sales 人设

    orch.handle("查订单 ORD123")
    assert "售后" in _FakeAgent.calls[-1][0]

    orch.handle("客服态度差，投诉！")
    assert "投诉" in _FakeAgent.calls[-1][0]


def test_orchestrator_lazy_loading_and_cache(monkeypatch):
    orch = _fake_orchestrator(monkeypatch)

    orch.handle("推荐耳机")      # 第一次 sales：创建
    orch.handle("查订单")        # 第一次 aftersale：创建
    orch.handle("有没有便宜手机")  # 第二次 sales：必须复用，不重建

    # 只创建了 2 个子 Agent（sales + aftersale），complaint 未被触发
    assert set(orch._subs) == {"sales", "aftersale"}
    # sales 的人设只创建了一次（懒加载），但 chat 被调用了两次（缓存复用）
    assert sum("售前" in s for s in _FakeAgent.created) == 1
    assert len([c for c in _FakeAgent.calls if "售前" in c[0]]) == 2


def test_orchestrator_handle_passes_callbacks(monkeypatch):
    orch = _fake_orchestrator(monkeypatch)

    tok, tool = lambda t: None, lambda n, k: None
    orch.handle("查订单", on_token=tok, on_tool=tool)

    # 回调被透传给子 Agent.chat，REPL 的流式输出和工具提示不丢
    assert _FakeAgent.calls[-1][2] is tok
    assert _FakeAgent.calls[-1][3] is tool


def test_orchestrator_messages_and_reset(monkeypatch):
    orch = _fake_orchestrator(monkeypatch)

    # 还没有子 Agent 时 messages 为空
    assert orch.messages == []

    orch.handle("查订单")
    # 最近活跃的是 aftersale 子 Agent
    assert orch._active is not None
    assert orch.messages == []

    # load_messages：恢复会话塞给默认售后子 Agent
    loaded = [{"role": "user", "content": "hi"}]
    orch.load_messages(loaded)
    assert "aftersale" in orch._subs
    assert orch._subs["aftersale"].messages == loaded

    # reset：清空所有子 Agent
    orch.reset()
    assert orch._active is None
    assert all(a.messages == [] for a in orch._subs.values())


def test_orchestrator_compact_without_active(monkeypatch):
    orch = _fake_orchestrator(monkeypatch)
    assert orch.compact() == (0, 0, 0)


# ---------------------------------------------------------------------------
# 5. build_personas：评估用的记忆隔离（防用例间/轮次间磁盘污染）
# ---------------------------------------------------------------------------
def test_build_personas_isolates_memory(tmp_path):
    """注入不同 MemoryStore 的 build_personas 之间记忆互不可见。"""
    from corecoder.memory_store import MemoryStore

    store_a = MemoryStore(tmp_path / "a")
    store_b = MemoryStore(tmp_path / "b")
    pa = build_personas(store_a)
    pb = build_personas(store_b)

    sa = next(t for t in pa["aftersale"]["tools"] if t.name == "save_memory")
    sb = next(t for t in pb["aftersale"]["tools"] if t.name == "save_memory")
    sa.execute(user="张三", fact="喜欢白色")
    # A 写的记忆 B 读不到：评估用例间不互相污染
    assert sb._store.lookup("张三")["facts"] == []


def test_build_personas_isolates_ticket_store(tmp_path):
    """注入不同 TicketStore 的 build_personas 之间工单互不可见（评估不污染 tickets.json）。"""
    from corecoder.ticket_store import TicketStore

    ta = TicketStore(tmp_path / "a")
    tb = TicketStore(tmp_path / "b")
    pa = build_personas(None, ta)
    pb = build_personas(None, tb)

    ca = next(t for t in pa["aftersale"]["tools"] if t.name == "create_ticket")
    cb = next(t for t in pb["aftersale"]["tools"] if t.name == "create_ticket")
    ca.execute(user="张三", summary="收货损坏", request="要求两倍赔偿")
    # A 建的工单不会落到 B，也不落进默认 data/tickets.json
    assert len(tb.load()) == 0
    assert len(ta.load()) == 1
    assert ca is not cb  # 各自持有独立 store


def test_build_personas_default_keeps_toolset():
    """不注入 store 时（生产路径）工具集合与模块级 PERSONAS 一致。"""
    ps = build_personas()
    assert {t.name for t in ps["aftersale"]["tools"]} == \
        {t.name for t in PERSONAS["aftersale"]["tools"]}
    assert ps is not PERSONAS  # 独立副本，不污染模块级配置


# --- M7: persona 按 read/write 元数据机械化裁剪（读留写裁） ---


def test_persona_mechanized_read_only_cut():
    """只读角色：即使误列 write 工具也会被机械化裁掉。"""
    from corecoder.personas import _build_tools

    tools = _build_tools(
        {"tools": ["search_product", "rag_search", "create_ticket", "save_memory"],
         "access": ("read",)},
    )
    assert {t.name for t in tools} == {"search_product", "rag_search"}


def test_persona_full_access_keeps_write_tools():
    """全权限角色（read+write）保留写类工具。"""
    from corecoder.personas import _build_tools

    tools = _build_tools(
        {"tools": ["query_order", "save_memory", "create_ticket"],
         "access": ("read", "write")},
    )
    assert {t.name for t in tools} == {"query_order", "save_memory", "create_ticket"}


def test_build_personas_sales_is_read_only():
    """sales 人设声明只读：工具集里不应有任何 write 工具。"""
    ps = build_personas()
    assert {t.name for t in ps["sales"]["tools"]} == {"search_product", "rag_search"}
    assert all(getattr(t, "access", "read") == "read" for t in ps["sales"]["tools"])
