"""
=============================================================================
M4 多角色编排器 — Orchestrator
=============================================================================

职责：把用户输入路由到对应的子 Agent，并负责子 Agent 的懒加载与缓存复用。

为什么要缓存（M4 最容易踩的坑）：

    如果每次用户输入都新建子 Agent，那子 Agent 的 messages 就是空的——
    用户问完「推荐耳机」再追问「这款怎么样」，售前子 Agent 已经忘了
    前面推荐了啥。缓存后，每个子 Agent 维护自己领域的多轮对话上下文，
    同一个角色的连续对话才能接得上。

对外接口（除了蓝图里的 handle）：
    - handle(user_input, on_token, on_tool)  路由 + 转发给子 Agent
    - messages（property） 最近活跃子 Agent 的对话历史（供 /save 用）
    - load_messages(...)   恢复会话时把消息塞给默认售后子 Agent（供 -r 用）
    - reset()              重置所有已创建的子 Agent（供 /reset 用）
    - compact()            压缩最近活跃子 Agent 的上下文（供 /compact 用）
=============================================================================
"""

from .agent import Agent
from .personas import PERSONAS, DEFAULT_INTENT
from .router import route


class Orchestrator:
    """按意图路由到子 Agent，懒加载 + 缓存复用，各自保留多轮上下文。"""

    def __init__(self, llm, max_context_tokens: int = 128_000, personas: dict | None = None):
        self.llm = llm
        self._personas = personas or PERSONAS   # 默认模块级；评估可注入隔离副本
        self._max_context_tokens = max_context_tokens   # 透传给子 Agent
        self._subs: dict[str, Agent] = {}   # intent -> Agent 缓存
        self._active: Agent | None = None   # 最近活跃的子 Agent

    # ------------------------------------------------------------------
    # 内部：按需创建子 Agent（懒加载）
    # ------------------------------------------------------------------
    def _get(self, intent: str) -> Agent:
        if intent not in self._subs:
            persona = self._personas[intent]
            self._subs[intent] = Agent(
                llm=self.llm,
                tools=persona["tools"],
                system_prompt_text=persona["prompt"],
                max_context_tokens=self._max_context_tokens,
            )
        return self._subs[intent]

    # ------------------------------------------------------------------
    # 对外主入口：路由 → 复用子 Agent → 转发（含流式/工具回调）
    # ------------------------------------------------------------------
    def handle(self, user_input: str, on_token=None, on_tool=None) -> str:
        # 关键词命中走快路径；未命中时用 LLM 分类兜底，覆盖错别字/口语化表达
        intent = route(user_input, llm=self.llm)
        agent = self._get(intent)   # 缓存命中就直接复用，保留多轮上下文
        self._active = agent
        # on_token / on_tool 透传给子 Agent.chat，保证 REPL 的流式输出与
        # 工具调用提示（"> query_order(...)"）正常显示
        return agent.chat(user_input, on_token=on_token, on_tool=on_tool)

    # ------------------------------------------------------------------
    # 供 cli.py 会话命令使用的便捷接口
    # ------------------------------------------------------------------
    @property
    def messages(self) -> list[dict]:
        """最近活跃子 Agent 的对话历史（/save 用）；尚无子 Agent 则为空。"""
        return self._active.messages if self._active else []

    def load_messages(self, messages: list[dict]):
        """恢复会话：把保存的消息塞给默认售后子 Agent（-r 用）。"""
        self._get(DEFAULT_INTENT).messages = messages

    def reset(self):
        """清空所有子 Agent 的对话历史（/reset 用）。"""
        for agent in self._subs.values():
            agent.reset()
        self._active = None

    def compact(self) -> tuple[int, int, int]:
        """压缩最近活跃子 Agent 的上下文，返回 (before, after, msg_count)。"""
        if not self._active:
            return 0, 0, 0
        from .context import estimate_tokens

        before = estimate_tokens(self._active.messages)
        self._active.context.maybe_compress(self._active.messages, self.llm)
        after = estimate_tokens(self._active.messages)
        return before, after, len(self._active.messages)
