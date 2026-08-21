"""
=============================================================================
Agent 主循环 — CoreCoder 的心脏，整个 Agent 的本体
=============================================================================

一句话讲清楚 Agent 是什么：

    把用户的话交给模型 → 模型想调工具就执行 → 把结果塞回上下文 →
    再问模型 → 直到它不再要工具、给出文字回答。

落到代码就是一个 while 循环。这个文件就是这个循环的完整实现。

工作流程（伪代码版）：

    user message -> LLM (with tools) -> tool calls? -> execute -> loop
                                      -> text reply? -> return to user

循环一直跑，直到 LLM 不再发起工具调用、返回纯文本回答为止——
说明它已经完成了所有工作，准备好向用户汇报了。

=============================================================================
"""

# ===========================================================================
# 导入依赖
# ===========================================================================

import concurrent.futures   # 线程池，用于并行执行多个工具调用
import inspect              # 反射，用于校验工具参数是否匹配函数签名

from .llm import LLM, BudgetExceeded     # LLM 客户端 + 预算超限异常（chat 开头闸门）
from .tools import ALL_TOOLS             # 默认的七个工具集合（bash, read, write, edit, glob, grep, agent）
from .tools.base import Tool             # 工具基类（类型标注用）
from .tools.agent import AgentTool       # 子 Agent 工具（可以派生子 Agent 去干独立的活）
from .prompt import system_prompt        # 生成系统提示词的函数（告诉 LLM 你是谁、有哪些工具）
from .context import ContextManager      # 上下文管理器（三层压缩：截断 → 总结 → 应急压缩）


# ===========================================================================
# Agent 类 — 整个 Agent 的唯一核心类
# ===========================================================================

class Agent:
    """
    CoreCoder 的 Agent 本体。

    持有：
    - llm:         LLM 连接（负责跟大模型通信）
    - tools:       可用工具列表（读写文件、执行命令、搜索代码等）
    - messages:    对话历史（轮次累积，LLM 每次都能看到完整历史）
    - context:     上下文管理器（token 快超了就自动压缩）
    - max_rounds:  单次对话最多走多少轮工具调用（防死循环，默认 50 轮）
    """

    def __init__(
        self,
        llm: LLM,                          # LLM 实例，必须传入
        tools: list[Tool] | None = None,   # 工具列表，不传就用默认全套 ALL_TOOLS
        system_prompt_text: str | None = None,  # 自定义系统提示词（M4 多角色人设），不传则自动生成
        max_context_tokens: int = 128_000, # 上下文窗口大小（超出就触发压缩）
        max_rounds: int = 50,              # 最大工具调用轮次上限
    ):
        # ── LLM 连接 ──────────────────────────────────────────────
        self.llm = llm
        # 每个 Agent 实例绑定一个 LLM 客户端，子 Agent 会复用父 Agent 的同一个连接
        # 这意味着所有 API 调用的 token 消耗都归到同一个账单里

        # ── 工具注册 ──────────────────────────────────────────────
        self.tools = tools if tools is not None else ALL_TOOLS
        # 如果用户不传 tools，就用 corecoder/tools/ 下预定义的七个工具：
        #   bash  — 执行 shell 命令（有危险命令黑名单）
        #   read  — 读取文件
        #   write — 写入文件
        #   edit  — 搜索替换式编辑（唯一匹配 + 不靠行号）
        #   glob  — 文件名模糊匹配
        #   grep  — 代码内容搜索
        #   agent — 派生子 Agent（只能复用前六个工具，不能递归派生）

        # ── 工具名 → 工具实例 的字典（O(1) 查找）─────────────────
        self._tool_by_name = {t.name: t for t in self.tools}
        # LLM 返回的是工具名字符串，需要快速找到对应的 Tool 实例来执行

        # ── 对话历史 ──────────────────────────────────────────────
        self.messages: list[dict] = []
        # 起点为空列表。每轮对话会不断往里追加：
        #   {"role": "user",      "content": "..."}    — 用户输入
        #   {"role": "assistant", "content": "...", "tool_calls": [...]} — LLM 回复（可能带工具调用）
        #   {"role": "tool",      "tool_call_id": "..", "content": "..."} — 工具执行结果
        # 每次发请求时，把整个 messages 列表发给 LLM，它就能记住之前的一切

        # ── 上下文管理器 ──────────────────────────────────────────
        self.context = ContextManager(max_tokens=max_context_tokens)
        # 会在每次操作后检查 token 数，超出阈值就分三档压缩：
        #   50%（半满）：截短过长的工具输出
        #   70%（警告）：把旧轮次交给 LLM 总结成摘要
        #   90%（紧急）：连摘要带最近几轮收到最紧

        # ── 轮次上限 ──────────────────────────────────────────────
        self.max_rounds = max_rounds
        # 防止 Agent 陷入「调工具 → 结果不好 → 再调 → 还不好」的死循环

        # ── 系统提示词 ────────────────────────────────────────────
        self._system = system_prompt_text or system_prompt(self.tools)
        # 优先用调用方传入的自定义提示词（M4 多角色人设），否则自动生成默认提示词。
        # 内容是告诉 LLM：
        #   - 你是一个 coding agent（或自定义人设：售前/售后/投诉专员）
        #   - 你有这些工具可用
        #   - 你的行为规范是什么
        # 每次调用 LLM 时，把它放在消息列表的最开头

        # ── 子 Agent 能力注入 ─────────────────────────────────────
        for t in self.tools:
            if isinstance(t, AgentTool):
                t._parent_agent = self
        # AgentTool 需要知道自己属于哪个父 Agent，以便派生子 Agent 时：
        #   1. 复用父 Agent 的 LLM 连接（不新建）
        #   2. 拿到父 Agent 的工具列表（去掉 agent 工具本身防止递归）
        #   3. 共享计费上下文

    # ==================================================================
    # _full_messages — 拼接出完整的消息列表发给 LLM
    # ==================================================================
    def _full_messages(self) -> list[dict]:
        """
        返回发给 LLM 的完整消息列表 =
            [系统提示词（role=system）] + [对话历史（role=user/assistant/tool）]

        系统提示词永远在最前面，对话历史跟在后面。
        LLM 每次请求都能看到完整的上下文（前提是没被压缩裁掉）。
        """
        return [{"role": "system", "content": self._system}] + self.messages

    # ==================================================================
    # _tool_schemas — 生成所有工具的 JSON Schema 定义
    # ==================================================================
    def _tool_schemas(self) -> list[dict]:
        """
        把每个工具的 schema() 方法结果收集起来，返回一个列表。

        每个工具的 schema 是 OpenAI 兼容的 function-calling 格式：
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "读取指定文件的内容",
                    "parameters": { ... }   // JSON Schema 描述参数
                }
            }

        LLM 拿到这个列表后，就知道它有哪些工具可用、每个工具需要什么参数。
        """
        return [t.schema() for t in self.tools]

    # ==================================================================
    # chat — Agent 的主入口，整个程序就这一个对外方法
    # ==================================================================
    def chat(self, user_input: str, on_token=None, on_tool=None) -> str:
        """
        处理一条用户消息。内部可能走多轮 LLM ↔ 工具调用，直到 LLM 返回纯文本。

        参数：
            user_input   — 用户在 REPL 里输入的内容（字符串）
            on_token      — 可选回调：每收到一个流式 token 就调一次（用于实时打印）
            on_tool       — 可选回调：每调用一个工具就调一次（用于显示工具名称）

        返回：
            LLM 的最终文本回复（当它不再需要调工具时）

        这就是整个 Agent 的「本体」——一个 while 循环。
        ==================================================================
        """

        # 【第 0 步】预算预检：累计费用已超预算则不发起请求，直接给兜底回复。
        # 用 getattr 防御：自定义 LLM（如测试替身 ScriptedLLM）可能没实现 check_budget，
        # 此时优雅降级为"不设预算"。
        _check = getattr(self.llm, "check_budget", None)
        if _check is not None:
            try:
                _check()
            except BudgetExceeded as e:
                return self._budget_reply(e)

        # 【第 1 步】把用户输入追加到对话历史
        self.messages.append({"role": "user", "content": user_input})

        # 【第 2 步】立刻检查是否需要压缩上下文
        # 如果对话历史太长，token 数接近窗口上限，ContextManager 会自动：
        #   - 截断过长的工具输出结果
        #   - 让 LLM 总结旧的对话轮次
        #   - 确保不会超出 LLM 的上下文窗口
        self.context.maybe_compress(self.messages, self.llm)

        # 【第 3 步】进入主循环 — 这就是 Agent 的 while 循环本体
        for _ in range(self.max_rounds):
            # ------------------------------------------------------------
            # 3a. 调用 LLM，把完整消息 + 工具列表发过去
            # ------------------------------------------------------------
            try:
                resp = self.llm.chat(
                    messages=self._full_messages(),  # 系统提示词 + 对话历史
                    tools=self._tool_schemas(),       # 所有可用工具的 JSON Schema
                    on_token=on_token,               # 流式输出回调（每收到一个 token 就打印）
                )
            except BudgetExceeded as e:
                # 多轮途中预算耗尽：优雅收尾，返回兜底说明而不是崩掉整个会话
                return self._budget_reply(e)
            # LLM 返回的是一个响应对象，包含：
            #   resp.content      — 文本内容（如果有的话）
            #   resp.tool_calls   — 工具调用列表（如果要调工具）
            #   resp.message      — 完整的 assistant 消息（用于追加到历史）
            #   resp.usage        — token 用量统计

            # ------------------------------------------------------------
            # 3b. 判断：LLM 是否还要调工具？
            # ------------------------------------------------------------
            if not resp.tool_calls:
                # LLM 不再要调工具 → 说明它已经完成了所有工作，
                # 现在给出的就是最终答案。把回复追加到历史，然后返回文本。
                self.messages.append(resp.message)
                return resp.content

            # ------------------------------------------------------------
            # 3c. LLM 要调工具 → 把 assistant 消息追加到历史
            # ------------------------------------------------------------
            # 这条消息里带着 tool_calls 列表，记录了 LLM 想调哪些工具、传什么参数
            self.messages.append(resp.message)

            # ------------------------------------------------------------
            # 3d. 执行工具调用
            # ------------------------------------------------------------
            try:
                if len(resp.tool_calls) == 1:
                    # 【只有一个工具调用】 → 串行执行即可
                    tc = resp.tool_calls[0]       # 取唯一的工具调用
                    if on_tool:
                        on_tool(tc.name, tc.arguments)  # 通知上层"正在调工具 X"
                    result = self._exec_tool(tc)   # 执行工具，拿到结果字符串
                    # 把工具结果作为 tool 消息追加到对话历史
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,     # 必须匹配 LLM 给的 id
                        "content": result,
                    })
                else:
                    # 【多个工具调用】 → 并行执行
                    # 参考 Claude Code 的 StreamingToolExecutor 设计：
                    # 当 LLM 一次性返回多个工具调用时（比如同时读两个文件），
                    # 它们之间没有依赖关系，用线程池并发执行，总耗时约等于最慢的那个。
                    results = self._exec_tools_parallel(resp.tool_calls, on_tool)
                    # 按顺序把每个工具结果追加到对话历史
                    for tc, result in zip(resp.tool_calls, results):
                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result,
                        })

            except KeyboardInterrupt:
                # 【特殊处理：用户按 Ctrl+C 打断了工具执行】
                #
                # 问题：如果 LLM 的消息里声明了要用 n 个工具，但实际只有 m 个
                # 执行完了（m < n），剩下的 n-m 个工具调用就缺了对应的 tool 消息。
                # OpenAI 兼容 API 要求：每条 assistant 消息里每个 tool_call_id
                # 都必须有一条 role=tool 的消息与之对应，否则请求会报错。
                #
                # 解决：给所有没拿到结果的 tool_call 补一条 content="[interrupted]"。
                self._answer_pending_tool_calls(resp.tool_calls)
                raise   # 把 KeyboardInterrupt 继续往上抛，让上层处理

            # ------------------------------------------------------------
            # 3e. 工具执行完后，再检查一次是否需要压缩上下文
            # ------------------------------------------------------------
            # 工具的输出可能很大（比如读了整个大文件），导致 token 暴涨
            self.context.maybe_compress(self.messages, self.llm)

        # 【第 4 步】如果走到了这里，说明 max_rounds 轮都用完了还没拿到最终答案
        # 这是一个安全兜底，防止 Agent 陷入无限循环
        return "(reached maximum tool-call rounds)"

    # ==================================================================
    # _exec_tool — 执行单个工具调用
    # ==================================================================
    def _exec_tool(self, tc) -> str:
        """
        执行一个工具调用，返回工具的输出结果字符串。

        参数：
            tc — LLM 返回的 ToolCall 对象，包含：
                 tc.name       — 工具名称（如 "read_file"）
                 tc.arguments  — 工具参数（如 {"path": "src/main.py"}）
                 tc.id         — 工具调用 ID（用于匹配 tool 消息）

        返回：
            工具执行的输出字符串。如果出错，返回错误描述字符串。

        三步安全校验：
            1. 工具是否存在？
            2. 参数签名是否匹配？（防止 LLM 乱传参数）
            3. 执行工具本身是否抛异常？
        """
        # ── 第 1 步：查找工具 ─────────────────────────────────────
        tool = self._tool_by_name.get(tc.name)
        if tool is None:
            # LLM 可能编了一个不存在的工具名 → 返回错误字符串，不打崩溃
            return f"Error: unknown tool '{tc.name}'"

        # ── 第 2 步：参数签名校验 ─────────────────────────────────
        # 用 Python 的 inspect 模块检查 LLM 传的参数能不能对上工具的真实签名。
        # 这是一道重要的防线：如果让一个 TypeError 在工具内部抛出来，
        # 外面分不清是"LLM 传错参数"还是"工具自身逻辑有 bug"。
        # 这里先绑一遍：绑不上 → 报"参数错误"；绑上了 → 参数没问题。
        try:
            inspect.signature(tool.execute).bind(**tc.arguments)
        except TypeError as e:
            return f"Error: bad arguments for {tc.name}: {e}"

        # ── 第 3 步：执行工具 ─────────────────────────────────────
        try:
            return tool.execute(**tc.arguments)
        except Exception as e:
            # 工具执行过程中抛异常 → 不崩溃 Agent，返回错误信息给 LLM
            # LLM 拿到错误信息后可以尝试修正参数再调一次
            return f"Error executing {tc.name}: {e}"

    # ==================================================================
    # _exec_tools_parallel — 线程池并行执行多个工具
    # ==================================================================
    def _exec_tools_parallel(self, tool_calls, on_tool=None) -> list[str]:
        """
        用线程池并发执行多个工具调用。

        设计背景：
            Claude Code 有一个 StreamingToolExecutor，能在 LLM 还在生成 token
            的时候就开始执行工具。CoreCoder 做了简化：等 LLM 把所有 tool_calls
            都生成完后，再把它们一起丢进线程池并发跑。

        为什么用线程而不是进程：
            这些工具大多是 I/O 密集型（读文件、调 API、执行命令），
            GIL 不是瓶颈，线程池足够。

        max_workers=8：最多同时跑 8 个工具，多了也没意义。
        """
        # 先通知上层要调哪些工具（REPL 里会打印 "> bash(...)" 这样的提示）
        for tc in tool_calls:
            if on_tool:
                on_tool(tc.name, tc.arguments)

        # 用线程池提交所有工具调用，然后用 futures 收集结果
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(self._exec_tool, tc) for tc in tool_calls]
            # f.result() 会阻塞到对应的工具执行完，返回结果字符串
            return [f.result() for f in futures]

    # ==================================================================
    # _answer_pending_tool_calls — 处理 Ctrl+C 打断后的脏数据
    # ==================================================================
    def _answer_pending_tool_calls(self, tool_calls):
        """
        给所有未执行的工具调用补一条 "[interrupted]" 消息。

        场景：
            用户按 Ctrl+C 打断了工具执行。此时对话历史里有一条 assistant 消息
            声明了 n 个 tool_calls，但只有 m 个（m < n）有对应的 tool 消息。
            OpenAI 兼容 API 会拒绝这种不对应的请求。

        做法：
            1. 扫描 messages，收集所有已经有回复的 tool_call_id
            2. 对于每个没有回复的 tool_call，追加一条 content="[interrupted]"
            3. 这样下次发请求时，所有 tool_call_id 都有对应的回复，不会报错
        """
        # 收集已经被回答的 tool_call_id
        answered = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}

        # 给每个缺回复的 tool_call 补一条
        for tc in tool_calls:
            if tc.id not in answered:
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": "[interrupted]",
                })

    # ==================================================================
    # _budget_reply — 预算超限的优雅收尾
    # ==================================================================
    def _budget_reply(self, e: BudgetExceeded) -> str:
        """
        返回用户可读的兜底说明，而非抛异常崩掉会话。

        e.current / e.budget 来自 LLM 的累计费用统计，展示具体数字
        让用户知道花了多少、超了多少，并给出下一步指引（/reset 或调预算）。
        """
        return (
            f"[预算已耗尽] 本次会话累计费用 ${e.current:.4f} 已超过预算上限 ${e.budget:.2f}，"
            "回复已中止。可输入 /reset 开始新会话，或调高 CORECODER_BUDGET 后继续。"
        )

    # ==================================================================
    # reset — 清空对话历史
    # ==================================================================
    def reset(self):
        """
        清空对话历史。在 REPL 里输入 /reset 时会调用这个。

        清空后 LLM 会忘记之前的一切对话，就像重新开了一个 Agent 实例。
        适合场景：
            - 上一个任务完成了，开始一个新任务
            - 对话历史太乱，LLM 被带偏了
            - 手动切换上下文
        """
        self.messages.clear()

# ============================================================================
# 总结：这个文件的价值
# ============================================================================
#
# 整个 CoreCoder 引擎的核心逻辑，就浓缩在这个 150 行的文件里。
# 它说明了一件事：一个能真正改代码的 AI Agent，本质就两个东西 ——
# 一个 while 循环 + 一套工具。
#
# 剩下的 900 多行代码（上下文压缩、工具实现、LLM 重试、REPL 界面），
# 都是为了让这个循环在真实世界里能扛得住各种意外情况的"脏活"。
#
# 读懂了这个文件，就读懂了 AI Coding Agent 的心脏。
# ============================================================================
