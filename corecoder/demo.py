"""Offline scripted demo: 电商客服全链路演示（无需 API key）。

用 ScriptedLLM 驱动真实的 Agent 循环，模拟用户问「订单怎么还没发货」，
观察 query_order -> track_logistics -> 客服式答复 的完整 ReAct 过程。
"""

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from .agent import Agent
from .llm import LLMResponse, ScriptedLLM, ToolCall

console = Console()

_TASK = "我的订单 ORD20260815001 怎么还没发货？"


def _script() -> list[LLMResponse]:
    return [
        LLMResponse(
            content="好的，我先帮您查一下订单状态。",
            tool_calls=[ToolCall(id="c1", name="query_order", arguments={"order_id": "ORD20260815001"})],
        ),
        LLMResponse(
            content="订单已经发货了，我再帮您查一下物流轨迹。",
            tool_calls=[ToolCall(id="c2", name="track_logistics", arguments={"tracking_no": "SF1234567890"})],
        ),
        LLMResponse(
            content="您的订单 **ORD20260815001** 已于 8 月 13 日发货，目前正在运输中。\n\n"
            "物流轨迹：\n"
            "1. 8-13 15:00 【广州】快件已揽收\n"
            "2. 8-13 18:30 【广州转运中心】等待中转\n"
            "3. 8-14 02:10 【广州转运中心】已发出，下一站【深圳】\n"
            "4. 8-14 09:40 【深圳转运中心】已到达，正在分拣\n\n"
            "预计今天内会离开深圳转运中心发往您所在城市，请耐心等待。"
            "如需申请退款或有其他问题，随时告诉我。"
        ),
    ]


def _summarize(args: dict) -> str:
    parts = []
    for key, value in args.items():
        text = str(value)
        if len(text) > 60:
            text = text[:57] + "..."
        parts.append(f"{key}={text}")
    return " ".join(parts)


def run_demo() -> int:
    agent = Agent(llm=ScriptedLLM(_script()))

    console.print(Panel.fit(f"[bold]{_TASK}[/]", title="电商客服 demo (offline)"))
    result = agent.chat(
        _TASK,
        on_tool=lambda name, args: console.print(f"[cyan]tool:[/] {name} {_summarize(args)}"),
    )
    console.print(Panel.fit(Markdown(result), title="客服答复"))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_demo())
