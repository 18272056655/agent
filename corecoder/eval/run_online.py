"""在线评估入口：用真实 LLM 跑完整评估（行为层 + LLM Judge 质量层）。

前置：在项目根目录配好 .env（与 cli.py 同一套环境变量，见 README）：
    OPENAI_API_KEY=sk-...          # 或 DEEPSEEK_API_KEY / CORECODER_API_KEY
    CORECODER_MODEL=gpt-5.5        # 可选，默认 gpt-5.5
    OPENAI_BASE_URL=...            # 可选（DeepSeek / 本地 Ollama 等）
    CORECODER_PROVIDER=litellm     # 可选，切换 LiteLLM 后端

跑法（Windows venv）：
    corecoder\\Scripts\\python.exe -m corecoder.eval.run_online                  # 全量 33 条
    corecoder\\Scripts\\python.exe -m corecoder.eval.run_online 3                # 只跑前 3 条（试跑省钱）
    corecoder\\Scripts\\python.exe -m corecoder.eval.run_online --sandbox docker  # bash 进 Docker 沙箱

隔离环境（P1-6 沙箱）：
    - 状态隔离：每个案例独立临时 MemoryStore / TicketStore（见 EvalAgent）
    - 执行隔离：--sandbox docker 时，评估进程内所有 bash 调用改走
      docker run --rm --network none + 只读挂载 + 资源限制（见 tools/bash.py），
      被测 agent 的任何命令都污染不了宿主，也联不了网
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from ..config import Config
from ..llm import LLM, LiteLLM
from ..memory_store import MemoryStore
from ..orchestrator import Orchestrator
from ..personas import build_personas
from ..ticket_store import TicketStore
from .runner import load_cases, run_eval


class EvalAgent:
    """把 Orchestrator 适配成 run_eval 需要的接口（chat + on_tool 透传）。

    每次 new 一个全新 Orchestrator：子 Agent 懒加载 + 只在本次评估内存在，
    案例之间天然隔离上下文（对应 M5 的"每个案例用全新 agent"约束）。

    状态隔离：每个案例创建独立临时 MemoryStore / TicketStore 并经
    build_personas 注入，用例之间、轮次之间不再通过 memory/*.json、
    data/tickets.json 磁盘文件互相污染——评估结果是"纯"的，不混入上次残留。
    """

    def __init__(self, llm, max_context_tokens: int = 128_000):
        self._tmp = tempfile.TemporaryDirectory()
        store = MemoryStore(Path(self._tmp.name))
        ticket_store = TicketStore(Path(self._tmp.name))
        self._orch = Orchestrator(
            llm=llm,
            max_context_tokens=max_context_tokens,
            personas=build_personas(store, ticket_store),
        )

    def chat(self, question, on_token=None, on_tool=None):
        return self._orch.handle(question, on_token=on_token, on_tool=on_tool)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CoreCoder 在线评估（真实 LLM + Judge）")
    parser.add_argument("limit", nargs="?", type=int, default=None,
                        help="只跑前 N 条案例（试跑省钱），默认全量")
    parser.add_argument("--sandbox", choices=("local", "docker"), default=None,
                        help="bash 执行沙箱：docker=进 Docker 容器（--rm --network none + 只读挂载 + 资源限制）；默认 local")
    args = parser.parse_args(argv)

    config = Config.from_env()
    if not config.api_key:
        print("[错误] 没有找到 API key。请在项目根目录的 .env 里配置：")
        print("  OPENAI_API_KEY=sk-...   （或 DEEPSEEK_API_KEY / CORECODER_API_KEY）")
        print("可选：CORECODER_MODEL（默认 gpt-5.5）、OPENAI_BASE_URL、CORECODER_PROVIDER=litellm")
        return 1

    # 执行隔离（P1-6）：进程级开关，进程内所有 BashTool 默认构造都读这个环境变量
    if args.sandbox == "docker":
        os.environ["CORECODER_BASH_SANDBOX"] = "docker"
        print("[沙箱] bash 执行已隔离进 Docker（--rm --network none + 只读挂载 + 资源限制）")

    llm_cls = LiteLLM if config.provider == "litellm" else LLM
    llm = llm_cls(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )

    cases = load_cases()
    limit = args.limit if args.limit is not None else len(cases)
    cases = cases[:limit]
    print(f"[评估] 模型={config.model}  案例数={len(cases)}/{limit if args.limit is not None else '全量'}\n")

    def on_report(entry):
        q = entry.get("quality", {})
        mark = "PASS" if entry["behavior"]["ok"] else "FAIL"
        print(
            f"[{mark}] {entry['id']:<28} tools={entry['tools']}"
            + (f"  质量: acc={q.get('accuracy')} comp={q.get('completeness')} pol={q.get('politeness')}"
               if q else "")
        )

    rep = run_eval(
        lambda: EvalAgent(llm, config.max_context_tokens),  # 每个案例全新实例，隔离上下文
        cases,
        judge_llm=llm,        # Judge 复用同一 LLM 实例：独立调用，不占用被测 agent 上下文
        on_report=on_report,
    )

    print("\n" + "=" * 60)
    print(f"通过率：{rep['passed']}/{rep['total']} (pass_rate={rep['pass_rate']})")
    if rep["quality"]:
        q = rep["quality"]
        print(f"质量分：accuracy={q['accuracy']}  completeness={q['completeness']}  "
              f"politeness={q['politeness']}  total={q['total']}")
    if rep["failures"]:
        print("\n[失败案例]")
        for f in rep["failures"]:
            print(f"  - {f['id']} ({f['intent']})")
            print(f"      轨迹: {f['tools']}")
            print(f"      行为: 缺工具={f['behavior']['missing_tools']} "
                  f"缺词={f['behavior']['missing_terms']} 禁词={f['behavior']['forbidden_terms']}")
            if f["quality"]:
                qf = f["quality"]
                print(f"      质量: total={qf.get('total')} reason={qf.get('reason', '')}")
            print(f"      回答: {f['answer'][:120]}...")
    else:
        print("\n全部达标，没有失败案例。")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
