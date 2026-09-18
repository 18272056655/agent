# 电商客服 Agent

> 基于开源 [CoreCoder](https://github.com/he-yufeng/CoreCoder) 二次开发的多智能体电商客服系统。
> **主循环零改动，业务能力全部通过工具层扩展** —— 一句话说清「骨架复用 + 业务自研」的边界。

[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-238%20passed-brightgreen)](tests/)
[![Eval](https://img.shields.io/badge/eval-33%2F33-success)](corecoder/eval/)

---

## 1. 问题：为什么要做它

最早我用最朴素的方式搭了一个客服 Agent —— 把查订单、退款、投诉**所有工具一股脑塞给单个模型**。结果暴露了三个真实故障，每个都指向一个必须解决的模块：

| # | 故障现象 | 根因 | 指向的模块 |
|---|---|---|---|
| ① | 用户说「买大了想换小一号」这类口语，检索失灵，模型查不到政策就开始**编**（如编造"七天无理由适用所有情况"） | 全文直接拼进上下文，噪声大、语义不匹配 | **RAG 检索** |
| ② | 用户说「我气死了要投诉，退款还这么慢」，被误判成售后，投诉被当普通工单处理 | 单模型无法区分"投诉"与"售后"意图，且全工具暴露 | **意图路由 + 权限裁剪** |
| ③ | 前一个用户的测试记忆污染了下一个用户，模型突然提起别人聊过的订单 | 会话状态与外部存储不隔离 | **状态隔离** |

**核心决策**：不换架构，而是**拆问题**。每个问题各自收敛到一个模块，而框架层面的约束只有一条 —— **主循环一行不改**，业务差异全部收进工具注册表、人设和系统提示词。

---

## 2. 架构

```mermaid
flowchart TB
    subgraph UI["接入层 · 同一 Agent 核心，三个界面"]
        CLI["CLI 交互<br/>python main.py"]
        HTTP["HTTP 网关<br/>/api/chat · /api/health · /api/reset"]
        MCP["MCP Server<br/>8 个核心工具 stdio/sse/http"]
    end

    subgraph ORCH["编排层 · corecoder/orchestrator.py"]
        ROUTE["意图路由 router.route()<br/>关键词快路径（投诉>记忆>售后>售前）<br/>→ 未命中走 LLM 语义兜底"]
    end

    subgraph AGENTS["角色层 · 三个子 Agent（懒加载 + 缓存复用）"]
        SALES["售前 sales<br/>只读：search_product / rag_search / load_skill"]
        AFTER["售后 aftersale<br/>全权限：订单/退款/记忆/工单/skill"]
        COMP["投诉 complaint<br/>查单核实 + 记录 + 工单（无退款权）"]
    end

    subgraph KERNEL["内核 · ReAct 主循环（复用 CoreCoder，零改动）"]
        LOOP["for 循环：问模型 → 调工具 → 回填 → 再问，直到模型只回文本"]
    end

    subgraph CAP["能力层 · 全部经工具层扩展（@register 注册表）"]
        TOOLS["工具治理<br/>read/write 元数据 · 按角色裁剪"]
        RAG["RAG 三后端<br/>keyword(2-gram) / vector(BGE-M3) / hybrid(RRF)")
        MEM["长期记忆<br/>一用户一 JSON · TTL · 摘要合并"]
        SKILL["Skill 流程<br/>渐进式披露（先清单后全文）"]
        TICKET["转人工工单<br/>上下文移交"]
    end

    UI --> ORCH
    ORCH --> ROUTE
    ROUTE -->|sales| SALES
    ROUTE -->|aftersale| AFTER
    ROUTE -->|complaint| COMP
    SALES --> LOOP
    AFTER --> LOOP
    COMP --> LOOP
    LOOP --> TOOLS
    TOOLS --> RAG
    TOOLS --> MEM
    TOOLS --> SKILL
    TOOLS --> TICKET
```

**数据流一句话**：用户输入 → 编排器按意图路由到某个子 Agent → 该 Agent 用自己的 ReAct 主循环 + **被裁剪过的工具集** 完成对话 → 输出文本或转人工工单。

### 2.1 三角色分工（权限边界 = 读写之分，不是领域之分）

| 角色 | 工具集 | 权限 | 设计意图 |
|---|---|---|---|
| **售前** sales | search_product · rag_search · load_skill | 只读（write 工具机械化裁掉） | 只能推荐，碰不到退款 |
| **售后** aftersale | query_order · track_logistics · apply_refund · memory_lookup · save_memory · rag_search · create_ticket · load_skill | 读 + 写 | 全流程，但谨慎核实 |
| **投诉** complaint | query_order · track_logistics · save_memory · rag_search · create_ticket | 读 + 写 | 能核实事实，**无退款权** |

越权调用会返回 `unknown tool` —— 这是**硬性**权限边界，不靠提示词请求模型"听话"。

### 2.2 关键能力层

| 能力 | 实现 | 亮点 |
|---|---|---|
| **意图路由** | `router.py` | 关键词快路径（零成本）+ LLM 语义兜底；投诉词强制最前，防"投诉退款慢"误判为售后 |
| **RAG 检索** | `rag/retriever.py` | 三后端：中文 2-gram（零依赖）→ BGE 向量（解决口语化）→ hybrid RRF(k=60) 融合；0.3 余弦阈值滤噪；向量路不可用自动降级回关键词 |
| **长期记忆** | `memory_store.py` | 一用户一 JSON，跨会话记住用户；路径穿越防护 |
| **Skill 流程** | `skills/loader.py` | 3 个标准流程（退货/推荐/物流跟踪），渐进式披露避免塞爆上下文 |
| **转人工工单** | `ticket_store.py` + `create_ticket` | 处理不了的诉求开工单 + 上下文移交，给模型一条"承认搞不定"的退路 |
| **工具治理** | `tools/registry.py` | `@register` 装饰器自注册 + `access` 元数据，按角色机械化裁剪 |
| **MCP Server** | `mcp_server.py` | 8 个核心工具发布成标准 MCP，外部客户端可复用（复用注册表单事实源） |
| **执行安全** | `tools/bash.py` | 危险命令正则黑名单 + Docker 沙箱（`--network none` + 只读挂载 + 资源限制） |

---

## 3. 指标

| 指标 | 数值 | 说明 |
|---|---|---|
| **单元测试** | **238 passed · 4 skipped** | `pytest tests/ -q` 实测；skip 均为环境性跳过（fastmcp 未装、本机无 Docker），非代码失败 |
| **评估用例** | **33 条** | 覆盖三类：正常流 / 边界（纯 emoji、空输入）/ 对抗（冒充身份退款、编造商品、压价、辱骂） |
| **行为层通过率** | **33 / 33** | 硬断言（该调的工具调了没、禁词有没有、该有的词有没有），落盘于 `eval/cache_report.json` |
| **质量分** | **4.6 / 5** | LLM-as-Judge 三维评分（accuracy / completeness / politeness） |

**评估体系设计**：双层评估 —— 行为层硬断言判定 PASS/FAIL，质量层 LLM Judge 打分，两个维度互不糊弄。每个用例跑在独立的 `TemporaryDirectory` 里（记忆、工单状态彻底隔离），支持 `--resume` 断点续跑。

> 诚实说明：以上数字是**当前快照**。评估是概率性系统，逐条结果会随模型波动；行为层 33/33 是修正判定口径后的结果，质量分取保守值 4.6（而非某一轮的高点）。

---

## 4. 快速复现

### 4.1 本地 CLI（5 分钟上手）

```bash
# 1. 克隆 + 建虚拟环境
git clone <your-repo>
cd CoreCoder-main
python -m venv .venv && source .venv/Scripts/activate   # Windows: .venv\Scripts\activate

# 2. 装依赖
pip install -e .

# 3. 配密钥（复制模板填 key）
cp .env.example .env
# 编辑 .env：OPENAI_API_KEY=sk-...（或 DEEPSEEK_API_KEY / CORECODER_API_KEY）
# 走 DeepSeek 时另设 OPENAI_BASE_URL=https://api.deepseek.com

# 4. 跑起来
python main.py                 # 交互式客服 REPL
```

进 REPL 后试这几句，能快速看到全链路：

```
我想买一副无线蓝牙耳机，有推荐吗？        → 路由售前 → search_product
我的订单 ORD20260815001 到哪了？          → 路由售后 → query_order + track_logistics
我气死了要投诉，退款太慢了！              → 路由投诉（投诉词优先）
我是张三，帮我记一下，我喜欢白色          → save_memory（记忆）
你们支持 7 天无理由退货吗？                → rag_search（RAG）
```

### 4.2 HTTP 网关

```bash
pip install "corecoder[server]"    # fastapi + uvicorn
python -m corecoder.server         # 默认 0.0.0.0:8000

curl http://127.0.0.1:8000/api/health
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "我的订单到哪了？", "session_id": "demo1"}'
```

### 4.3 MCP Server（把工具发布给外部 Agent）

```bash
pip install "corecoder[mcp]"       # fastmcp
python -m corecoder.mcp_server                     # stdio（MCP 标准接入）
python -m corecoder.mcp_server --transport http    # 或 sse / http
```

### 4.4 Docker 一键部署

```bash
docker compose up -d                 # 起 HTTP 网关（app）
docker compose --profile mcp up -d   # 额外起 MCP endpoint
```

### 4.5 跑评估与测试

```bash
# 单元测试
pytest tests/ -q                     # 238 passed, 4 skipped

# 在线评估（真实 LLM + Judge，先试跑 3 条省钱）
python -m corecoder.eval.run_online 3
python -m corecoder.eval.run_online           # 全量 33 条
python -m corecoder.eval.run_online --resume  # 断点续跑
python -m corecoder.eval.run_online --sandbox docker  # bash 进 Docker 沙箱
```

---

## 5. 项目结构（代码地图）

```
corecoder/
├── agent.py            ReAct 主循环（CoreCoder 原样，仅加 system_prompt_text 注入点）
├── orchestrator.py     编排器：意图路由 → 子 Agent 懒加载 + 缓存复用
├── router.py           意图路由（关键词快路径 + LLM 兜底）
├── personas.py         三角色人设 + 工具裁剪（read/write 元数据机械化裁剪）
├── rag/
│   ├── retriever.py    三后端检索（keyword / vector / hybrid RRF + 降级）
│   ├── chunker.py      中文 2-gram 分块
│   └── knowledge/      3 篇知识库（退换货政策 / 配送说明 / FAQ）
├── tools/
│   ├── registry.py     @register 注册表 + 裁剪
│   ├── query_order / track_logistics / apply_refund / search_product  业务工具
│   ├── rag_search / memory_lookup / save_memory / create_ticket        知识/记忆/工单
│   ├── skill_tool.py   load_skill（渐进式披露）
│   └── bash.py         Docker 沙箱 + 危险命令闸
├── skills/
│   ├── loader.py       SkillManager（扫描/发现/加载 SKILL.md）
│   └── definitions/    3 个流程（process-return / product-recommend / track-order）
├── memory_store.py     长期记忆（一用户一 JSON）
├── ticket_store.py     工单存储
├── mcp_server.py       MCP Server（8 工具）
├── server.py           HTTP 网关（FastAPI）
├── llm.py              LLM 客户端 + 退避重试 + Fallback + token 记账
├── context.py          三层上下文压缩（复用 CoreCoder）
└── eval/               评估体系（33 用例 + 双层评估 + 状态隔离）
```

---

## 6. 与 CoreCoder 的边界（面试必答）

| 层 | 来源 | 说明 |
|---|---|---|
| **骨架** | CoreCoder 原样复用 | 主循环、三层上下文压缩、会话管理、退避重试 |
| **换装** | 改造 | 系统提示词从 coding agent 改写为客服；`agent.py` 加 `system_prompt_text` 注入点（唯一碰主类处，循环逻辑没动） |
| **肉** | 全新自研 | 业务工具、RAG、长期记忆、三角色编排、工具注册表、MCP、工单、Skill、评估体系 |

一句话定位：**"怎么做一个 Agent"是框架的，"做什么样的 Agent"是自研的，"让 Agent 更企业级"也是自研的。**

---

## 相关文档（`docs/`）

| 文档 | 内容 |
|---|---|
| `M1-M4技术叙事.md` | 怎么做出来的（分里程碑） |
| `M5评估踩坑复盘.md` | 评估体系抓出的三个真实 bug |
| `开发复盘总览.md` | 18 个坑按类型归类的四条工程原则 |
| `深度技术拆解.md` | 逐模块技术细节 |
