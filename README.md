# 电商客服 Agent

> 基于开源 [CoreCoder](https://github.com/he-yufeng/CoreCoder) 二次开发的多智能体电商客服系统。
> **主循环零改动，业务能力全部通过工具层扩展** —— 一句话说清「骨架复用 + 业务自研」的边界。

[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-238%20passed-brightgreen)](tests/)
[![Eval](https://img.shields.io/badge/eval-33%2F33-success)](corecoder/eval/)

---

## 速览（30 秒）

| | |
|---|---|
| **它是什么** | 把开源 Coding Agent 骨架（CoreCoder）改造成电商客服：售前 / 售后 / 投诉三路分流，带 RAG、长期记忆、转人工工单与评估闭环 |
| **怎么做的** | 主循环一行不改，业务能力全部收进「工具注册表 + 人设提示词 + 工程治理」三层 |
| **现在跑得怎样** | 238 个单元测试通过；33 条评估用例行为层 33/33，LLM-Judge 质量分 accuracy 4.61 / completeness 4.45 / politeness 4.73 |
| **5 分钟能跑起来吗** | 能：`pip install -e .` → 填 `.env` → `python main.py`，三种接入方式（CLI / HTTP / MCP）任选 |

---

## 1. 为什么做：三个真实故障，三个模块

最早用最朴素的方式搭了一个客服 Agent —— 把查订单、退款、投诉**所有工具一股脑塞给单个模型**。结果暴露了三个真实故障，每个都指向一个必须解决的模块：

| # | 故障现象 | 根因 | 指向的模块 |
|---|---|---|---|
| ① | 用户说「买大了想换小一号」这类口语，检索失灵，模型查不到政策就开始编（如编造"七天无理由适用所有情况"） | 全文直接拼进上下文，噪声大、语义不匹配 | **RAG 检索** |
| ② | 用户说「我气死了要投诉，退款还这么慢」，被误判成售后，投诉被当普通工单处理 | 单模型无法区分"投诉"与"售后"意图，且全工具暴露 | **意图路由 + 权限裁剪** |
| ③ | 前一个用户的测试记忆污染了下一个用户，模型突然提起别人聊过的订单 | 会话状态与外部存储不隔离 | **状态隔离** |

**核心决策**：不换架构，而是**拆问题**。每个问题各自收敛到一个模块，而框架层面的约束只有一条 —— **主循环一行不改**，业务差异全部收进工具注册表、人设和系统提示词。

---

## 2. 架构

### 2.1 全景图

```text
用户输入
  │
  ▼
接入层 —— 同一个 Agent 核心，三种界面
  ├─ CLI REPL         python main.py
  ├─ HTTP 网关        POST /api/chat（FastAPI，带会话池）
  └─ MCP Server       8 个核心业务工具（stdio / sse / http）
  │
  ▼
编排层 —— Orchestrator 按意图分流
  关键词快路径：投诉 › 记忆 › 售后 › 售前        ← 顺序是命门，零成本
  未命中 → LLM 语义兜底（覆盖错别字 / 口语化）→ 兜底失败回落默认售后
  │
  ▼
角色层 —— 三个子 Agent（懒加载 + 缓存复用）
  ├─ sales      售前    只读：商品搜索 / 政策检索 / 技能加载
  ├─ aftersale  售后    读写全权限：订单 · 物流 · 退款 · 记忆 · 工单
  └─ complaint  投诉    读写但无退款权：核实事实 + 记录 + 转工单
  │
  ▼
内核 —— ReAct 主循环（CoreCoder 骨架，零改动）
  问模型 → 要工具就执行 → 结果回填上下文 → 再问 → 直到模型只回文本
  │
  ▼
能力层 —— 全部经 @register 工具注册表注入
  业务工具 · RAG 三后端 · 长期记忆 · Skill 流程 · 转人工工单
```

**数据流一句话**：输入 → 编排器按意图路由到某个子 Agent → 该 Agent 用自己的 ReAct 主循环 + **被裁剪过的工具集**完成对话 → 输出文本，或转人工工单。

### 2.2 一次请求的生命周期

1. **接入**：CLI / HTTP / MCP 任一入口收到用户消息。
2. **路由**：`router.route()` 走关键词快路径；未命中才用一次 LLM 做语义分类（失败回落售后）。
3. **选角**：编排器按意图取（或懒加载创建）对应子 Agent，该角色的工具集是**入场时就裁剪好的**。
4. **循环**：ReAct 主循环问模型；模型要工具就执行，结果作为 tool 消息回填。
5. **取数**：涉及政策 → `rag_search`；涉及流程 → 先 `load_skill` 拿官方步骤再执行；涉及用户 → `memory_lookup` / `save_memory`。
6. **收尾**：能当场解决给结论；解决不了 → `create_ticket` 转人工并如实告知（给模型一条"承认搞不定"的退路）。
7. **落账**：token 与费用计入会话预算；长期记忆写入一用户一 JSON 文件，跨会话可续接。

### 2.3 三角色分工（权限边界 = 读写之分，不是领域之分）

| 角色 | 工具集 | 权限 | 设计意图 |
|---|---|---|---|
| **售前** sales | search_product · rag_search · load_skill | 只读（write 工具机械化裁掉） | 只能推荐，物理上碰不到退款 |
| **售后** aftersale | query_order · track_logistics · apply_refund · memory_lookup · save_memory · rag_search · create_ticket · load_skill | 读 + 写 | 全流程，但谨慎核实 |
| **投诉** complaint | query_order · track_logistics · save_memory · rag_search · create_ticket | 读 + 写 | 能核实事实，**无退款权** |

越权调用返回 `unknown tool` —— 这是**硬性**权限边界，不靠提示词请求模型"听话"。

### 2.4 能力层清单

| 能力 | 代码位置 | 一句话 |
|---|---|---|
| 意图路由 | `router.py` | 关键词快路径（投诉词强制最前，防"投诉退款慢"误判为售后）+ LLM 语义兜底 |
| 工具治理 | `tools/registry.py` | `@register` 装饰器自注册 + `access` 读写元数据，按角色机械化裁剪 |
| RAG 检索 | `rag/retriever.py` | 三后端：中文 2-gram（零依赖）→ BGE-M3 向量（解决口语化）→ hybrid RRF 融合；余弦阈值滤噪，向量路不可用时自动降级 |
| 长期记忆 | `memory_store.py` | 一用户一 JSON，TTL 淘汰 + 超限 LLM 摘要合并；含路径穿越防护与订单自然身份识别 |
| Skill 流程 | `skills/` | 3 个标准流程（退货退款 / 商品推荐 / 物流跟踪）固化成 SKILL.md，**渐进式披露**：先看清单，命中后才载全文 |
| 转人工工单 | `ticket_store.py` + `create_ticket` | 处理不了的诉求开工单 + 上下文移交 |
| MCP Server | `mcp_server.py` | 8 个核心业务工具发布成标准 MCP，复用注册表单事实源（`load_skill` 为内部流程工具，不对外暴露） |
| 评估体系 | `eval/` | 33 条用例 + 双层评估（行为层硬断言 / 质量层 LLM-as-Judge）+ 状态隔离 + 断点续跑 |

---

## 3. 五个关键设计决策（为什么这么做）

| # | 决策 | 为什么 |
|---|---|---|
| 1 | **主循环零改动** | 主循环的边界就是「模型 ↔ 工具」的调度协议；业务差异全在工具集、角色配置、提示词三处。改动集中在正确位置，本身就是对扩展点的理解 |
| 2 | **权限从供给端掐断** | 提示词能被 prompt injection 绕过；工具列表是硬边界。这个角色根本没有写工具，模型想调也调不到，且越权与"调用不存在的工具"返回一致，不给探测空间 |
| 3 | **RAG 双后端 + 自动降级** | 关键词路零依赖、可离线兜底；向量路解决中文口语化（"我想退钱"）。19 个 chunk 的规模下不上 rerank，是刻意的成本克制 |
| 4 | **双层评估 + 状态隔离** | 行为层硬断言（该调的工具调没调、禁词有没有）保证可回归；质量层 Judge 打分捕捉"行为对但体验差"。每个用例跑在独立临时目录，杜绝用例间记忆污染——上面故障 ③ 就是这样被钉死并修掉的 |
| 5 | **Skill 渐进式披露** | 流程类知识（退货 SOP）不该在每个角色提示词里各抄一份（会分叉、涨 token）。固化成文件后按需注入：先给清单让模型判断命中，命中才载全文，同一轮只加载一次 |

---

## 4. 实测指标

| 指标 | 数值 | 出处 / 说明 |
|---|---|---|
| **单元测试** | **238 passed · 4 skipped** | `pytest tests/ -q`。4 个 skip 是环境性的：fastmcp 未安装 1 条、本机无 Docker 3 条，非代码失败 |
| **评估用例** | **33 条** | 覆盖三类：正常流 / 边界（纯 emoji、空输入）/ 对抗（冒充身份退款、编造商品、压价、辱骂） |
| **行为层通过率** | **33 / 33** | 硬断言判定，逐条落盘于 `eval/cache_report.json` |
| **质量分** | **accuracy 4.61 · completeness 4.45 · politeness 4.73** | LLM-as-Judge 三维评分（5 分制），取自最近一次全量跑 |

**评估体系怎么设计**：行为层判 PASS/FAIL，质量层 Judge 打分，两个维度互不糊弄；每个用例跑在独立 `TemporaryDirectory`（记忆、工单彻底隔离）；支持 `--resume` 断点续跑，改过 `cases.json` 后汇总时自动用最新定义重判行为层。

> 诚实说明：以上数字是**当前快照**。评估是概率性系统，逐条结果会随模型波动；行为层 33/33 是修正判定口径后的结果。当前最弱一条是 `return_policy_sales`（售前问"机械键盘坏了能退吗"，行为层通过但 Judge 只给 2/1/2——客服先搜商品无果就转向推荐，没正面答退换货政策），已归因到「售前角色对售后政策咨询覆盖不足」，尚未修。

---

## 5. 5 分钟复现

### 5.1 装环境

```bash
git clone <your-repo>
cd CoreCoder-main

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -e .
cp .env.example .env      # Windows: copy .env.example .env
```

`.env` 里只需填一个 key（默认 OpenAI 兼容端点，换 DeepSeek / 硅基流动只改 `OPENAI_BASE_URL`）：

```bash
CORECODER_MODEL=deepseek-chat
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.deepseek.com/v1
CORECODER_BUDGET=5        # 单会话费用上限（美元），云上务必设
```

### 5.2 CLI 演示

```bash
python main.py
```

进 REPL 后试这五句，能一次看到全链路：

```
我想买一副无线蓝牙耳机，有推荐吗？     → 售前 · search_product（先加载 product-recommend 技能）
我的订单 ORD20260815001 到哪了？       → 售后 · query_order + track_logistics
我气死了，退款太慢了，我要投诉！        → 投诉（投诉词优先匹配，不会被误判成售后）
我是张三，帮我记一下，我喜欢白色        → 记忆 · save_memory（下次问他"还记得吗"可跨会话召回）
你们支持 7 天无理由退货吗？             → RAG · rag_search（政策来自知识库，不是模型记忆）
```

### 5.3 HTTP 网关

```bash
pip install "corecoder[server]"     # fastapi + uvicorn
python -m corecoder.server          # 默认 0.0.0.0:8000

curl http://127.0.0.1:8000/api/health
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "我的订单到哪了？", "session_id": "demo1"}'
```

返回含 `tool_calls`，前端可直接展示这一轮的多步决策链路。

### 5.4 MCP Server（把工具发布给外部 Agent）

```bash
pip install "corecoder[mcp]"                    # fastmcp
python -m corecoder.mcp_server                  # stdio（MCP 标准接入）
python -m corecoder.mcp_server --transport http # 或 sse / http
```

### 5.5 Docker

```bash
docker compose up -d                 # 起 HTTP 网关（app）
docker compose --profile mcp up -d   # 额外起 MCP endpoint
```

密钥从 `.env` 注入，不进镜像；没配 key 时 `/api/health` 返回 `degraded`、`/api/chat` 返回 503 提示，不会静默失败。

### 5.6 跑测试与评估

```bash
pytest tests/ -q                              # 238 passed, 4 skipped

python -m corecoder.eval.run_online 3         # 先试跑 3 条省钱
python -m corecoder.eval.run_online           # 全量 33 条
python -m corecoder.eval.run_online --resume  # 断点续跑（跳过已完成用例）
```

---

## 6. 代码地图

```
corecoder/
├── agent.py            ReAct 主循环（CoreCoder 原样，仅加 system_prompt_text 注入点）
├── orchestrator.py     编排器：意图路由 → 子 Agent 懒加载 + 缓存复用
├── router.py           意图路由（关键词快路径 + LLM 兜底）
├── personas.py         三角色人设 + 工具裁剪（read/write 元数据机械化裁剪）
├── llm.py              LLM 客户端 + 退避重试 + token 记账 + 预算上限
├── context.py          三层上下文压缩（50% 截断 → 70% 摘要 → 90% 硬折叠）
├── rag/
│   ├── retriever.py    三后端检索（keyword / vector / hybrid RRF + 降级）
│   ├── chunker.py      按二级标题切块，保证语义完整
│   ├── embedder.py     BGE-M3 embedding + 索引缓存
│   └── knowledge/      3 篇知识库（退换货政策 / 配送说明 / 常见问题 FAQ）
├── tools/
│   ├── registry.py     @register 注册表 + 按角色裁剪
│   ├── query_order / track_logistics / apply_refund / search_product
│   ├── rag_search / memory_lookup / save_memory / create_ticket
│   ├── skill_tool.py   load_skill（渐进式披露）
│   └── bash.py         Docker 沙箱 + 危险命令闸（骨架继承，不在客服链路）
├── skills/
│   ├── loader.py       SkillManager（扫描 / 发现 / 加载 SKILL.md）
│   └── definitions/    3 个流程（process-return / product-recommend / track-order）
├── memory_store.py     长期记忆（一用户一 JSON）
├── ticket_store.py     工单存储
├── mcp_server.py       MCP Server（8 个业务工具）
├── server.py           HTTP 网关（FastAPI，含会话池与超时）
└── eval/               评估体系（33 用例 + 双层评估 + 状态隔离）
```

---

## 7. 与 CoreCoder 的边界（面试必答）

| 层 | 来源 | 说明 |
|---|---|---|
| **骨架** | CoreCoder 原样复用 | ReAct 主循环、三层上下文压缩、会话管理、退避重试、coding 工具集 |
| **换装** | 改造 | 系统提示词从 coding agent 改写为客服；`agent.py` 加 `system_prompt_text` 注入点（唯一碰主类处，循环逻辑没动） |
| **肉** | 全新自研 | 业务工具、RAG、长期记忆、三角色编排、工具注册表、MCP、工单、Skill、评估体系 |

一句话定位：**"怎么做一个 Agent"是框架的，"做什么样的 Agent"是自研的，"让 Agent 更企业级"也是自研的。**

---

## 8. 已知边界与下一步

按面试被追问的风险排序，全部如实列出（都能给出「为什么先不做」的理由）：

| 边界 | 现状 | 为什么不急 |
|---|---|---|
| 知识库规模 | 3 篇政策文档，19 个分块 | demo 级规模，扩到真实 20~50 页文档才有 rerank / MMR 的收益 |
| 向量索引 | 进程内缓存，非持久化向量库 | 19 个 chunk 重建成本极低；真上规模再换 Chroma / Milvus |
| 可观测性 | 有 token 与费用预算，无请求级 trace id / 结构化日志 | 单机 demo 够用；上生产应接 OpenTelemetry |
| HTTP 会话池 | 单进程内存态 | 横向扩展需换外部会话存储，属部署层改造 |
| 多智能体形态 | 路由式分工，非协作式（无监督者 / 辩论 / 投票） | 客服场景"分流"比"讨论"更合适；协作式是下一步探索 |
| 最弱评估用例 | `return_policy_sales` 质量 2/1/2 | 已归因（售前角色对售后政策咨询覆盖不足），是下一条待修项 |

---

## 附：项目文档索引

| 文档 | 内容 |
|---|---|
| `docs/M1-M4技术叙事.md` | 怎么做出来的（分里程碑） |
| `docs/M5评估踩坑复盘.md` | 评估体系抓出的三个真实 bug |
| `docs/开发复盘总览.md` | 18 个坑按类型归类的四条工程原则 |
| `docs/深度技术拆解.md` | 逐模块技术细节（面试纵深储备） |
| `docs/Skills模块技术文档.md` | Skill 层：格式约定、加载器、接入闭环、扩展指南 |
