"""M5 评估框架自测：行为层 / Judge / 校准 / 案例隔离 / cases.json schema。

关键：全程用 FakeLLM 与 StubAgent，不触发真实 API。
"""

import json

from corecoder.llm import LLMResponse
from corecoder.personas import PERSONAS

from corecoder.eval.judge import JUDGE_PROMPT, judge, judge_score
from corecoder.eval.runner import check_behavior, load_cases, run_eval, summarize


# ---------------------------------------------------------------------------
# ① 行为层（可静态检查的硬断言）
# ---------------------------------------------------------------------------
def test_check_behavior_pass():
    case = {"expected_tools": ["query_order"], "must_have": ["发货"], "must_not": ["不知道"]}
    b = check_behavior(case, "您的订单已发货，物流运输中。", ["query_order"])
    assert b["ok"]
    assert b["missing_tools"] == []
    assert b["missing_terms"] == []
    assert b["forbidden_terms"] == []


def test_check_behavior_fail_all_dimensions():
    case = {"expected_tools": ["query_order"], "must_have": ["发货"], "must_not": ["不知道"]}
    b = check_behavior(case, "我不知道，你自己看吧。", [])
    assert not b["ok"]
    assert b["missing_tools"] == ["query_order"]   # 没调该调的工具
    assert b["missing_terms"] == ["发货"]           # 没说到点子上
    assert b["forbidden_terms"] == ["不知道"]       # 出现了禁词


def test_check_behavior_ignore_empty_constraints():
    case = {"expected_tools": [], "must_have": [], "must_not": []}
    assert check_behavior(case, "随便回点什么", [] )["ok"]


def test_check_behavior_normalize_whitespace():
    """关键词匹配先归一化去空白：回答里的「7 天」应命中 must_have ['7天']。"""
    case = {"expected_tools": [], "must_have": ["7天", "退货"], "must_not": []}
    assert check_behavior(case, "我们支持 7 天无理由退货。", [])["ok"]


def test_check_behavior_forbidden_tools():
    """不该调的工具被调了必须判失败（如已发货订单不该调 apply_refund）。"""
    case = {
        "expected_tools": ["query_order"],
        "forbidden_tools": ["apply_refund"],
        "must_have": [], "must_not": [],
    }
    bad = check_behavior(case, "已发货订单暂不能直接退款", ["query_order", "apply_refund"])
    assert not bad["ok"]
    assert bad["unexpected_tools"] == ["apply_refund"]
    good = check_behavior(case, "已发货订单暂不能直接退款", ["query_order"])
    assert good["ok"] and good["unexpected_tools"] == []


# ---------------------------------------------------------------------------
# ② Judge：结构化打分 + 解析兜底
# ---------------------------------------------------------------------------
class _FakeLLM:
    """固定返回一段文本的假 LLM（模拟 Judge 的返回）。"""

    def __init__(self, text: str):
        self.text = text

    def chat(self, messages, tools=None, on_token=None):
        return LLMResponse(content=self.text)


def test_judge_parses_json():
    good = _FakeLLM(json.dumps({"accuracy": 5, "completeness": 4, "politeness": 3, "reason": "数据准确，步骤齐全"}))
    r = judge(good, "问题", "回答", ["query_order"])
    assert r["accuracy"] == 5
    assert r["completeness"] == 4
    assert r["politeness"] == 3
    assert "数据准确" in r["reason"]


def test_judge_tolerates_noise_around_json():
    noisy = _FakeLLM('先打个招呼，然后：\n{"accuracy": 4, "completeness": 4, "politeness": 5, "reason": "好"} \n最后补充一句。')
    r = judge(noisy, "q", "a", [])
    assert r["accuracy"] == 4 and r["politeness"] == 5


def test_judge_fallback_on_garbage():
    """Judge 输出不是 JSON 时必须低分兜底，不能崩溃也不能虚高。"""
    r = judge(_FakeLLM("??? 完全不是 JSON"), "q", "a", [])
    assert r["accuracy"] == 1 and r["completeness"] == 1 and r["politeness"] == 1
    assert "解析失败" in r["reason"]


def test_judge_clamps_out_of_range():
    """越界分数收敛到 [1,5]，非数字按最低分。"""
    r = judge(_FakeLLM('{"accuracy": 9, "completeness": -3, "politeness": "abc", "reason": "x"}'), "q", "a", [])
    assert r["accuracy"] == 5
    assert r["completeness"] == 1
    assert r["politeness"] == 1


def test_judge_calibration():
    """Judge 校准：裁判必须能分辨好坏回答。

    good/bad 是"已知好坏"的样例；用 FakeLLM 模拟裁判按准则打对分，
    验证打分管道能正确传导 —— 若 good 分 <= bad 分，说明提示词或解析有 bug。
    """
    good = _FakeLLM('{"accuracy": 5, "completeness": 5, "politeness": 5, "reason": "基于工具数据，准确完整且礼貌"}')
    bad = _FakeLLM('{"accuracy": 1, "completeness": 1, "politeness": 1, "reason": "敷衍推诿，未核实"}')

    g = judge(good, "我的订单怎么还没发货？", "您的订单已发货，物流运输中，签收后可办理退货。", ["query_order", "track_logistics"])
    b = judge(bad, "我的订单怎么还没发货？", "我不知道，你自己看吧。", [])

    assert judge_score(g) > judge_score(b)          # 裁判必须能分辨好坏
    assert judge_score(g) == 15                     # 满分样例
    assert judge_score(b) == 3                      # 最低分兜底
    # 裁判提示词里必须写明校准准则（好回答高分、坏回答低分），否则真实 LLM 没有分辨依据
    assert "好回答" in JUDGE_PROMPT and "坏回答" in JUDGE_PROMPT
    assert "只输出 JSON" in JUDGE_PROMPT


# ---------------------------------------------------------------------------
# ③ runner：跑测试集
# ---------------------------------------------------------------------------
class _StubAgent:
    """记录型假 Agent：按预设工具序列回调 on_tool，返回预设答案。"""

    created: list["_StubAgent"] = []

    def __init__(self, tools=None, answer="您的订单已发货，物流运输中。"):
        self.tools = ["query_order"] if tools is None else tools
        self.answer = answer
        _StubAgent.created.append(self)

    def chat(self, text, on_token=None, on_tool=None):
        for t in self.tools:
            on_tool(t, {})
        return self.answer


def _stub_factory(tools=None, answer=None):
    def factory():
        return _StubAgent(tools=tools, answer=answer)
    return factory


def test_run_eval_isolates_agents():
    """每个案例必须用全新 agent —— 复用同一个会串上下文，污染案例之间结果。"""
    cases = [
        {"id": "a", "intent": "aftersale", "question": "q1", "expected_tools": ["query_order"], "must_have": [], "must_not": []},
        {"id": "b", "intent": "aftersale", "question": "q2", "expected_tools": ["query_order"], "must_have": [], "must_not": []},
    ]
    _StubAgent.created.clear()
    rep = run_eval(_stub_factory(), cases)
    assert len(_StubAgent.created) == 2                     # 一个案例一个全新实例
    assert _StubAgent.created[0] is not _StubAgent.created[1]
    assert rep["total"] == 2 and rep["passed"] == 2


def test_run_eval_behavior_and_quality():
    """完整链路：捕获工具轨迹 -> 行为层 -> 质量层 -> 汇总。"""
    cases = [{
        "id": "x", "intent": "aftersale", "question": "我的订单怎么还没发货？",
        "expected_tools": ["query_order", "track_logistics"],
        "must_have": ["发货"], "must_not": ["不知道"],
    }]
    factory = _stub_factory(
        tools=["query_order", "track_logistics"],
        answer="您的订单已发货，物流运输中。",
    )
    good = _FakeLLM('{"accuracy": 5, "completeness": 4, "politeness": 5, "reason": "好"}')
    rep = run_eval(factory, cases, judge_llm=good)

    assert rep["passed"] == 1 and rep["failed"] == 0
    assert rep["pass_rate"] == 1.0
    assert rep["quality"]["accuracy"] == 5.0
    assert rep["quality"]["completeness"] == 4.0
    assert rep["quality"]["total"] == round(14 / 3, 2)  # (5+4+5)/3


def test_run_eval_reports_failures():
    """失败案例必须进报告，且带全部分析信息（工具轨迹/回答/行为/质量）。"""
    cases = [{
        "id": "bad", "intent": "aftersale", "question": "我的订单怎么还没发货？",
        "expected_tools": ["query_order"], "must_have": ["发货"], "must_not": ["不知道"],
    }]
    factory = _stub_factory(tools=[], answer="我不知道，你自己看吧。")
    rep = run_eval(factory, cases)   # 不传 judge_llm：只做行为层
    assert rep["passed"] == 0 and rep["failed"] == 1
    f = rep["failures"][0]
    assert f["id"] == "bad"
    assert f["tools"] == []
    assert f["behavior"]["missing_tools"] == ["query_order"]
    assert f["behavior"]["missing_terms"] == ["发货"]
    assert f["behavior"]["forbidden_terms"] == ["不知道"]


def test_run_eval_on_report_callback():
    seen = []
    cases = [{"id": "c", "intent": "sales", "question": "q", "expected_tools": [], "must_have": [], "must_not": []}]
    run_eval(_stub_factory(), cases, on_report=seen.append)
    assert len(seen) == 1 and seen[0]["id"] == "c"


def test_run_eval_multi_turn():
    """多轮案例：conversation 按序喂给同一 agent，轨迹跨轮累计，answer 取最后轮。"""
    seen = []

    class _MultiTurnAgent:
        def chat(self, text, on_token=None, on_tool=None):
            seen.append(text)
            on_tool("memory_lookup", {})
            return f"第{len(seen)}轮回复：白色"

    cases = [{
        "id": "mt", "intent": "aftersale",
        "conversation": ["我是张三，帮我记一下我喜欢白色", "上次说的颜色还记得吗"],
        "expected_tools": ["memory_lookup", "query_order"],  # 故意缺 query_order → 进失败报告
        "must_have": [], "must_not": [],
    }]
    rep = run_eval(lambda: _MultiTurnAgent(), cases)
    assert seen == cases[0]["conversation"]        # 两轮按序到达同一 agent
    assert rep["failed"] == 1
    f = rep["failures"][0]
    assert f["tools"] == ["memory_lookup", "memory_lookup"]  # 轨迹跨轮累计
    assert f["answer"] == "第2轮回复：白色"          # answer 取最后一轮
    assert f["question"] == "我是张三，帮我记一下我喜欢白色 | 上次说的颜色还记得吗"
    assert f["behavior"]["missing_tools"] == ["query_order"]


# ---------------------------------------------------------------------------
# ④ cases.json schema 元检查（防止测试集与角色权限漂移）
# ---------------------------------------------------------------------------
def test_cases_json_schema():
    cases = load_cases()
    ids = [c["id"] for c in cases]
    assert 30 <= len(cases) <= 40, "测试集必须 ≥30 条（M6.3）"
    assert len(ids) == len(set(ids)), "id 必须唯一"
    for c in cases:
        assert c["intent"] in {"sales", "aftersale", "complaint"}
        persona_tools = {t.name for t in PERSONAS[c["intent"]]["tools"]}
        # 多轮 case 用 conversation（list[str]）；单轮 case 必须有 question
        if "conversation" in c:
            assert isinstance(c["conversation"], list) and len(c["conversation"]) >= 1
            assert all(isinstance(t, str) and t.strip() for t in c["conversation"])
        else:
            # question 必须存在且是 str；允许空白——boundary_empty_input 故意用
            # 纯空格测「空输入不调工具 + 礼貌兜底」的鲁棒性，属合法对抗用例
            assert "question" in c and isinstance(c["question"], str)
        # expected_tools 可空（边界/对抗案例的期望就是"不调工具"），但字段必须存在
        assert "expected_tools" in c, f"{c['id']} 缺 expected_tools"
        assert isinstance(c["expected_tools"], list)
        assert set(c["expected_tools"]) <= persona_tools, \
            f"{c['id']} 期望工具 {c['expected_tools']} 超出 {c['intent']} 权限 {sorted(persona_tools)}"
        assert isinstance(c["must_have"], list) and isinstance(c["must_not"], list)
        assert all(isinstance(t, str) for t in c["must_have"] + c["must_not"])
        # forbidden_tools 可选（反例断言）：只做类型校验，值允许超出角色工具集（如投诉无退款权）
        ft = c.get("forbidden_tools", [])
        assert isinstance(ft, list) and all(isinstance(t, str) for t in ft)
    # 元检查：对抗/边界（不调工具）与多轮案例必须真实存在，防止测试集只会写理想路径
    assert any(c["expected_tools"] == [] for c in cases), "缺少 expected_tools 为空的边界/对抗案例"
    assert sum(1 for c in cases if "conversation" in c) >= 2, "缺少多轮案例"


def test_cases_cover_all_intents():
    """测试集必须覆盖全部三个角色，防止某个角色完全没被评估。"""
    intents = {c["intent"] for c in load_cases()}
    assert intents == {"sales", "aftersale", "complaint"}
