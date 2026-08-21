"""Tests for the offline scripted ecom demo and ScriptedLLM."""

import pytest

from corecoder.llm import LLMResponse, ScriptedLLM, ToolCall
from corecoder.demo import run_demo, _script


def test_scripted_llm_plays_turns_in_order():
    llm = ScriptedLLM([
        LLMResponse(content="first"),
        LLMResponse(content="second", tool_calls=[ToolCall(id="c1", name="query_order", arguments={"order_id": "ORD20260815001"})]),
    ])

    r1 = llm.chat(messages=[])
    r2 = llm.chat(messages=[])

    assert r1.content == "first"
    assert r2.content == "second"
    assert r2.tool_calls[0].name == "query_order"

    with pytest.raises(RuntimeError):
        llm.chat(messages=[])


def test_demo_runs_the_full_loop():
    assert run_demo() == 0


def test_script_queries_order_then_tracks_logistics():
    turns = _script()
    names = [tc.name for turn in turns for tc in turn.tool_calls]
    assert names == ["query_order", "track_logistics"]
    assert turns[0].tool_calls[0].arguments["order_id"] == "ORD20260815001"
    assert turns[1].tool_calls[0].arguments["tracking_no"] == "SF1234567890"
