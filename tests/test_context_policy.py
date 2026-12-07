"""Context policy v0 stays byte-identical; v1 ante-style folding invariants."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest

from cooperagents.vendor.mini_swe.agents.default import _V1_CONTINUATION, AgentConfig, DefaultAgent, _estimate_tokens
from cooperagents.vendor.mini_swe.models.litellm_model import LitellmModel

FIXTURE = Path(__file__).parent / "fixtures" / "context_policy_v0_compaction.json"
WINDOW = 262144


class FakeModel:
    def __init__(self, prompt_tokens: int = 10):
        self.prompt_tokens = prompt_tokens
        self.summaries: list[dict] = []
        self.summary_prompts: list[str] = []

    def format_message(self, **kwargs):
        return kwargs

    def get_template_vars(self):
        return {}

    def query(self, messages):
        return {"role": "assistant", "content": "next", "extra": {"response": {"usage": {"prompt_tokens": self.prompt_tokens}}}}

    def summarize_context(self, messages, summary_prompt, **kwargs):
        self.summary_prompts.append(summary_prompt)
        self.summaries.append({"messages": json.loads(json.dumps(messages)), "kwargs": kwargs})
        return {"role": "assistant", "content": "SUMMARY", "extra": {"summary": True}}


class FakeCoordinator:
    coordination_mode = "group-chat"

    def __init__(self):
        self.restores: list[bool] = []

    def before_action(self):
        pass

    def before_query(self, agent_id, agent):
        return {"phase": "implementation"}

    def worker_reminder(self, agent_id, step):
        return None

    def restore_context(self, agent_id, agent, *, request=False):
        self.restores.append(request)
        agent.add_messages({"role": "user", "content": "Recent public conversation (restored):\n..."})


def history(big: int = 10) -> list[dict]:
    """system, task, then turns with tool calls, chat, and a format error."""
    msgs: list[dict] = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    for i in range(6):
        msgs.append(
            {
                "role": "assistant",
                "content": f"think {i}",
                "tool_calls": [
                    {"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": f"cmd {i}"})}}
                ],
            }
        )
        msgs.append({"role": "tool", "content": f"out {i} " + "x" * big, "tool_call_id": f"c{i}"})
        if i == 1:
            msgs.append({"role": "user", "content": "[Message from agent2]: hello"})
        if i == 2:
            msgs.append({"role": "user", "content": "bad format", "extra": {"interrupt_type": "FormatError"}})
        if i == 3:
            msgs.append({"role": "user", "content": "[Message from coordinator]: ruling"})
    return msgs


def make_agent(agent_cls=DefaultAgent, *, prompt_tokens: int, big: int = 10, **cfg):
    model = FakeModel()
    agent = agent_cls(model, SimpleNamespace(get_template_vars=lambda: {}), system_template="s", instance_template="t", **cfg)
    events: list = []
    agent.trace = lambda event, **data: events.append([event, json.loads(json.dumps(data, default=str))])
    agent.coordinator = FakeCoordinator()
    agent.messages = history(big)
    agent._last_prompt_tokens = prompt_tokens
    return agent, model, events


def v0_scenario(agent_cls=DefaultAgent, **cfg) -> dict:
    agent, model, events = make_agent(agent_cls, prompt_tokens=30000, compaction_token_trigger=28000, **cfg)
    agent.query()
    return {
        "messages": agent.messages,
        "events": events,
        "summaries": model.summaries,
        "restores": agent.coordinator.restores,
        "segments": agent._segments,
    }


def test_v0_compaction_byte_identical_to_pin():
    # Fixture recorded from cooperagents 1df249e's DefaultAgent with this same scenario.
    expected = json.loads(FIXTURE.read_text())
    assert json.loads(json.dumps(v0_scenario())) == expected
    # An explicit v0 with a window set behaves exactly like the default.
    assert json.loads(json.dumps(v0_scenario(context_policy="v0", context_window=WINDOW))) == expected


def test_default_policy_is_v0_and_v1_requires_window():
    assert AgentConfig(system_template="s", instance_template="t").context_policy == "v0"
    for window in (None, 0, -1):
        with pytest.raises(ValueError, match="context_window"):
            AgentConfig(system_template="s", instance_template="t", context_policy="v1", context_window=window)


def test_v1_fires_only_at_six_tenths_of_window():
    trigger = math.ceil(0.6 * WINDOW)
    assert trigger == 157287
    agent, model, _ = make_agent(prompt_tokens=trigger - 1, context_policy="v1", context_window=WINDOW)
    agent.query()
    assert agent._compaction_count == 0 and not model.summaries
    # v0's own trigger is ignored under v1.
    agent, model, _ = make_agent(prompt_tokens=30000, context_policy="v1", context_window=WINDOW, compaction_token_trigger=28000)
    agent.query()
    assert agent._compaction_count == 0
    agent, model, _ = make_agent(prompt_tokens=trigger, big=60000, context_policy="v1", context_window=WINDOW)
    agent.query()
    assert agent._compaction_count == 1
    assert model.summaries[0]["kwargs"] == {"max_tokens": 16384}


def fold(window: int, big: int = 10, **cfg):
    agent, model, _ = make_agent(prompt_tokens=window, context_policy="v1", context_window=window, **cfg)
    agent.messages = history(big)
    before = list(agent.messages)
    agent._compact_messages_v1()
    return agent, model, before


@pytest.mark.parametrize("window", [400, 600, 900, 1200, 2000])
def test_v1_tail_never_starts_at_orphan_tool_and_fits_budget(window):
    agent, _, before = fold(window, big=200)
    summary_at = next(i for i, m in enumerate(agent.messages) if m.get("extra", {}).get("summary"))
    tail = agent.messages[summary_at + 1 :]
    assert not tail or tail[0]["role"] != "tool"
    assert sum(map(_estimate_tokens, tail)) <= int(0.25 * math.ceil(0.6 * window))
    assert tail == before[len(before) - len(tail) :]  # verbatim suffix


def test_v1_result_layout_anchors_and_summary():
    agent, model, before = fold(1200, big=200)
    msgs = agent.messages
    assert msgs[:2] == before[:2]
    summary_at = next(i for i, m in enumerate(msgs) if m.get("extra", {}).get("summary"))
    anchors, summary = msgs[2:summary_at], msgs[summary_at]
    assert summary["role"] == "user" and summary["content"] == _V1_CONTINUATION + "SUMMARY"
    assert summary["content"].startswith("This session is being continued from a previous conversation")
    old = before[2 : len(before) - len(msgs[summary_at + 1 :])]
    expected = [m for m in old if m["role"] == "user" and m.get("extra", {}).get("interrupt_type") != "FormatError"]
    assert anchors == expected and anchors  # ordered, verbatim, no format errors
    assert all("bad format" not in m["content"] for m in anchors)
    # The summarizer sees system + task + everything before the cut.
    assert model.summaries[0]["messages"] == json.loads(json.dumps(before[:2] + old))
    assert agent._segments[-1]["kind"] == "summarizer"


def test_v1_demotes_oldest_anchors_over_budget():
    agent, _, _ = make_agent(prompt_tokens=400, context_policy="v1", context_window=400)
    long = "y" * 100  # ~30 tokens each; anchor budget is 60
    agent.messages = history(10)[:2] + [{"role": "user", "content": f"a{i} {long}"} for i in range(3)]
    agent.messages += [{"role": "assistant", "content": "x" * 300}, {"role": "assistant", "content": "tail"}]
    agent._compact_messages_v1()
    anchors = [m for m in agent.messages[2:] if m["content"].startswith("a")]
    assert [m["content"][:2] for m in anchors] == ["a1", "a2"]


def test_v1_budget_is_quarter_of_trigger(monkeypatch):
    agent, _, _ = make_agent(prompt_tokens=WINDOW, context_policy="v1", context_window=WINDOW)
    budgets = []
    monkeypatch.setattr(agent, "_v1_tail_start", lambda conversation, budget: budgets.append(budget) or len(conversation))
    agent._compact_messages_v1()
    assert budgets == [39321]  # floor(0.25 * ceil(0.6 * 262144))


def test_compaction_uses_policy_specific_prompt():
    v0, model0, _ = make_agent(prompt_tokens=30000, compaction_token_trigger=28000)
    v0._compact_messages()
    v1, model1, _ = fold(1200, big=200)
    prompt = model1.summary_prompts[0]
    assert model0.summary_prompts == [v0.config.compaction_summary_prompt]
    assert prompt == v1.config.compaction_summary_prompt_v1
    assert v1._segments[-1]["messages"][-2]["content"] == prompt
    assert prompt != model0.summary_prompts[0]
    assert all(f"**{heading}:**" in prompt for heading in ("Goal", "Done", "Learned & decided", "Index", "In progress", "Next"))
    assert "/compact" not in prompt and "[result cleared" not in prompt


def test_v1_second_fold_resummarizes_previous_summary():
    agent, model, _ = fold(1200, big=200)
    agent.messages += history(200)[2:]
    agent._compact_messages_v1()
    summaries = [m for m in agent.messages if m.get("extra", {}).get("summary")]
    assert len(summaries) == 1
    assert any(m["content"].startswith(_V1_CONTINUATION) for m in model.summaries[1]["messages"])


def test_v1_skips_restore_but_overflow_retry_still_requests():
    agent, _, _ = make_agent(prompt_tokens=math.ceil(0.6 * WINDOW), big=60000, context_policy="v1", context_window=WINDOW)
    agent.query()
    assert agent._compaction_count == 1 and agent.coordinator.restores == []
    assert not any("restored" in str(m.get("content")) for m in agent.messages)

    agent, model, _ = make_agent(prompt_tokens=10, context_policy="v1", context_window=WINDOW)
    calls = []

    def overflow_once(messages):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("context length exceeded")
        return FakeModel.query(model, messages)

    model.query = overflow_once
    agent.query()
    assert agent.coordinator.restores == [True]


def test_v1_noop_when_everything_fits_the_tail():
    agent, model, _ = make_agent(prompt_tokens=math.ceil(0.6 * WINDOW), context_policy="v1", context_window=WINDOW)
    before = list(agent.messages)
    agent.query()
    assert agent._compaction_count == 0 and not model.summaries and agent.messages[: len(before)] == before


def test_v0_still_restores_after_compaction():
    assert v0_scenario()["restores"] == [False]


def litellm_summary(monkeypatch, model_kwargs, **kwargs):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    calls = []

    def complete(**request):
        calls.append(request)
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "s"}}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    monkeypatch.setattr(litellm, "completion", complete)
    model = LitellmModel(model_name="openai/dummy", cost_tracking="ignore_errors", model_kwargs=model_kwargs)
    model.summarize_context([{"role": "user", "content": "x"}], summary_prompt="p", **kwargs)
    return calls[0]


def test_summarize_context_without_max_tokens_unchanged(monkeypatch):
    request = litellm_summary(monkeypatch, {"max_tokens": 777})
    assert request["max_tokens"] == 777 and "max_completion_tokens" not in request
    assert "max_tokens" not in litellm_summary(monkeypatch, {})
    assert litellm_summary(monkeypatch, {"max_tokens": 777}, max_tokens=16384)["max_tokens"] == 16384
    capped = litellm_summary(monkeypatch, {"max_completion_tokens": 777}, max_tokens=16384)
    assert capped["max_completion_tokens"] == 16384 and "max_tokens" not in capped


def test_harness_validates_and_records_context_policy():
    from cooperagents.harness import UnifiedHarness

    assert UnifiedHarness().context_policy == "v0"
    with pytest.raises(ValueError, match="context window"):
        UnifiedHarness(context_policy="v1")
    harness = UnifiedHarness(context_policy="v1", context_window=WINDOW)
    assert (harness.context_policy, harness.context_window) == ("v1", WINDOW)
