"""Context folding preserves handoffs and keeps the legacy policy unchanged."""

from types import SimpleNamespace

import pytest
from litellm import ModelResponse

from cooperagents.completion import CompletionBinding, CompletionSettings
from cooperagents.vendor.mini_swe.agents.default import AgentConfig, DefaultAgent
from cooperagents.vendor.mini_swe.models.litellm_model import LitellmModel


def agent(**options):
    calls = []
    model = SimpleNamespace(
        summarize_context=lambda messages, **kw: calls.append((messages, kw)) or {"role": "assistant", "content": "summary"},
        query=lambda messages: {"role": "assistant", "content": "ok"},
    )
    obj = DefaultAgent(model, SimpleNamespace(), system_template="system", instance_template="task", **options)
    obj.messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    return obj, calls


def test_v0_fixture_unchanged():
    obj, calls = agent(compaction_keep_recent_turns=1)
    old = [{"role": "assistant", "content": "old"}, {"role": "user", "content": "note"}]
    tail = [{"role": "assistant", "content": "recent"}, {"role": "tool", "content": "output"}]
    obj.messages += old + tail
    events = []
    obj.trace = lambda event, **data: events.append((event, data))
    obj._compact_messages()
    expected = obj.messages[:2] + [{"role": "assistant", "content": "summary"}] + tail
    assert obj.messages == expected
    assert calls == [(obj.messages[:2] + old, {"summary_prompt": obj.config.compaction_summary_prompt})]
    assert events == [("context", {"messages": expected, "reason": "compaction"})]
    assert obj.config.context_policy == "v0"


def test_v1_fold_anchors_tail_and_demotions():
    obj, calls = agent(context_policy="v1", context_window=800)
    prefix = obj.messages[:]
    obj.messages += [
        {"role": "user", "content": "first " + "x" * 700},
        {"role": "assistant", "content": "old"},
        {"role": "user", "content": "second"},
        {"role": "user", "content": "bad", "extra": {"interrupt_type": "FormatError"}},
        {"role": "user", "content": "third"},
        {"role": "assistant", "content": "a" * 800},
        {"role": "tool", "content": "tool output"},
        {"role": "user", "content": "tail"},
    ]
    obj._compact_messages_v1()
    assert obj.messages[:2] == prefix
    summary_index = next(i for i, m in enumerate(obj.messages) if m.get("content", "").startswith("This session is being continued"))
    assert [m["content"] for m in obj.messages[2:summary_index]] == ["second", "third"]
    assert obj.messages[summary_index + 1]["role"] != "tool"
    assert any(m.get("content", "").startswith("first ") for m in calls[0][0])
    assert any(m.get("content") == "bad" for m in calls[0][0])
    assert calls[0][1]["max_tokens"] == 16384


def test_v1_threshold_and_validation():
    with pytest.raises(ValueError):
        AgentConfig(system_template="s", instance_template="t", context_policy="v1")
    obj, _ = agent(context_policy="v1", context_window=262144)
    obj._last_prompt_tokens = 157286
    assert not obj._should_compact_v1()
    obj._last_prompt_tokens = 157287
    assert obj._should_compact_v1()


def test_v1_skips_restore_but_keeps_overflow_retry():
    obj, _ = agent(context_policy="v1", context_window=100)
    obj.messages += [{"role": "assistant", "content": "x" * 200}]
    obj._last_prompt_tokens = 60
    restored = []
    obj.coordinator = SimpleNamespace(
        coordination_mode="planning",
        before_action=lambda: None,
        restore_context=lambda *args, **kw: restored.append(kw),
        before_query=lambda *args: {},
        worker_reminder=lambda *args: None,
    )
    obj.query()
    assert restored == []
    calls = []

    def overflow_once(messages):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("context window exceeded")
        return {"role": "assistant", "content": "ok"}

    obj.model.query = overflow_once
    obj._last_prompt_tokens = 0
    obj.query()
    assert restored == [{"request": True}]


def test_summary_optional_cap_preserves_existing_request():
    seen = []

    def summary(request):
        seen.append(request)
        return ModelResponse(choices=[{"message": {"role": "assistant", "content": "ok"}}])

    settings = CompletionSettings(model="model", revision="sha", generation={"max_tokens": 128}, timeout=30)
    model = LitellmModel(
        model_name="model",
        cost_tracking="ignore_errors",
        actor_id="integrator1",
        completion=CompletionBinding(summary, settings, summary, settings),
    )
    messages = [{"role": "user", "content": "hello"}]
    model.summarize_context(messages, "summarize")
    model.summarize_context(messages, "summarize", max_tokens=16384)
    assert seen[0].settings.generation == {"max_tokens": 128}
    assert seen[1].settings.generation == {"max_tokens": 16384}
    assert seen[0].messages == seen[1].messages
