import json
import logging
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import litellm
from pydantic import BaseModel

from cooperagents.completion import CompletionBinding
from cooperagents.vendor.mini_swe.models import GLOBAL_MODEL_STATS
from cooperagents.vendor.mini_swe.models.utils.actions_toolcall import (
    BASH_TOOL,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)
from cooperagents.vendor.mini_swe.models.utils.anthropic_utils import _reorder_anthropic_thinking_blocks
from cooperagents.vendor.mini_swe.models.utils.cache_control import set_cache_control
from cooperagents.vendor.mini_swe.models.utils.openai_multimodal import expand_multimodal_content
from cooperagents.vendor.mini_swe.models.utils.retry import retry

logger = logging.getLogger("litellm_model")


class SamplingTransportError(ValueError):
    """An explicitly configured request parameter would not reach the endpoint."""



def _toolcalls_from_xml(content: str) -> list:
    """Fallback: parse Qwen-style <tool_call> XML out of raw content.

    OpenAI-compatible servers without a tool parser (e.g. Tinker's shim)
    return the model's tool-call markup verbatim in message.content; vLLM's
    hermes parser would have converted it to tool_calls. Returns objects with
    the same .function.name / .function.arguments shape litellm produces.
    """
    import re
    from types import SimpleNamespace

    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.S):
        m = re.match(r"<function=([\w-]+)>\s*(.*?)\s*</function>\s*$", block, re.S)
        if not m:
            continue
        name, body = m.group(1), m.group(2)
        args = {}
        for pm in re.finditer(r"<parameter=([\w-]+)>\n?(.*?)\n?</parameter>", body, re.S):
            v = pm.group(2)
            args[pm.group(1)] = {"true": True, "false": False}.get(v.strip().lower(), v)
        calls.append(SimpleNamespace(
            id=f"xmlcall-{len(calls)}", type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(args))))
    return calls


def _strip_think(text: str) -> str:
    """Remove <think>...</think> chain-of-thought from a plain-text completion.

    The serving stack runs WITHOUT a reasoning parser (the qwen3 reasoning
    parser corrupts tool-call parsing on vLLM 0.19), so raw think blocks
    arrive in content. Tool-call paths are unaffected; text consumers
    (compaction summarizer, nudge/planner completions) must strip them —
    observed leak: summaries beginning "The user is asking me to..." with a
    dangling </think>, injected into agents' contexts.
    """
    import re as _re

    out = _re.sub(r"<think>.*?</think>", "", text, flags=_re.S)
    # unmatched opener/closer (truncated blocks)
    if "</think>" in out:
        out = out.split("</think>", 1)[1]
    return out.strip()



class LitellmModelConfig(BaseModel):
    model_name: str
    """Model name. Highly recommended to include the provider in the model name, e.g., `anthropic/claude-sonnet-4-5-20250929`."""
    model_kwargs: dict[str, Any] = {}
    """Additional arguments passed to the API."""
    litellm_model_registry: Path | str | None = os.getenv("LITELLM_MODEL_REGISTRY_PATH")
    """Model registry for cost tracking and metadata.

    See https://mini-swe-agent.com/latest/models/local_models/ for details.
    """
    set_cache_control: Literal["default_end"] | None = None
    """Set explicit cache control markers, for example for Anthropic models"""
    cost_tracking: Literal["default", "ignore_errors"] = os.getenv("MSWEA_COST_TRACKING", "default")
    """Cost tracking mode for this model. Can be "default" or "ignore_errors" (ignore errors/missing cost info)"""
    format_error_template: str = "{{ error }}"
    """Template used when the LM's output is not in the expected format."""
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )
    """Template used to render the observation after executing an action."""
    multimodal_regex: str = ""
    """Regex to extract multimodal content. Empty string disables multimodal processing."""


class LitellmModel:
    _validate_active_tools = False

    abort_exceptions: list[type[BaseException]] = [
        SamplingTransportError,
        litellm.exceptions.UnsupportedParamsError,
        litellm.exceptions.NotFoundError,
        litellm.exceptions.PermissionDeniedError,
        litellm.exceptions.ContextWindowExceededError,
        # NOTE: AuthenticationError is intentionally NOT aborted. Azure/OpenAI
        # endpoints intermittently return it under transient outages/quota blips
        # (observed mid-run: a valid key started rejecting calls, then recovered).
        # Aborting nuked agents after 1 step → empty patches → spurious fails.
        # The retry cap (10, exp backoff 4-60s) survives blips; a truly bad key
        # still terminates after the cap.
        KeyboardInterrupt,
    ]

    def __init__(self, *, config_class: Callable = LitellmModelConfig,
                 extra_tools: list[dict] | None = None,
                 completion: CompletionBinding | None = None, actor_id: str = "", **kwargs):
        self.completion = completion
        self.actor_id = actor_id
        self.completion_calls = 0
        self.config = config_class(**kwargs)
        self._tools = [BASH_TOOL] + (extra_tools or [])
        if self.config.litellm_model_registry and Path(self.config.litellm_model_registry).is_file():
            litellm.utils.register_model(json.loads(Path(self.config.litellm_model_registry).read_text()))

    # Ceiling on any single completion call. Env-overridable per model
    # profile: long-thinking models with large max_tokens need more than the
    # default (e.g. 32k tokens at ~72 tok/s ≈ 455s).
    _HARD_TIMEOUT_S = int(os.getenv("COOPER_HARD_TIMEOUT_S", "240"))

    def _query(self, messages: list[dict[str, str]], **kwargs):
        # The litellm/httpx `timeout` kwarg does not reliably arm the READ
        # timeout on this stack: py-spy showed calls blocked >2h in
        # ssl.read waiting for response headers with timeout=180 passed
        # (four solo runs stuck this way). Enforce the bound ourselves: run
        # the completion in a worker thread and abandon it on expiry — the
        # raised Timeout feeds the existing tenacity retry, which reissues
        # on a fresh connection.
        # THREAD-PER-CALL, not a pool: an abandoned hung call permanently
        # occupies its thread; with a fixed pool a few hangs clog the queue
        # and every later call times out against dead workers (observed:
        # 3/4 agents idle in retry loops). A fresh daemon thread per call
        # leaks at most one thread per genuine hang and never blocks others.
        if self.completion is not None:
            self.completion_calls += 1
            try:
                return self.completion.complete(
                    messages=messages, tools=kwargs.pop("_tools", self._tools),
                    actor_id=self.actor_id, call_id=self.completion_calls, trace=self.trace,
                )
            except Exception as exc:
                # Do not let DefaultAgent's legacy context-error retries truncate
                # or reissue an injected endpoint failure.
                from cooperagents.repair import RepairInfrastructureError
                raise RepairInfrastructureError("Injected completion transport failed") from exc
        import queue as _q
        import threading as _t

        box: _q.Queue = _q.Queue(maxsize=1)
        trace = self.trace
        call_id = None

        def _trace(event, **data):
            nonlocal call_id
            seq = trace(event, **data)
            if event == "request":
                call_id = seq
            return seq

        def _run():
            try:
                box.put(("ok", self._query_inner(messages, _trace=_trace if trace else None, **kwargs)))
            except BaseException as e:  # noqa: BLE001
                box.put(("err", e))

        _t.Thread(target=_run, daemon=True).start()
        try:
            kind, val = box.get(timeout=self._HARD_TIMEOUT_S)
        except _q.Empty:
            if trace is not None:
                # A blocked recorder may not have assigned a request ID yet.
                trace("call_abandoned", call_id=call_id, reason="hard_timeout", wait_s=self._HARD_TIMEOUT_S)
            raise litellm.Timeout(
                f"completion exceeded hard cap {self._HARD_TIMEOUT_S}s (read-timeout bug workaround)",
                model=self.config.model_name, llm_provider="openai",
            ) from None
        if kind == "err":
            raise val
        return val

    trace = None

    def _query_inner(self, messages: list[dict[str, str]], *, _trace=None, worker_sampling=True, verify_wire=False, **kwargs):
        from cooperagents.trajectory import record_call

        merged = self.config.model_kwargs | kwargs
        if "max_tokens" in merged and "max_completion_tokens" in merged:
            raise ValueError("max_tokens and max_completion_tokens are mutually exclusive")
        tools = merged.pop("_tools", self._tools)  # _tools=None: plain call (summarizer)
        # LiteLLM can silently drop unsupported parameters when drop_params is set.
        # Verify the serialized body at the HTTP boundary before it is sent.
        from cooperagents.sampling import sampling_kwargs

        expected = sampling_kwargs(temperature=merged.get("temperature"), worker=worker_sampling)
        expected_extra = expected.pop("extra_body", {})
        expected.update(expected_extra)
        for name in ("max_tokens", "max_completion_tokens"):
            if name in kwargs and name in expected:
                expected[name] = kwargs[name]  # an explicit per-call cap (v1 summary) wins over env
        if verify_wire:
            for name in ("max_tokens", "max_completion_tokens"):
                if name in merged:
                    expected.setdefault(name, merged[name])
        strict = verify_wire or any(os.getenv(key) is not None for key in (
            "COOPER_MAX_COMPLETION_TOKENS", "COOPER_WORKER_MAX_COMPLETION_TOKENS",
            "COOPER_REASONING_EFFORT", "COOPER_SEND_EXTRA_BODY", "COOPER_TEMPERATURE", "COOPER_TEMPERATURE_FORCE",
            "COOPER_TOP_P", "COOPER_PRESENCE_PENALTY", "COOPER_TOP_K", "COOPER_MIN_P", "COOPER_REPETITION_PENALTY",
            "COOPER_MAX_TOKENS", "COOPER_WORKER_MAX_TOKENS", "COOPER_REASONING_ENABLED", "COOPER_REQUIRE_PARAMETERS",
            "COOPER_CHAT_TEMPLATE_ENABLE_THINKING", "COOPER_WORKER_CHAT_TEMPLATE_ENABLE_THINKING", "COOPER_PROVIDER_ONLY",
        ))
        if "reasoning_effort" in merged:
            merged["allowed_openai_params"] = sorted(set(merged.get("allowed_openai_params", [])) | {"reasoning_effort"})
        http_client = None
        verified = False
        rejected = []
        if strict and not self.config.model_name.startswith("openai/"):
            raise ValueError("Cannot verify configured sampling fields for this provider")
        if strict:
            import httpx
            from openai import OpenAI

            def verify_body(request):
                nonlocal verified
                body = json.loads(request.content)
                missing = [name for name, value in expected.items() if name not in body or body[name] != value]
                if missing:
                    rejected.extend(missing)
                    raise SamplingTransportError("Configured sampling fields missing or changed in outgoing request: " + ", ".join(missing))
                if "max_completion_tokens" in expected and "max_tokens" in body:
                    rejected.append("max_tokens")
                    raise SamplingTransportError("Outgoing request contains both token limit fields")
                trace = self.trace if _trace is None else _trace
                if trace is not None:
                    trace("wire_request", request=body)
                verified = True

            http_client = httpx.Client(event_hooks={"request": [verify_body]})
            client = OpenAI(api_key=merged.get("api_key") or os.getenv("OPENAI_API_KEY") or "missing",
                            base_url=merged.get("api_base"), http_client=http_client, max_retries=0)
        else:
            client = None

        def completion(**request):
            if client is not None:
                request["client"] = client
            return litellm.completion(**request)

        try:
            result = record_call(
                self.trace if _trace is None else _trace, completion,
                model=self.config.model_name,
                messages=messages,
                tools=tools,
                **merged,
            )
            if strict and not verified:
                raise SamplingTransportError("request was not verified at the HTTP boundary")
            return result
        except Exception as e:
            if rejected:
                raise SamplingTransportError("Configured sampling fields missing, changed, or conflicting: " + ", ".join(rejected)) from e
            if isinstance(e, litellm.exceptions.AuthenticationError):
                e.message += " You can permanently set your API key with `mini-extra config set KEY VALUE`."
            raise
        finally:
            if http_client is not None:
                http_client.close()

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        prepared = [{k: v for k, v in msg.items() if k != "extra" and (v is not None or k == "content")} for msg in messages]
        prepared = _reorder_anthropic_thinking_blocks(prepared)
        return set_cache_control(prepared, mode=self.config.set_cache_control)

    # Set by the worker when COOPER_HEARTBEAT_DIR is configured: path of a
    # telemetry file that gets one line per completed LLM call. Lets a live
    # checker distinguish "agent thinking" (recent heartbeat) from "agent
    # starving" (no heartbeat since launch) without touching agent behavior.
    heartbeat_path: str | None = None

    def _heartbeat(self, wait_s: float) -> None:
        if not self.heartbeat_path:
            return
        try:
            with open(self.heartbeat_path, "a") as fh:
                fh.write(f"{time.time():.1f} wait={wait_s:.1f}\n")
        except Exception:  # noqa: BLE001 - telemetry must never break a call
            pass

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        _t0 = time.time()
        if self.completion is not None:
            response = self._query(self._prepare_messages_for_api(messages), **kwargs)
        else:
            for attempt in retry(logger=logger, abort_exceptions=self.abort_exceptions):
                with attempt:
                    response = self._query(self._prepare_messages_for_api(messages), **kwargs)
        self._heartbeat(time.time() - _t0)
        cost_output = self._calculate_cost(response)
        GLOBAL_MODEL_STATS.add(cost_output["cost"])
        response_message = response.choices[0].message
        message = response_message.model_dump()
        # Some provider adapters expose reasoning as an attribute outside their dump.
        reasoning = getattr(response_message, "reasoning_content", None)
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        message["extra"] = {
            "actions": self._parse_actions(response),
            "response": response.model_dump(),
            **cost_output,
            "timestamp": time.time(),
        }
        return message

    def _calculate_cost(self, response, *, model: str | None = None) -> dict[str, float]:
        model = model or self.config.model_name
        try:
            cost = litellm.cost_calculator.completion_cost(response, model=model)
            if cost <= 0.0:
                raise ValueError(f"Cost must be > 0.0, got {cost}")
        except Exception as e:
            cost = 0.0
            if self.config.cost_tracking != "ignore_errors":
                msg = (
                    f"Error calculating cost for model {self.config.model_name}: {e}, perhaps it's not registered? "
                    "You can ignore this issue from your config file with cost_tracking: 'ignore_errors' or "
                    "globally with export MSWEA_COST_TRACKING='ignore_errors'. "
                    "Alternatively check the 'Cost tracking' section in the documentation at "
                    "https://klieret.short.gy/mini-local-models. "
                    " Still stuck? Please open a github issue at https://github.com/SWE-agent/mini-swe-agent/issues/new/choose!"
                )
                logger.critical(msg)
                raise RuntimeError(msg) from e
        return {"cost": cost}

    @staticmethod
    def _serialize_transcript_for_summary(messages: list[dict]) -> str:
        """Flatten turn-wise messages into a single text transcript.

        Used by summarize_context so the conversation is presented as data to
        summarize rather than as turns the model should continue. Without this,
        the model can role-play as the next agent turn (emitting tool-call-like
        text) instead of producing a summary.
        """
        parts = []
        for m in messages:
            role = m.get("role", "?")
            content = m.get("content", "") or ""
            if role == "assistant":
                tool_calls = m.get("tool_calls") or []
                tc_text = ""
                if tool_calls:
                    lines = []
                    for tc in tool_calls:
                        fn = (tc.get("function") or {}).get("name", "?")
                        args = (tc.get("function") or {}).get("arguments", "")
                        lines.append(f"  -> tool_call {fn}({args})")
                    tc_text = "\n" + "\n".join(lines)
                parts.append(f"[assistant]\n{content}{tc_text}\n")
            elif role == "tool":
                parts.append(f"[tool_output]\n{content}\n")
            else:
                parts.append(f"[{role}]\n{content}\n")
        return "\n".join(parts)

    def summarize_context(self, messages: list[dict], summary_prompt: str, *, max_tokens: int | None = None) -> dict:
        """Call the model to summarize conversation history for context compaction.

        The prior conversation is serialized into a single user message as a
        transcript (rather than passed as turn-wise messages). This frames the
        model as an outside observer producing a summary, preventing mode
        contamination where the model continues the conversation as the next
        assistant turn.

        ``max_tokens`` caps the summary output on the LiteLLM path, under whichever
        token field the configured model kwargs already use; omitted, the request is
        unchanged. An injected completion binding keeps its own summary budget.
        """
        prepared = self._prepare_messages_for_api(messages)
        transcript = self._serialize_transcript_for_summary(prepared)
        summary_messages = [
            {
                "role": "user",
                "content": (f"{summary_prompt}\n\n--- BEGIN TRANSCRIPT ---\n{transcript}\n--- END TRANSCRIPT ---"),
            }
        ]
        # goes through _query for the hard-timeout wrapper: a direct
        # litellm.completion here can hang FOREVER on a dead pooled socket
        # (the httpx read timeout does not arm — observed as agents wedged
        # >50min inside compaction with no retry and no timeout).
        limit = {}
        if max_tokens is not None:
            key = "max_completion_tokens" if "max_completion_tokens" in self.config.model_kwargs else "max_tokens"
            limit = {key: max_tokens}
        if self.completion is not None:
            response = self._query(summary_messages, _tools=None)
        else:
            for attempt in retry(logger=logger, abort_exceptions=self.abort_exceptions):
                with attempt:
                    response = self._query(summary_messages, _tools=None, **limit)
        cost_output = self._calculate_cost(
            response, model=self.completion.summary_settings.model if self.completion else None
        )
        GLOBAL_MODEL_STATS.add(cost_output["cost"])
        return {
            "role": "assistant",
            "content": _strip_think(response.choices[0].message.content or ""),
            "extra": {
                "summary": True,
                **cost_output,
                "response": response.model_dump(),
                "timestamp": time.time(),
            },
        }

    def _parse_actions(self, response) -> list[dict]:
        """Parse tool calls; injected responses use the active tool schemas for both transports."""
        tool_calls = response.choices[0].message.tool_calls or []
        schema_validation = self.completion is not None or (
            self._validate_active_tools
            and (tool_calls or re.search(r"<tool_call>.*?</tool_call>", response.choices[0].message.content or "", re.S))
        )
        if schema_validation:
            from types import SimpleNamespace

            from cooperagents.completion import parse_completion_tool_calls
            from cooperagents.vendor.mini_swe.exceptions import FormatError

            try:
                rows = parse_completion_tool_calls(response, self._tools)
            except (ValueError, TypeError) as exc:
                raise FormatError({"role": "user", "content": str(exc), "extra": {"interrupt_type": "FormatError"}}) from exc
            if not tool_calls:
                tool_calls = [SimpleNamespace(id=f"xmlcall-{i}", function=SimpleNamespace(**row)) for i, row in enumerate(rows)]
        elif not tool_calls:
            tool_calls = _toolcalls_from_xml(response.choices[0].message.content or "")
        return parse_toolcall_actions(tool_calls, format_error_template=self.config.format_error_template)

    def format_message(self, **kwargs) -> dict:
        return expand_multimodal_content(kwargs, pattern=self.config.multimodal_regex)

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        """Format execution outputs into tool result messages."""
        actions = message.get("extra", {}).get("actions", [])
        return format_toolcall_observation_messages(
            actions=actions,
            outputs=outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
            multimodal_regex=self.config.multimodal_regex,
        )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return self.config.model_dump()

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": self.config.model_dump(mode="json"),
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
            }
        }
