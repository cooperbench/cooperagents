"""Basic agent class. See https://mini-swe-agent.com/latest/advanced/control_flow/ for visual explanation
or https://minimal-agent.com for a tutorial on the basic building principles.
"""

import json
import logging
import math
import re
import traceback
import typing
from collections.abc import Callable
from pathlib import Path

from jinja2 import StrictUndefined, Template
from pydantic import BaseModel, model_validator

from cooperagents.vendor.mini_swe import Environment, Model, __version__
from cooperagents.vendor.mini_swe.exceptions import InterruptAgentFlow, LimitsExceeded
from cooperagents.vendor.mini_swe.utils.serialize import recursive_merge

# Messaging is wired by CooperAgents' bus, not mini-swe's own connector.
MessagingConnector = object  # type: ignore[assignment,misc]


class AgentConfig(BaseModel):
    """Check the config files in config/ for example settings."""

    system_template: str
    """Template for the system message (the first message)."""
    instance_template: str
    """Template for the first user message specifying the task (the second message overall)."""
    step_limit: int = 0
    """Maximum number of steps the agent can take."""
    cost_limit: float = 3.0
    """Stop agent after exceeding (!) this cost."""
    output_path: Path | None = None
    """Save the trajectory to this path."""
    compaction_enabled: bool = True
    """Enable context compaction (summarization of old messages)."""
    compaction_token_trigger: int = 20000
    """Compact when prompt token count exceeds this threshold."""
    compaction_keep_recent_turns: int = 2
    """Number of recent assistant turns to keep verbatim after compaction."""
    context_policy: typing.Literal["v0", "v1"] = "v0"
    """v0: summarize all but the last turns at ``compaction_token_trigger``.
    v1: ante-style folding at 0.6 x ``context_window`` (anchors + summary + token-budgeted tail)."""
    context_window: int | None = None
    """Model context window in tokens; required by ``context_policy="v1"``."""
    compaction_summary_max_tokens: int = 16384
    """Output cap of the v1 summary call (v0 summary calls are uncapped)."""
    wall_deadline: float | None = None
    """Unix timestamp after which the run must stop. Checked at query()
    entry as well as at action execution: an agent whose model calls hang or
    retry for long stretches never reaches execute(), so an execute-only cap
    cannot bound it (observed: 8h runs in connection-error retry loops
    against a saturated endpoint)."""
    compaction_summary_prompt: str = (
        "You are summarizing the transcript below so the agent can continue in a "
        "fresh context without re-running commands. You are an outside observer "
        "of the conversation, not its next participant — output the summary as a "
        "single text response.\n"
        "\n"
        "The system prompt and the original task are preserved separately — DO NOT "
        "restate them. Focus on what would otherwise be LOST when the prior turns "
        "are discarded.\n"
        "\n"
        "Cite only what actually appears in the transcript. Do NOT invent line "
        "counts, file sizes, line numbers, or file contents you did not see. "
        "If you don't know a value, omit the field rather than guessing.\n"
        "\n"
        "Output ONLY the summary, using these exact section headings. Quote "
        "verbatim where stated; paraphrasing forces the agent to re-run commands.\n"
        "\n"
        "## FILE MAP\n"
        "One line per file the agent has touched (read, edited, or referenced):\n"
        "    `<path>`: <one-phrase description of what it contains>. Read so far: "
        '<line ranges or "all" or "first N lines" — only if known from `wc`, '
        "`head`, `tail`, or `sed -n` output above>. Modified: <yes/no>.\n"
        "Include `<line_count> lines` ONLY if a `wc -l` was actually run on it.\n"
        "\n"
        "## RELEVANT CODE READ\n"
        "For each file the agent read, quote the lines that matter for the task, "
        "verbatim, with citations:\n"
        "\n"
        "    `<path>` lines `<a>-<b>`: <one-line note on why this region matters>\n"
        "    ```\n"
        "    <verbatim snippet — exact indentation>\n"
        "    ```\n"
        "\n"
        "Include the parts likely needed again (definitions, key call sites, "
        "similar patterns nearby, struct shapes). Skip true boilerplate (license "
        "headers, unused imports). If a file was read and nothing in it matters, "
        "write one line: `<path>: read, nothing relevant`.\n"
        "\n"
        "## KEY SYMBOLS / IDENTIFIERS\n"
        "Flat list of important names the agent has discovered, with locations:\n"
        "`<name>` -> `<path>:<line>` — <one-phrase role>.\n"
        "Only include locations actually seen in the transcript.\n"
        "\n"
        "## SEARCH RESULTS WORTH KEEPING\n"
        "For each grep/find/ls/git-log: command + only the matches that matter:\n"
        "    `<cmd>` -> `<file>:<line>: <verbatim match>`.\n"
        "Also note negative results: `<cmd>` -> no matches.\n"
        "\n"
        "## EDITS ALREADY APPLIED\n"
        "For each edit (sed/echo>/cat-heredoc/python-write):\n"
        "    `<path>` <one-line description>:\n"
        "    ```diff\n"
        "    - <before>\n"
        "    + <after>\n"
        "    ```\n"
        "\n"
        "## BUILD / TEST OUTPUT\n"
        "For each test/build run: command, exit code, verbatim error lines "
        "(with `<file>:<line>:` refs). Skip pass noise.\n"
        "\n"
        "## COLLEAGUE MESSAGES\n"
        "Every send_message sent and `[Message from …]` received, verbatim, "
        "chronological.\n"
        "\n"
        "## OPEN QUESTIONS / UNREAD REGIONS\n"
        "What still needs investigation. Be specific — list file paths + line "
        "ranges + what to look for, so the next read is targeted not exploratory.\n"
        "\n"
        "## CURRENT PLAN\n"
        "The most recent stated plan and the immediate next intended step.\n"
        "\n"
        "Sections with no content: write `(none)`. Begin with `## FILE MAP` — "
        "no preamble."
    )
    """Prompt appended to conversation history when requesting a summary."""

    compaction_summary_prompt_v1: str = (
        "Write a handoff for a successor agent. The conversation above is being replaced by your handoff; "
        "the successor continues the work with it, any user messages preserved verbatim alongside it, "
        "and everything newer than what you can see, also verbatim.\n\n"
        "Point to files and other recoverable sources rather than transcribing them. Spend the words on what "
        "cannot be recovered by looking: the user's intent and corrections, the decisions and the reasoning "
        "behind them, and the findings and uncertainties that took work to reach.\n\n"
        "Distinguish confirmed findings from hypotheses. Record what was changed, what was executed, and what "
        "was verified. Preserve pending job identifiers, status/output paths, and unknown outcomes.\n\n"
        "Structure it as:\n"
        "**Goal:** what the user asked for, in their own terms: intent, constraints, every correction, and "
        "every direction they rejected.\n"
        "**Done:** what is complete and how it was verified.\n"
        "**Learned & decided:** findings and decisions with the reasoning that still matters, including what "
        "was rejected and why, so it is not proposed again.\n"
        "**Index:** where things are: exact file paths, identifiers, commands, branches, URLs, and the short "
        "error messages that matter. Pointers, not contents.\n"
        "**In progress:** what was underway at the cut, and its exact state.\n"
        "**Next:** the immediate next steps, in order.\n\n"
        "Output only the handoff."
    )
    """Handoff prompt used only by v1 compaction."""

    @model_validator(mode="after")
    def _check_context_policy(self) -> "AgentConfig":
        if self.context_policy == "v1" and (self.context_window is None or self.context_window <= 0):
            raise ValueError('context_policy="v1" requires a positive context_window')
        if self.compaction_summary_max_tokens <= 0:
            raise ValueError("compaction_summary_max_tokens must be positive")
        return self


_V1_TRIGGER_RATIO = 0.6
_V1_BUDGET_RATIO = 0.25  # tail and anchor budgets, as a fraction of the trigger
_V1_CHARS_PER_TOKEN = 3.5
_V1_CONTINUATION = (
    "This session is being continued from a previous conversation that ran out of context. "
    "The summary below covers the earlier portion of the conversation.\n\n"
)


def _estimate_tokens(message: dict) -> int:
    chars = len(str(message.get("content") or ""))
    chars += sum(len(json.dumps(tc, default=str)) for tc in message.get("tool_calls") or [])
    return math.ceil(chars / _V1_CHARS_PER_TOKEN)


def _is_anchor(message: dict) -> bool:
    extra = message.get("extra") or {}
    return (
        message.get("role") == "user"
        and extra.get("interrupt_type") != "FormatError"
        and not extra.get("summary")  # an earlier v1 summary is re-summarized, not kept verbatim
    )


class DefaultAgent:
    # Optional team-mode hooks, assigned by the cooperagents adapter after
    # construction; absent in solo runs (read via ``getattr`` with a fallback),
    # so these are annotations only — no class-level value is set.
    team_poller: "typing.Any"
    tool_handlers: "dict[str, typing.Callable[[dict], str]]"

    def __init__(
        self,
        model: Model,
        env: Environment,
        *,
        comm: MessagingConnector | None = None,
        agent_id: str = "agent",
        config_class: type = AgentConfig,
        **kwargs,
    ):
        """See the `AgentConfig` class for permitted keyword arguments."""
        self.config = config_class(**kwargs)
        self.trace = None
        self.messages: list[dict] = []
        self.model = model
        self.env = env
        self.comm = comm
        self.agent_id = agent_id
        self.extra_template_vars = {}
        self.logger = logging.getLogger("agent")
        self.cost = 0.0
        self.n_calls = 0
        self.sent_messages: list[dict] = []
        # Compaction state
        self._last_prompt_tokens: int = 0
        self._compaction_count: int = 0
        self._segments: list[dict] = []
        self._current_segment_messages: list[dict] = []

    def log(self, msg: str):
        """Log message with agent prefix."""
        self.logger.debug(f"[{self.agent_id}] {msg}")

    def get_template_vars(self, **kwargs) -> dict:
        return recursive_merge(
            self.config.model_dump(),
            self.env.get_template_vars(),
            self.model.get_template_vars(),
            {"n_model_calls": self.n_calls, "model_cost": self.cost},
            self.extra_template_vars,
            kwargs,
        )

    def _render_template(self, template: str) -> str:
        return Template(template, undefined=StrictUndefined).render(**self.get_template_vars())

    def add_messages(self, *messages: dict) -> list[dict]:
        self.logger.debug(messages)  # set log level to debug to see
        if self.trace is not None:
            self.trace("messages", messages=messages)
        self.messages.extend(messages)
        return list(messages)

    def handle_uncaught_exception(self, e: Exception) -> list[dict]:
        return self.add_messages(
            self.model.format_message(
                role="exit",
                content=str(e),
                extra={
                    "exit_status": type(e).__name__,
                    "submission": "",
                    "exception_str": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
        )

    def run(self, task: str = "", *, initial_messages: list[dict] | None = None,
            on_start: Callable[["DefaultAgent"], None] | None = None, **kwargs) -> dict:
        """Run step() until agent is finished. Returns dictionary with exit_status, submission keys."""
        self.extra_template_vars |= {"task": task, **kwargs}
        self.messages = []
        if self.trace is not None:
            self.trace("context", messages=[], reason="start")
        self.add_messages(*(initial_messages if initial_messages is not None else [
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
            self.model.format_message(role="user", content=self._render_template(self.config.instance_template)),
        ]))
        if on_start is not None:
            on_start(self)
        while True:
            try:
                self.step()
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            except Exception as e:
                self.handle_uncaught_exception(e)
                raise
            finally:
                self.save(self.config.output_path)
            if self.messages[-1].get("role") == "exit":
                break
        return self.messages[-1].get("extra", {})

    def step(self) -> list[dict]:
        """Query the LM, execute actions. Polls for inter-agent messages
        and (in team mode) the shared task list before querying."""
        coordinator = getattr(self, "coordinator", None)
        if coordinator is not None:
            coordinator.before_action()
        # Check for inter-agent messages before querying LLM
        if self.comm:
            messages = self.comm.receive()
            for msg in messages:
                ts = msg.get("timestamp", "")[:19].replace("T", " ")
                self.log(f"INBOX: [{msg['from']} @ {ts}] {msg['content']}")
                self.add_messages(
                    self.model.format_message(
                        role="user",
                        content=f"[Message from {msg['from']}]: {msg['content']}",
                    )
                )
        # In team mode, also refresh the shared task list so the LLM
        # sees the live state of who's working on what before its next
        # response.  ``team_poller`` is set by the adapter when team
        # kwargs are present; absent for solo/coop.
        poller = getattr(self, "team_poller", None)
        if poller is not None:
            summary = poller.poll()
            if summary:
                self.add_messages(self.model.format_message(role="user", content=summary))
        return self.execute_actions(self.query())

    def _get_prompt_tokens(self, message: dict) -> int:
        return message.get("extra", {}).get("response", {}).get("usage", {}).get("prompt_tokens", 0)

    def _should_compact(self) -> bool:
        return self.config.compaction_enabled and self._last_prompt_tokens >= self.config.compaction_token_trigger

    @staticmethod
    def _find_turn_boundary(messages: list[dict], n_turns: int) -> int:
        """Return the index where the last n_turns complete assistant turns start."""
        assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
        if not assistant_indices or n_turns <= 0:
            return len(messages)
        start = max(0, len(assistant_indices) - n_turns)
        return assistant_indices[start]

    def _close_current_segment(self, kind: str = "solver") -> None:
        """Append accumulated messages as a named segment and reset the buffer."""
        msgs = self._current_segment_messages or self.messages
        if msgs:
            self._segments.append({"kind": kind, "messages": list(msgs)})
            self._current_segment_messages = []

    def _emergency_truncate(self) -> None:
        """Mechanical history truncation after a context-window overflow.

        No model call (a summarizer request would overflow too): keep
        system + task + the last complete assistant turns, clip any oversized
        message bodies/tool arguments, and insert a re-orientation stub."""
        prefix = self.messages[:2]  # system + task
        conversation = self.messages[2:]
        boundary = self._find_turn_boundary(conversation, self.config.compaction_keep_recent_turns)
        recent = conversation[boundary:]

        def clip(m: dict) -> dict:
            m = dict(m)
            c = m.get("content")
            if isinstance(c, str) and len(c) > 20000:
                m["content"] = c[:8000] + "\n...[clipped after context overflow]...\n" + c[-4000:]
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                a = fn.get("arguments")
                if isinstance(a, str) and len(a) > 20000:
                    # arguments is parsed as JSON server-side: a raw character
                    # clip can split an escape sequence and every later request
                    # then 400s ("Invalid \escape" at the clip boundary —
                    # killed both coopgitc2-zoxide-i6 agents at step ~116).
                    # Truncate INSIDE the parsed values and re-dump so the
                    # string stays valid JSON.
                    import json as _json

                    def _shrink(v):
                        if isinstance(v, str) and len(v) > 12000:
                            return v[:8000] + "...[clipped]..." + v[-4000:]
                        if isinstance(v, dict):
                            return {k: _shrink(x) for k, x in v.items()}
                        if isinstance(v, list):
                            return [_shrink(x) for x in v]
                        return v

                    try:
                        fn["arguments"] = _json.dumps(_shrink(_json.loads(a)))
                    except Exception:
                        # unparseable arguments: dump the head as a JSON string
                        # (always valid) rather than concatenating raw halves.
                        fn["arguments"] = _json.dumps({"clipped": a[:8000]})
            return m

        stub = {
            "role": "user",
            "content": (
                "[Context overflow: earlier steps were dropped from your history. "
                "Your work so far is intact ON DISK — re-orient with `git status`, "
                "`git diff --stat`, and `ls` instead of re-doing it.]"
            ),
        }
        self._close_current_segment("solver")
        self.messages = prefix + [stub] + [clip(m) for m in recent]
        if self.trace is not None:
            self.trace("context", messages=self.messages, reason="compaction")
        self._compaction_count += 1
        self.log(
            f"Emergency truncation #{self._compaction_count}: kept system+task+{len(recent)} recent messages"
        )

    def _compact_messages(self) -> None:
        """Summarize old messages and replace history, keeping recent turns verbatim."""
        summarize_fn = getattr(self.model, "summarize_context", None)
        if not callable(summarize_fn):
            self.log("Model does not support summarize_context, skipping compaction")
            return

        prefix = self.messages[:2]  # system + task
        conversation = self.messages[2:]
        boundary = self._find_turn_boundary(conversation, self.config.compaction_keep_recent_turns)
        old_turns = conversation[:boundary]
        recent_turns = conversation[boundary:]

        if not old_turns:
            return

        self._close_current_segment("solver")

        summarizer_input = prefix + old_turns
        summary_msg = summarize_fn(
            summarizer_input,
            summary_prompt=self.config.compaction_summary_prompt,
        )
        self._segments.append(
            {
                "kind": "summarizer",
                "messages": [
                    *[{k: v for k, v in m.items() if k != "extra"} for m in summarizer_input],
                    {"role": "user", "content": self.config.compaction_summary_prompt},
                    summary_msg,
                ],
            }
        )

        self.messages = prefix + [summary_msg] + recent_turns
        if self.trace is not None:
            self.trace("context", messages=self.messages, reason="compaction")
        self._compaction_count += 1
        self.log(
            f"Compaction #{self._compaction_count}: {self._last_prompt_tokens} prompt tokens -> compacted "
            f"({len(old_turns)} messages summarized, {len(recent_turns)} kept)"
        )

    def _v1_trigger(self) -> int:
        return math.ceil(_V1_TRIGGER_RATIO * typing.cast(int, self.config.context_window))

    def _should_compact_v1(self) -> bool:
        return self.config.compaction_enabled and self._last_prompt_tokens >= self._v1_trigger()

    @staticmethod
    def _v1_tail_start(conversation: list[dict], budget: int) -> int:
        """Earliest index whose suffix fits ``budget`` estimated tokens and does not
        start with a tool result orphaned from its assistant tool call."""
        start, used = len(conversation), 0
        while start > 0 and used + _estimate_tokens(conversation[start - 1]) <= budget:
            start -= 1
            used += _estimate_tokens(conversation[start])
        while start < len(conversation) and conversation[start].get("role") == "tool":
            start += 1
        return start

    def _compact_messages_v1(self) -> None:
        """Ante-style fold: [system, task] + user anchors + summary + recent tail."""
        summarize_fn = getattr(self.model, "summarize_context", None)
        if not callable(summarize_fn):
            self.log("Model does not support summarize_context, skipping compaction")
            return

        budget = int(_V1_BUDGET_RATIO * self._v1_trigger())
        prefix = self.messages[:2]  # system + task
        conversation = self.messages[2:]
        cut = self._v1_tail_start(conversation, budget)
        old_turns = conversation[:cut]
        tail = conversation[cut:]
        if not old_turns:
            return

        anchors = [m for m in old_turns if _is_anchor(m)]
        while anchors and sum(map(_estimate_tokens, anchors)) > budget:
            anchors.pop(0)  # demoted: only the summary (which sees all old turns) keeps it

        self._close_current_segment("solver")

        summarizer_input = prefix + old_turns
        summary_msg = summarize_fn(
            summarizer_input,
            summary_prompt=self.config.compaction_summary_prompt_v1,
            max_tokens=self.config.compaction_summary_max_tokens,
        )
        self._segments.append(
            {
                "kind": "summarizer",
                "messages": [
                    *[{k: v for k, v in m.items() if k != "extra"} for m in summarizer_input],
                    {"role": "user", "content": self.config.compaction_summary_prompt_v1},
                    summary_msg,
                ],
            }
        )
        summary = {
            **summary_msg,
            "role": "user",
            "content": _V1_CONTINUATION + (summary_msg.get("content") or ""),
            "extra": {**(summary_msg.get("extra") or {}), "summary": True},
        }

        self.messages = prefix + anchors + [summary] + tail
        if self.trace is not None:
            self.trace("context", messages=self.messages, reason="compaction")
        self._compaction_count += 1
        self.log(
            f"Compaction v1 #{self._compaction_count}: {self._last_prompt_tokens} prompt tokens -> compacted "
            f"({len(old_turns)} messages summarized, {len(anchors)} anchors, {len(tail)} kept)"
        )

    def query(self) -> dict:
        """Query the model and return model messages. Override to add hooks."""
        import time as _time
        coordinator = getattr(self, "coordinator", None)
        if coordinator is not None:
            coordinator.before_action()
        if self.config.wall_deadline is not None and _time.time() > self.config.wall_deadline:
            raise LimitsExceeded(
                {"role": "exit", "content": "LimitsExceeded",
                 "extra": {"exit_status": "LimitsExceeded", "submission": ""}}
            )
        if 0 < self.config.step_limit <= self.n_calls or 0 < self.config.cost_limit <= self.cost:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        v1 = self.config.context_policy == "v1"
        if self._should_compact_v1() if v1 else self._should_compact():
            try:
                self._compact_messages_v1() if v1 else self._compact_messages()
            except Exception as e:  # noqa: BLE001
                # The summarizer call sends prefix + all old turns; when a
                # single giant observation has already blown past the window,
                # the SUMMARIZE call itself overflows (terminal-killed the
                # fx/zoxide team agents). Fall back to mechanical truncation.
                es = str(e).lower()
                if ("ContextWindow" not in type(e).__name__
                        and "context length" not in es and "contextwindow" not in es
                        and "context window" not in es):
                    raise
                self._emergency_truncate()
        coordinator = getattr(self, "coordinator", None)
        # v1 keeps the user anchors (incl. delivered chat) verbatim, so it skips the restore.
        if coordinator is not None and coordinator.coordination_mode != "direct" and not v1:
            if getattr(self, "_restored_compaction", 0) != self._compaction_count:
                coordinator.restore_context(self.agent_id, self)
                self._restored_compaction = self._compaction_count
        if coordinator is not None and coordinator.coordination_mode != "direct":
            snapshot = coordinator.before_query(self.agent_id, self)
            if hasattr(self, "_planning_tools"):
                self.model._tools = [
                    tool for tool in self._planning_tools if snapshot["phase"] == "planning" or tool["function"]["name"] != "confirm_plan"
                ]
        reminder = coordinator.worker_reminder(self.agent_id, self.n_calls + 1) if coordinator is not None else None
        reminder_message = self.model.format_message(role="user", content=reminder) if reminder is not None else None
        if reminder_message is not None:
            self.add_messages(reminder_message)
        self.n_calls += 1
        try:
            message = self.model.query(self.messages)
        except Exception as e:  # noqa: BLE001 - reactive compaction for overflow only
            # Proactive compaction can miss a single-step jump (one tool call
            # writing a whole file adds >10k tokens at once). On a context
            # overflow, mechanically truncate history — a summarize call would
            # itself overflow — and retry once.
            if ("ContextWindow" not in type(e).__name__ and "context length" not in str(e).lower()
                    and "context window" not in str(e).lower()):
                raise
            # One truncation can be insufficient when the kept recent turns are
            # themselves huge (observed: solo-i3style-i6c died at step 324 on
            # the retry's own overflow). Escalate: retry up to 3 times, keeping
            # fewer recent turns each time (2 -> 1 -> 0).
            keep = self.config.compaction_keep_recent_turns
            last_err: Exception = e
            for attempt in range(3):
                self.config.compaction_keep_recent_turns = max(0, keep - attempt)
                self._emergency_truncate()
                if coordinator is not None:
                    coordinator.restore_context(self.agent_id, self, request=True)
                # Preserve the scheduled reminder if overflow truncation dropped it.
                if reminder_message is not None and reminder_message not in self.messages:
                    self.add_messages(reminder_message)
                try:
                    message = self.model.query(self.messages)
                    break
                except Exception as e2:  # noqa: BLE001
                    last_err = e2
                    if ("ContextWindow" not in type(e2).__name__ and "context length" not in str(e2).lower()
                        and "context window" not in str(e2).lower()):
                        self.config.compaction_keep_recent_turns = keep
                        raise
            else:
                self.config.compaction_keep_recent_turns = keep
                raise last_err
            self.config.compaction_keep_recent_turns = keep
        self.cost += message.get("extra", {}).get("cost", 0.0)
        self._last_prompt_tokens = self._get_prompt_tokens(message)
        self.add_messages(message)
        self._current_segment_messages = list(self.messages)
        return message

    def execute_actions(self, message: dict) -> list[dict]:
        """Execute actions in message, add observation messages, return them.

        Only the ``bash`` tool is registered with the model (see adapter.py) —
        ``send_message`` is invoked by the agent embedding a shell command
        like ``send_message <recipient> <<'MSG' ... MSG`` inside the bash
        command string.  We parse any such calls out of the command, run
        them through the messaging connector, and execute the remainder (if
        any) against the docker env.  Single-tool registration is much
        more reliable for smaller models than exposing two tools.
        """
        from cooperagents.trajectory import record_call

        coordinator = getattr(self, "coordinator", None)
        if coordinator is not None:
            coordinator.before_action()
        actions = message.get("extra", {}).get("actions", [])
        outputs = []
        self._sole_confirmation = len(actions) == 1 and actions[0].get("tool_name") == "confirm_plan"
        for action in actions:
            if coordinator is not None:
                coordinator.before_action()
            tool_name = action.get("tool_name", "bash")
            handler = getattr(self, "tool_handlers", {}).get(tool_name)
            if handler is not None:
                # Generic registered-tool dispatch (TK4 task board etc.): the
                # harness wires host-side handlers; output goes back as a
                # normal observation.
                try:
                    outputs.append(record_call(self.trace, handler, action=action))
                except Exception as e:  # noqa: BLE001 - a tool bug must not kill the agent
                    outputs.append({"output": f"tool {tool_name} failed: {e}", "returncode": 1, "exception_info": ""})
                continue
            if tool_name == "send_message" and self.comm:
                # Defensive: supported for legacy callers that still
                # register send_message as a tool.
                outputs.append(record_call(self.trace, self._handle_send_message, action=action))
                continue

            cmd = action.get("command", "")
            if self.comm:
                sm_matches = _parse_send_messages(cmd)
                if sm_matches:
                    sm_outputs = []
                    sm_returncode = 0
                    for recipient, content, wait in sm_matches:
                        r = record_call(self.trace, self._handle_send_message,
                                        action={"recipient": recipient, "content": content, "wait": wait})
                        sm_outputs.append(r["output"])
                        sm_returncode = sm_returncode or r["returncode"]
                    remaining = _strip_send_message(cmd)
                    combined = "\n".join(sm_outputs)
                    if not remaining.strip():
                        outputs.append({"output": combined, "returncode": sm_returncode, "exception_info": ""})
                        continue
                    env_out = self.env.execute({**action, "command": remaining})
                    env_out["output"] = combined + "\n" + env_out.get("output", "")
                    env_out["returncode"] = env_out.get("returncode", 0) or sm_returncode
                    outputs.append(env_out)
                    continue

            outputs.append(self.env.execute(action))
        if self.trace is not None:
            self.trace("tool_results", actions=actions, outputs=outputs)
        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))

    def _handle_send_message(self, action: dict) -> dict:
        """Handle a send_message call via the messaging connector.

        ``wait=True`` (when the agent wrote ``send_message --wait ...`` in
        bash) uses ``send_and_wait`` so the peer's reply comes back in the
        same tool output.
        """
        recipient = action.get("recipient", "")
        content = action.get("content", "")
        wait = action.get("wait", False)
        if wait and getattr(self.comm, "group", None) is not None:
            return {"output": "wait is unavailable in group chat", "returncode": 1, "exception_info": ""}

        if wait and hasattr(self.comm, "send_and_wait"):
            replies = self.comm.send_and_wait(recipient, content, timeout=60)
            self.log(f"SENT (blocking) to {recipient}: {content[:80]}...")
            self.sent_messages.append({"to": recipient, "content": content})
            output = f"Message sent to {recipient}"
            for r in replies or []:
                output += f"\n\n[Reply from {r['from']}]: {r['content']}"
            return {"output": output, "returncode": 0, "exception_info": ""}

        try:
            self.comm.send(recipient, content)
        except ValueError as exc:
            return {"output": f"send_message failed: {exc}", "returncode": 1, "exception_info": ""}
        self.log(f"SENT to {recipient}: {content[:80]}...")
        self.sent_messages.append({"to": recipient, "content": content})
        return {"output": f"Message sent to {recipient}", "returncode": 0, "exception_info": ""}

    def serialize(self, *extra_dicts) -> dict:
        """Serialize agent state to a json-compatible nested dictionary for saving."""
        last_message = self.messages[-1] if self.messages else {}
        last_extra = last_message.get("extra", {})
        agent_data = {
            "info": {
                "model_stats": {
                    "instance_cost": self.cost,
                    "api_calls": self.n_calls,
                },
                "config": {
                    "agent": self.config.model_dump(mode="json"),
                    "agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
                "mini_version": __version__,
                "exit_status": last_extra.get("exit_status", ""),
                "submission": last_extra.get("submission", ""),
            },
            "messages": self.messages,
            "trajectory_format": "mini-swe-agent-1.1",
        }
        if self._compaction_count > 0:
            segments = list(self._segments)
            current = self._current_segment_messages or self.messages
            if current:
                segments.append({"kind": "solver", "messages": list(current)})
            agent_data["segments"] = segments
        return recursive_merge(agent_data, self.model.serialize(), self.env.serialize(), *extra_dicts)

    def save(self, path: Path | None, *extra_dicts) -> dict:
        """Save the trajectory of the agent to a file if path is given. Returns full serialized data.
        You can pass additional dictionaries with extra data to be (recursively) merged into the output data.
        """
        data = self.serialize(*extra_dicts)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2))
        return data


def _parse_send_messages(cmd: str) -> list[tuple[str, str, bool]]:
    """Extract (recipient, content, wait) tuples from send_message calls.

    ``--wait`` may appear before or after the recipient.  Supports three
    formats: heredoc (``<<'MSG'``), double-quoted, single-quoted.
    """
    matches: list[tuple[str, str, bool]] = []
    for m in re.finditer(
        r"send_message\s+(--wait\s+)?(\w+)(\s+--wait)?\s+<<'?(\w+)'?\s*\n(.*?)\n\4",
        cmd,
        re.DOTALL,
    ):
        wait = bool(m.group(1) or m.group(3))
        matches.append((m.group(2), m.group(5), wait))
    if not matches:
        for m in re.finditer(r'send_message\s+(--wait\s+)?(\w+)(\s+--wait)?\s+"([^"]*)"', cmd):
            wait = bool(m.group(1) or m.group(3))
            matches.append((m.group(2), m.group(4), wait))
        for m in re.finditer(r"send_message\s+(--wait\s+)?(\w+)(\s+--wait)?\s+'([^']*)'", cmd):
            wait = bool(m.group(1) or m.group(3))
            matches.append((m.group(2), m.group(4), wait))
    return matches


def _strip_send_message(cmd: str) -> str:
    """Remove send_message calls from a compound bash command."""
    cmd = re.sub(
        r"send_message\s+(--wait\s+)?\w+(\s+--wait)?\s+<<'?(\w+)'?\s*\n.*?\n\3",
        "",
        cmd,
        flags=re.DOTALL,
    )
    cmd = re.sub(r'send_message\s+(--wait\s+)?\w+(\s+--wait)?\s+"[^"]*"', "", cmd)
    cmd = re.sub(r"send_message\s+(--wait\s+)?\w+(\s+--wait)?\s+'[^']*'", "", cmd)
    cmd = re.sub(r"^\s*&&\s*", "", cmd)
    cmd = re.sub(r"\s*&&\s*$", "", cmd)
    cmd = re.sub(r"&&\s*&&", "&&", cmd)
    cmd = re.sub(r"\|\|\s*\|\|", "||", cmd)
    return cmd.strip()
