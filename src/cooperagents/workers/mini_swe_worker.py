"""Run the vendored mini-swe-agent loop as a worker inside the unified harness.

The unified harness owns orchestration (shared workspace, sequential
build-on-each-other, commit-between-agents, integration, metrics); this module
supplies the *worker* — mini-swe-agent's ``DefaultAgent`` tool-calling loop —
so "team vs solo" is measured with the same agent class CooperBench benchmarks
(rather than CooperAgents' minimal built-in loop).

The bridge is :class:`MiniSweEnvAdapter`, which makes the harness's own
:class:`~cooperagents.env.base.Environment` (one shared container) satisfy
mini-swe's ``Environment`` protocol — so every sequential mini-swe agent acts
on the *same* shared git tree.
"""

from __future__ import annotations

import os
import platform
import re
import time
from collections.abc import Callable
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from cooperagents.checkpoint import RepairCheckpointCaptured
from cooperagents.completion import CompletionBinding
from cooperagents.env.base import Environment
from cooperagents.human_phase_prompts import HUMAN_PLANNING_CHAT, HUMAN_PLANNING_GIT, HUMAN_PLANNING_INSTANCE
from cooperagents.sampling import sampling_kwargs
from cooperagents.types import AgentResult
from cooperagents.vendor.mini_swe.agents.default import DefaultAgent
from cooperagents.vendor.mini_swe.exceptions import LimitsExceeded, Submitted
from cooperagents.vendor.mini_swe.models.litellm_model import LitellmModel

if TYPE_CHECKING:
    from cooperagents.channel_runtime import ChannelEvents
    from cooperagents.repair import RepairInput
    from cooperagents.shared_tests import SharedTests

_CONFIG = Path(__file__).resolve().parents[1] / "vendor" / "mini_swe" / "config" / "solo.yaml"
# Exports mini-swe normally injects via `docker run -e` (kill pagers/progress
# bars that would otherwise hang a non-interactive shell).
_ENV_PREFIX = "export PAGER=cat MANPAGER=cat LESS=-R PIP_PROGRESS_BAR=off TQDM_DISABLE=1 2>/dev/null; "

# S7: destructive git on the shared tree would wipe teammates' committed work.
_DESTRUCTIVE_GIT = re.compile(
    r"git\s+(reset\s+--hard|checkout\s+(--\s+)?\.|checkout\s+--\s|clean\s+-[a-z]*[df]|stash)|rm\s+-rf?\s+[^\n]*\.git\b"
)


@lru_cache(maxsize=1)
def _solo_config() -> dict:
    return yaml.safe_load(_CONFIG.read_text())


class MiniSweEnvAdapter:
    """Adapt a CooperAgents :class:`Environment` to mini-swe's env protocol."""

    config: Any = None

    def __init__(
        self,
        env: Environment,
        *,
        timeout: int = 240,
        guard_git: bool = False,
        deadline: float | None = None,
        completion_gate=None,
        submission_guard: Callable[[bool], str | None] | None = None,
        gate_max_rejections: int = 3,
        trace=None,
        worker_id: str = "",
        channel_events: ChannelEvents | None = None,
        shared_tests: SharedTests | None = None,
    ) -> None:
        self.trace = trace
        self._env = env
        self._timeout = timeout
        self._guard_git = guard_git
        self._deadline = deadline
        # Iteration 6 (gate-at-source): callable(env) -> None (pass) or error
        # text. Run when the agent tries to finish; on failure the finish is
        # rejected and the error injected as the observation, so the agent
        # fixes the problem with its full context and remaining budget
        # (post-hoc repair agents start cold and failed 150-step budgets on
        # errors the original agent could fix in-context).
        self._submission_guard = submission_guard
        self._completion_gate = completion_gate
        self._gate_rejections = 0
        self._gate_max_rejections = gate_max_rejections
        self._worker_id = worker_id
        self._channel_events = channel_events
        self._shared_tests = shared_tests
        self.step = lambda: 0

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        if self._deadline is not None:
            import time as _time

            if _time.time() > self._deadline:
                # Wall-clock budget (repair tail cap): end the run gracefully;
                # the harness still extracts whatever the agent achieved.
                raise LimitsExceeded(
                    {"role": "exit", "content": "LimitsExceeded", "extra": {"exit_status": "LimitsExceeded", "submission": ""}}
                )
        command = action.get("command", "")
        if (
            self._channel_events is not None and not self._channel_events.run.config.peer_messages
            and re.match(r"^\s*send_message(?:\s|$)", command)
        ):
            from cooperagents.channels import Channel, ChannelEventKind, ChannelEventReason

            self._channel_events.emit(
                self._worker_id, Channel.PEER_MESSAGE, ChannelEventKind.REJECTED, reason=ChannelEventReason.FORGED_SEND, step=self.step(),
            )
            return _disabled_message()
        # models occasionally emit literal NUL bytes; subprocess raises
        # ValueError("embedded null byte") and kills the agent thread
        if "\x00" in command:
            command = command.replace("\x00", "")
        if command.strip() == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
            rejection = self._reject_submission(executed=False)
            if rejection is not None:
                return rejection
        if self._guard_git and _DESTRUCTIVE_GIT.search(command):
            return {
                "output": "BLOCKED: destructive git on the shared team tree is not allowed "
                "(it would wipe teammates' work). Edit files directly instead.",
                "returncode": 1,
                "exception_info": "",
            }
        from cooperagents.trajectory import record_call

        observed_files = {}

        def observe(files: dict) -> None:
            observed_files.update(files)

        execute = self._env.execute
        if self._shared_tests is not None:
            def execute(command: str, *, timeout: int):
                return self._shared_tests.execute(self._env, self._worker_id, command, timeout=timeout, observe=observe)
        res = record_call(self.trace, execute, command=_ENV_PREFIX + command, timeout=timeout or self._timeout)
        output = {"output": res.stdout, "returncode": res.exit_code, "exception_info": ""}
        raw_output = output.copy()
        try:
            self._check_finished(output)
        finally:
            if self.trace is not None:
                extra = {"raw_output": raw_output} if raw_output != output else {}
                seq = self.trace("environment_output", action=action, command=_ENV_PREFIX + command, output=output, **extra)
                if self._channel_events is not None:
                    self._channel_events.observe_shell(self._worker_id, command, res.exit_code, self.step(), seq, observed_files)
        return output

    def _reject_submission(self, *, executed: bool) -> dict | None:
        error = self._submission_guard(executed) if self._submission_guard is not None else None
        if error is None:
            return None
        return {"output": error, "returncode": 1, "exception_info": ""}

    def _check_finished(self, output: dict) -> None:
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            rejection = self._reject_submission(executed=True)
            if rejection is not None:
                rejection["output"] += "\nCommand output (already executed):\n" + output["output"]
                output.update(rejection)
                return
            if self._completion_gate is not None and self._gate_rejections < self._gate_max_rejections:
                err = self._completion_gate(self._env)
                if err:
                    self._gate_rejections += 1
                    left = self._gate_max_rejections - self._gate_rejections
                    output["output"] = (
                        "SUBMISSION REJECTED by the completion gate "
                        f"({left} rejection(s) left before forced accept):\n{err}\n"
                        "Fix the problem, verify, then submit again."
                    )
                    output["returncode"] = 1
                    return
            submission = "".join(lines[1:])
            raise Submitted({"role": "exit", "content": submission, "extra": {"exit_status": "Submitted", "submission": submission}})

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {**platform.uname()._asdict(), "cwd": self._env.repo_path, **kwargs}

    def serialize(self) -> dict:
        return {}


_TASK_TOOLS = [
    {"type": "function", "function": {
        "name": "task_create", "description": "Post a shared task to the team board (visible to teammates)",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string", "description": "Short task title"},
            "note": {"type": "string", "description": "Optional detail"},
        }, "required": ["title"]}}},
    {"type": "function", "function": {
        "name": "task_update", "description": "Update a board task's status so teammates see your progress",
        "parameters": {"type": "object", "properties": {
            "task_id": {"type": "string"},
            "status": {"type": "string", "description": "open | doing | done"},
            "note": {"type": "string"},
        }, "required": ["task_id", "status"]}}},
    {"type": "function", "function": {
        "name": "task_list", "description": "List the shared team board (yours and teammates' tasks with status)",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "task_claim", "description": "Claim an unclaimed board task so you own it (first claimer wins)",
        "parameters": {"type": "object", "properties": {"task_id": {"type": "string"}}, "required": ["task_id"]}}},
]

SPAWN_TOOL = {
    "type": "function",
    "function": {
        "name": "spawn_helper",
        "description": "Recruit a helper agent in a fresh copy of the repo to work on a subtask in parallel;"
        " its diff is merged with yours at the end",
        "parameters": {
            "type": "object",
            "properties": {"task": {"type": "string", "description": "Complete, self-contained subtask brief for the helper"}},
            "required": ["task"],
        },
    },
}

_GIT_SHARE_SYSTEM = (
    "\n\nA shared git remote named 'shared' connects you to teammates working in "
    "parallel copies of this repository. Their in-progress branches are fetched "
    "for you automatically and announced as [git] notes with changed-file lists. "
    "View teammate code: `git diff HEAD...shared/<agent> -- <file>`. Take their "
    "version of a file: `git checkout shared/<agent> -- <file>`. Reusing their "
    "public names and code avoids conflicts when the work is merged."
)

_SPAWN_SYSTEM = (
    "\n\nYou can also recruit help: spawn_helper {task} starts another agent in a "
    "fresh copy of this repository working on the subtask you describe, in "
    "parallel; its changes are merged with everyone's at the end. Write the task "
    "brief as if for a competent colleague with no other context. Use it when "
    "your feature splits into independent pieces."
)

_TASK_BOARD_SYSTEM = (
    "\n\nYou also have shared TASK BOARD tools visible to your teammates: "
    "task_create {title, note?} posts a task; task_update {task_id, status, note?} "
    "sets its status (open|doing|done); task_list {} shows the whole board. "
    "The board is how the team tracks who is doing what."
)

_WAIT_SYSTEM = (
    "\n\nsend_message accepts \"wait\": true — the call blocks up to 60s and the "
    "teammate's reply comes back in the same tool output. Use it when you need "
    "an answer (e.g. an agreed name) BEFORE you can proceed."
)


class TaskBoard:
    """TK4: host-side handlers exposing the TeamBus task board to mini-swe."""

    def __init__(self, bus, agent_id: str) -> None:
        self._bus = bus
        self._id = agent_id

    def handlers(self) -> dict:
        return {"task_create": self._create, "task_update": self._update, "task_list": self._list, "task_claim": self._claim}

    def _claim(self, action: dict) -> dict:
        ok = self._bus.claim_task(str(action.get("task_id", "")), by=self._id)
        return {"output": "claimed — it is yours" if ok else "already taken — pick another (task_list)",
                "returncode": 0 if ok else 1, "exception_info": ""}

    def _create(self, action: dict) -> dict:
        tid = self._bus.create_task(title=str(action.get("title", ""))[:200], created_by=self._id, owner=self._id)
        return {"output": f"task {tid} created on the board", "returncode": 0, "exception_info": ""}

    def _update(self, action: dict) -> dict:
        self._bus.update_task(str(action.get("task_id", "")), by=self._id,
                              status=str(action.get("status", "")) or None, note=str(action.get("note", "")) or None)
        return {"output": "task updated", "returncode": 0, "exception_info": ""}

    def _list(self, action: dict) -> dict:
        rows = self._bus.list_tasks()
        if not rows:
            return {"output": "(board empty)", "returncode": 0, "exception_info": ""}
        lines = [f"[{t.get('id')}] {t.get('status','open')} · {t.get('owner') or 'unclaimed'} · {t.get('title','')}" for t in rows]
        return {"output": "\n".join(lines), "returncode": 0, "exception_info": ""}


class BusComm:
    """Adapts the TeamBus to the vendored mini-swe MessagingConnector shape:
    ``send(recipient, content)`` / ``receive() -> [{"from", "content"}, ...]``.
    Bus receive() drains the inbox, which matches the agent's per-step drain."""

    def __init__(self, bus, agent_id: str, *, group=None, channel_events: ChannelEvents | None = None) -> None:
        self._bus = bus
        self._id = agent_id
        self.group = group
        self.trace = None
        self.step = lambda: 0
        self._channel_events = channel_events

    def send(self, recipient: str, content: str) -> None:
        events = self._channel_events
        if events is not None:
            from cooperagents.channels import Channel, ChannelEventKind

        with events.peer_lock if events is not None else nullcontext():
            try:
                if self.group is not None:
                    self.group.publish(self._id, recipient, content)
                else:
                    self._bus.send(sender=self._id, to=recipient, content=content)
            except Exception:
                if events is not None:
                    events.emit(self._id, Channel.PEER_MESSAGE, ChannelEventKind.TRANSPORT_ERROR, step=self.step())
                raise
            if events is not None and recipient == events.peers[self._id]:
                events.emit(self._id, Channel.PEER_MESSAGE, ChannelEventKind.SENT, step=self.step())
        if self.trace is not None:
            self.trace("message_sent", recipient=recipient, content=content, bytes=len(content.encode("utf-8")), step=self.step())

    def receive(self) -> list[dict]:
        events = self._channel_events
        if events is not None:
            from cooperagents.channels import Channel, ChannelEventKind

        with events.peer_lock if events is not None else nullcontext():
            try:
                messages = [] if self.group is not None else self._bus.receive(self._id)
            except Exception:
                if events is not None:
                    events.emit(self._id, Channel.PEER_MESSAGE, ChannelEventKind.TRANSPORT_ERROR, step=self.step() + 1)
                raise
            if events is not None:
                for message in messages:
                    if message["from"] == events.peers[self._id]:
                        events.emit(self._id, Channel.PEER_MESSAGE, ChannelEventKind.DELIVERED, step=self.step() + 1)
        if self.trace is not None:
            for message in messages:
                content = message["content"]
                self.trace("message_delivered", sender=message["from"], content=content,
                           bytes=len(content.encode("utf-8")), step=self.step() + 1)
        return messages

    def send_and_wait(self, recipient: str, content: str, timeout: int = 60) -> list[dict]:
        """TK5: blocking request — send, then poll the inbox for a reply."""
        import time as _time

        if self.group is not None:
            raise ValueError("wait is unavailable in group chat")
        self.send(recipient, content)
        deadline = _time.time() + timeout
        got: list[dict] = []
        while _time.time() < deadline:
            got = self.receive()
            if got:
                break
            _time.sleep(2)
        return got


def build_model(
    model_name: str,
    *,
    temperature: float | None = None,
    with_send_message: bool = False,
    with_task_board: bool = False,
    with_spawn: bool = False,
    worker_sampling: bool = True,
) -> LitellmModel:
    """Build a mini-swe LitellmModel against the configured OpenAI-compatible endpoint."""
    base_url = os.getenv("AZURE_OPENAI_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    model_cfg = _solo_config()["model"]
    model_kwargs = dict(model_cfg.get("model_kwargs", {}))
    if base_url:
        model_kwargs["api_base"] = base_url
    if api_key:
        model_kwargs["api_key"] = api_key
    model_kwargs.update(sampling_kwargs(temperature, worker=worker_sampling))
    # Short request timeout: the litellm/httpx default (~600s) makes an agent
    # hang 10 minutes on a dead pooled connection (socket to a scaled-down
    # serving container that vanished without RST) before retrying onto a
    # healthy one — measured as 8-25min mid-run stalls while the endpoint
    # answered fresh probes in <3s. Healthy calls are 1-3s; productive
    # long generations <=90s; 180s cuts dead-socket waits 3x with margin.
    # Slower endpoints (e.g. 27B thinking mode, ~50-250 tok/s per stream) need
    # a larger value or long generations die in timeout-retry storms; keep it
    # below COOPER_HARD_TIMEOUT_S so litellm times out before the hard kill.
    model_kwargs.setdefault(
        "timeout", int(os.getenv("COOPER_LLM_TIMEOUT_S", "180")))
    # COOPER_CONN_CLOSE=1: one connection per request. Cloud LBs silently
    # drop idle NAT entries (~10 min); with thinking-mode gaps longer than
    # that, pooled keep-alive sockets die between calls and the next call
    # hangs to the hard timeout (observed as recurring 600s stalls). A
    # fresh connection per call trades a handshake (<1s) for no dead-socket
    # hangs on minutes-long completions.
    if os.getenv("COOPER_CONN_CLOSE"):
        model_kwargs.setdefault("extra_headers", {})["Connection"] = "close"
    # litellm needs the openai/ provider prefix to treat it as OpenAI-compatible.
    # HF-style names ("Qwen/Qwen3.5-9B") contain a slash but are not provider
    # prefixes, so only skip the prefix for explicit litellm providers.
    _providers = ("openai/", "azure/", "anthropic/", "hosted_vllm/")
    name = model_name if model_name.startswith(_providers) else f"openai/{model_name}"
    extra_tools = []
    if with_send_message:
        from cooperagents.vendor.mini_swe.models.utils.actions_toolcall import SEND_MESSAGE_TOOL

        extra_tools.append(SEND_MESSAGE_TOOL)
    if with_task_board:
        extra_tools.extend(_TASK_TOOLS)
    if with_spawn:
        extra_tools.append(SPAWN_TOOL)
    extra_tools = extra_tools or None
    return LitellmModel(
        model_name=name,
        model_kwargs=model_kwargs,
        cost_tracking="ignore_errors",
        observation_template=model_cfg["observation_template"],
        format_error_template=model_cfg["format_error_template"],
        extra_tools=extra_tools,
    )


_SEND_MESSAGE_SYSTEM = (
    "\n\nYou also have a second tool: send_message — use it to coordinate with "
    "teammates working on the same repository in parallel. Call it with "
    '{"recipient": "<agent_id>", "content": "<text>"}. Replies and teammate '
    "messages appear in your observations as [Message from <agent_id>]: ... . "
    'Example: send_message with {"recipient": "agent2", "content": "I am adding '
    'class RouteMetrics in metrics.py; reuse that name."} — then continue your '
    "bash work in the same response. Coordinating shared names/files early "
    "prevents merge conflicts later."
)


def _disabled_message() -> dict:
    return {"output": "Peer messaging is disabled.", "returncode": 1, "exception_info": ""}


class _ChannelAgent(DefaultAgent):
    """Observe study events at normal action and decision boundaries."""

    def query(self) -> dict:
        from cooperagents.channels import Channel, ChannelEventKind

        deliveries = []
        if (
            self.shared_tests is not None
            and (self.config.wall_deadline is None or time.time() <= self.config.wall_deadline)
            and not (0 < self.config.step_limit <= self.n_calls or 0 < self.config.cost_limit <= self.cost)
        ):
            notes, deliveries = self.shared_tests.poll(self.agent_id, self.n_calls + 1)
            if notes:
                self.add_messages(self.model.format_message(role="user", content="\n".join(notes)))
        message = super().query()
        for delivery in deliveries:
            self.channel_events.emit(self.agent_id, Channel.SHARED_TESTS, ChannelEventKind.DECISION,
                                     step=self.n_calls, related_event_id=delivery)
        return message

    def execute_actions(self, message: dict) -> list[dict]:
        if self.shared_tests is None or not any(
            action.get("tool_name", "bash") == "bash" for action in message.get("extra", {}).get("actions", [])
        ):
            return super().execute_actions(message)
        self.shared_tests.begin(self.agent_id, self.n_calls)
        try:
            return super().execute_actions(message)
        finally:
            self.shared_tests.complete(self.agent_id)


def run_mini_swe_agent(
    env: Environment,
    *,
    task: str,
    agent_id: str,
    role: str,
    model_name: str,
    step_limit: int,
    cost_limit: float,
    feature_id: int | None = None,
    command_timeout: int = 240,
    guard_git: bool = False,
    temperature: float | None = None,
    comm: BusComm | None = None,
    poller=None,
    tool_protocol: bool = False,
    task_board: TaskBoard | None = None,
    wait_protocol: bool = False,
    spawn_handler=None,
    time_limit_s: int | None = None,
    monitor=None,
    deterministic_monitor=None,
    git_share: bool = False,
    completion_gate=None,
    trace=None,
    repair_input: RepairInput | None = None,
    completion: CompletionBinding | None = None,
    on_start: Callable[[DefaultAgent], None] | None = None,
    channel_events: ChannelEvents | None = None,
    shared_tests: SharedTests | None = None,
) -> AgentResult:
    """Run one mini-swe DefaultAgent on the shared ``env``; return an AgentResult.

    The patch is intentionally left empty — the harness computes the integrated
    diff from the shared tree after all agents run.
    """
    if completion is not None and role != "integrator" and not (monitor is not None and monitor.coordination_mode == "group-chat-planning"):
        raise ValueError("completion injection is restricted to integrators")
    if channel_events is not None:
        from cooperagents.channel_runtime import ChannelInfrastructureError

        treatment = channel_events.run.config
        if (comm is not None) != treatment.peer_messages or (shared_tests is not None) != treatment.shared_tests:
            raise ChannelInfrastructureError("The worker's channel adapters do not match the selected arm")
    cfg = repair_input.agent_config if repair_input is not None else _solo_config()["agent"]
    if repair_input is not None:
        model_config = dict(repair_input.model_config_data)
        model_kwargs = dict(model_config["model_kwargs"])
        for field, value in (
            ("api_base", os.getenv("AZURE_OPENAI_BASE_URL") or os.getenv("OPENAI_BASE_URL")),
            ("api_key", os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")),
        ):
            if value:
                model_kwargs[field] = value
        model_config["model_kwargs"] = model_kwargs
        model = LitellmModel(**model_config, extra_tools=repair_input.tools[1:])
    else:
        model = build_model(
            model_name,
            temperature=temperature,
            with_send_message=comm is not None,
            with_task_board=task_board is not None,
            with_spawn=spawn_handler is not None,
        )
    if completion is not None:
        model.completion = completion
        model.actor_id = agent_id
        model.config.model_name = completion.action_settings.model
        model.config.model_kwargs = dict(completion.action_settings.generation)
        model.config.cost_tracking = "ignore_errors"
    model.trace = trace
    if trace is not None:
        trace(
            "agent_start", role=role, feature_id=feature_id, task=task, model=model_name, step_limit=step_limit, time_limit_s=time_limit_s
        )
    import time as _time  # noqa: E402 - also imported below; needed before first use

    hb_dir = os.getenv("COOPER_HEARTBEAT_DIR")
    if hb_dir:
        # one file per (harness process, agent): live starvation checker
        # (scripts/fleet/live_starvation_check.py) maps pid -> cell via /proc
        os.makedirs(hb_dir, exist_ok=True)
        # process start time in the name prevents pid-recycling collisions
        # from appending new lines onto a dead run's file
        model.heartbeat_path = os.path.join(hb_dir, f"{os.getpid()}_{int(_time.time())}_{agent_id}.hb")
    model._validate_active_tools = monitor is not None and monitor._planning
    human_phase = monitor is not None and monitor.coordination_variant == "human-prompt" and monitor._planning

    def system_for_phase(planning: bool) -> str:
        system_template = cfg["system_template"]
        if not isinstance(system_template, str):
            raise ValueError("Agent system_template must be a string")
        if monitor is not None and git_share:
            # Keep both coordinator arms' shared prefix in the human-reviewed order.
            system_template = system_template.rstrip("\n") + (HUMAN_PLANNING_GIT if planning else _GIT_SHARE_SYSTEM)
        if (tool_protocol or monitor is not None) and comm is not None:
            system_template = system_template + (HUMAN_PLANNING_CHAT if planning else _SEND_MESSAGE_SYSTEM)
        if monitor is not None:
            system_template += (monitor.worker_instructions(planning=planning) if human_phase else monitor.worker_instructions())
            system_template += (
                '\nThe coordinator is also a valid send_message recipient: {"recipient":"coordinator","content":"..."}. '
                "Report proposed edit regions, interface agreements, blockers and verification results without waiting for a reply."
            )
        if wait_protocol and comm is not None:
            system_template = system_template + _WAIT_SYSTEM
        if task_board is not None:
            system_template = system_template + _TASK_BOARD_SYSTEM
        if spawn_handler is not None:
            system_template = system_template + _SPAWN_SYSTEM
        if git_share and monitor is None:
            system_template = system_template + (HUMAN_PLANNING_GIT if planning else _GIT_SHARE_SYSTEM)
        return system_template

    initial_planning = human_phase and monitor.phase in ("planning", "finalizing")
    system_template = system_for_phase(initial_planning)
    import time as _time

    deadline = (_time.time() + time_limit_s) if time_limit_s else None
    if monitor is not None and monitor.coordination_mode == "group-chat-planning" and time_limit_s:
        deadline = monitor._planning_started + time_limit_s
    agent_class = DefaultAgent if channel_events is None else _ChannelAgent
    agent = agent_class(
        model,
        MiniSweEnvAdapter(
            env,
            timeout=command_timeout,
            guard_git=guard_git,
            deadline=deadline,
            completion_gate=completion_gate,
            submission_guard=(
                (lambda executed: monitor.submission_error(agent_id, executed=executed))
                if monitor is not None and monitor._planning else None
            ),
            trace=trace,
            worker_id=agent_id,
            channel_events=channel_events,
            shared_tests=shared_tests,
        ),
        agent_id=agent_id,
        system_template=system_template,
        wall_deadline=deadline,
        instance_template=HUMAN_PLANNING_INSTANCE if initial_planning else cfg["instance_template"],
        step_limit=step_limit,
        cost_limit=cost_limit,
        compaction_token_trigger=cfg.get("compaction_token_trigger", 28000),
        comm=comm,
    )
    if repair_input is not None:
        agent.config = agent.config.model_validate(repair_input.agent_config)
        agent.config.wall_deadline = (_time.time() + time_limit_s) if time_limit_s else None
    agent.trace = trace
    if channel_events is not None:
        agent.channel_events = channel_events
        agent.shared_tests = shared_tests
        agent.env.step = lambda: agent.n_calls
        if not channel_events.run.config.peer_messages:
            agent.config.compaction_summary_prompt = agent.config.compaction_summary_prompt.replace(
                "## COLLEAGUE MESSAGES\nEvery send_message sent and `[Message from …]` received, verbatim, chronological.\n\n", ""
            )
    if isinstance(comm, BusComm):
        comm.trace = trace
        comm.step = lambda: agent.n_calls
    agent.coordinator = monitor
    if human_phase:
        prompt_phase = "planning" if initial_planning else "implementation"

        def set_prompt_phase(phase: str) -> None:
            nonlocal prompt_phase
            if phase not in ("planning", "implementation") or phase == prompt_phase:
                return
            agent.config.system_template = system_for_phase(phase == "planning")
            agent.config.instance_template = HUMAN_PLANNING_INSTANCE if phase == "planning" else cfg["instance_template"]
            # Keep inspection/discussion history, but replace the active system/task prefix.
            agent.messages[:2] = [
                agent.model.format_message(role="system", content=agent._render_template(agent.config.system_template)),
                agent.model.format_message(role="user", content=agent._render_template(agent.config.instance_template)),
            ]
            if phase == "implementation":
                for message in agent.messages[2:]:
                    if message.get("extra", {}).get("host_phase_notice") == "planning":
                        _, _, notebook = message["content"].partition("Current notebook version:")
                        message["content"] = "Historical planning notebook (superseded by the implementation handoff):\n" + notebook
                        message["extra"]["host_phase_notice"] = "historical"
            prompt_phase = phase
            if trace is not None:
                trace("context", messages=agent.messages, reason="human_prompt_phase_transition")

        agent.set_prompt_phase = set_prompt_phase
    if comm is not None and getattr(comm, "group", None) is not None:
        model._tools = [
            dict(
                tool,
                function={
                    **tool["function"],
                    "parameters": {
                        **tool["function"]["parameters"],
                        "properties": {key: value for key, value in tool["function"]["parameters"]["properties"].items() if key != "wait"},
                    },
                },
            )
            if tool["function"]["name"] == "send_message"
            else tool
            for tool in model._tools
        ]
    if poller is not None:
        agent.team_poller = poller  # per-step coordination updates
        if channel_events is not None:
            poller.step = lambda: agent.n_calls + 1
    if monitor is not None:
        monitor.register(agent_id, agent)  # C2 coordinator watches live trajectory
    handlers = {}
    if channel_events is not None and not channel_events.run.config.peer_messages:
        from cooperagents.channels import Channel, ChannelEventKind, ChannelEventReason

        def reject_peer_message(action: dict) -> dict:
            channel_events.emit(agent_id, Channel.PEER_MESSAGE, ChannelEventKind.REJECTED,
                                reason=ChannelEventReason.FORGED_SEND, step=agent.n_calls)
            return _disabled_message()

        handlers["send_message"] = reject_peer_message
    if task_board is not None:
        handlers.update(task_board.handlers())  # TK4 board tools, host-side
    if spawn_handler is not None:
        handlers["spawn_helper"] = spawn_handler  # TK7 recruit tool
    if monitor is not None and monitor.coordination_mode == "group-chat-planning":
        from cooperagents.vendor.mini_swe.models.utils.actions_toolcall import CONFIRM_PLAN_TOOL

        model._tools.append(CONFIRM_PLAN_TOOL)
        agent._planning_tools = list(model._tools)
        handlers["confirm_plan"] = lambda action: monitor.confirm_plan(agent_id, action, sole=getattr(agent, "_sole_confirmation", False))
    if handlers:
        agent.tool_handlers = handlers

    def _hb_end(final: str) -> None:
        # terminal marker so the live starvation checker can tell a finished
        # or crashed agent apart from a stalled one (both stop heartbeating)
        if getattr(model, "heartbeat_path", None):
            try:
                with open(model.heartbeat_path, "a") as fh:
                    fh.write(f"{_time.time():.1f} end={final}\n")
            except Exception:  # noqa: BLE001
                pass

    capture_failed = False
    stopped_at_capture = False
    status = "error"
    error = None
    try:
        if deterministic_monitor is not None:
            deterministic_monitor.register(agent_id, agent)

        def started(current: DefaultAgent) -> None:
            nonlocal capture_failed, stopped_at_capture
            if on_start is not None:
                try:
                    on_start(current)
                except RepairCheckpointCaptured:
                    stopped_at_capture = True
                    raise
                except Exception:
                    capture_failed = True
                    raise
            # Filesystem capture is outside the model's repair time budget.
            if time_limit_s and on_start is not None:
                current.config.wall_deadline = _time.time() + time_limit_s
                current.env._deadline = current.config.wall_deadline

        exit_extra = agent.run(
            task=task,
            initial_messages=repair_input.messages_for(task) if repair_input is not None else None,
            on_start=started,
        )
        status = (
            "planned" if exit_extra.get("exit_status") == "PlanningComplete"
            else "submitted" if exit_extra.get("exit_status") == "Submitted" else "limit"
        )
    except RepairCheckpointCaptured:
        if not stopped_at_capture:
            raise
        status = "checkpointed"
    except Exception as e:  # noqa: BLE001 - surface any failure as an error result
        from cooperagents.repair import RepairInfrastructureError

        error = str(e)
        if completion is not None and isinstance(e, RepairInfrastructureError) and monitor is not None:
            from cooperagents.planning import PlanningInfrastructureError
            from cooperagents.vendor.mini_swe.exceptions import PlanningComplete

            with monitor._condition:
                try:
                    monitor.before_action()
                except PlanningComplete:
                    status = "planned"
                else:
                    monitor._failure_kind = "infrastructure"
                    raise PlanningInfrastructureError("Worker completion transport failed") from e
        elif (
            capture_failed or (channel_events is not None and isinstance(e, ChannelInfrastructureError))
            or (completion is not None and isinstance(e, RepairInfrastructureError))
        ):
            raise
    finally:
        if monitor is not None:
            monitor.mark_finished(agent_id, status)
        if deterministic_monitor is not None:
            deterministic_monitor.mark_finished(agent_id)
        _hb_end(status)
        if trace is not None:
            trace("agent_end", status=status, steps=agent.n_calls, **({"error": error} if error is not None else {}))
    return AgentResult(
        agent_id=agent_id,
        role=role,
        status=status,
        cost=agent.cost,
        steps=agent.n_calls,
        feature_id=feature_id,
        messages=agent.messages,
        error=error,
        segments=(agent._segments or None),
    )


__all__ = ["MiniSweEnvAdapter", "build_model", "run_mini_swe_agent"]
