"""Public binding and source telemetry for the opt-in coordination study."""

from __future__ import annotations

import re
import shlex
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from cooperagents.channels import Channel, ChannelConfig, ChannelEvent, ChannelEventKind, ChannelGuidance, EvidenceKind, EvidenceRef

_ARMS = {
    "a1": ChannelConfig(peer_messages=False, shared_tests=False),
    "a3": ChannelConfig(peer_messages=False, shared_tests=True),
    "a4": ChannelConfig(peer_messages=True, shared_tests=True),
    **{
        arm: ChannelConfig(peer_messages=True, shared_tests=True, guidance=guidance)
        for arm, guidance in (
            ("b1", ChannelGuidance.MESSAGE_FIRST),
            ("b2", ChannelGuidance.TEST_FIRST),
            ("b3", ChannelGuidance.CODE_FIRST),
            ("b4", ChannelGuidance.ESCALATION),
        )
    },
}

_GUIDANCE = {
    ChannelGuidance.MESSAGE_FIRST: "When coordinating, prefer asking your teammate directly by message first.",
    ChannelGuidance.TEST_FIRST: "When coordinating, prefer sharing and running behavioral tests first.",
    ChannelGuidance.CODE_FIRST: "When coordinating, prefer inspecting your teammate's code changes first.",
    ChannelGuidance.ESCALATION: "Inspect your teammate's code and run shared tests first, then message your teammate if questions remain.",
}


class ChannelInfrastructureError(RuntimeError):
    """The requested channel could not be safely provided or recorded."""


@dataclass(frozen=True, kw_only=True)
class ChannelRun:
    """One explicit arm and its join keys. TeamSpec.run_id is the attempt ID."""

    arm: str
    run_id: str
    pair_id: str
    rollout_idx: int

    def __post_init__(self) -> None:
        if self.arm == "a2":
            raise ValueError("Channel arm a2 is archive-only")
        if not isinstance(self.arm, str) or self.arm not in _ARMS:
            raise ValueError("Expected a canonical launchable channel arm")
        for value in (self.run_id, self.pair_id):
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._:/#,-]{1,256}", value):
                raise ValueError("Expected an opaque channel run ID and pair ID")
        if type(self.rollout_idx) is not int or self.rollout_idx < 1:
            raise ValueError("Expected a positive rollout index")

    @property
    def config(self) -> ChannelConfig:
        return _ARMS[self.arm]


def shared_tests_prompt(config: ChannelConfig, worker: str, peer: str) -> str:
    if not config.shared_tests:
        return ""
    text = (
        "\n\nYou can share executable examples of the behavior required by your feature. "
        f"Write test files to `/shared-tests/{worker}/`. "
        f"Your teammate's published tests are available read-only in `/shared-tests/{peer}/`. "
        "New and updated tests are announced automatically. You may inspect or run them against your local code. "
        "Your teammate's implementation may still be in progress."
    )
    if config.guidance in _GUIDANCE:
        text += "\n\n" + _GUIDANCE[config.guidance]
    return text


class ChannelEvents:
    def __init__(self, run: ChannelRun, attempt_id: str, workers: list[str], trajectory) -> None:
        if trajectory is None:
            raise ValueError("Channel runs require a trajectory journal")
        if len(workers) != 2 or len(set(workers)) != 2 or any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", worker) for worker in workers
        ):
            raise ValueError("Channel runs require two workers with distinct shell-safe IDs")
        self.peers = dict(zip(workers, reversed(workers), strict=True))
        self.run = run
        self.attempt_id = attempt_id
        self._trajectory = trajectory
        self._start = time.monotonic()
        self._sequence = 0
        self._lock = threading.Lock()
        self.peer_lock = threading.Lock()
        self._event(workers[0], Channel.GIT, ChannelEventKind.FETCHED)

    def _event(self, worker: str, channel: Channel, kind: ChannelEventKind, **fields) -> ChannelEvent:
        return ChannelEvent(
            arm=self.run.arm, run_id=self.run.run_id, pair_id=self.run.pair_id, rollout_idx=self.run.rollout_idx,
            attempt_id=self.attempt_id, worker_id=worker, peer_id=self.peers[worker], sequence=self._sequence,
            timestamp_utc=datetime.now(UTC), elapsed_ms=int((time.monotonic() - self._start) * 1000),
            channel=channel, kind=kind, **fields,
        )

    def emit(self, worker: str, channel: Channel, kind: ChannelEventKind, **fields) -> str:
        with self._lock:
            self._sequence += 1
            event = self._event(worker, channel, kind, **fields)
            try:
                self._trajectory.emit(worker, "channel_event", **event.to_dict())
            except Exception as exc:
                raise ChannelInfrastructureError("Cannot record channel evidence") from exc
            return event.event_id

    def allow_broadcast(self, sender: str, recipient: str) -> bool:
        if self.peers.get(sender) != recipient:
            return True
        if self.run.config.peer_messages:
            self.emit(sender, Channel.PEER_MESSAGE, ChannelEventKind.SENT)
            return True
        self.emit(recipient, Channel.PEER_MESSAGE, ChannelEventKind.SUPPRESSED)
        return False

    def observe_shell(self, worker: str, command: str, status: int, step: int, trace_seq: int, files: dict) -> None:
        """Infer only simple commands with explicit operands and a trace reference."""
        if any(char in command for char in "\n\r$\x60"):
            return
        try:
            lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            args = list(lexer)
        except ValueError:
            return
        if len(args) < 2 or any(any(char in token for char in "|&;()<>") for token in args):
            return
        evidence = EvidenceRef(kind=EvidenceKind.INFERRED, ref=f"trajectory:{trace_seq}")
        peer = self.peers[worker]
        head, *operands = args
        shared_ref = f"shared/{peer}"
        if status == 0 and head == "git" and args[1] in {"diff", "show", "log"} and any(
            re.search(rf"(^|\.{{2,3}}){re.escape(shared_ref)}($|[~^:])", arg) for arg in args[2:]
        ):
            self.emit(worker, Channel.GIT, ChannelEventKind.INSPECTED, evidence=evidence, step=step)
        if status == 0 and head in {"cat", "head", "tail", "less", "ls"}:
            kind = ChannelEventKind.INSPECTED
        elif status == 0 and head == "cp":
            kind = ChannelEventKind.COPIED
            operands = operands[:-1]
        elif status not in {124, 126, 127}:
            kind = ChannelEventKind.EXECUTED
            if head in {"python", "python3"} and operands[:2] in (["-m", "pytest"], ["-m", "unittest"]):
                operands = operands[2:]
            elif head in {"bash", "sh", "node", "python", "python3"} and not operands[0].startswith("-"):
                operands = operands[:1]
            elif head != "pytest":
                return
        else:
            return
        prefix = f"/shared-tests/{peer}/"
        for path in sorted({arg.removeprefix(prefix).partition("::")[0] for arg in operands if arg.startswith(prefix)} & files.keys()):
            self.emit(worker, Channel.SHARED_TESTS, kind, evidence=evidence, file=files[path], step=step)
