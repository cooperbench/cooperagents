"""Opt-in coordination settings and versioned channel evidence.

Callers select treatments and pass their effective settings as a ChannelConfig.
An absent configuration is represented by None. This module defines data only.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from typing import Any, ClassVar

CHANNEL_EVENT_SCHEMA_VERSION = 1
SHARED_TEST_MAX_FILES = 64
SHARED_TEST_MAX_FILE_BYTES = 1024 * 1024
SHARED_TEST_MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024
SHARED_TEST_MAX_PATH_BYTES = 4096

_DIGEST = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9._:/#,-]{1,256}")


class ChannelGuidance(StrEnum):
    NONE = "none"
    MESSAGE_FIRST = "message_first"
    TEST_FIRST = "test_first"
    CODE_FIRST = "code_first"
    ESCALATION = "escalation"


@dataclass(frozen=True, kw_only=True)
class ChannelConfig:
    """Effective settings supplied by an opt-in caller."""

    peer_messages: bool
    shared_tests: bool
    guidance: ChannelGuidance = ChannelGuidance.NONE

    def __post_init__(self) -> None:
        if type(self.peer_messages) is not bool or type(self.shared_tests) is not bool:
            raise ValueError("Channel capabilities must be booleans")
        if not isinstance(self.guidance, ChannelGuidance):
            raise ValueError("Expected a ChannelGuidance value")
        if self.guidance is not ChannelGuidance.NONE and not (self.peer_messages and self.shared_tests):
            raise ValueError("Channel guidance requires both peer messages and shared tests")


class Channel(StrEnum):
    PEER_MESSAGE = "peer_message"
    SHARED_TESTS = "shared_tests"
    GIT = "git"


class ChannelEventKind(StrEnum):
    """Source actions and observations. Git FETCHED records automatic fetches."""

    SENT = "sent"
    PUBLISHED = "published"
    UPDATED = "updated"
    WITHDRAWN = "withdrawn"
    DELIVERED = "delivered"
    SUPPRESSED = "suppressed"
    REJECTED = "rejected"
    TRANSPORT_ERROR = "transport_error"
    SUPERSEDED = "superseded"
    UNAVAILABLE = "unavailable"
    DECISION = "decision"
    INSPECTED = "inspected"
    COPIED = "copied"
    EXECUTED = "executed"
    FETCHED = "fetched"


class ChannelEventReason(StrEnum):
    LATE_PUBLICATION = "late_publication"
    TERMINATED_BEFORE_OBSERVATION = "terminated_before_observation"
    FORGED_SEND = "forged_send"
    INVALID_PATH = "invalid_path"
    INVALID_FILE_TYPE = "invalid_file_type"
    FILE_TOO_LARGE = "file_too_large"
    TOO_MANY_FILES = "too_many_files"
    SNAPSHOT_TOO_LARGE = "snapshot_too_large"


class EvidenceKind(StrEnum):
    """Direct observation, inference from a trace, or manual trajectory review."""

    DIRECT = "direct"
    INFERRED = "inferred"
    MANUAL = "manual"


_FILE_EVENTS = {
    ChannelEventKind.PUBLISHED,
    ChannelEventKind.UPDATED,
    ChannelEventKind.WITHDRAWN,
    ChannelEventKind.DELIVERED,
    ChannelEventKind.SUPERSEDED,
}
_ACTION_EVENTS = {ChannelEventKind.INSPECTED, ChannelEventKind.COPIED, ChannelEventKind.EXECUTED}
_CHANNEL_EVENTS = {
    Channel.PEER_MESSAGE: {
        ChannelEventKind.SENT,
        ChannelEventKind.DELIVERED,
        ChannelEventKind.SUPPRESSED,
        ChannelEventKind.REJECTED,
        ChannelEventKind.TRANSPORT_ERROR,
    },
    Channel.SHARED_TESTS: _FILE_EVENTS
    | _ACTION_EVENTS
    | {
        ChannelEventKind.REJECTED,
        ChannelEventKind.TRANSPORT_ERROR,
        ChannelEventKind.UNAVAILABLE,
        ChannelEventKind.DECISION,
    },
    Channel.GIT: {ChannelEventKind.FETCHED, ChannelEventKind.INSPECTED, ChannelEventKind.TRANSPORT_ERROR},
}
_EVENT_REASONS = {
    (Channel.PEER_MESSAGE, ChannelEventKind.REJECTED): {ChannelEventReason.FORGED_SEND},
    (Channel.SHARED_TESTS, ChannelEventKind.REJECTED): {
        ChannelEventReason.INVALID_PATH,
        ChannelEventReason.INVALID_FILE_TYPE,
        ChannelEventReason.FILE_TOO_LARGE,
        ChannelEventReason.TOO_MANY_FILES,
        ChannelEventReason.SNAPSHOT_TOO_LARGE,
    },
    (Channel.SHARED_TESTS, ChannelEventKind.UNAVAILABLE): {
        ChannelEventReason.LATE_PUBLICATION,
        ChannelEventReason.TERMINATED_BEFORE_OBSERVATION,
    },
}


def _validate_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{name} must be an opaque identifier")


def _validate_integer(name: str, value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


@dataclass(frozen=True, kw_only=True)
class SharedTestFile:
    """Metadata for one file at a published snapshot revision.

    A withdrawal refers to the last published revision of the removed file.
    """

    path: str
    revision: int
    content_sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.path, str)
            or len(self.path) > SHARED_TEST_MAX_PATH_BYTES
            or any(part in {"", ".", ".."} for part in self.path.split("/"))
            or any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in self.path)
            or len(self.path.encode("utf-8")) > SHARED_TEST_MAX_PATH_BYTES
        ):
            raise ValueError("Expected a bounded relative shared-test path")
        _validate_integer("revision", self.revision, minimum=1)
        if not isinstance(self.content_sha256, str) or not _DIGEST.fullmatch(self.content_sha256):
            raise ValueError("Expected a lowercase SHA-256 digest")
        _validate_integer("size_bytes", self.size_bytes)
        if self.size_bytes > SHARED_TEST_MAX_FILE_BYTES:
            raise ValueError("Shared-test file exceeds the size limit")


@dataclass(frozen=True, kw_only=True)
class EvidenceRef:
    """Opaque reference into private evidence, such as a trajectory action ID."""

    kind: EvidenceKind
    ref: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EvidenceKind):
            raise ValueError("Expected an EvidenceKind value")
        _validate_id("ref", self.ref)


@dataclass(frozen=True, kw_only=True)
class ChannelEvent:
    """One source event for a run, pair, rollout and attempt.

    Allocate sequence numbers across the attempt and reuse them on retries.
    File events use one record per file. worker_id is the actor (the recipient
    for deliveries and decisions). For a decision following a shared-test
    note, related_event_id points to the delivery. Producers use only safe
    identifiers and paths and keep commands, file bodies and errors in private
    evidence.
    """

    schema_version: ClassVar[int] = CHANNEL_EVENT_SCHEMA_VERSION

    arm: str
    run_id: str
    pair_id: str
    rollout_idx: int
    attempt_id: str
    worker_id: str
    sequence: int
    timestamp_utc: datetime
    elapsed_ms: int
    channel: Channel
    kind: ChannelEventKind
    peer_id: str | None = None
    step: int | None = None
    file: SharedTestFile | None = None
    evidence: EvidenceRef | None = None
    reason: ChannelEventReason | None = None
    related_event_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("arm", "run_id", "pair_id", "attempt_id", "worker_id"):
            _validate_id(name, getattr(self, name))
        if self.peer_id is not None:
            _validate_id("peer_id", self.peer_id)
            if self.peer_id == self.worker_id:
                raise ValueError("A channel peer must be a different worker")
        for name in ("rollout_idx", "sequence", "elapsed_ms"):
            _validate_integer(name, getattr(self, name))
        if self.step is not None:
            _validate_integer("step", self.step)
        if not isinstance(self.timestamp_utc, datetime) or self.timestamp_utc.utcoffset() != UTC.utcoffset(None):
            raise ValueError("timestamp_utc must be a UTC datetime")
        if not isinstance(self.channel, Channel) or not isinstance(self.kind, ChannelEventKind):
            raise ValueError("Expected Channel and ChannelEventKind values")
        if self.kind not in _CHANNEL_EVENTS[self.channel]:
            raise ValueError("Event kind is unsupported for this channel")
        if self.kind in {ChannelEventKind.SENT, ChannelEventKind.DELIVERED, ChannelEventKind.DECISION} and self.peer_id is None:
            raise ValueError("This event kind requires a peer ID")
        if self.channel is Channel.SHARED_TESTS and self.kind in _FILE_EVENTS and self.file is None:
            raise ValueError("Shared-test snapshot events require file metadata")
        if self.file is not None and (self.channel is not Channel.SHARED_TESTS or not isinstance(self.file, SharedTestFile)):
            raise ValueError("Expected shared-test file metadata")
        if self.evidence is not None and not isinstance(self.evidence, EvidenceRef):
            raise ValueError("Expected an EvidenceRef")
        if self.kind in _ACTION_EVENTS and self.evidence is None:
            raise ValueError("Channel actions require an evidence reference")
        reasons = _EVENT_REASONS.get((self.channel, self.kind))
        if reasons is None:
            if self.reason is not None:
                raise ValueError("This event kind has no reason code")
        elif not isinstance(self.reason, ChannelEventReason) or self.reason not in reasons:
            raise ValueError("Expected a reason code for this event")
        if self.related_event_id is not None and (
            not isinstance(self.related_event_id, str) or not _DIGEST.fullmatch(self.related_event_id)
        ):
            raise ValueError("Expected a channel event ID")
        if self.kind is ChannelEventKind.DECISION and self.related_event_id is None:
            raise ValueError("A decision requires the related delivery event ID")

    @property
    def event_id(self) -> str:
        key = (self.arm, self.run_id, self.pair_id, self.rollout_idx, self.attempt_id, self.sequence)
        return sha256(json.dumps(key, separators=(",", ":")).encode("ascii")).hexdigest()

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready version 1 record."""
        file = self.file
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "arm": str(self.arm),
            "run_id": self.run_id,
            "pair_id": self.pair_id,
            "rollout_idx": self.rollout_idx,
            "attempt_id": self.attempt_id,
            "worker_id": self.worker_id,
            "peer_id": self.peer_id,
            "sequence": self.sequence,
            "timestamp_utc": self.timestamp_utc.isoformat().replace("+00:00", "Z"),
            "elapsed_ms": self.elapsed_ms,
            "step": self.step,
            "channel": self.channel.value,
            "kind": self.kind.value,
            "file": (
                {"path": file.path, "revision": file.revision, "content_sha256": file.content_sha256, "size_bytes": file.size_bytes}
                if file is not None
                else None
            ),
            "evidence": {"kind": self.evidence.kind.value, "ref": self.evidence.ref} if self.evidence is not None else None,
            "reason": self.reason.value if self.reason is not None else None,
            "related_event_id": self.related_event_id,
        }

    @classmethod
    def from_dict(cls, record: dict[str, object]) -> ChannelEvent:
        """Read a version 1 record and reject unknown fields or inconsistent IDs."""
        if not isinstance(record, dict):
            raise ValueError("Expected a channel event record")
        data: dict[str, Any] = dict(record)
        version = data.pop("schema_version", None)
        if type(version) is not int or version != cls.schema_version:
            raise ValueError("Unsupported channel event schema version")
        event_id = data.pop("event_id", None)
        timestamp = data.get("timestamp_utc")
        if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
            raise ValueError("Expected a UTC timestamp ending in Z")
        try:
            data["timestamp_utc"] = datetime.fromisoformat(timestamp)
            data["channel"] = Channel(data["channel"])
            data["kind"] = ChannelEventKind(data["kind"])
            if data.get("reason") is not None:
                data["reason"] = ChannelEventReason(data["reason"])
            file = data.get("file")
            if file is not None:
                if not isinstance(file, dict):
                    raise ValueError("Expected a shared-test file record")
                data["file"] = SharedTestFile(**file)
            evidence = data.get("evidence")
            if evidence is not None:
                if not isinstance(evidence, dict):
                    raise ValueError("Expected an evidence reference record")
                data["evidence"] = EvidenceRef(**{**evidence, "kind": EvidenceKind(evidence["kind"])})
            event = cls(**data)
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid channel event fields") from exc
        if event.event_id != event_id:
            raise ValueError("Channel event ID does not match the event key")
        return event
