"""Offline checks for the opt-in coordination contract."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from cooperagents.channels import (
    SHARED_TEST_MAX_FILE_BYTES,
    SHARED_TEST_MAX_PATH_BYTES,
    Channel,
    ChannelConfig,
    ChannelEvent,
    ChannelEventKind,
    ChannelEventReason,
    ChannelGuidance,
    EvidenceKind,
    EvidenceRef,
    SharedTestFile,
)


def test_config_accepts_each_capability_combination_and_canonical_guidance():
    for messages, tests in ((False, False), (True, False), (False, True), (True, True)):
        config = ChannelConfig(peer_messages=messages, shared_tests=tests)
        assert (config.peer_messages, config.shared_tests, config.guidance) == (messages, tests, ChannelGuidance.NONE)
    for wire in ("none", "message_first", "test_first", "code_first", "escalation"):
        config = ChannelConfig(peer_messages=True, shared_tests=True, guidance=ChannelGuidance(wire))
        assert config.guidance.value == wire


@pytest.mark.parametrize(
    "options",
    [
        {"peer_messages": 1},
        {"shared_tests": "false"},
        {"guidance": "test_first"},
        {"guidance": ChannelGuidance.MESSAGE_FIRST, "peer_messages": False},
        {"guidance": ChannelGuidance.CODE_FIRST, "shared_tests": False},
    ],
)
def test_config_rejects_wrong_types_and_incomplete_guidance(options):
    with pytest.raises(ValueError):
        ChannelConfig(**({"peer_messages": True, "shared_tests": True} | options))


@pytest.fixture
def file():
    return SharedTestFile(path="fixtures/test_config.py", revision=2, content_sha256="a" * 64, size_bytes=11)


@pytest.fixture
def publication(file):
    return ChannelEvent(
        arm="a4",
        run_id="run-01",
        pair_id="outlines:1706:4,6",
        rollout_idx=0,
        attempt_id="attempt-1",
        worker_id="agent2",
        peer_id="agent1",
        sequence=7,
        timestamp_utc=datetime(2026, 1, 2, 3, 4, 5, 123000, tzinfo=UTC),
        elapsed_ms=1234,
        step=3,
        channel=Channel.SHARED_TESTS,
        kind=ChannelEventKind.PUBLISHED,
        file=file,
    )


def test_event_v1_json_wire_format(publication):
    record = json.loads(json.dumps(publication.to_dict()))
    assert record == {
        "schema_version": 1,
        "event_id": "ebb8dcc9c37f028779d534e23841becd5c6fe0720626ff4bed3c8aadfa054ac4",
        "arm": "a4",
        "run_id": "run-01",
        "pair_id": "outlines:1706:4,6",
        "rollout_idx": 0,
        "attempt_id": "attempt-1",
        "worker_id": "agent2",
        "peer_id": "agent1",
        "sequence": 7,
        "timestamp_utc": "2026-01-02T03:04:05.123000Z",
        "elapsed_ms": 1234,
        "step": 3,
        "channel": "shared_tests",
        "kind": "published",
        "file": {"path": "fixtures/test_config.py", "revision": 2, "content_sha256": "a" * 64, "size_bytes": 11},
        "evidence": None,
        "reason": None,
        "related_event_id": None,
    }
    assert ChannelEvent.from_dict(record) == publication
    assert replace(publication, elapsed_ms=2000).event_id == publication.event_id
    for change in ({"sequence": 8}, {"attempt_id": "attempt-2"}, {"rollout_idx": 1}, {"pair_id": "another/pair"}):
        assert replace(publication, **change).event_id != publication.event_id


@pytest.mark.parametrize(
    "updates",
    [
        {"schema_version": 2},
        {"schema_version": True},
        {"event_id": "0" * 64},
        {"kind": "undefined"},
        {"rollout_idx": True},
        {"worker_id": "agent2\n"},
        {"timestamp_utc": "2026-01-02T03:04:05"},
        {"timestamp_utc": "2026-01-02T03:04:05+01:00"},
        {"content": "arbitrary test body"},
        {"file": {"path": "test_config.py", "revision": 1, "content_sha256": "a" * 64, "size_bytes": 0, "contents": "raw"}},
        {"evidence": {"kind": "direct", "ref": "trace/1", "body": "raw"}},
    ],
)
def test_decoding_rejects_invalid_records(publication, updates):
    with pytest.raises(ValueError):
        ChannelEvent.from_dict(publication.to_dict() | updates)


@pytest.mark.parametrize(
    "updates",
    [
        {"peer_id": "agent2"},
        {"timestamp_utc": datetime(2026, 1, 2)},
        {"timestamp_utc": datetime(2026, 1, 2, tzinfo=timezone(timedelta(hours=1)))},
        {"channel": Channel.PEER_MESSAGE},
        {"file": None},
        {"kind": ChannelEventKind.EXECUTED},
        {"kind": ChannelEventKind.DECISION, "file": None},
        {"kind": ChannelEventKind.UNAVAILABLE, "reason": ChannelEventReason.INVALID_PATH},
    ],
)
def test_invalid_event_combinations(publication, updates):
    with pytest.raises(ValueError):
        replace(publication, **updates)


@pytest.mark.parametrize(
    "updates",
    [
        {"path": "../test.py"},
        {"path": "/test.py"},
        {"path": "dir//test.py"},
        {"path": "dir/./test.py"},
        {"path": "test\x00.py"},
        {"path": "test\u0085.py"},
        {"path": "test\ud800.py"},
        {"path": "é" * (SHARED_TEST_MAX_PATH_BYTES // 2 + 1)},
        {"revision": 0},
        {"content_sha256": "a" * 63},
        {"size_bytes": True},
        {"size_bytes": SHARED_TEST_MAX_FILE_BYTES + 1},
    ],
)
def test_invalid_shared_test_metadata(file, updates):
    with pytest.raises(ValueError):
        replace(file, **updates)


def test_distinguishes_delivery_opportunity_and_adoption(publication):
    delivery = replace(
        publication,
        kind=ChannelEventKind.DELIVERED,
        sequence=8,
        worker_id="agent1",
        peer_id="agent2",
        related_event_id=publication.event_id,
    )
    decision = replace(delivery, kind=ChannelEventKind.DECISION, sequence=9, file=None, related_event_id=delivery.event_id)
    unobserved = replace(
        delivery,
        kind=ChannelEventKind.UNAVAILABLE,
        sequence=10,
        step=None,
        reason=ChannelEventReason.TERMINATED_BEFORE_OBSERVATION,
        related_event_id=delivery.event_id,
    )
    copied = replace(
        delivery,
        kind=ChannelEventKind.COPIED,
        sequence=11,
        evidence=EvidenceRef(kind=EvidenceKind.INFERRED, ref="trajectory/agent1#17"),
        related_event_id=delivery.event_id,
    )
    executed = replace(copied, kind=ChannelEventKind.EXECUTED, sequence=12, evidence=EvidenceRef(kind=EvidenceKind.DIRECT, ref="runner/18"))
    for event in (delivery, decision, unobserved, copied, executed):
        assert ChannelEvent.from_dict(event.to_dict()) == event
    assert delivery.evidence is None
    assert decision.related_event_id == delivery.event_id
    assert copied.evidence.kind is EvidenceKind.INFERRED


def test_source_events_allow_transport_errors_and_rejections_without_raw_input(publication):
    rejected = replace(
        publication, kind=ChannelEventKind.REJECTED, file=None, reason=ChannelEventReason.INVALID_PATH, peer_id=None, sequence=8
    )
    error = replace(rejected, kind=ChannelEventKind.TRANSPORT_ERROR, reason=None, sequence=9)
    suppressed = replace(error, channel=Channel.PEER_MESSAGE, kind=ChannelEventKind.SUPPRESSED, sequence=10)
    fetched = replace(error, channel=Channel.GIT, kind=ChannelEventKind.FETCHED, sequence=11)
    for event in (rejected, error, suppressed, fetched):
        assert ChannelEvent.from_dict(event.to_dict()) == event


def test_same_path_update_and_withdrawal_refer_to_distinct_revisions(publication, file):
    new_file = replace(file, revision=3, content_sha256="b" * 64)
    updated = replace(publication, kind=ChannelEventKind.UPDATED, file=new_file, sequence=8)
    withdrawn = replace(updated, kind=ChannelEventKind.WITHDRAWN, sequence=9)
    assert ChannelEvent.from_dict(updated.to_dict()).file == new_file
    assert ChannelEvent.from_dict(withdrawn.to_dict()).file == new_file
    assert publication.file.path == withdrawn.file.path
    assert len({publication.event_id, updated.event_id, withdrawn.event_id}) == 3


def test_default_imports_and_cli_do_not_load_channel_contract():
    script = """
import sys
from cooperagents import TeamSpec
from cooperagents.cli import main

assert 'cooperagents.channels' not in sys.modules
spec = TeamSpec(run_id='default', repo='example', task_id=1, features=[1, 2])
assert getattr(spec, 'channel_config', None) is None
try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
assert 'cooperagents.channels' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=10)
    assert "usage: cooperagents" in result.stdout
    assert "--channel" not in result.stdout
