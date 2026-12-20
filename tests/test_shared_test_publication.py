"""Test publication and lifecycle separately from the Apptainer mount boundary."""

import os
import stat
import threading
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from threading import RLock

import pytest

from cooperagents.channel_runtime import ChannelEvents, ChannelInfrastructureError, ChannelRun
from cooperagents.channels import ChannelEvent
from cooperagents.env.apptainer import ApptainerEnv
from cooperagents.env.local import LocalEnv
from cooperagents.shared_tests import SharedTests, read_shared_test_evidence


class Journal:
    def __init__(self):
        self.path = None
        self.rows = []
        self.condition = threading.Condition()

    def emit(self, actor, event, **record):
        assert event == "channel_event"
        with self.condition:
            self.rows.append(ChannelEvent.from_dict(record))
            self.condition.notify_all()

    def wait(self, kind, count=1):
        with self.condition:
            assert self.condition.wait_for(lambda: sum(row.kind == kind for row in self.rows) >= count, timeout=5)


@pytest.fixture
def publisher(tmp_path):
    journal = Journal()
    events = ChannelEvents(ChannelRun(arm="a4", run_id="study", pair_id="fixture", rollout_idx=1),
                           "attempt", ["one", "two"], journal)
    with ExitStack() as stack:
        tests = SharedTests(events, tmp_path)
        stack.callback(tests.close)
        with tests.mounts("one") as (one, _, _):
            yield tests, journal, one
    assert not tests.root.exists()


def write(tests, own, path, text, step):
    tests.begin("one", step)
    (own / path).write_text(text)
    tests.complete("one")


def test_atomic_updates_deduplication_coalescing_and_withdrawal(publisher):
    tests, journal, own = publisher
    write(tests, own, "example.py", "first", 1)
    journal.wait("published")
    with tests.mounts("two") as (_, old, old_files):
        write(tests, own, "example.py", "second", 2)
        journal.wait("updated")
        with tests.mounts("two") as (_, current, current_files):
            assert (old / "example.py").read_text() == "first"
            assert (current / "example.py").read_text() == "second"
            assert old_files["example.py"].content_sha256 != current_files["example.py"].content_sha256
            assert current_files["example.py"].revision == 2
    notes, delivered = tests.poll("two", 4)
    assert notes == ['[tests] one updated "/shared-tests/one/example.py" (revision 2).']
    assert len(delivered) == 1
    tests.begin("one", 3)
    tests.complete("one")
    tests.begin("one", 4)
    (own / "example.py").unlink()
    tests.complete("one")
    journal.wait("withdrawn")
    assert tests.poll("two", 5) == (['[tests] one withdrawn "/shared-tests/one/example.py" (revision 3).'], [])
    assert Counter(row.kind for row in journal.rows) == {
        "published": 1, "updated": 1, "superseded": 1, "delivered": 1, "withdrawn": 1,
    }
    assert [row.sequence for row in journal.rows] == list(range(1, len(journal.rows) + 1))


def test_rejections_and_safe_notes(publisher, tmp_path):
    tests, journal, own = publisher
    outside = tmp_path / "outside"
    outside.write_text("private")
    tests.begin("one", 1)
    (own / "escape").symlink_to(outside)
    os.mkfifo(own / "pipe")
    (own / "hard-linked").write_text("private")
    os.link(own / "hard-linked", own / "alias")
    (own / "too-large").write_bytes(b"x" * (1024 * 1024 + 1))
    (own / "bad\npath").write_text("invalid")
    (own / 'quote";name.py').write_text("valid")
    tests.complete("one")
    journal.wait("published")
    assert {row.reason for row in journal.rows if row.kind == "rejected"} == {"invalid_file_type", "invalid_path", "file_too_large"}
    with tests.mounts("two") as (_, snapshot, _):
        assert sorted(child.name for child in snapshot.iterdir()) == ['quote";name.py']
    assert '\\"' in tests.poll("two", 2)[0][0]
    assert len(tests.poll("one", 2)[0]) == 3


@pytest.mark.parametrize(("count", "size", "reason"), [
    (65, 1, "too_many_files"),
    (5, 1024 * 1024, "snapshot_too_large"),
])
def test_snapshot_limits_preserve_previous_revision(publisher, count, size, reason):
    tests, journal, own = publisher
    write(tests, own, "stable", "first", 1)
    journal.wait("published")
    tests.begin("one", 2)
    for i in range(count):
        with (own / str(i)).open("wb") as handle:
            handle.truncate(size)
    tests.complete("one")
    journal.wait("rejected")
    assert journal.rows[-1].reason == reason
    with tests.mounts("two") as (_, snapshot, _):
        assert list(snapshot.iterdir()) == [snapshot / "stable"]


def test_path_swap_is_skipped_then_retried(publisher, tmp_path, monkeypatch):
    from cooperagents import shared_tests

    tests, journal, own = publisher
    swap = shared_tests._read_file
    outside = tmp_path / "outside"
    outside.write_text("private")
    swapped = False

    def replace_first(directory, name, expected):
        nonlocal swapped
        if not swapped:
            swapped = True
            (own / name).unlink()
            (own / name).symlink_to(outside)
        return swap(directory, name, expected)

    monkeypatch.setattr(shared_tests, "_read_file", replace_first)
    write(tests, own, "swap", "first", 1)
    journal.wait("rejected")
    assert all(row.kind != "published" for row in journal.rows)
    (own / "swap").unlink()
    write(tests, own, "swap", "second", 2)
    journal.wait("published")
    with tests.mounts("two") as (_, snapshot, _):
        assert (snapshot / "swap").read_text() == "second"


def test_early_exit_and_late_publication(publisher):
    tests, journal, own = publisher
    tests.begin("one", 1)
    (own / "final").write_text("first")
    tests.finish("one")
    journal.wait("published")
    assert len(tests.poll("two", 2)[1]) == 1
    with tests.mounts("two") as (two, _, _):
        tests.begin("two", 1)
        (two / "late").write_text("last")
        tests.finish("two")
    journal.wait("unavailable")
    assert journal.rows[-1].reason == "late_publication"


def test_termination_before_observation_and_cancellation(publisher):
    tests, journal, own = publisher
    write(tests, own, "queued", "first", 1)
    journal.wait("published")
    tests.finish("two")
    assert journal.rows[-1].kind == "unavailable"
    assert journal.rows[-1].reason == "terminated_before_observation"
    with pytest.raises(KeyboardInterrupt), ExitStack() as stack:
        other = SharedTests(tests._events, tests.root.parent)
        stack.callback(other.close)
        assert other.root != tests.root
        with other.mounts("two") as (_, snapshot, _):
            assert list(snapshot.iterdir()) == []
        raise KeyboardInterrupt
    assert not other.root.exists()


def test_unsupported_backend_fails_closed(publisher):
    tests, journal, _ = publisher
    envs = {worker: LocalEnv(str(Path.cwd())) for worker in ("one", "two")}
    with pytest.raises(ChannelInfrastructureError, match="Apptainer"):
        tests.prepare(envs)
    assert journal.rows[-1].kind == "transport_error"


def test_apptainer_refuses_staging_under_existing_mount(tmp_path):
    env = ApptainerEnv.__new__(ApptainerEnv)
    env._lock = RLock()
    env.root = tmp_path / "sandbox"
    env._checkpoint_mounts = {"/cbshared": tmp_path / "git"}
    for directory in (env.root / "fs", tmp_path / "git"):
        directory.mkdir(parents=True)
        with pytest.raises(ValueError, match="overlaps"):
            env.prepare_shared_tests(("one", "two"), tmp_path / "safe", directory / "private")
    assert not (env.root / "fs/shared-tests").exists()


@pytest.mark.parametrize("cancel", [False, True])
def test_published_bytes_survive_withdrawal_cancellation_and_teardown(tmp_path, cancel):
    from hashlib import sha256

    journal = Journal()
    journal.path = tmp_path / "trajectory.jsonl"
    run = ChannelRun(arm="a4", run_id="study", pair_id="fixture", rollout_idx=1)
    events = ChannelEvents(run, "published-attempt", ["one", "two"], journal)
    tests = SharedTests(events, tmp_path)
    first = b"first (private)\x00\xff"
    second = b"second (private)\x00\xfe"
    third = b"final (private)\x00\xfd"
    with ExitStack() as cancellation:
        if cancel:
            cancellation.enter_context(pytest.raises(KeyboardInterrupt))
        with tests:
            with tests.mounts("one") as (own, _, _):
                tests.begin("one", 1)
                (own / "untrusted name").write_bytes(first)
                (own / "same bytes").write_bytes(first)
                tests.complete("one")
                journal.wait("published", 2)
                tests.begin("one", 2)
                (own / "untrusted name").write_bytes(second)
                tests.complete("one")
                journal.wait("updated")
                tests.begin("one", 3)
                (own / "untrusted name").unlink()
                tests.complete("one")
                journal.wait("withdrawn")
                tests.begin("one", 4)
                (own / "final").write_bytes(third)
                if cancel:
                    raise KeyboardInterrupt
                tests.finish("one")
    assert not tests.root.exists()
    retained = tests.evidence_root
    assert not retained.is_relative_to(tests.root)
    assert stat.S_IMODE(retained.parent.stat().st_mode) == stat.S_IMODE(retained.stat().st_mode) == 0o700
    expected = {sha256(body).hexdigest(): body for body in (first, second, third)}
    assert {file.name for file in retained.iterdir()} == set(expected)
    assert all(stat.S_IMODE(file.stat().st_mode) == 0o600 for file in retained.iterdir())
    records = [event for event in journal.rows if event.kind in {"published", "updated", "withdrawn"}]
    assert {read_shared_test_evidence(journal.path, event) for event in records} == {first, second, third}
    assert read_shared_test_evidence(journal.path, next(e for e in records if e.kind == "withdrawn")) == second
    assert all("private)" not in str(event.to_dict()) for event in journal.rows)

    other_events = ChannelEvents(run, "other-attempt", ["one", "two"], Journal())
    with SharedTests(other_events, tmp_path) as other:
        assert other.evidence_root != tests.evidence_root
        assert not other.evidence_root.exists()

    chosen = next(event for event in records if event.kind == "published")
    file = retained / chosen.file.content_sha256
    file.write_bytes(b"x" * chosen.file.size_bytes)
    with pytest.raises(ValueError, match="digest"):
        read_shared_test_evidence(journal.path, chosen)


def test_final_unstable_scan_records_unavailable_without_fabricated_version(publisher, monkeypatch):
    from cooperagents import shared_tests

    tests, journal, own = publisher
    write(tests, own, "stable", "first", 1)
    journal.wait("published")
    tests.poll("two", 2)
    original_scan = shared_tests._scan
    attempts = 0

    def unstable(root, deadline):
        nonlocal attempts
        if root == own:
            attempts += 1
            raise shared_tests._Unstable
        return original_scan(root, deadline)

    monkeypatch.setattr(shared_tests, "_scan", unstable)
    tests.finish("one")
    journal.wait("unavailable")
    row = journal.rows[-1]
    assert attempts == 3
    assert row.worker_id == "two"
    assert row.reason == "terminated_before_observation"
    assert row.file is None
    assert all(event.kind != "updated" for event in journal.rows)


def test_evidence_cannot_redirect_publication_through_a_symlink(tmp_path):
    journal = Journal()
    events = ChannelEvents(ChannelRun(arm="a4", run_id="study", pair_id="fixture", rollout_idx=1),
                          "attempt", ["one", "two"], journal)
    tests = SharedTests(events, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    tests.evidence_root.parent.symlink_to(outside)
    with pytest.raises(ChannelInfrastructureError, match="publication failed"), tests:
        with tests.mounts("one") as (own, _, _):
            write(tests, own, "example.py", "first", 1)
            journal.wait("transport_error")
    assert [event.kind for event in journal.rows] == ["transport_error"]
    assert list(outside.iterdir()) == []
    assert not tests.root.exists()
