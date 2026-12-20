"""Test publication and lifecycle separately from the Apptainer mount boundary."""

import os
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
from cooperagents.shared_tests import SharedTests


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
            env.prepare_shared_tests(("one", "two"), directory / "private")
    assert not (env.root / "fs/shared-tests").exists()
