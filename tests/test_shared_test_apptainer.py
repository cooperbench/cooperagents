"""Real, offline isolation check using a locally prepared Coop-style SIF."""

import json
import os
import shlex
import shutil
import socket
import sys
import threading
import time
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from cooperagents import shared_tests
from cooperagents.channel_runtime import ChannelEvents, ChannelRun
from cooperagents.channels import ChannelEvent
from cooperagents.env.apptainer import ApptainerEnv
from cooperagents.shared_tests import SharedTests, read_shared_test_evidence
from cooperagents.trajectory import Trajectory, open_events


@pytest.fixture
def apptainer_sif():
    if sys.platform != "linux" or shutil.which("apptainer") is None or not os.getenv("COOPER_SHARED_TEST_SIF"):
        pytest.skip("Requires Linux Apptainer and COOPER_SHARED_TEST_SIF")
    return Path(os.environ["COOPER_SHARED_TEST_SIF"]).resolve(strict=True)


def _channel_events(path):
    with open_events(path) as stream:
        return [ChannelEvent.from_dict(row["data"]) for row in map(json.loads, stream) if row["event"] == "channel_event"]


def _publication(event):
    file = event.file
    assert file is not None
    return event.kind, event.worker_id, event.peer_id, file.path, file.revision, file.content_sha256, file.size_bytes


def _expected_publication(kind, worker, peer, path, revision, body):
    return kind, worker, peer, path, revision, sha256(body).hexdigest(), len(body)


def test_two_apptainer_workers_share_only_published_revisions(tmp_path, apptainer_sif):
    journal = Trajectory(tmp_path / "isolation.jsonl")
    key = ChannelRun(arm="a4", run_id="local-offline", pair_id="fixture", rollout_idx=1)
    workers = ("agent1", "agent2")

    with ExitStack() as scope:
        scope.callback(journal.close)
        envs = {}
        git_root = tmp_path / "git-share"
        for worker in workers:
            env = envs[worker] = ApptainerEnv(str(apptainer_sif), scratch=str(tmp_path), shared=str(git_root))
            scope.callback(env.cleanup)
            assert env.execute("test ! -e /shared-tests").exit_code == 0
        assert {env.execute("id -u").stdout.strip() for env in envs.values()} == {str(os.getuid())}
        with pytest.raises(ValueError, match="overlaps"):
            envs["agent1"].prepare_shared_tests(workers, git_root / "exposed-staging")
        tests = SharedTests(ChannelEvents(key, "first-attempt", list(workers), journal), tmp_path)
        scope.callback(tests.close)
        tests.prepare(envs)

        def execute(worker, command, *, timeout=60):
            return tests.execute(envs[worker], worker, command, timeout=timeout)

        def bash(worker, command):
            result = execute(worker, command)
            assert result.exit_code == 0, result.stdout
            return result.stdout.strip()

        peer_file = "/shared-tests/agent1/test_fixture.py"
        code = "import unittest\nclass TestFixture(unittest.TestCase):\n    def test_answer(self):\n        self.assertEqual(2+2, 4)\n"
        tests.begin("agent1", 1)
        bash("agent1", f"printf %s {shlex.quote(code)} > {peer_file}")
        assert bash("agent2", f"test ! -e {peer_file} && test ! -e {shlex.quote(str(tests.root))}") == ""
        tests.complete("agent1")

        def await_revision(number):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                with tests.mounts("agent2") as (_, _, files):
                    if files.get("test_fixture.py") and files["test_fixture.py"].revision == number:
                        return
                time.sleep(0.02)
            pytest.fail(f"Shared-test revision {number} was never published")

        await_revision(1)
        assert len(tests.poll("agent2", 1)[1]) == 1
        bash("agent2", f"test ! -e {shlex.quote(str(tests.evidence_root.parent))}")
        bash("agent2", "PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s /shared-tests/agent1 -p test_fixture.py")
        for attempt in (
            f"echo forbidden >> {peer_file}", f"chmod u+w {peer_file}", f"rm {peer_file}",
            "touch /shared-tests/new",
        ):
            assert execute("agent2", attempt).exit_code != 0
        # GNU mv can copy across mountpoints before failing to unlink the
        # read-only source. os.rename exercises only the rename operation.
        rename_check = """
import errno
import os

source = "/shared-tests/agent1"
destination = "/shared-tests/agent2/renamed"
assert os.path.isdir(source) and not os.path.lexists(destination)
try:
    os.rename(source, destination)
except OSError as exc:
    assert exc.errno in {errno.EBUSY, errno.EXDEV, errno.EROFS, errno.EACCES, errno.EPERM}, exc
else:
    raise AssertionError("peer mountpoint rename succeeded")
assert os.path.isdir(source) and not os.path.lexists(destination)
"""
        bash("agent2", f"python3 -c {shlex.quote(rename_check)}")
        unchanged = execute("agent2", f"cat {peer_file}")
        assert unchanged.exit_code == 0
        assert unchanged.stdout == code
        bash("agent2", "test -w /shared-tests/agent2 && test ! -e /shared-tests/agent2/test_fixture.py")

        tests.begin("agent1", 2)
        bash("agent1", f"printf %s {shlex.quote(code + '# revision two')} > {peer_file}")
        assert bash("agent2", f"cat {peer_file}") == code.strip()
        tests.finish("agent1")
        envs["agent1"].finish_shared_tests(workers)
        await_revision(2)
        assert len(tests.poll("agent2", 2)[1]) == 1
        assert bash("agent2", f"cat {peer_file}").endswith("# revision two")
        tests.finish("agent2")
        envs["agent2"].finish_shared_tests(workers)
        for env in envs.values():
            assert env.execute("test ! -e /shared-tests").exit_code == 0
            assert not env.git_diff().strip()

        with pytest.raises(KeyboardInterrupt), ExitStack() as cancelled:
            second = SharedTests(ChannelEvents(key, "second-attempt", list(workers), journal), tmp_path)
            cancelled.callback(second.close)
            second.prepare(envs)
            for env in envs.values():
                cancelled.callback(env.finish_shared_tests, workers)
            result = second.execute(envs["agent2"], "agent2", f"test ! -e {peer_file}", timeout=10)
            assert result.exit_code == 0
            result = second.execute(envs["agent2"], "agent2", "sleep 30", timeout=1)
            assert result.exit_code == 124
            raise KeyboardInterrupt
        assert not second.root.exists()
    assert not tests.root.exists()
    records = [event for event in _channel_events(journal.path) if event.kind in {"published", "updated"}]
    bodies = [code.encode(), (code + "# revision two").encode()]
    assert [_publication(event) for event in records] == [
        _expected_publication("published", "agent1", "agent2", "test_fixture.py", 1, bodies[0]),
        _expected_publication("updated", "agent1", "agent2", "test_fixture.py", 2, bodies[1]),
    ]
    assert [read_shared_test_evidence(journal.path, record) for record in records] == bodies


def test_apptainer_completion_and_scoring_inputs_with_and_without_early_exit(tmp_path, apptainer_sif, monkeypatch):
    """Exercise real worker submission and patch export with scripted decisions."""
    import litellm

    from cooperagents.eval.cooperbench import write_run_outputs
    from cooperagents.harness import UnifiedHarness
    from cooperagents.types import Assignment, TeamSpec
    from cooperagents.vendor.mini_swe.models.litellm_model import LitellmModel

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected network access or model call")

    monkeypatch.setattr(litellm, "completion", unexpected)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(socket.socket, "connect", unexpected)

    workers = ("agent1", "agent2")
    submit = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    example = b"assert 2 + 2 == 4\n"
    peer_path = "/shared-tests/agent1/test_early_example.py"
    copied_path = "/shared-tests/agent2/test_copied_example.py"
    files = {worker: f"channel_qualification_{worker}.txt" for worker in workers}
    list_shared_tests = "ls -A /shared-tests/agent1 && ls -A /shared-tests/agent2"

    def run(case_dir, *, early):
        case_dir.mkdir()
        author_detached = threading.Event()
        published = threading.Event()
        finished = {}
        gate_calls = []
        envs = {}
        commands = {
            "agent1": [
                f"printf '%s\\n' agent1 > {files['agent1']}",
                f"printf %s {shlex.quote(example.decode())} > {peer_path} && {submit}" if early else submit,
            ],
            "agent2": [
                f"cp {peer_path} {copied_path}" if early else list_shared_tests,
                f"cmp {peer_path} {copied_path} && printf '%s\\n' agent2 > {files['agent2']}"
                if early else f"printf '%s\\n' agent2 > {files['agent2']}",
                submit,
            ],
        }
        queued = {worker: iter(script) for worker, script in commands.items()}

        class CompletionJournal(Trajectory):
            def emit(self, actor, event, **data):
                seq = super().emit(actor, event, **data)
                if event == "channel_event" and data["kind"] == "published" and actor == "agent1":
                    published.set()
                return seq

        def query(model, messages, **kwargs):
            task = messages[1]["content"]
            actor = next(worker for worker in workers if f"Qualification task for {worker}." in task)
            if early and actor == "agent2":
                assert author_detached.wait(60), "The first worker did not finish"
                assert published.wait(60), "The final scan did not publish the first worker's example"
            action = {"tool_name": "bash", "tool_call_id": f"{actor}-bash", "command": next(queued[actor])}
            return model.format_message(role="assistant", content="", extra={"actions": [action]})

        original_scan = shared_tests._scan
        original_finish = SharedTests.finish_worker

        def scan(root, deadline):
            if early and root.name == "own-agent1" and (root / "test_early_example.py").exists():
                # Delay the real scan until detach so the example is pending
                # at exit. All publication and sandbox operations remain real.
                assert author_detached.wait(60), "The author did not detach"
                deadline = time.monotonic() + 2
            return original_scan(root, deadline)

        def finish(tests, worker, env):
            detached = original_finish(tests, worker, env)
            finished[worker] = (detached, tests.root, not (env.root / "fs/shared-tests").exists())
            if worker == "agent1":
                author_detached.set()
            return detached

        def gate(env):
            # Scoring and completion commands use the ordinary unmounted env.
            command = f"test ! -e {peer_path} && test ! -e {copied_path} && git diff --check"
            result = env.execute(command)
            assert result.exit_code == 0, result.stdout
            gate_calls.append(env.root)
            return None

        def factory(actor):
            env = ApptainerEnv(str(apptainer_sif), scratch=str(case_dir), shared=str(git_root))
            envs[actor] = env
            return env

        journal = CompletionJournal(case_dir / "trajectory.jsonl")
        spec = TeamSpec(
            run_id=case_dir.name, repo="qualification", task_id=1, features=[1, 2],
            assignments=[
                Assignment(agent_id=actor, task=f"Qualification task for {actor}.", feature_id=index)
                for index, actor in enumerate(workers, start=1)
            ],
            worker="mini_swe", shared_workspace=True, seed_prior=False, coop_tools=True, git_share=True,
            deterministic_coordinator=True, completion_gate=gate,
        )
        try:
            with monkeypatch.context() as case, TemporaryDirectory(prefix="git-share-", dir=case_dir) as share:
                git_root = Path(share)
                case.setattr(LitellmModel, "query", query)
                case.setattr(shared_tests, "_scan", scan)
                case.setattr(SharedTests, "finish_worker", finish)
                result = UnifiedHarness(trajectory=journal, step_limit=5, persist_worker_patches=True).run(
                    spec, env_factory=factory,
                    channels=ChannelRun(arm="a4", run_id="local-offline", pair_id="qualification-1-f1_f2", rollout_idx=1),
                )
        finally:
            journal.close()

        assert {actor: seed.status for actor, seed in result.seeds.items()} == dict.fromkeys(workers, "submitted")
        assert sorted(gate_calls) == sorted(envs[worker].root for worker in workers)
        assert set(finished) == set(workers)
        assert all(detached and absent and not root.exists() for detached, root, absent in finished.values())
        assert all(not env.root.exists() for env in envs.values())
        assert not git_root.exists()
        assert set(envs) == {*workers, "merge"}
        assert result.integrated.status == "submitted"
        patches = result.metrics["raw_worker_patches"]
        for worker, file in files.items():
            assert f"diff --git a/{file} b/{file}" in patches[worker]
            assert f"diff --git a/{file} b/{file}" in result.integrated.patch
        logs = write_run_outputs(result, run_name=case_dir.name, logs_dir=case_dir)
        scoring = {name: (logs / name).read_bytes() for name in ("agent1.patch", "agent2.patch", "integrated.patch")}
        assert scoring == {
            "agent1.patch": result.integrated.patch.encode(), "agent2.patch": b"", "integrated.patch": result.integrated.patch.encode(),
        }

        with open_events(journal.path) as stream:
            rows = list(map(json.loads, stream))
        for actor, script in commands.items():
            observations = [row["data"] for row in rows if row["actor"] == actor and row["event"] == "environment_output"]
            assert [item["action"]["command"] for item in observations] == script
            assert all(item["output"]["returncode"] == 0 for item in observations)
            if not early and actor == "agent2":
                assert observations[0]["output"]["output"] == ""

        events = [event for event in _channel_events(journal.path) if event.channel == "shared_tests"]
        if early:
            publications = [event for event in events if event.kind in {"published", "updated"}]
            assert [_publication(event) for event in publications] == [
                _expected_publication("published", "agent1", "agent2", "test_early_example.py", 1, example),
                _expected_publication("published", "agent2", "agent1", "test_copied_example.py", 1, example),
            ]
            assert [read_shared_test_evidence(journal.path, event) for event in publications] == [example, example]
            copied, = [event for event in events if event.kind == "copied"]
            assert (copied.worker_id, copied.peer_id, copied.file) == ("agent2", "agent1", publications[0].file)
            delivered, = [event for event in events if event.kind == "delivered"]
            assert (delivered.worker_id, delivered.peer_id, delivered.file) == ("agent2", "agent1", publications[0].file)
            assert any(event.kind == "decision" and event.related_event_id == delivered.event_id for event in events)
            late, = [event for event in events if event.kind == "unavailable"]
            assert (late.worker_id, late.peer_id, late.reason, late.file) == ("agent1", "agent2", "late_publication", publications[1].file)
            author_end, = [row["seq"] for row in rows if row["actor"] == "agent1" and row["event"] == "agent_end"]
            author_publication, = [
                row["seq"] for row in rows if row["event"] == "channel_event" and row["data"]["event_id"] == publications[0].event_id
            ]
            peer_copy, = [
                row["seq"] for row in rows
                if row["actor"] == "agent2" and row["event"] == "environment_output" and row["data"]["action"]["command"].startswith("cp ")
            ]
            assert author_end < author_publication < peer_copy
        else:
            assert events == []
            assert not (journal.path.parent / "shared-test-evidence-v1").exists()
        return patches, scoring

    assert run(tmp_path / "early", early=True) == run(tmp_path / "no-tests", early=False)
