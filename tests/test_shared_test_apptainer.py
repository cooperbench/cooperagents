"""Real, offline isolation check using a locally prepared Coop-style SIF."""

import json
import os
import shlex
import shutil
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import pytest

from cooperagents.channel_runtime import ChannelEvents, ChannelRun
from cooperagents.channels import ChannelEvent
from cooperagents.env.apptainer import ApptainerEnv
from cooperagents.shared_tests import SharedTests, read_shared_test_evidence
from cooperagents.trajectory import Trajectory, open_events


def test_two_apptainer_workers_share_only_published_revisions(tmp_path):
    if sys.platform != "linux" or shutil.which("apptainer") is None or not os.getenv("COOPER_SHARED_TEST_SIF"):
        pytest.skip("Requires Linux Apptainer and COOPER_SHARED_TEST_SIF")
    image = Path(os.environ["COOPER_SHARED_TEST_SIF"]).resolve(strict=True)
    journal = Trajectory(tmp_path / "isolation.jsonl")
    key = ChannelRun(arm="a4", run_id="local-offline", pair_id="fixture", rollout_idx=1)
    workers = ("agent1", "agent2")

    with ExitStack() as scope:
        scope.callback(journal.close)
        envs = {}
        git_root = tmp_path / "git-share"
        for worker in workers:
            env = envs[worker] = ApptainerEnv(str(image), scratch=str(tmp_path), shared=str(git_root))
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
            "mv /shared-tests/agent1 /shared-tests/agent2/renamed", "touch /shared-tests/new",
        ):
            assert execute("agent2", attempt).exit_code != 0
        assert bash("agent2", f"cat {peer_file}") == code.strip()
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
    with open_events(journal.path) as stream:
        records = [
            ChannelEvent.from_dict(row["data"]) for row in map(json.loads, stream)
            if row["event"] == "channel_event" and row["data"]["kind"] in {"published", "updated"}
        ]
    assert [read_shared_test_evidence(journal.path, record) for record in records] == [
        code.encode(), (code + "# revision two").encode(),
    ]
