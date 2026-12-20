"""Offline checks for treatment binding, worker dispatch and source events."""

import json
import socket

import pytest

from cooperagents.bus.memory import InMemoryBus
from cooperagents.channel_runtime import ChannelEvents, ChannelInfrastructureError, ChannelRun, shared_tests_prompt
from cooperagents.channels import Channel, ChannelEvent, ChannelEventKind, SharedTestFile
from cooperagents.env.local import LocalEnv
from cooperagents.harness import UnifiedHarness
from cooperagents.shared_tests import SharedTests
from cooperagents.trajectory import Trajectory, open_events
from cooperagents.types import Assignment, TeamSpec
from cooperagents.vendor.mini_swe.models.litellm_model import LitellmModel
from cooperagents.workers.mini_swe_worker import BusComm, run_mini_swe_agent

_SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_WORKERS = ("worker1", "worker2")
_HISTORICAL = (
    "\n\nTEAMMATES: worker2 (feature 2) are implementing their features RIGHT NOW in parallel "
    "copies of this repo; your diffs will be merged at the end. Coordinate via the "
    "send_message tool (incoming messages appear as [Message from ...]): agree on "
    "shared names/signatures early and avoid editing the same regions."
)
_CAPABILITY = (
    "\n\nYou can share executable examples of the behavior required by your feature. "
    "Write test files to `/shared-tests/worker1/`. Your teammate's published tests are "
    "available read-only in `/shared-tests/worker2/`. New and updated tests are announced "
    "automatically. You may inspect or run them against your local code. Your teammate's "
    "implementation may still be in progress."
)
_GUIDANCE = {
    "b1": "When coordinating, prefer asking your teammate directly by message first.",
    "b2": "When coordinating, prefer sharing and running behavioral tests first.",
    "b3": "When coordinating, prefer inspecting your teammate's code changes first.",
    "b4": "Inspect your teammate's code and run shared tests first, then message your teammate if questions remain.",
}


def channel_run(arm):
    return ChannelRun(arm=arm, run_id="study", pair_id="fixture-1-f1_f2", rollout_idx=1)


@pytest.mark.parametrize("arm", ["a2", "A1", "a0", None, []])
def test_invalid_channel_selector(arm):
    with pytest.raises(ValueError):
        channel_run(arm)


@pytest.fixture
def episode(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("Unexpected network call")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr("cooperagents.harness._GITSHARE", str(tmp_path / "git-share"))
    seed_env = LocalEnv.fresh(workdir=str(tmp_path))
    # Only the prompt test uses this in-process double. The Linux integration
    # test exercises the actual mount boundary.
    monkeypatch.setattr(SharedTests, "prepare", lambda self, envs: None)
    monkeypatch.setattr(SharedTests, "execute", lambda self, env, worker, cmd, *, timeout, **_: env.execute(cmd, timeout=timeout))
    monkeypatch.setattr(LocalEnv, "finish_shared_tests", lambda self, workers: None, raising=False)

    def run(arm, *, forged=False):
        calls = {worker: [] for worker in _WORKERS}
        gate_calls = []
        bus = InMemoryBus("attempt")
        # Seed a direct and broadcast message independently of model dispatch.
        if forged:
            for worker in _WORKERS:
                bus.register_agent(worker, role="member")
            bus.broadcast(sender="worker1", content="seeded broadcast")
            bus.send(sender="worker2", to="worker1", content="seeded direct")

        def query(self, messages, **kwargs):
            task = messages[1]["content"]
            worker = next(worker for worker in _WORKERS if f"Implement {worker}." in task)
            tools = [tool["function"]["name"] for tool in self._tools]
            calls[worker].append((list(messages), tools))
            command = _SUBMIT
            action = {"tool_name": "bash", "tool_call_id": "action", "command": command}
            if forged and len(calls[worker]) == 1:
                if worker == "worker1":
                    action = {"tool_name": "send_message", "tool_call_id": "action", "recipient": "all", "content": "forged", "wait": True}
                else:
                    action["command"] = 'send_message --wait worker1 "forged"'
            return self.format_message(role="assistant", content="", extra={"actions": [action]})

        monkeypatch.setattr(LitellmModel, "query", query)

        def gate(env):
            gate_calls.append(env.repo_path)
            return None

        spec = TeamSpec(
            run_id="attempt", repo="fixture", task_id=1, features=[1, 2],
            assignments=[Assignment(agent_id=w, task=f"Implement {w}.", feature_id=i) for i, w in enumerate(_WORKERS, 1)],
            worker="mini_swe", shared_workspace=True, seed_prior=False, coop_tools=True, git_share=True,
            deterministic_coordinator=True, completion_gate=gate, tool_protocol=True,
        )
        path = tmp_path / (arm or "default") / "trajectory.jsonl.gz"
        journal = Trajectory(path)
        try:
            result = UnifiedHarness(bus=bus, trajectory=journal, step_limit=4).run(
                spec, env_factory=lambda _: LocalEnv.clone(seed_env.repo_path, workdir=str(tmp_path)),
                channels=channel_run(arm) if arm else None,
            )
        finally:
            journal.close()
        with open_events(path) as stream:
            rows = [json.loads(line) for line in stream]
        assert [seed.status for seed in result.seeds.values()] == ["submitted", "submitted"]
        assert len(set(gate_calls)) == 2
        assert result.metrics["coordinator_events"] == []
        return calls, rows, bus

    return run


@pytest.mark.parametrize("arm", [None, "a1", "a3", "a4", "b1", "b2", "b3", "b4"])
def test_rendered_prompt_and_tools(episode, arm):
    calls, rows, _ = episode(arm)
    messages, tools = calls["worker1"][0]
    system, task = [msg["content"] for msg in messages[:2]]
    assert "[git]" in system
    if arm in ("a1", "a3"):
        assert "send_message" not in system + task
        assert "[Message from" not in system + task
        assert tools == ["bash"]
        assert "your diffs will be merged at the end. Agree on shared names/signatures early" in task
    else:
        assert _HISTORICAL in task
        assert "You also have a second tool: send_message" in system
        assert tools == ["bash", "send_message"]
    if arm and arm != "a1":
        expected = _CAPABILITY + ("\n\n" + _GUIDANCE[arm] if arm in _GUIDANCE else "")
        assert shared_tests_prompt(channel_run(arm).config, *_WORKERS) == expected
        assert task.count(_CAPABILITY) == 1
        assert expected in task
    else:
        assert "/shared-tests" not in system + task
    assert any(row["event"] == "channel_event" for row in rows) is (arm is not None)


def test_message_off_blocks_forged_tools_and_delivery(episode):
    calls, rows, bus = episode("a1", forged=True)
    events = [ChannelEvent.from_dict(row["data"]) for row in rows if row["event"] == "channel_event"]
    peers = [event for event in events if event.channel == Channel.PEER_MESSAGE]
    assert sorted(event.kind for event in peers) == ["rejected", "rejected", "suppressed", "suppressed"]
    assert all(event.kind in (ChannelEventKind.REJECTED, ChannelEventKind.SUPPRESSED) for event in peers)
    assert len(bus.message_log()) == 2
    for turns in calls.values():
        assert len(turns) == 2
        context = str(turns[1][0])
        assert "Peer messaging is disabled." in context
        assert "seeded broadcast" not in context
        assert "seeded direct" not in context


def test_a4_and_b_prompt_diffs_are_only_the_approved_additions(episode):
    baseline, _, _ = episode(None)
    free_choice, _, _ = episode("a4")
    message_first, _, _ = episode("b1")
    for worker, peer in [_WORKERS, _WORKERS[::-1]]:
        base, base_tools = baseline[worker][0]
        a4, a4_tools = free_choice[worker][0]
        b1, b1_tools = message_first[worker][0]
        capability = shared_tests_prompt(channel_run("a4").config, worker, peer)
        assert base[0] == a4[0] == b1[0]
        assert base_tools == a4_tools == b1_tools
        assert a4[1]["content"].replace(capability, "", 1) == base[1]["content"]
        assert b1[1]["content"].replace("\n\n" + _GUIDANCE["b1"], "", 1) == a4[1]["content"]


def test_peer_message_and_shell_source_events_keep_bodies_out(tmp_path):
    path = tmp_path / "source.jsonl"
    journal = Trajectory(path)
    try:
        events = ChannelEvents(channel_run("a4"), "attempt", list(_WORKERS), journal)
        bus = InMemoryBus("attempt")
        author = BusComm(bus, "worker1", channel_events=events)
        peer = BusComm(bus, "worker2", channel_events=events)
        author.send("worker2", "message body")
        assert peer.receive()[0]["content"] == "message body"
        file = SharedTestFile(path="test.py", revision=1, content_sha256="0" * 64, size_bytes=19)
        files = {"test.py": file}
        for index, (command, exit_code) in enumerate([
            ("cat /shared-tests/worker1/test.py", 0),
            ("cp /shared-tests/worker1/test.py ./copy.py", 0),
            ("pytest -q /shared-tests/worker1/test.py", 1),
            ("git diff HEAD...shared/worker1 -- source.py", 0),
            ("git fetch shared worker1", 0),
            ("echo 'cat /shared-tests/worker1/test.py'", 0),
            ("python3 -c 'print(1)' /shared-tests/worker1/test.py", 0),
        ], start=3):
            trace = journal.emit("worker2", "environment_output", command=command)
            events.observe_shell("worker2", command, exit_code, index, trace, files)
    finally:
        journal.close()
    assert "message body" not in path.read_text()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [ChannelEvent.from_dict(row["data"]) for row in records if row["event"] == "channel_event"]
    assert [row.kind for row in rows] == ["sent", "delivered", "inspected", "copied", "executed", "inspected"]
    assert rows[4].file == file
    assert all(row.evidence.kind == "inferred" and row.evidence.ref.startswith("trajectory:") for row in rows[2:])
    assert rows[-1].channel == Channel.GIT


def test_study_requires_trajectory_and_historical_team():
    spec = TeamSpec(run_id="attempt", repo="fixture", task_id=1, features=[1, 2])
    with pytest.raises(ValueError, match="trajectory"):
        UnifiedHarness().run(spec, channels=channel_run("a1"), env_factory=lambda _: pytest.fail("opened an environment"))


def test_worker_refuses_conflicting_adapters_before_model_setup(tmp_path):
    journal = Trajectory(tmp_path / "conflict.jsonl")
    try:
        events = ChannelEvents(channel_run("a1"), "attempt", list(_WORKERS), journal)
        with pytest.raises(ChannelInfrastructureError, match="adapters"):
            run_mini_swe_agent(
                LocalEnv(str(tmp_path), base_commit="HEAD"), task="fixture", agent_id="worker1", role="member",
                model_name="dummy", step_limit=1, cost_limit=0, channel_events=events,
                comm=BusComm(InMemoryBus("attempt"), "worker1"),
            )
    finally:
        journal.close()


def test_cli_rejects_unknown_archive_and_missing_isolation(monkeypatch, capsys):
    from scripts import bench_compare

    monkeypatch.setattr(bench_compare, "_load_env", lambda: None)
    monkeypatch.setenv("COOPER_RUNTIME", "docker")
    for args, expected in [
        (["--channel-arm", "a2"], "archive-only"),
        (["--channel-arm", "unknown"], "canonical"),
        (["--channel-arm", "a1", "--channel-arm", "a4"], "exactly one --channel-arm"),
        (["--channel-run-id", "study"], "require --channel-arm"),
        ([
            "--channel-arm", "a3", "--channel-run-id", "study", "--channel-rollout-idx", "1",
            "--team-only", "--no-seed", "--deterministic-coordinator", "--coop-tools", "--git-share", "--record-trajectory",
        ], "require a local Linux Apptainer runtime"),
    ]:
        monkeypatch.setattr(bench_compare.sys, "argv", ["bench_compare.py", *args])
        with pytest.raises(SystemExit, match="2"):
            bench_compare.main()
        assert expected in capsys.readouterr().err
