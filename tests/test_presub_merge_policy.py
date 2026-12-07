from types import SimpleNamespace

import pytest

from cooperagents import verification
from cooperagents.presub_merge import PairSubmissionState
from test_bench_budget import compare as compare


class Env:
    def __init__(self, *, markers=False, merge_ok=True):
        self.markers = markers
        self.merge_ok = merge_ok
        self.commands = []

    def git_diff(self):
        return "own-only patch"

    def execute(self, command, timeout=60):
        self.commands.append(command)
        if command.startswith("C=$(git stash create)"):
            return SimpleNamespace(stdout="a" * 40, exit_code=0)
        if command == verification._MERGE:
            return SimpleNamespace(stdout="MERGED_OK" if self.merge_ok else "TEAMMATE_MERGE_CONFLICT", exit_code=0)
        if command.startswith("grep -rl"):
            return SimpleNamespace(stdout="file" if self.markers else "", exit_code=0 if self.markers else 1)
        raise AssertionError(command)


def test_only_last_worker_merges_and_pre_merge_is_saved(monkeypatch):
    calls = []

    def validate(env, *, merged, **_kwargs):
        calls.append(merged)
        return None

    monkeypatch.setattr(verification, "validate", validate)
    state = PairSubmissionState(["a", "b"])
    a, b = Env(), Env()
    assert state.gate("a")(a) is None
    assert calls == [False]
    state.published("a", "a" * 40)
    assert state.gate("b")(b) is None
    assert calls == [False, True]
    assert state.owner == "b"
    assert state.pre_merge == {"b": "own-only patch"}
    assert state.merge_ok


def test_forced_last_runs_merge_and_rejects_markers():
    state = PairSubmissionState(["a", "b"])
    state.published("a", "a" * 40)
    env = Env(markers=True)
    state.gate("b").forced(env)
    assert env.commands.count(verification._MERGE) == 1
    assert state.owner == "b"
    assert state.terminal_conflict
    assert not state.merge_ok


def test_conflict_round_trip_keeps_owner(monkeypatch):
    responses = iter(["Before finishing you must MERGE: TEAMMATE_MERGE_CONFLICT", None])
    monkeypatch.setattr(verification, "validate", lambda *args, **kwargs: next(responses))
    state = PairSubmissionState(["a", "b"])
    state.published("a", "a" * 40)
    env = Env()
    gate = state.gate("b")
    assert "TEAMMATE_MERGE_CONFLICT" in gate(env)
    assert gate(env) is None
    assert state.owner == "b"
    assert state.merge_ok
    assert state.pre_merge == {"b": "own-only patch"}


@pytest.mark.parametrize("case", ["success", "terminal_conflict", "fallback"])
def test_harness_selects_last_tree_and_preserves_independent_patches(monkeypatch, case):
    import threading
    from functools import partial

    import cooperagents.harness as harness_module
    from cooperagents.bus.memory import InMemoryBus
    from cooperagents.types import AgentResult, Assignment, TeamSpec
    from cooperagents.workers import mini_swe_worker

    published = threading.Event()
    events = []

    class Trace:
        def emit(self, actor, event, **data):
            events.append((actor, event, data))
            if event == "worker_published" and actor == "a":
                published.set()

    class HarnessEnv(Env):
        def __init__(self, aid):
            super().__init__()
            self.aid = aid
            self.merged = False

        def execute(self, command, timeout=60):
            if command.startswith("C=$(git stash create)"):
                return SimpleNamespace(stdout="a" * 40, exit_code=0)
            if command == verification._MERGE:
                return SimpleNamespace(stdout="TEAMMATE_MERGE_CONFLICT", exit_code=0)
            if command.startswith("grep -rl"):
                return SimpleNamespace(stdout="", exit_code=0 if case == "terminal_conflict" else 1)
            return SimpleNamespace(stdout="", exit_code=0)

        def git_diff(self):
            content = self.aid + (" merged" if self.merged else "")
            return f"diff --git a/{self.aid} b/{self.aid}\n--- a/{self.aid}\n+++ b/{self.aid}\n@@ -0,0 +1 @@\n+{content}\n"

        def cleanup(self):
            pass

    class Sync:
        def __init__(self, envs, **kwargs):
            pass

        def run(self):
            pass

        def finish(self, thread):
            thread.join()

        def publish_now(self, aid):
            return "a" * 40

    def validate(env, *, merged, **kwargs):
        env.merged = merged
        return None

    def worker(env, *, agent_id, role, feature_id, completion_gate, **kwargs):
        if agent_id == "b":
            assert published.wait(5)
        if agent_id == "b" and case == "fallback":
            return AgentResult(agent_id, role, "limit", feature_id=feature_id)
        if agent_id == "b" and case == "terminal_conflict":
            completion_gate.forced(env)
        else:
            assert completion_gate(env) is None
        return AgentResult(agent_id, role, "submitted", feature_id=feature_id)

    monkeypatch.setattr(harness_module, "_GitShareSync", Sync)
    monkeypatch.setattr(verification, "validate", validate)
    monkeypatch.setattr(mini_swe_worker, "run_mini_swe_agent", worker)
    fallback_patches = []

    def threeway(env, patches):
        fallback_patches.extend(patches)
        return False, ""

    monkeypatch.setattr(harness_module, "_threeway_merge", threeway)

    def forbidden(_patches):
        raise AssertionError("v1 must never select")

    spec = TeamSpec(
        "r",
        "fixture",
        1,
        [1, 2],
        assignments=[Assignment("a", "task a", feature_id=1), Assignment("b", "task b", feature_id=2)],
        shared_workspace=True,
        worker="mini_swe",
        coop_tools=True,
        seed_prior=False,
        git_share=True,
        completion_gate=partial(validate, merged=True),
        select_integration=forbidden,
        presub_merge_policy="v1",
    )
    result = harness_module.UnifiedHarness(bus=InMemoryBus("r"), trajectory=Trace()).run(spec, env_factory=HarnessEnv)
    expected = {"success": "last_merged", "terminal_conflict": "terminal_conflict", "fallback": "fallback_threeway"}
    assert result.metrics["merged_state"]["integration_mode"] == expected[case]
    if case == "success":
        assert result.metrics["merged_state"]["owner"] == "b"
        assert "+b merged" in result.integrated.patch
        assert "+b merged" not in result.metrics["raw_worker_patches"]["b"]
    elif case == "terminal_conflict":
        assert result.integrated.status == "merge_unresolved"
        assert result.integrated.patch == ""
    else:
        assert len(fallback_patches) == 2
        assert "+b merged" not in fallback_patches[1]
    assert [e[0] for e in events if e[1] == "worker_published"] == ["a", "b"]


def test_forced_accept_after_build_rejections_still_merges(monkeypatch):
    from cooperagents.vendor.mini_swe.exceptions import Submitted
    from cooperagents.workers.mini_swe_worker import MiniSweEnvAdapter

    state = PairSubmissionState(["a", "b"])
    env = Env()
    monkeypatch.setattr(verification, "validate", lambda *args, **kwargs: "build failed")
    adapter = MiniSweEnvAdapter(env, completion_gate=state.gate("b"))
    for _ in range(3):
        output = {"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "returncode": 0}
        adapter._check_finished(output)
        assert output["returncode"] == 1
    state.published("a", "a" * 40)
    with pytest.raises(Submitted):
        adapter._check_finished({"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "returncode": 0})
    assert env.commands.count(verification._MERGE) == 1
    assert state.merge_ok


def test_capture_refuses_v1():
    from cooperagents.repair import validate_capture_spec
    from cooperagents.types import TeamSpec

    spec = TeamSpec("r", "fixture", 1, [1, 2], presub_merge_policy="v1")
    with pytest.raises(ValueError):
        validate_capture_spec(spec)


def test_terminal_conflict_is_scored_as_failure(compare, tmp_path):
    import json

    item = SimpleNamespace(repo="fixture", task_id=1, features=[1, 2])
    directory = compare._pair_dir(tmp_path / "run", "team", item)
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(json.dumps({"metrics": {"merged_state": {"integration_mode": "terminal_conflict"}}}))
    (directory / "eval.json").write_text(json.dumps({"both_passed": True}))
    assert compare.read_eval(tmp_path, "run", "team", item) == (False, 0)


def test_final_publication_includes_untracked_files(tmp_path):
    from cooperagents.env.local import LocalEnv
    from cooperagents.git_snapshots import GitShareSync

    env = LocalEnv.fresh(workdir=str(tmp_path))
    try:
        remote = tmp_path / "shared.git"
        assert env.execute(f"git init -q --bare {remote}").exit_code == 0
        assert env.execute(f"git remote add shared {remote}").exit_code == 0
        env.write_file("final.txt", "finished work\n")
        sha = GitShareSync({"a": env}).publish_now("a")
        assert len(sha) == 40
        result = env.execute("git fetch -q shared a && git show FETCH_HEAD:final.txt")
        assert result.stdout == "finished work\n"
    finally:
        env.cleanup()


def test_simultaneous_nonlast_submissions_do_not_elect_owner(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    calls = []
    barrier = Barrier(2)

    def validate(env, *, merged, **kwargs):
        calls.append(merged)
        return None

    monkeypatch.setattr(verification, "validate", validate)
    state = PairSubmissionState(["a", "b"])

    def submit(aid):
        barrier.wait(timeout=5)
        return state.gate(aid)(Env())

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(submit, ["a", "b"])) == [None, None]
    assert calls == [False, False]
    assert state.owner is None
    state.published("a", "a" * 40)
    assert state.gate("b")(Env()) is None
    assert state.owner == "b"
    assert calls == [False, False, True]


def test_v0_forced_accept_preserves_gate_bypass():
    from cooperagents.types import TeamSpec
    from cooperagents.vendor.mini_swe.exceptions import Submitted
    from cooperagents.workers.mini_swe_worker import MiniSweEnvAdapter

    assert TeamSpec("r", "fixture", 1, [1, 2]).presub_merge_policy == "v0"
    calls = []

    class LegacyGate:
        def __call__(self, env):
            calls.append(env)
            return "build failed"

        def forced(self, env):
            raise AssertionError("v0 must not call a custom forced hook")

    adapter = MiniSweEnvAdapter(Env(), completion_gate=LegacyGate())
    for _ in range(3):
        output = {"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "returncode": 0}
        adapter._check_finished(output)
        assert output["returncode"] == 1
    with pytest.raises(Submitted):
        adapter._check_finished({"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "returncode": 0})
    assert len(calls) == 3


def test_v0_scoring_ignores_unreadable_result(compare, tmp_path):
    import json

    item = SimpleNamespace(repo="fixture", task_id=1, features=[1, 2])
    directory = compare._pair_dir(tmp_path / "run", "team", item)
    directory.mkdir(parents=True)
    (directory / "result.json").write_text("not json")
    (directory / "eval.json").write_text(json.dumps({"both_passed": True, "feature1": {"passed": True}}))
    assert compare.read_eval(tmp_path, "run", "team", item) == (True, 1)
