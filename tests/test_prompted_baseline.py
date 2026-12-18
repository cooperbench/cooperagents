"""Offline checks of the versioned Coop-official prompt and Git sharing."""

import base64
import gzip
import hashlib
import importlib.util
import json
import os
import platform
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
from jinja2 import Template

from cooperagents import harness, verification
from cooperagents.env import apptainer
from cooperagents.env.base import ExecResult
from cooperagents.env.local import LocalEnv
from cooperagents.env.runtime import task_environment
from cooperagents.prompted_baselines import COOP_GITSHARE_SELFCOORD_V1, SELF_COORD_V1, SELF_COORD_V1_SHA256, render_selfcoord_v1
from cooperagents.types import Assignment, TeamSpec
from cooperagents.workers import mini_swe_worker


def load_bench():
    path = Path(__file__).parents[1] / "scripts/bench_compare.py"
    spec = importlib.util.spec_from_file_location("bench_prompted_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE = COOP_GITSHARE_SELFCOORD_V1
APPROVED_SHA = "39165a456dc75826ad4b2630d46bdd82a036aeff73155b906145b44a29be874a"
HISTORICAL_PAIR_START = {
    "run_id": "1234abcd",
    "repo": "demo",
    "task_id": 1,
    "features": [1, 2],
    "coordinator": False,
    "coordinator_notebook": False,
    "coordination_variant": "auto-prompt",
    "coordination_mode": "direct",
    "coordinator_implementation_enabled": True,
    "planning_step_limit": 200,
    "planning_time_limit_s": 600,
    "worker_reminder_interval": 10,
}


def incompatible_flags():
    allowed = {
        "help",
        "pairs",
        "log_dir",
        "step_limit",
        "agent_time_limit",
        "concurrency",
        "record_trajectory",
        "persist_worker_patches",
        "team_name",
        "team_only",
        "max_agents",
        "no_seed",
        "coop_tools",
        "git_share",
        "prompted_baseline",
    }
    parser = load_bench()._argument_parser()
    for action in parser._actions:
        if action.dest in allowed:
            continue
        flag = action.option_strings[0]
        if action.nargs == 0:
            yield (flag,)
            continue
        if action.choices:
            value = next(option for option in action.choices if option != action.default)
        elif action.type in (int, float):
            value = "1001"
        else:
            value = "non-default"
        yield (flag, value)


@pytest.mark.parametrize("flags", [*incompatible_flags(), ("--max-agents", "3"), ("--max-agents", "1")], ids=lambda flags: flags[0])
def test_cli_rejects_incompatible_flags(monkeypatch, capsys, flags):
    bench = load_bench()
    monkeypatch.setattr(bench, "_load_env", lambda: None)
    monkeypatch.setattr(bench, "load_subset", lambda *a: pytest.fail("must reject before loading pairs"))
    monkeypatch.setattr(sys, "argv", ["bench_compare.py", "--prompted-baseline", BASELINE, *flags])
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code == 2
    assert flags[0] in capsys.readouterr().err


@pytest.mark.parametrize("features", ["1", "1,2,3", "1,1"])
def test_cli_requires_two_distinct_features(monkeypatch, capsys, features):
    bench = load_bench()
    monkeypatch.setattr(bench, "_load_env", lambda: None)
    monkeypatch.setattr(sys, "argv", ["bench_compare.py", "--prompted-baseline", BASELINE, "--pairs", f"demo:1:{features}"])
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code == 2
    assert "two distinct features" in capsys.readouterr().err


def test_approved_template():
    assert hashlib.sha256(SELF_COORD_V1.encode()).hexdigest() == SELF_COORD_V1_SHA256 == APPROVED_SHA
    assert load_bench()._argument_parser().parse_args([]).prompted_baseline == "none"


@pytest.mark.parametrize("output", [b"partial", b"non-utf8-\xff\0", b"/absolute\0", b"../outside\0"])
def test_untracked_path_probe_rejects_unreliable_inventory(output):
    env = SimpleNamespace(execute=lambda *args, **kwargs: ExecResult(base64.b64encode(output).decode(), 0))
    assert harness._untracked_worker_paths(env) is None


@pytest.mark.parametrize(
    ("teammate", "base"),
    [
        ("agent1\n", "a" * 40),
        ("agent1; echo unexpected", "a" * 40),
        ("agent²", "a" * 40),
        ("agent1", "A" * 40),
        ("agent1", "a" * 39),
        ("agent1", "a" * 40 + "\n"),
        ("agent1", None),
    ],
)
def test_template_rejects_invalid_inputs(teammate, base):
    with pytest.raises(ValueError):
        render_selfcoord_v1(teammate=teammate, base=base)


@pytest.fixture
def source(tmp_path):
    env = LocalEnv.fresh(workdir=str(tmp_path))
    env.write_file("tracked.txt", "original tracked\n")
    env.write_file("staged.txt", "original staged\n")
    assert env.execute("git add . && git commit -qm 'feature base'").exit_code == 0
    try:
        yield env
    finally:
        env.cleanup()


def test_untracked_gitlink_path_matches_patch(source):
    command = "git init -q embedded && git -C embedded -c user.name=Test -c user.email=test@example.test commit --allow-empty -qm base"
    assert source.execute(command).exit_code == 0
    assert harness._untracked_worker_paths(source) == ["embedded"]
    assert "diff --git a/embedded b/embedded\nnew file mode 160000\n" in source.git_diff()


@pytest.mark.parametrize("quote_path", ["true", "false"])
def test_git_note_observation_binds_displayed_paths_to_the_snapshot(tmp_path, source, monkeypatch, quote_path):
    peer = LocalEnv.clone(source.repo_path, workdir=str(tmp_path))
    bare = shlex.quote(str(tmp_path / "shared.git"))
    assert source.execute(f"git init -q --bare {bare} && git remote add shared {bare}").exit_code == 0
    assert source.execute(f"git config core.quotePath {quote_path}").exit_code == 0
    shown = ["000 dir/prefix foo.py", "001,comma.py", '002 café\nquote".py', *(f"{n:03}.py" for n in range(3, 8))]
    try:
        for path in [*shown, ".cb_private.py", "008-later.py"]:
            peer.write_file(path, "snapshot content\n")
        assert (
            peer.execute(
                "git add -A && git -c user.name=Test -c user.email=test@example.test commit -qm snapshot && "
                f"git push -q {bare} HEAD:refs/heads/agent1"
            ).exit_code
            == 0
        )
        expected_oid = peer.execute("git rev-parse HEAD").stdout.strip()
        own_oid = source.execute("git rev-parse HEAD").stdout.strip()
        envs = {"agent1": peer, "agent2": source}
        legacy = harness._TeammatePoller("agent2", envs)
        legacy.watch_gitshare()
        old_note = legacy.poll()
        assert "foo.py" not in shown and "foo.py" in old_note and "001,comma.py" in old_note

        original_execute = source.execute

        def execute(command, **kwargs):
            result = original_execute(command, **kwargs)
            if "| head -8" in command:
                # Move the ref after the note query and before the NUL query.
                assert original_execute(f"git update-ref refs/remotes/shared/agent1 {own_oid}").exit_code == 0
            return result

        monkeypatch.setattr(source, "execute", execute)
        evidence = []
        traced = harness._TeammatePoller("agent2", envs)
        traced.watch_gitshare(trace=lambda event, **data: evidence.append((event, data)))
        assert traced.poll() == old_note
        assert source.execute("git rev-parse shared/agent1").stdout.strip() == own_oid
        assert evidence == [("peer_git_observed", {"peer": "agent1", "snapshot_oid": expected_oid, "paths": shown, "note": old_note})]
    finally:
        peer.cleanup()


@pytest.mark.parametrize("failure", ["ambiguous-ref", "failed-path-query", "truncated-path-list", "unmatched-path"])
def test_legacy_git_note_survives_unavailable_evidence(failure):
    head, snapshot = "a" * 40, "b" * 40

    def execute(command, **kwargs):
        if command.startswith("git fetch"):
            return ExecResult("", 0)
        if command.startswith("git rev-parse"):
            warning = "warning: ambiguous ref\n" if failure == "ambiguous-ref" else ""
            return ExecResult(f"{warning}{head}\n{snapshot}\n", 0)
        if "| head -8" in command:
            expected_range = "HEAD...shared/agent1" if failure == "ambiguous-ref" else f"{head}...{snapshot}"
            assert expected_range in command
            return ExecResult("prefix foo.py\n", 0)
        assert failure != "ambiguous-ref" and "--name-only -z" in command
        output = b"prefix foo.py" if failure == "truncated-path-list" else b"foo.py\0"
        return ExecResult(base64.b64encode(output).decode(), int(failure == "failed-path-query"))

    poller = harness._TeammatePoller("agent2", {"agent1": SimpleNamespace(), "agent2": SimpleNamespace(execute=execute)})
    poller.watch_gitshare(trace=lambda *args, **kwargs: pytest.fail("unverified paths are not evidence"))
    assert "(changed files: foo.py, prefix)" in poller.poll()


@pytest.mark.parametrize("mode", ["official", "git-share", "prompted", "recovered", "unavailable"])
def test_worker_requests_and_original_git_share(monkeypatch, tmp_path, source, mode):
    prompted = mode in {"prompted", "recovered", "unavailable"}
    sharing = mode != "official"
    original = source.execute("git rev-parse HEAD").stdout.strip()
    bare = tmp_path / "shared.git"
    monkeypatch.setattr(harness, "_GITSHARE", shlex.quote(str(bare)))
    bench = load_bench()
    for key in os.environ:
        if key.startswith("COOPER_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setattr(bench, "_load_env", lambda: None)
    monkeypatch.setattr(bench, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="1234abcd")))
    monkeypatch.setattr(bench, "read_feature", lambda repo, task, fid: f"FEATURE_{fid}")
    evaluations = []
    monkeypatch.setattr(bench, "run_eval", lambda *a, **kw: evaluations.append(a) or subprocess.CompletedProcess(a, 0, "", ""))

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected worker, coordinator, build check, or completion gate")

    monkeypatch.setattr(bench, "run_solo", unexpected)
    monkeypatch.setattr(verification, "validate", unexpected)
    for name in ("_Coordinator", "_tree_health", "_tree_health_behavioral", "_build_contract"):
        monkeypatch.setattr(harness, name, unexpected)
    calls = []
    collection_order = {}

    class BaseViaHead:
        def __init__(self, env):
            self.env = env

        def __getattr__(self, name):
            if name == "_base_commit":
                raise AttributeError(name)
            return getattr(self.env, name)

        def recover_shared_diff(self, agent_id):
            result = self.env.execute(f"git --git-dir={shlex.quote(str(bare))} diff --binary {original} {agent_id}")
            return result.stdout if result.exit_code == 0 else ""

    def environment(image, *, volumes, coordinator_dir):
        env = LocalEnv.clone(source.repo_path, workdir=str(tmp_path))
        calls.append((volumes, coordinator_dir))
        worker = len(calls)
        assert env.execute("git config user.name Test && git config user.email test@example.test").exit_code == 0
        if worker == 1:
            # HEAD can move while the environment still scores from its captured base.
            assert env.execute("git commit --allow-empty -qm 'new head'").exit_code == 0
            assert env.execute("git rev-parse HEAD").stdout.strip() != original
            assert env.execute("echo ignored.txt >> .git/info/exclude").exit_code == 0

        collection_order[worker] = []
        original_execute = env.execute
        original_diff = env.git_diff

        def execute(command, **kwargs):
            if "git ls-files --full-name --others" in command:
                collection_order[worker].append("untracked")
                if worker == 1 and mode == "unavailable":
                    return ExecResult("unavailable", 1)
            return original_execute(command, **kwargs)

        def git_diff():
            collection_order[worker].append("diff")
            return original_diff()

        monkeypatch.setattr(env, "execute", execute)
        monkeypatch.setattr(env, "git_diff", git_diff)
        if worker == 2 and prompted:
            return BaseViaHead(env)
        return env

    monkeypatch.setattr(bench, "task_environment", environment)
    specs = []
    original_run = harness.UnifiedHarness.run

    def observe_run(self, spec, **kwargs):
        specs.append(spec)
        return original_run(self, spec, **kwargs)

    monkeypatch.setattr(harness.UnifiedHarness, "run", observe_run)
    syncs = []
    original_sync = harness._GitShareSync

    def observe_sync(envs, *, observe):
        assert not observe
        sync = original_sync(envs, observe=observe)
        syncs.append(sync)
        return sync

    monkeypatch.setattr(harness, "_GitShareSync", observe_sync)
    snapshot_ready = threading.Event()
    requests = {"agent1": [], "agent2": []}
    finish = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    odd_path = "nested/line\r\nbreak.txt"

    def complete(**kwargs):
        actor = "agent1" if "FEATURE_1" in kwargs["messages"][1]["content"] else "agent2"
        requests[actor].append(kwargs)
        step = len(requests[actor])
        tool = "bash"
        args = {"command": finish}
        if actor == "agent1" and step == 1:
            tool, args = "send_message", {"recipient": "agent2", "content": "I will edit tracked.txt."}
        elif actor == "agent1" and step == 2:
            args = {"command": "echo changed > tracked.txt && echo staged > staged.txt && git add staged.txt && echo new > untracked.txt"}
        elif actor == "agent1" and step == 3:
            if sharing:
                syncs[0].publish_cycle()
            snapshot_ready.set()
            if mode == "recovered":
                args = {
                    "command": (
                        "git restore --source=HEAD --staged --worktree tracked.txt staged.txt && rm untracked.txt && "
                        f"mkdir -p tests && echo scratch > tests/test_untracked.py && {finish}"
                    )
                }
            else:
                args = {
                    "command": (
                        "echo staged after snapshot > staged-new.txt && git add staged-new.txt && echo ignored > ignored.txt && "
                        f"mkdir -p nested && echo odd > {shlex.quote(odd_path)} && cd nested && {finish}"
                    )
                }
        elif actor == "agent2" and step == 1:
            assert snapshot_ready.wait(10)
            args = {"command": "echo staged > second.txt && git add second.txt" if mode == "prompted" else "true"}
        return litellm.ModelResponse(
            choices=[
                {
                    "message": {
                        "role": "assistant",
                        "content": "work",
                        "tool_calls": [
                            {
                                "id": f"{actor}-{step}",
                                "type": "function",
                                "function": {"name": tool, "arguments": json.dumps(args)},
                            }
                        ],
                    }
                }
            ],
            usage={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        )

    monkeypatch.setattr(litellm, "completion", complete)
    flags = ["--prompted-baseline", BASELINE] if prompted else ["--team-only", "--max-agents", "2", "--coop-tools", "--no-seed"]
    if mode in {"git-share", "recovered"}:
        flags += ["--git-share"]
    if mode == "recovered":
        flags += ["--max-agents", "2"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_compare.py",
            "--pairs",
            "demo:1:2,1",
            "--log-dir",
            str(tmp_path),
            "--record-trajectory",
            "--persist-worker-patches",
            *flags,
        ],
    )
    bench.main()
    [spec] = specs
    assert spec.max_agents == 2 and spec.coop_tools and spec.git_share == sharing
    assert not (spec.seed_prior or spec.guard_git or spec.coordinator or spec.repair_integrator or spec.tool_protocol)
    assert spec.completion_gate is None and spec.select_integration is None
    assert spec.prompted_baseline == (BASELINE if prompted else "none")
    assert calls == [(["cbs1234abcd:/cbshared"] if sharing else None, None)] * 3
    assert evaluations == [("cmp-team",)]
    output = tmp_path / "cmp-team/team/demo/1/f1_f2"
    with gzip.open(output / "trajectory.jsonl.gz", "rt") as log:
        events = [json.loads(line) for line in log]
    pair_start = next(event["data"] for event in events if event["event"] == "pair_start")
    assert pair_start == (
        HISTORICAL_PAIR_START | dict(prompted_baseline=BASELINE, prompted_baseline_sha256=APPROVED_SHA, git_share=True)
        if prompted
        else HISTORICAL_PAIR_START
    )
    collected = {event["actor"]: event["data"] for event in events if event["event"] == "worker_patch_collected"}
    assert collection_order[1] == collection_order[2] == (["untracked", "diff"] if prompted else ["diff"])
    assert collection_order[3] == ["diff", "diff"]
    assert collected == (
        {
            "agent1": {
                "source": "shared_branch" if mode == "recovered" else "working_tree",
                "untracked_paths": [odd_path, "untracked.txt"] if mode == "prompted" else None,
            },
            "agent2": {"source": "working_tree", "untracked_paths": []}
            if mode == "prompted"
            else {"source": "empty_working_tree", "untracked_paths": None},
        }
        if prompted
        else {}
    )
    assert {actor: len(rows) for actor, rows in requests.items()} == {"agent1": 3, "agent2": 2}

    config = mini_swe_worker._solo_config()["agent"]
    for fid, peer in ((1, 2), (2, 1)):
        brief = (
            f"FEATURE_{fid}\n\nTEAMMATES: agent{peer} (feature {peer}) are implementing their features RIGHT NOW in parallel "
            "copies of this repo; your diffs will be merged at the end. Coordinate via the "
            "send_message tool (incoming messages appear as [Message from ...]): agree on "
            "shared names/signatures early and avoid editing the same regions."
        )
        if prompted:
            addon = SELF_COORD_V1.replace("@@TEAMMATE@@", f"agent{peer}").replace("@@BASE@@", original)
            assert render_selfcoord_v1(teammate=f"agent{peer}", base=original) == addon
            brief += addon
        first = requests[f"agent{fid}"][0]
        system = config["system_template"] + (mini_swe_worker._GIT_SHARE_SYSTEM if sharing else "")
        assert first["messages"][0]["content"] == Template(system).render()
        assert first["messages"][1]["content"] == Template(config["instance_template"]).render(task=brief, **platform.uname()._asdict())
        bash, message = [tool["function"] for tool in first["tools"]]
        assert (bash["name"], message["name"]) == ("bash", "send_message")
        assert list(message["parameters"]["properties"]) == ["recipient", "content", "wait"]
        assert message["parameters"]["required"] == ["recipient", "content"]

    assert any(message["content"] == "[Message from agent1]: I will edit tracked.txt." for message in requests["agent2"][1]["messages"])
    git_notes = [message["content"] for message in requests["agent2"][1]["messages"] if message["content"].startswith("[git] ")]
    observations = [event for event in events if event["event"] == "peer_git_observed"]
    if prompted:
        [observed] = observations
        [note] = git_notes
        delivery = next(
            event
            for event in events
            if event["event"] == "messages"
            and event["actor"] == "agent2"
            and any(message["content"] == note for message in event["data"]["messages"])
        )
        snapshot_oid = subprocess.check_output(["git", f"--git-dir={bare}", "rev-parse", "agent1"], text=True).strip()
        assert observed["seq"] < delivery["seq"] and observed["actor"] == "agent2"
        assert observed["data"] == {"peer": "agent1", "snapshot_oid": snapshot_oid, "paths": ["staged.txt", "tracked.txt"], "note": note}
    else:
        assert not observations
    patch = (output / "agent1.raw.patch").read_text()
    assert "tracked.txt" in patch and "staged.txt" in patch
    assert ("a/untracked.txt" in patch) == (mode != "recovered")
    assert ("a/staged-new.txt" in patch) == (mode != "recovered")
    assert "ignored.txt" not in patch and "tests/test_untracked.py" not in patch
    if sharing:
        assert len(git_notes) == 1 and "changed files: staged.txt, tracked.txt" in git_notes[0]
        assert "git checkout shared/agent1 -- <file>" in git_notes[0]
        refs = subprocess.check_output(["git", f"--git-dir={bare}", "for-each-ref", "--format=%(refname)"], text=True)
        assert refs.splitlines() == ["refs/heads/agent1", "refs/heads/agent2"]
        names = subprocess.check_output(["git", f"--git-dir={bare}", "diff", "--name-only", original, "agent1"], text=True)
        assert names.splitlines() == ["staged.txt", "tracked.txt"]
    else:
        assert not git_notes and not bare.exists()


def test_historical_apptainer_share_mount_without_containers(monkeypatch, tmp_path, source):
    image = tmp_path / "prepared.sif"
    image.touch()
    manifest = tmp_path / "images.json"
    manifest.write_text(json.dumps({"example": str(image)}))
    scratch = tmp_path / "containers"
    monkeypatch.setenv("COOPER_RUNTIME", "apptainer")
    monkeypatch.setenv("COOPER_IMAGE_MANIFEST", str(manifest))
    monkeypatch.setenv("COOPER_SCRATCH", str(scratch))
    monkeypatch.setattr(apptainer.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0))
    monkeypatch.setattr(apptainer.ApptainerEnv, "execute", lambda *a, **kw: ExecResult(source._base_commit + "\n", 0))
    env = task_environment("example", volumes=["cbs1234abcd:/cbshared"])
    try:
        shared = scratch.resolve() / "shared/cbs1234abcd"
        assert shared.is_dir() and env._checkpoint_mounts == {"/cbshared": shared}
        assert f"{shared}:/cbshared" in env._argv
        assert env._base_commit == source._base_commit
    finally:
        env.cleanup()


@pytest.mark.parametrize(
    ("head", "error", "message"),
    [("b" * 40, 0, "same commit"), ("a" * 40, 1, "Read original worker commit"), ("garbage", 0, "Invalid original commit")],
)
def test_bad_worker_base_stops_before_git_sync_or_inference(head, error, message):
    closed = []

    def execute(command):
        assert command == "git rev-parse HEAD"
        return ExecResult(head + "\n", error)

    environments = {
        "agent1": SimpleNamespace(
            _base_commit="a" * 40, execute=lambda *a: pytest.fail("already have agent1's base"), cleanup=lambda: closed.append("agent1")
        ),
        "agent2": SimpleNamespace(execute=execute, cleanup=lambda: closed.append("agent2")),
    }
    spec = TeamSpec(
        "test",
        "demo",
        1,
        [1, 2],
        assignments=[Assignment("agent1", "one", feature_id=1), Assignment("agent2", "two", feature_id=2)],
        max_agents=2,
        worker="mini_swe",
        shared_workspace=True,
        seed_prior=False,
        coop_tools=True,
        git_share=True,
        prompted_baseline=BASELINE,
    )
    with pytest.raises((ValueError, RuntimeError), match=message):
        harness.UnifiedHarness().run(spec, env_factory=environments.__getitem__)
    assert sorted(closed) == ["agent1", "agent2"]
