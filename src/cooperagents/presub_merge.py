"""Last-finisher pre-submission merge coordination."""

from __future__ import annotations

import threading

from cooperagents import verification


class PairSubmissionState:
    def __init__(self, workers, *, js_build=False, trace=None):
        self.workers = set(workers)
        self.js_build = js_build
        self.trace = trace
        self.lock = threading.Lock()
        self.done = set()
        self.owner = None
        self.pre_merge = {}
        self.pre_merge_sha = {}
        self.merge_ok = False
        self.terminal_conflict = False
        self.heads = {}
        self.attempts = {}

    def published(self, aid, sha):
        with self.lock:
            self.heads[aid] = sha
            self.done.add(aid)
            if self.trace:
                self.trace(aid, "worker_published", aid=aid, sha=sha)

    def gate(self, aid):
        return PresubMergeGate(self, aid)

    def attempt(self, aid, env, forced, postcheck=None):
        with self.lock:
            attempt = self.attempts.get(aid, 0) + 1
            self.attempts[aid] = attempt
            last = self.workers - {aid} <= self.done
            merge = "skipped"
            markers = False
            error = None
            if last:
                if self.owner is None:
                    self.owner = aid
                    self.pre_merge[aid] = env.git_diff()
                    snapshot = env.execute(
                        'C=$(git stash create) || exit 1; if [ -z "$C" ]; then C=$(git rev-parse HEAD) || exit 1; fi; printf "%s\n" "$C"',
                        timeout=60,
                    )
                    if snapshot.exit_code or not snapshot.stdout.strip():
                        raise RuntimeError("pre-merge snapshot failed")
                    self.pre_merge_sha[aid] = snapshot.stdout.strip()
                if self.owner != aid:
                    raise RuntimeError("more than one merge owner")
                if forced:
                    out = env.execute(verification._MERGE, timeout=300).stdout
                    merge = "ok" if "MERGED_OK" in out else "conflict"
                else:
                    error = verification.validate(env, merged=True, build_artifact=None, js_build=self.js_build)
                    merge = "conflict" if error and error.startswith("Before finishing you must MERGE") else "ok"
                scan = env.execute("grep -rl '^<<<<<<< ' --exclude-dir=.git .", timeout=60)
                if scan.exit_code not in (0, 1):
                    raise RuntimeError("Conflict marker scan failed")
                markers = scan.exit_code == 0
                if markers:
                    merge = "conflict"
                    if not forced and error is None:
                        error = "TEAMMATE_MERGE_CONFLICT: remove conflict markers and submit again."
                if forced and (merge == "conflict" or markers):
                    self.terminal_conflict = True
                self.merge_ok = merge == "ok" and not markers and (forced or error is None)
            elif not forced:
                error = verification.validate(env, merged=False, build_artifact=None, js_build=self.js_build)
            if not forced and postcheck is not None:
                error = postcheck(env, error)
                if last and error is not None:
                    self.merge_ok = False
            if self.trace:
                self.trace(
                    aid,
                    "gate_attempt",
                    attempt=attempt,
                    last=last,
                    owner=self.owner,
                    merge=merge,
                    peer_heads=dict(self.heads),
                    markers=markers,
                    accepted=forced or error is None,
                    forced=forced,
                )
            return error


class PresubMergeGate:
    """Worker-bound gate with a v1-only forced submission hook."""

    def __init__(self, state, aid):
        self.state = state
        self.aid = aid
        self.postcheck = None

    def __call__(self, env):
        return self.state.attempt(self.aid, env, False, self.postcheck)

    def with_postcheck(self, callback):
        self.postcheck = callback
        return self

    def forced(self, env):
        return self.state.attempt(self.aid, env, True)
