# Shepherd Mini-SWE Cooperative Benchmark: Run Report

Status: In progress (367 / 652 pairs complete as of 2026-11-24).

Style: per CLAUDE.md style guide (standard terminology, neutral headers, no
metaphors, no colloquialisms, no anthropomorphism).

---

## 1. Experimental Setup

### Motivation

The Shepherd Docker harness previously used opencode (a Bun-based HTTP server
running inside the container) as the worker agent. Under heavy context load,
opencode reached ~22 GB RSS and crashed, causing silent failures. The decision
was to replace opencode with mini-swe and hold it constant across solo and
cooperative conditions, so that the comparison measures the effect of
coordination only.

### Infrastructure

| Component | Value |
|-----------|-------|
| Instance | AWS EC2 p5.48xlarge (8× H100 80 GB), ap-northeast-1 |
| Model | Qwen3.8-27B (served via vLLM v0.19.0) |
| vLLM configuration | TP=8, `--max-model-len 262144`, `--max-num-seqs 16`, `--enable-prefix-caching`, `--network host` |
| Agent | mini-swe (vendored at `cooperagents/src/cooperagents/vendor/mini_swe/`) |
| Harness | Shepherd Docker backend (`shepherd-experiments/exp/live-intervention/`) |
| Benchmark subset | CooperBench `all.json` — 652 pairs across 30 tasks |
| Concurrency | 8 task-pairs in parallel (16 agent instances simultaneously) |
| Step limit | 100 steps per agent (mini-swe default) |

### Architecture

mini-swe runs on the host as a Python step loop. Each `execute(action)` call
issues `docker exec` into the Shepherd-managed container. The LitellmModel
calls vLLM at `localhost:8000` from the host. No installation or background
server is required inside the container.

The supervisor (meta-agent) uses `meta-llm` mode: it monitors both agents'
tool-call event streams and fires steer/redirect/revert interventions via
litellm at the same vLLM endpoint.

---

## 2. Per-Agent Timeout Issue

### Description

The initial per-agent timeout was 1200 s. With 16 concurrent agents all
issuing LLM requests to a single vLLM instance, per-step latency increased due
to request queuing. At 100 steps per agent, the 1200 s limit was reached before
completion on a substantial fraction of features.

The timeout was increased to 3600 s. At this setting, throughput degraded
because concurrency slots were held for the full 3600 s by stuck agents before
being released.

### Observation

All 203 timed-out features produced zero output: `patch_length = 0` and
`files_modified = []` in every case. No agent that timed out had modified any
file. This indicates the agent did not reach the implementation phase before the
timeout.

### Current configuration

Per-agent timeout is set to 1800 s for the continuation run (293 remaining
pairs). The outer task timeout is 3600 s. No new timeout errors have appeared
in the continuation run as of the latest check.

---

## 3. go_chi_task Issue

### Description

`go_chi_task` was originally excluded from the benchmark (`SKIP_REPOS`) because
its Docker image uses Alpine Linux, which does not include `bash`. The
mini-swe bridge calls commands as `bash -lc <cmd>`. On Alpine, this call fails
or hangs.

`go_chi_task` was re-added to the run when the SKIP_REPOS set was cleared. This
resulted in 25 timeout errors across `go_chi_task` pairs, all with zero output.

### Status

`go_chi_task` will be re-added to SKIP_REPOS. Its 25 pairs will be excluded
from the final evaluation.

---

## 4. Results (Partial — 367 / 652 pairs)

### Summary

| Metric | Value |
|--------|-------|
| Pairs completed | 367 / 652 |
| Features completed (done) | 528 |
| Features with errors | 206 |
| Feature error rate | 28.1% |
| Non-empty patches (of completed features) | 520 / 528 (98.5%) |
| Timeout errors | 203 |
| LiteLLM hard-cap errors (240 s single call) | 2 |
| Other errors | 1 |

### Per-Repo Breakdown

| Repo | Features done | Timeouts |
|------|--------------|----------|
| dottxt_ai_outlines_task | 40 | 2 |
| dspy_task | 77 | 33 |
| go_chi_task | 8 | 25 |
| llama_index_task | 10 | 0 |
| openai_tiktoken_task | 76 | 14 |
| pallets_click_task | 68 | 32 |
| pallets_jinja_task | 114 | 54 |
| pillow_task | 28 | 6 |
| react_hook_form_task | 44 | 6 |
| samuelcolvin_dirty_equals_task | 59 | 13 |
| typst_task | 4 | 20 |

Repos with the highest timeout rates: `pallets_jinja_task` (54 timeouts),
`dspy_task` (33), `pallets_click_task` (32), `go_chi_task` (25),
`typst_task` (20). All timed-out features produced zero output, suggesting
the agent did not proceed past the initial exploration phase on these tasks.

### Patch quality

Of the 528 features that completed without error, 520 (98.5%) produced a
non-empty patch. The remaining 8 completed with `status = done` but an empty
diff.

---

## 5. Open Items

- Complete the remaining 293 pairs (continuation run, `--log-name miniswe-coop-all-t3600`).
- Re-add `go_chi_task` to `SKIP_REPOS` and exclude its pairs from evaluation.
- Investigate the cause of zero-output timeouts in `pallets_jinja_task`,
  `dspy_task`, and `typst_task` — spot-check Docker images for environment
  issues that cause the agent's first bash commands to hang.
- Run `run_eval_docker` to grade completed patches and produce pass-rate results.
- Compare coop pass-rate against solo baseline (same mini-swe agent, single-agent mode).
