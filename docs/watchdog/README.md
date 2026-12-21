# Paper Watchdog

Watches for new transformer-inference papers, triages them, and — when enabled —
implements the single most feasible one as a tested ready-for-review PR, then
follows review feedback hourly until all issues are closed.

The watchdog is three layers:

1. **Deterministic watcher** (`tools/paper_watchdog/`) — fetches sources, dedupes
   by canonical arXiv ID, applies a weighted relevance prefilter, enforces run
   caps and locking, probes hardware, and keeps a SQLite ledger. It never calls
   an LLM and never edits code.
2. **Loop dispatcher** (`dispatch-loop` + `loop-verify` / `loop-postrun` hooks)
   — polls, and when a run has candidates starts a bounded OpenCode Loop job in
   a dedicated persistent session pinned to the watchdog agent and model.
3. **Watchdog agent** (`.opencode/agents/paper-watchdog.md` + `RUNBOOK.md`) —
   reads abstracts/full texts, applies the feasibility gate, records decisions,
   and in `implement` mode implements/tests at most one paper in an isolated
   worktree and opens a ready-for-review PR. The hourly review follow-up then
   addresses reviewer/Copilot feedback until issues are closed.

## Current setup

| Setting | Value |
|---|---|
| Automation | `snapmind-paper-watchdog` (`aut_298a4bbdd001U4SuEe0DQTf4HB`) — paper discovery/implementation |
| Schedule | Mon/Wed/Fri 08:00 `Europe/Berlin` |
| First due | 2026-12-23 08:00 CET (check `automation.list` for the current next run) |
| Dispatch | Shell action runs `dispatch-loop`; starts an OpenCode Loop job only if candidates exist |
| Mode | `implement` — one feasible paper per run becomes a ready-for-review PR |
| Loop session | Dedicated persistent session titled `SnapMind paper watchdog loop` |
| Loop agent / model | `paper-watchdog` / `opencode/deepseek-v4.1-flash` (variant `default`) |
| Loop bounds | 12 turns, 90 min runtime, plus host stop-file verification |
| Review automation | `snapmind-watchdog-pr-reviews` (`aut_29950182f001Cq07BOVLHNPydN`) — hourly `dispatch-reviews` check for open `watchdog/*` PRs |
| Review session | Dedicated persistent session titled `SnapMind watchdog PR reviews` |
| Review policy | Copilot review requested when available; fixes start after a 60 min delay; repeats hourly until issues are closed/approved or marked `needs_human` after 12 passes |
| Sources | arXiv API (cs.CL, cs.LG + search terms) and HF Daily Papers |
| Scope | all SnapMind plugin points; new extension points need an ADR |
| Caps | 20 candidates triaged, 2 full texts, 1 implementation, 2 repair attempts, 60 min, 180 min lock TTL |

The automation lives in the OpenCode service, not in git. Check it with
`automation.list` / pause it with `automation.pause` (id above). It only runs
while the OpenCode background service is available; missed slots move to the
next scheduled slot, and per-source watermarks with 12h overlap pick up the gap
on the next successful poll. The loop requires the `@bybrawe/opencode-loop`
plugin already configured in the global OpenCode config.

## How the loop works

1. At the scheduled slot the automation runs
   `uv run python -m tools.paper_watchdog dispatch-loop`.
2. `dispatch-loop` runs `poll`. If no candidates (or all sources fail), the run
   is already closed and **no loop job or model turn is started**.
3. If a run is active, it writes per-run `.watchdog/loops/<run_id>/PROMPT.md`
   and `PROGRESS.md`, ensures the persistent loop session exists, and sends the
   `/loop` command to it through the local OpenCode API with:
   - `--stop-file .watchdog/loops/<run_id>/DONE` (host-owned)
   - `--verify ... loop-verify --run <run_id>`
   - `--postrun ... loop-postrun --run <run_id>`
   - `--max-runs 8 --max-runtime 60m`, `--prompt-file ...`, `--progress-file ...`
   - `--ask-never --no-overlap`
4. The agent works one turn at a time in the same session. When a turn ends
   before the assignment is complete, the ledger run is still active:
   `loop-verify` exits non-zero (so Loop continues with a failure note) and
   `loop-postrun` does not create `DONE`, so Loop sends a continuation turn.
5. As soon as the agent calls `finish` (or `finish --failed`), `loop-verify`
   passes and `loop-postrun` creates `DONE`. Loop sees the stop file on the next
   scheduling check and pauses the job. Nothing loops after the assignment is
   closed, and the per-job `max-runs` / `max-runtime` bounds stop a stuck run.
6. The next scheduled dispatch clears old jobs in the dedicated session and
   replaces them with the new run's job.

The plugin's session state lives under `.opencode/opencode-loop/` and is
gitignored; loop prompts, progress checklists, and `DONE` markers are under
`.watchdog/loops/` (also gitignored).

## PR review follow-up

Watchdog PRs are opened **ready for review** (never as drafts) and have Copilot
code review requested when available. An hourly automation
(`snapmind-watchdog-pr-reviews`, cron `15 * * * *` `Europe/Berlin`) runs
`dispatch-reviews`:

1. It checks open `watchdog/*` PRs. A PR is eligible for review feedback once
   `review.delay_minutes` (default 60) has elapsed since it was opened or since
   the previous review-fix pass finished.
2. If there is no review on the current head yet, it requests Copilot review
   (if available) and waits.
3. When there are unresolved review threads, changes requested, or failing
   checks, it starts a bounded OpenCode Loop **review-fix pass** in the
   dedicated `SnapMind watchdog PR reviews` session. The prompt lists every open
   thread with its id, path, author, comment, and URL.
4. The agent fixes each finding in the PR's existing worktree, runs the gates,
   pushes to the same `watchdog/<slug>` branch, replies to and resolves every
   thread, re-requests Copilot review if available, and closes the pass with
   `review-pass-complete`.
5. Host hooks `review-verify` / `review-postrun` stop the pass loop when the
   pass closes. The next hourly check looks again after the delay; it keeps
   going until the PR is approved or has no unresolved issues on the current
   head, or marks it `needs_human` after `review.max_fix_rounds` passes or a
   blocked pass. A human always merges.

Review state lives in `.watchdog/state.sqlite` (`pr_reviews`, `review_passes`),
per-pass prompts/progress/stop markers under `.watchdog/reviews/<pr>/<pass>/`,
and the latest summary in `.watchdog/latest-review-digest.md`.

## Run manually

From the repository root:

```bash
# Show ledger counts, active run, watermarks, recent runs
uv run python -m tools.paper_watchdog status

# Fetch, prefilter, and open a run (prints JSON with candidates)
uv run python -m tools.paper_watchdog poll

# Scheduled entry point: poll, and if candidates exist start an OpenCode Loop job
uv run python -m tools.paper_watchdog dispatch-loop

# Loop host hooks (run by the plugin as verify/postrun commands)
uv run python -m tools.paper_watchdog loop-verify --run <run-id>
uv run python -m tools.paper_watchdog loop-postrun --run <run-id>

# Hourly review follow-up (also run by the review automation)
uv run python -m tools.paper_watchdog dispatch-reviews
uv run python -m tools.paper_watchdog dispatch-reviews --pr 1 --force   # manual immediate pass
uv run python -m tools.paper_watchdog review-verify --pr 1 --pass <pass-id>
uv run python -m tools.paper_watchdog review-postrun --pr 1 --pass <pass-id>
uv run python -m tools.paper_watchdog review-pass-complete --pr 1 --pass <pass-id> --outcome fixed --note "..."
uv run python -m tools.paper_watchdog review-request-copilot --pr 1
uv run python -m tools.paper_watchdog review-thread-reply --thread-id <id> --body "Fixed in <commit>: ..."

# Record triage decisions
uv run python -m tools.paper_watchdog decide <arxiv-id> --status proposed --reason implement-now --note "..."
uv run python -m tools.paper_watchdog decide <arxiv-id> --status rejected --reason out-of-scope --note "..."
uv run python -m tools.paper_watchdog decide <arxiv-id> --status deferred --reason needs-training --note "..."

# Implement mode only
uv run python -m tools.paper_watchdog claim <arxiv-id> --note "chosen because ..."
uv run python -m tools.paper_watchdog complete <arxiv-id> --status implemented --reason implement-now \
  --branch watchdog/<slug> --pr-url <url> --note "tests pass"
uv run python -m tools.paper_watchdog complete <arxiv-id> --status blocked --reason test-failed --note "..."

# Always close an active run (releases the lock and writes the digest)
uv run python -m tools.paper_watchdog finish --note "..."

# Manual backfill of an older paper / re-queue a rejected, deferred, or blocked paper
uv run python -m tools.paper_watchdog add 2405.04434
uv run python -m tools.paper_watchdog reopen 2612.30841 --note "revisit with MPS benchmark"
```

Output is JSON. The human-readable digest is at `.watchdog/latest-digest.md`
(per-run copies in `.watchdog/digests/<run-id>.md`).

## Ledger statuses

| Status | Meaning |
|---|---|
| `ingested` | Seen, not yet prefiltered (transient) |
| `screened_out` | Failed the deterministic prefilter (reason stored) |
| `queued` | Passed prefilter, waiting for triage; re-offered up to the run cap |
| `proposed` | Triage passed with `implement-now`; waiting for an implementation slot |
| `in_progress` | Claimed in an `implement`-mode run |
| `implemented` | Branch/ready-for-review PR created (PR optional only if push failed) |
| `blocked` | Attempted but a gate failed or was abandoned |
| `deferred` | Feasible but blocked for now (training, hardware, detail, value) |
| `rejected` | Out of scope, duplicate, low value, etc.; terminal unless reopened |
| `accepted` | Merged by a human (not set automatically) |

Candidates are ordered `proposed` first, then by relevance score, then recency.
`screened_out` papers stay in the ledger so the same id is never re-triaged.

## Enabling implementation (Phase 3)

Commit the watchdog tooling to `main` first: implementation worktrees are
created from `main`, so they need `docs/watchdog/RUNBOOK.md` and
`tools/paper_watchdog/` present for the test gate.

After reviewing a few shadow-mode runs:

1. Edit `tools/paper_watchdog/config.json`: set `"mode": "implement"`.
2. Keep the same automation; the dispatcher reads the mode from config and the
   generated prompt switches to implementation rules.
3. Watch the first few PRs closely. The agent works only in
   `../SnapMind-watchdog-<slug>` worktrees on `watchdog/<slug>` branches, opens
   **ready-for-review** PRs, requests Copilot review when available, and is
   configured/runbook-instructed never to merge or push to `main`. The hourly
   review check handles feedback until issues are closed.

To return to triage-only, set `"mode": "shadow"` again.

## Feasibility gate

"Feasible" means implementable and correctness-verifiable on the probed machine
(Apple M2 Pro, 32 GB, MPS; no CUDA), not reproducing headline benchmarks.

- **Implement now:** pure PyTorch CPU/MPS, maps to a plugin point, correctness
  testable on tiny deterministic configs; at most a small auxiliary module that
  trains in minutes to a couple of hours.
- **Defer:** needs learned weights/training or real-model quality evaluation at
  scale to mean anything, or hardware/data not present.
- **Reject:** Triton/CUDA/C++ kernels, multi-GPU, pretraining/fine-tuning
  recipes, serving-only work, surveys, duplicates.

Exact rules and the per-stage output format are in `RUNBOOK.md`.

## Tuning

All settings live in `tools/paper_watchdog/config.json`:

- `sources` — enable/disable `arxiv` and `hf_daily`.
- `arxiv.categories`, `arxiv.search_terms`, `arxiv.max_results` — discovery
  breadth (the API query is broad; the prefilter ranks and filters).
- `prefilter.weighted_keywords`, `min_score`, `title_bonus_multiplier` —
  deterministic scoring. Keywords are whole-token matches with optional plural
  (so `rope` doesn't match `Europe`).
- `prefilter.exclude_keywords` — title/abstract words that drop a paper
  immediately (surveys, tutorials, etc.).
- `caps` — candidates/full texts/implementations/repair attempts/minutes/lock
  TTL. Raising `candidates_per_run` triages more per run; raising
  `full_texts_per_run` spends more reading time.
- `review` — `enabled`, `delay_minutes` (default 60), `copilot` (request Copilot
  when available), `max_fix_rounds` (default 12, then `needs_human`),
  `session_title`, `job_name`, `max_runs`, `max_runtime_minutes`.
  The review session uses the agent/model from `loop`.
- `loop` — `enabled`, `agent`, `model` (`provider_id`, `model_id`, optional
  `variant`), `session_title`, `job_name`, `max_runs`, `max_runtime_minutes`.
  Change `model` to pin a different model for loop turns; the dedicated session
  is recreated automatically when the configured model changes. Keep
  `max_runtime_minutes` below `caps.lock_ttl_minutes` so a stuck run is
  recoverable at the next poll.

Runbook rules and the agent prompt are in `docs/watchdog/RUNBOOK.md` and
`.opencode/agents/paper-watchdog.md`.

## Files

- `tools/paper_watchdog/` — watcher package, loop dispatcher, OpenCode API client, config, and tests
- `docs/watchdog/RUNBOOK.md` — agent procedure (source of truth)
- `.opencode/agents/paper-watchdog.md` — agent profile (`mode: all`) and hard permission denies
- `.watchdog/` — local ledger, lock, loop prompts/progress/stop markers, and digests (gitignored)
- `.opencode/opencode-loop/` — OpenCode Loop runtime state (gitignored)

## Tests

```bash
uv run pytest tools/paper_watchdog/tests -q
```

Tests use fake source payloads and never touch the network. A live dry run is a
normal `poll` against a temporary `--state-dir`, followed by `finish`.
