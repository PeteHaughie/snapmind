# Paper Watchdog

Watches for new transformer-inference papers, triages them, and — when enabled —
implements the single most feasible one as a tested draft PR.

The watchdog is two layers:

1. **Deterministic watcher** (`tools/paper_watchdog/`) — fetches sources, dedupes
   by canonical arXiv ID, applies a weighted relevance prefilter, enforces run
   caps and locking, probes hardware, and keeps a SQLite ledger. It never calls
   an LLM and never edits code.
2. **Watchdog agent** (`.opencode/agents/paper-watchdog.md` + `RUNBOOK.md`) —
   reads abstracts/full texts, applies the feasibility gate, records decisions,
   and in `implement` mode implements/tests at most one paper in an isolated
   worktree and opens a draft PR.

## Current setup

| Setting | Value |
|---|---|
| Automation | `snapmind-paper-watchdog` (`aut_298a4bbdd001U4SuEe0DQTf4HB`) |
| Schedule | Mon/Wed/Fri 08:00 `Europe/Berlin` |
| First due | 2026-12-23 08:00 CET (check `automation.list` for the current next run) |
| Mode | `shadow` — triage only, no code changes, no branches, no PRs |
| Sources | arXiv API (cs.CL, cs.LG + search terms) and HF Daily Papers |
| Scope | all SnapMind plugin points; new extension points need an ADR |
| Caps | 20 candidates triaged, 2 full texts, 1 implementation, 2 repair attempts, 60 min, 180 min lock TTL |

The automation lives in the OpenCode service, not in git. Check it with
`automation.list` / pause it with `automation.pause` (id above). It only runs
while the OpenCode background service is available; missed slots move to the
next scheduled slot, and per-source watermarks with 12h overlap pick up the gap
on the next successful poll.

## Run manually

From the repository root:

```bash
# Show ledger counts, active run, watermarks, recent runs
uv run python -m tools.paper_watchdog status

# Fetch, prefilter, and open a run (prints JSON with candidates)
uv run python -m tools.paper_watchdog poll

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
| `implemented` | Branch/draft PR created (PR optional only if push failed) |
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
2. Keep the same automation (its prompt says the watcher's reported mode
   controls behavior) or pause/re-create it.
3. Watch the first few PRs closely. The agent works only in
   `../SnapMind-watchdog-<slug>` worktrees on `watchdog/<slug>` branches, opens
   **draft** PRs, and is configured/runbook-instructed never to merge or push to
   `main`.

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

Runbook rules and the agent prompt are in `docs/watchdog/RUNBOOK.md` and
`.opencode/agents/paper-watchdog.md`.

## Files

- `tools/paper_watchdog/` — watcher package, config, and tests
- `docs/watchdog/RUNBOOK.md` — agent procedure (source of truth)
- `.opencode/agents/paper-watchdog.md` — agent profile and hard permission denies
- `.watchdog/` — local ledger, lock, and digests (gitignored)

## Tests

```bash
uv run pytest tools/paper_watchdog/tests -q
```

Tests use fake source payloads and never touch the network. A live dry run is a
normal `poll` against a temporary `--state-dir`, followed by `finish`.
