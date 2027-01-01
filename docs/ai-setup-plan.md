# AI setup plan for BloodTorch (history: the plan of 28 December 2026, not current guidance)

AI setup playbook v4 · 28 December 2026 · base `7da686b` · route **Adopt** (working code, no shared AI setup) · approved by the repository owner before any file was written. Results are in the [setup record](ai-setup.md).

## What was found

- A Blood 0.0.25 library in the root, with `cli/`, `gpu/`, `runtime/`, `verify/`, `benchmarks/` and `examples/`.
- No agent guides, Claude hooks or custom Git hooks. The only automation was the [CPU workflow](../.github/workflows/cpu.yml).
- Three scripts hard-code lists of root modules: `gpu/build.ps1`, `runtime/build.ps1` and `verify/parity.ps1`.
- CI covers CPU only. CUDA checks need a local run.
- `docs/` had no index, and `ladder.md`, `matched.md` and `pilot.md` were not linked from the main guides.

## Decisions

- Shared guidance lives in `AGENTS.md` files. No `CLAUDE.md` and no role agents.
- No hooks, secrets setup or evaluation suite.
- The work ships as one pull request to `main`.

Assumptions: Claude Code on Windows is the only client, `tribaxat` owns the guides, and the untracked `ROADMAP.md` stays out of the change.

## Files

| File | Purpose |
| --- | --- |
| `AGENTS.md` | Commands, working agreements and pointers |
| `gpu/AGENTS.md`, `runtime/AGENTS.md`, `verify/AGENTS.md`, `benchmarks/AGENTS.md` | Rules specific to one directory |
| `docs/stack.md` | Project profile |
| `docs/README.md` | Documentation index |
| `docs/ai-setup.md` | Setup record |
| `CONTRIBUTING.md` | One line pointing to `AGENTS.md` |

## Left out

- Guides in `cli/`, `examples/` and `docs/`: the root rules cover them.
- Skills, permissions, MCP servers, new dependencies and CI changes: outside the agreed scope.
- A combined `check` script: the existing scripts are documented instead.

## Slices

Each slice is one commit and is undone by reverting it.

| Slice | Outcome | Check |
| --- | --- | --- |
| 1 | Plan saved, baseline recorded | `build.ps1` |
| 2 | Project profile and documentation index | Links resolve |
| 3 | Root guide and `CONTRIBUTING.md` pointer | Commands match the scripts, under 100 lines |
| 4 | Four directory guides | Claims match the sources, no duplication of the root |
| 5 | Setup record and pull request | `build.ps1` matches the baseline, CI passes |

## Verification left to a person

Open fresh sessions in the root, in `gpu/` and in a `runs/wt-issue-*` worktree. Ask for a rule unique to each guide and look for duplicate guidance. If native loading fails, report it before adding any other instruction file. Review the complete diff independently.
