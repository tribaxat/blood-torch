# AI setup record

AI setup playbook v4 · 28 December 2026 · base `7da686b` · [approved plan](ai-setup-plan.md)

## Parts in use

Owner of every part: tribaxat.

| File | Reason |
| --- | --- |
| [AGENTS.md](../AGENTS.md) | Shared commands, limits and traps |
| [gpu](../gpu/AGENTS.md) | CUDA has its own build, reference checks and hardware needs |
| [runtime](../runtime/AGENTS.md) | Two backends share one protocol and its replay guarantees |
| [verify](../verify/AGENTS.md) | Many scripts with different hardware needs and CI coverage |
| [benchmarks](../benchmarks/AGENTS.md) | Recorded evidence must not be rewritten |
| [Project profile](stack.md) and [index](README.md) | One place for facts and navigation |

## Decisions

Guidance is written in `AGENTS.md` only. The owner left out `CLAUDE.md`, role agents, hooks, secrets setup and evaluations. The repository has no Claude hooks or custom Git hooks. Its only automation is the [CPU workflow](../.github/workflows/cpu.yml).

## Results

Tested on Windows 11 with Blood 0.0.25.

| Check | Result |
| --- | --- |
| `build.ps1` before the change, verdict cache disabled | 24 of 24 tests passed, example ran |
| Documented command for matching tests, in a fresh shell | Passed |

The pull request lists the checks run on the final commit.

## Not verified

- Which guides a fresh Claude Code session loads, in the root and in each subdirectory. Installed version: 2.1.358.
- Whether a session in `runs/wt-issue-*` loads the root guide twice.
- Any other agent.
- The CUDA commands in the guides. They were copied from existing documentation and scripts and were not run for this change.
- Independent review of the complete change.

## Review again when

A build script, checkpoint format or CI step changes, a client upgrade changes how guides load, or an agent repeats a mistake that a guide should prevent.
