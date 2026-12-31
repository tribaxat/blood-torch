# AI setup record

Owner: tribaxat. The 29 December 2026 update builds on `1fa3927`. The owner chose Codex project skills and shared `AGENTS.md` files. The [original setup plan](ai-setup-plan.md) records the earlier scope.

## Parts in use

| File | Reason |
| --- | --- |
| [AGENTS.md](../AGENTS.md) | Shared commands, limits and traps |
| [gpu](../gpu/AGENTS.md) | CUDA has its own build, reference checks and hardware needs |
| [vulkan](../vulkan/AGENTS.md) | Vulkan has its own build, SPIR-V generator and hardware needs |
| [runtime](../runtime/AGENTS.md) | Two backends share one protocol and its replay guarantees |
| [verify](../verify/AGENTS.md) | Many scripts with different hardware needs and CI coverage |
| [benchmarks](../benchmarks/AGENTS.md) | Recorded evidence must not be rewritten |
| [examples](../examples/AGENTS.md) | Workspace builds and independent packages need different checks |
| [Project profile](stack.md) and [index](README.md) | One place for facts and navigation |

## Project skills

Use the skills from the checkout under review. Each skill lives in its own directory under `.agents/skills/` and inherits the [root rules](../AGENTS.md). The skills introduce no new commands or permissions for those directories. The hardware record skill describes the layout that the Vulkan records already share.

Codex finds them there. Claude Code only lists project skills in `.claude/skills/`, so on 30 December 2026 each skill got an entry there with the same name and description that points to the shared file. Edit the instructions only in `.agents/skills/`, and change a name or description in both places.

| Skill | Use it for |
| --- | --- |
| [$bloodtorch-setup-review](../.agents/skills/bloodtorch-setup-review/SKILL.md) | Independent checks of instructions, layout and verification policy against the approved baseline |
| [$bloodtorch-code-review](../.agents/skills/bloodtorch-code-review/SKILL.md) | Independent checks of code, builds and tests against expected behavior and a counterexample |
| [$bloodtorch-docs](../.agents/skills/bloodtorch-docs/SKILL.md) | Every change, page by page from the main README and changelog to the guides, including the reason when a page remains accurate |
| [$bloodtorch-vulkan-kernel](../.agents/skills/bloodtorch-vulkan-kernel/SKILL.md) | A new or changed Vulkan kernel, from a CPU reference and a bound derived before the first run to wrong versions that must fail |
| [$bloodtorch-hardware-record](../.agents/skills/bloodtorch-hardware-record/SKILL.md) | A check on one GPU recorded in `benchmarks/`, or the prompt that has another machine run it |
| [$bloodtorch-failure-triage](../.agents/skills/bloodtorch-failure-triage/SKILL.md) | A failing build, test or check: reproduce, find the commit and cause, and propose a fix before changing code |

Use both reviews for overlapping changes. Record the location, impact and evidence for each finding. The implementer fixes issues and reruns affected checks. No client-specific instruction file, hooks, agent evaluations, CI changes or new dependencies are part of the 29 December update.

## How to verify

1. Follow the root links to the examples guide, its parent and the skills. Follow the [translation example](test-coverage.md#library) to its tests and worker check.
2. In the [compiler environment](stack.md#commands), disable the verdict cache and run `.tools\bin\blood.exe test --list` and `.tools\bin\blood.exe test -k translation`. Check the names and the number executed. Run `build.ps1`, the matching [verification scripts](../verify/AGENTS.md) and `verify/candidate.ps1` on committed HEAD.
3. On 29 December 2026, Codex CLI 0.180.0 listed the three skills and included the root guide once in `codex debug prompt-input` from the checkout root, `examples/gpt`, `runtime/cpu`, `gpu`, `verify` and `benchmarks`. Each nested check included its scoped guide. Check locally after client upgrades. Keep the full prompt private. Automatic selection and other clients remain unverified.
4. On 30 December 2026, a new session of Claude Code 2.1.358 listed the three skills from the checkout root, `runtime`, `gpu` and `verify`. Each session loaded the root guide, and those started in a subdirectory also loaded its scoped guide. Started by name, `bloodtorch-docs` opened the shared file completely. Codex CLI 0.180.0 still listed each skill once from the root and `runtime`. To repeat the check, read `skills` in the first line of `claude -p "ok" --output-format stream-json --verbose`.
5. On 31 December 2026 `bloodtorch-docs` got a new description and a page table, after a pull request reached review without a word about its new backend in the main README. In single trials with Claude Code 2.1.150 it was selected for three of four requests about the README, changelog or docs and for neither of two unrelated questions. A request to update documents after a changed limit was missed once and selected once. Codex CLI 0.180.0 listed all skills there by name only, without descriptions, so in Codex the line in the root guide has to lead to it.
6. On 31 December 2026 three skills were added for the steps that the Vulkan work of #107, #108 and #110 repeated on every GPU: `bloodtorch-vulkan-kernel`, `bloodtorch-hardware-record` and `bloodtorch-failure-triage`. From the checkout root, a new session of Claude Code 2.1.150 listed all six skills in the first line of the command in step 4, and Codex CLI 0.180.0 listed all six in `codex debug prompt-input`. Whether either client selects the new skills on its own was not tried.

## Setup checks, 29 December 2026

On Windows x64 with Blood 0.0.25, the focused translation run executed both tests and the full build passed 206 tests with cached verdicts disabled. Worker replay, adapters, inspection, snapshot writers, local examples, classifier, custom layer and archived baseline checks passed. Independent review caught a PowerShell placeholder and an inaccurate link label. The guide now uses the runnable translation filter and labels the verification guide directly.

## Original setup, 28 December 2026

The sections below describe the initial setup based on `7da686b`.

### Decisions

Guidance is written in `AGENTS.md` only. The owner left out `CLAUDE.md`, role agents, hooks, secrets setup and evaluations. The repository has no Claude hooks or custom Git hooks. Its only automation is the [CPU workflow](../.github/workflows/cpu.yml).

### Results

Tested on Windows 11 with Blood 0.0.25.

| Check | Result |
| --- | --- |
| `build.ps1` before the change, verdict cache disabled | 24 of 24 tests passed, example ran |
| Documented command for matching tests, in a fresh shell | Passed |

The pull request lists the checks run on the final commit.

### Not verified at the time

- Which guides a fresh Claude Code session loads, in the root and in each subdirectory. Installed version: 2.1.358.
- Whether a session in `runs/wt-issue-*` loads the root guide twice.
- Any other agent.
- The CUDA commands in the guides. They were copied from existing documentation and scripts and were not run for this change.
- Independent review of the complete change.

## Review again when

A build script, checkpoint format or CI step changes, a client upgrade changes how guides load, or an agent repeats a mistake that a guide should prevent.
