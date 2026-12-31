---
name: bloodtorch-work-branch
description: Use to start, finish, merge or clean up a BloodTorch change, for example "start issue 107", "push it and open a pull request", "merge it once CI is green" or "remove the worktree and branch". Covers the branch and worktree with the shared toolchain, checks, CI on the exact commit, a safe merge to main and removal without damage to the toolchain.
---

# Take a change from branch to main

The [root guide](../../../AGENTS.md) decides what needs the owner's request. A yes covers the change it names, once. Green CI is not a yes to merge, and a yes to merge is not a yes to close the issue.

## Start

Look at `git status --short` and `git worktree list` first. Leave files and worktrees of other work alone. From the main checkout:

```powershell
git fetch origin main
git worktree add --no-track runs/wt-topic -b work/topic origin/main
New-Item -ItemType Junction -Path runs/wt-topic/.tools -Target "$PWD/.tools"
```

The junction shares the pinned toolchain. Run `bootstrap.ps1` in the worktree instead when the change concerns the toolchain itself.

## Build and check

1. Run one build at a time in a worktree. Two builds there stop each other with `source was superseded by a newer owner`. Give parallel work its own worktrees, and do changes to the same file one after the other.
2. Pick the checks from the [verification guide](../../../verify/AGENTS.md). Apply the [documentation skill](../bloodtorch-docs/SKILL.md) and the matching review.
3. Commit named paths, then run `verify/candidate.ps1`. It tests the committed `HEAD`, so a run before the commit says nothing about the change.

## Push and wait for CI

```powershell
git push -u origin work/topic
gh run list --commit (git rev-parse HEAD) --json databaseId,event,status,conclusion
gh run watch <id> --exit-status
```

A result counts for that commit only. CI has no GPU, so name the CUDA and Vulkan checks that ran locally and those that did not run.

## Merge when asked

1. Fetch again. If `main` has moved, merge `origin/main` into the branch instead of rewriting pushed commits. In guides, the README and the changelog keep the facts of both sides. Then repeat the affected checks and wait for CI on the new commit. Test names and helpers share one namespace, so two branches that pass alone can still fail together.
2. Without a pull request, run `git merge --ff-only work/topic` in the main checkout and push `main`. With one, run `gh pr merge <number> --merge --match-head-commit <sha>` with the commit that CI tested.
3. Bring the local `main` up to date with `git pull --ff-only`. Compare `git rev-parse main origin/main` with that commit. After a merge commit compare the files with `git diff <sha> main`.

## Clean up when asked

Remove only the worktree of this change, after `git fetch origin main` and `git merge-base --is-ancestor work/topic origin/main` succeed. Move measurements that are not recorded elsewhere from its `runs/` to the main one. Remove the junction first, so that nothing can reach the shared toolchain through it. Scratch copies inside the worktree can hold another one.

```powershell
if ((Get-Item runs/wt-topic/.tools -Force).LinkType -ne 'Junction') { throw 'Not a junction' }
cmd /c rmdir runs\wt-topic\.tools
git worktree remove runs/wt-topic
git branch -d work/topic
git push origin --delete work/topic
Test-Path .tools/bin/blood.exe
```

A `.tools` made by `bootstrap.ps1` is a real folder and goes with the worktree. If `git worktree remove` refuses, find out what is left there before using `--force`. Links to the deleted branch break, so point those in the pull request to `main`.

Report the commit, each check with its result, the CI run, what was not tested, and what stays open, such as the issue or the branch.
