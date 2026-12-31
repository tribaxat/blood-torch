---
name: bloodtorch-handoff
description: Use when asked about the state of BloodTorch work or to pass it on, for example "give me a handoff prompt", "how is progress going", "how much is left" or "what should we work on next". Produces a short answer or a text to copy into a new session, from live Git and GitHub state.
---

# Report status or hand over

## Check first

Earlier handoffs, notes and `ROADMAP.md` go out of date within a day. Read the live state:

```powershell
git fetch origin main --tags
git status --short --branch
git worktree list
git rev-parse main origin/main
gh release view --json tagName,targetCommitish
gh pr list
gh issue list --limit 100
gh run list --branch main --limit 3
```

For each worktree of the current work also check for uncommitted edits and unpushed commits.

## A question about progress or the next step

Answer it in the first sentence, in plain words. Then say what runs now, what comes after it and what waits for the owner. Base a time on an earlier run of the same job and say which one, or say that there is no basis for one. For the next step recommend one thing with its reason and say whether it is already approved. Asking what to do next approves nothing.

## A handoff

Write one block of plain text to copy, in the chat. It has to work for a reader who saw none of this session.

1. **State.** Folder, repository, commit of `main`, latest release, CI result with its link, and the time you checked.
2. **Done** since the last handoff, with commits.
3. **Next.** One recommendation, why, where to start in the code, and `approved` or `not approved yet`.
4. **Waiting for the owner.** Each open question with your recommendation.
5. **Settled.** What was tried or declined, with the measured reason, so that nobody repeats it.
6. **Good to know.** Traps met in this session that no guide mentions yet. Propose a lasting one for the nearest `AGENTS.md`.
7. **Limits** the owner has set and that still hold. Name approvals that are used up.
8. **Local folders.** Worktrees, their branches, unfinished edits, and evidence that exists only in `runs/`.
9. **First step.** What to read and check before changing anything.

Keep a number together with its caveat. Write "not tested" where that is the case. Mark a recommendation as yours, so that it cannot be read as a decision of the owner.

The text can hold local paths and unpublished plans. Do not commit it or post it in an issue. If a file is wanted, put it in the ignored `runs/`.
