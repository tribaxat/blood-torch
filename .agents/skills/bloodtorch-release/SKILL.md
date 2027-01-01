---
name: bloodtorch-release
description: Use to decide on, prepare, publish or check a BloodTorch version, for example "should we do a release with a changelog", "prepare v0.6.3" or "is the release complete". Covers the version files, release notes, checks on the release commit, the tag, the GitHub release and what follows.
---

# Release a version

Preparing, merging, tagging and publishing each need the owner's request. One message can name several of them for one version. Say which ones you take it to cover before you start.

## Decide

List `git log --oneline <last tag>..origin/main` and the Unreleased section of the [changelog](../../../CHANGELOG.md). Use a patch version for fixes and optional additions that need no change in user code. The [milestones](https://github.com/tribaxat/blood-torch/milestones) reserve the minor versions. Say what a user gains and which open issues do not block the release.

## Prepare on a work branch

Follow the [work branch skill](../bloodtorch-work-branch/SKILL.md). One commit changes:

| File | Change |
| --- | --- |
| `package.blood`, `gpu/package.blood`, `vulkan/package.blood`, `WORKER_VERSION` in `runtime/worker.blood` | Version. The candidate check compares only the first two. `verify/worker_handshake.ps1` checks the worker one |
| [verify/candidate.ps1](../../../verify/candidate.ps1) | Expected version |
| [CHANGELOG.md](../../../CHANGELOG.md) | Unreleased becomes the version with its compare link and date |
| `docs/release-<version>.md` | New notes, laid out like [v0.6.2](../../../docs/release-0.6.2.md) |
| [docs/README.md](../../../docs/README.md) | A row for the notes |
| [docs/library.md](../../../docs/library.md) | Tag in the install command and upgrade note |
| [docs/stack.md](../../../docs/stack.md) | Package version and link |
| [README.md](../../../README.md) | Only if a reader would now decide differently |

Search with `git grep -n -F '<old version>'` for the rest and leave historical statements alone. The notes say what to change when upgrading. Name every reply field, default or token ID whose meaning changed, and every file that must be rebuilt, even if old files still load without an error.

## Check the release commit

1. Run the checks for all changes since the last tag, not only for the version commit. Add `verify/candidate.ps1 -Gpu` and the [CUDA checks](../../../gpu/AGENTS.md) if shared or CUDA code changed. CI cannot do that.
2. Have the notes reviewed independently, with each number recomputed from the raw files. This found wording that was too broad in both v0.6.1 and v0.6.2.
3. Look through the outgoing commits for private data, local paths and binaries.
4. Push the branch and wait for CI on this exact commit. A correction makes a new commit, which needs CI again.

## Publish

Stop if `origin/main` has moved or the tag exists locally or on GitHub. Fast-forward `main`, then:

```powershell
git tag -a v<version> <sha> -m 'BloodTorch <version>'
git push origin refs/tags/v<version>
git rev-parse 'v<version>^{commit}'
pwsh -NoProfile -File verify/consumer.ps1 -Revision <sha>
gh release create v<version> --verify-tag --latest --title '<title>' --notes-file <file>
```

Install the tag with the documented `blood pkg add` command in a new project outside the checkout before creating the release. Relative links do not work on the release page, so pin each link in the notes file to the release commit. Afterwards compare the published text with the file and open its links.

CI runs again for `main` and for the tag, and only the tag run installs the published version. Report both results. Never move a published tag. A mistake gets a new patch version.

List the issues whose work has shipped and ask whether to close them. After v0.6.0 they stayed open unnoticed.
