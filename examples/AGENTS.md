# Example packages

Follow the [root guide](../AGENTS.md). Run these commands from the checkout root.

- [one-step](one-step/main.blood) and [tensor](tensor/main.blood) are [workspace members](../workspace.blood). Run `pwsh -NoProfile -File build.ps1`. For the separate CUDA example, follow the [library check](../runtime/README.md#in-process-cuda-api).
- [classifier](../docs/classifier.md) and [gpt](../docs/composable-gpt.md) consume public APIs in independent packages. Run `pwsh -NoProfile -File verify/examples.ps1 -Local` and the [classifier check](../verify/classifier.ps1) for classifier changes.
- For [custom-layer](../docs/extending.md), run `pwsh -NoProfile -File verify/custom-layer.ps1`. Keep the positive gradient check and both refusal cases.
- Keep packages self-contained and examples reproducible on generated inputs. Update the matching guide when the command, output or required grants change. For a pushed revision, run `verify/examples.ps1 -Revision <full-sha>` to check both lockfiles and refusal without the Scheduler grant. See the [verification guide](../verify/AGENTS.md).
