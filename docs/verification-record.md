# Verification record

Dated results moved from the [coverage map](test-coverage.md). They apply to the revisions and hardware they name.

## Regression cases added after the operator profiles

| Area | Counterexample and check |
| --- | --- |
| CPU products | `operators_tests` compares compact packing and repeated columns to ordinary storage. A zero stride need not expand to a full matrix. |
| CPU tape and layers | `tape_tests` and `tape_custom_tests` check replaced sets during forward. `tape_ops_tests` and `layers_tests` cover extreme finite quotient gradients and losses. |
| Composed GPT | `gpt_tape_tests` rejects incompatible QKV projections and invalid configurations, checks loss rounding and restores the original tape after a refused call. |
| Worker replay | `decode.ps1` preserves prefill on rejected restore. `batches.ps1` switches a materialized teacher. `worker-boundaries.ps1` covers teacher shapes and exhausted steps. |
| Streaming and checkpoints | `stream.ps1` rejects invalid reply types and missing losses. `training_tests` exercises the resume ceiling and unchanged sampler on an invalid sampled token. |
| Comparison | `pytorch-comparison-tests.ps1` uses the optional reference environment and a local smoke folder. It covers nonfinite gradients, thread counts, run identity and completion, including a dirty measured record. |

The combined tree at `1fa3927` passed 206 Blood tests, 73 compatibility rows,
188 CUDA tensor cases on one RTX 3090 and all 30 legacy checkpoint comparisons.
The integrated inspection check covers averaged ablation, folded projection
exports and unchanged CPU replay. [CPU CI](https://github.com/tribaxat/blood-torch/actions/runs/52536189074)
also passed on that revision. CUDA checks ran locally.

## Earlier coverage assessment

Checked 29 December 2026 on Windows x64 against `1c0a091` and the added tests.
These results apply to this revision and one RTX 3090. Record new results
when the affected behavior changes.

| Result | Evidence |
| --- | --- |
| Passed after the fix | [profile-replay.ps1](../verify/profile-replay.ps1) checks the [CPU profiling refusal](refactoring-assessment.md#cpu-profiling-refusal) against an uninterrupted run, including both snapshots and the next loss. |
| Passed after refactoring | Both writers agreed on all six formats. Interrupting a large save preserved the previous 535,154,368-byte checkpoint. The combined adapter test covered both load orders, clearing, raw logits and separate exports. |
| Passed | Fresh Blood runs went from 188 to 195 passing tests, retaining all original names. The CLI, adapters, inspection and worker boundary checks passed. |
| Passed | CPU workflow checks including the 73 compatibility rows, CLI smoke, CPU worker, snapshots, small ladder and archived baseline. The v0.4.0 recheck found zero mismatches in 30 comparisons after rebuilding both binaries. |
| Passed | CUDA trainer and library, worker checks with `-Gpu` except ladder, cached decoding and all 180 CUDA tensor cases. A one-step GPU checkpoint reloaded with the same validation score on CPU. |
| Passed | Local examples and the package consumer and examples at the pushed base revision. The archive check covered the committed base only. |
| Passed | LibTorch CPU parity for all three presets. The 68-case PyTorch smoke run passed 380 initial correctness checks, completed its single round and generated a report. |
| Detected faults | In disposable copies, omitting either the translation history reset or the suffix odds reset broke the corresponding test. Excluding the maximum valid FP16 scale broke the precision test. |

## Limited or unverified

- Only fixture preparation ran for `pilot.ps1`. The operator, GPT and CUDA
  tensor benchmark programs were type-checked in isolated packages.
  `matched.py` and `python_gpu.py` reached their CLI help. The optional
  `torch_gpu.cpp` comparator built and refused missing arguments.
- Full timing protocols were excluded. These include baseline, workers,
  matched and standalone benchmarks, the three benchmark programs above,
  and the attention, precision and accumulation benchmarks. The full pilot,
  large GPU ladder, fresh tool installation and release-tag installation
  were also outside this run.
- `lora.ps1` at GPT-2 small: the merged model is 9.2e-6 from a float64 forward of the adapted model and the adapter forward 7.28e-4, with the held-out loss within 6.6e-6 between them. The first bound (adapter 6.67e-4) failed by 9 percent and stays in the record. The second bound, derived after that run and before the next with a term for attention scores and softmax, is 1.24e-2 for the adapter forward and 1.27e-2 for the merged model, and both pass; it is loose and its assumptions are listed in the [guide](lora.md#the-second-bound-derived-after-the-failed-run-and-before-the-next-one). The unit tests hold 2e-5 on the tiny model. The rule of the fixture is a bigram over 16 symbols, which shows that the adapter learns it, not that it generalizes to another rule.
- The synthetic BTP1 case checks positions and refusal on a tiny model. BTP2 has no file from a real converted model yet: its importer is glyphraft#18, so only generated weights were loaded, and no forward pass was run over the XL file.
  It does not establish compatibility with every converted model. Published
  GPT-2 small was [compared once with Hugging Face](release-0.6.2.md#check-against-published-gpt-2)
  for v0.6.2, outside the checks listed here. Concurrent
  save races, physical device loss and other GPU
  architectures need separate tests before changes to those paths.
