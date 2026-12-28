# Non-GPT classifier from an external package

This page is unreleased work for issue 31. It shows a second model family, a multilayer classifier on a deterministic data set, trained and reloaded from a package outside the library using only public functions. The protocol below was committed before any training and is not changed after results exist. Anything learned later goes in a section after it.

## Protocol

Fixed before the first run. A later commit may add sections below but must not edit this one.

### Data

A generator makes labeled points in the plane. For point `i` the class is `c = i % 3`, the radius is `r = 0.4 + 0.6*c + 0.1*z` with `z` standard normal, and the angle is uniform in `[0, 2*pi)`. The features are `(r*cos, r*sin)`. The data are three concentric rings with spacing of three standard deviations to the half way point between rings, so a good model can reach about 99%, and no line separates them.

| Split | Points | Per class | Generator seed |
| --- | --- | --- | --- |
| Train | 600 | 200 | 1001 |
| Test (held out) | 600 | 200 | 2002 |

The generator is `Random { state: seed }` of the library with the first 8 draws discarded (a small seed mixes slowly). It draws `u1`, `u2` for the normal (Box-Muller) and then `u3` for the angle, per point. The splits do not depend on the model seed. The test split is used only to report.

### Baselines

| Baseline | Definition |
| --- | --- |
| Majority class | The most frequent training class, the lowest index on a tie. Training is balanced, so it predicts class 0. |
| Linear | `Linear(2, 3)` with softmax cross-entropy, trained with the same optimizer, budget and seeds as the multilayer model. |

### Model, optimizer and budget

Multilayer model: `Linear(2,32)`, ReLU, `Linear(32,32)`, ReLU, `Linear(32,3)`, trained with `cross_entropy` on all 600 training points per update (no batching).

Budget: 400 updates of AdamW. Schedule `Linear { peak: 0.02, warmup: 20, total: 400, floor: 0.002 }`, decay 0.01, clip `Some(1.0)`, `beta2` 0.99.

Seeds: the initial values of both models come from `Random { state: s }` with the first 8 draws discarded, for `s` in 101, 102, 103, 104, 105. All five are run and all five are reported, whether they pass or not.

### Held-out success criterion

A seed succeeds when all of these hold on the test split after the last update:

1. The multilayer model's accuracy is at least 0.90.
2. It is at least 0.30 above the linear model's accuracy for the same seed.
3. Its training loss and test loss are finite.

The data set is valid evidence only if the linear model's test accuracy is below 0.60 for every seed. The claim holds only if all five seeds succeed. The check script reports every seed and exits nonzero when any seed fails or the data set is not valid.

### Save and reload

For seed 101 the trained multilayer model is saved, then loaded in a second process into a model initialized with another seed. The logits of all 600 test points must equal the first process's logits in every bit. A damaged file and a file saved from a model of another width must be refused and leave the receiving model unchanged.

### Time

`verify/classifier.ps1` must finish in about one minute on a CI machine with 4 slower cores.

## The example

`examples/classifier/main.blood` is a package outside the library, like `examples/tensor`. It depends on `bloodtorch` by path and uses only public functions: `Tensor.from_vec`, `GradTape` (`input`, `relu`, `cross_entropy`, `backward`, `value`), `Linear`, `ParamSet` (`save`, `load`, `zero_grad`), `Optimizer`, `Schedule` and `Random`. It has three modes. `table` trains the linear and multilayer models for the five seeds and prints every row. `save <seed> <hidden> <model> <logits>` trains one model and writes the model and the bits of its 600 x 3 test logits. `load <model> <logits>` builds the model with another seed, loads the file, recomputes the logits and compares all 7200 bytes. A refused file prints the error and whether the parameters are unchanged (compared as saved bytes), and exits nonzero.

`verify/classifier.ps1` copies the library and the example into a new folder in `runs/`, with Python off the path, builds a release executable, and runs the three modes in separate processes. It then checks a file with a flipped magic byte, a file cut short, a file with a NaN in the last value, and a file saved from a model with hidden width 16, which must each be refused with the receiving parameters unchanged. The CI workflow runs it after the optimizer check. The CPU needs no GPU, no network and no private checkout.

```powershell
pwsh -NoProfile -File verify/classifier.ps1
```

## Results

Output of the script on the committed code. The run is deterministic: the data, the initial values and every update are fixed by the seeds above.

| Seed | Linear test correct | Multilayer train loss | Multilayer test loss | Multilayer test correct | Verdict |
| --- | --- | --- | --- | --- | --- |
| 101 | 198/600 | 0.00025 | 0.0173 | 596/600 | success |
| 102 | 198/600 | 0.00023 | 0.0145 | 597/600 | success |
| 103 | 198/600 | 0.00043 | 0.0132 | 597/600 | success |
| 104 | 198/600 | 0.00022 | 0.0173 | 597/600 | success |
| 105 | 197/600 | 0.00027 | 0.0152 | 596/600 | success |

The majority class gets 200/600. The linear model's training loss is 1.0958 for every seed (about `ln 3`), so it learned nothing beyond the class prior, and its test accuracy is below the majority class. No seed failed. The script prints a failed seed the same way and exits nonzero, and the table above must be regenerated, not edited, if the code changes. Training accuracy is 600/600 for every multilayer run. The loss is on the 600 training or test points with an inference tape.

Reloaded in a second process, the 7200 logit bytes of seed 101 are equal. The script prints the digest of both processes. The time on the development machine is a few seconds for all of it after the build, far below the one minute allowed. It has not run on a CI machine.

## Gaps found while writing it

- The library could not save a `ParamSet`. This is fixed by `ParamSet.save` and `ParamSet.load`, documented in [parameters](parameters.md).
- `Random` has a uniform draw but no scalar normal draw (`normal` fills a slice of `f32` and is for weights). The example makes its own Box-Muller values. Not changed.
- The protocol text says the spacing is "three standard deviations to the half way point". It means the midpoint between two ring centres is three standard deviations from each, and the sentence was left as committed.
- `examples/classifier` is not in `workspace.blood`, so `blood check` and `build.ps1` at the root do not build it. Only `verify/classifier.ps1` does.
