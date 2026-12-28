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
