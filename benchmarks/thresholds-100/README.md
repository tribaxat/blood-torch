# CPU dispatch thresholds, #100

The [production release build](environment.json) at clean commit
`0353659` used the previous cutoff of 65,536 for every family. The
[predeclared rule](../../docs/operators.md#dispatch-thresholds) selects
262,144 multiply-adds for matrix products and 65,536 input elements for
reductions. No pair qualified for arithmetic, so its previous cutoff
remains in place. These measurements on a Ryzen 7 5700X are specific
to eight requested workers, the shapes below and Blood 0.0.25.

Each entry is the parallel variant's median time divided by the ordinary
operator's median. Below 1 is faster. The first column runs the serial
fallback for both variants. [All medians and ratios](ratios.csv) are
derived from the [raw windows](windows.csv).

| Operation | 32,768 | 65,536 | 131,072 | 262,144 | 524,288 | 1,048,576 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Add | 1.008 | 1.496 | 1.058 | 0.909 | 1.374 | 1.196 |
| Subtract | 0.999 | 1.502 | 1.035 | 0.944 | 1.377 | 1.183 |
| Multiply | 1.001 | 1.466 | 0.957 | 0.952 | 1.379 | 1.171 |
| Divide | 1.010 | 1.623 | 1.105 | 1.043 | 1.453 | 1.261 |
| Row sum | 0.998 | 0.506 | 0.425 | 0.563 | 0.377 | 0.290 |
| Row mean | 0.995 | 0.538 | 0.472 | 0.523 | 0.378 | 0.297 |
| Row max | 0.993 | 0.717 | 0.566 | 0.743 | 0.523 | 0.436 |
| Column sum | 0.907 | 0.655 | 0.476 | 0.596 | 0.386 | 0.301 |
| Matrix product | 1.011 | 1.955 | 1.056 | 0.959 | 0.692 | 0.608 |

The arithmetic ratios rise at the first size using the 1 MiB work
block. The [larger allocation probe](../elementwise-92/README.md)
compares versions of parallel addition, a different comparison.
These results do not demonstrate a benefit on every input, a lowest
possible reduction threshold or a universal crossover.

## Repeat

Run `pwsh -NoProfile -File verify/operator-profile.ps1 -Suite thresholds`
alone at the measured revision. The [program](../../verify/profile-thresholds.blood.txt)
uses 512 columns for arithmetic and reductions and 32 inner elements and
32 columns for products. Check [input hashes](fixtures.csv). Each case must
agree bit for bit before timing. No model is trained and no GPU is used.

Keep the [transcript](raw.txt). Divide each window's `ns` by `reps`,
then take the median of samples 2 through 6 after two warmups. The rule
requires every measured operation in a family to win at two consecutive
sizes starting at or above the previous cutoff. Run
`blood test -k "multiple chunks"` after the [compiler setup](../../docs/stack.md#commands)
at the revised cutoff to exercise the new dispatch decisions.
