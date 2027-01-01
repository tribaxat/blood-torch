# Patch embedding

`PatchEmbed` turns one image into one embedding per square patch, in spatial
order, so a transformer can read it
([#117](https://github.com/tribaxat/blood-torch/issues/117)). It is CPU only
and built from the tape's reshape, permute, matmul, add and embedding. It needs
no convolution kernel and no new backward rule, so the gradients of the
weights, the positions and the pixels are those of the existing operators. It
reads the image layout of [paired inputs](paired-inputs.md). No model or worker
uses it yet, and it changes no file format or protocol.

## Use

```blood
let ps = ParamSet.new()
let rng = Random { state: 1 }
let embed = PatchEmbed.new(mut ps, "patches", 64, 64, 8, 64, mut rng)?
let t = GradTape.new(true)
let image = t.input(example.pixels().to_tensor()?)   // [3, 64, 64]
let tokens = embed.forward(mut t, ps, image)?         // [64, 64]
```

`new(ps, name, width, height, patch, outputs, rng)` registers four parameters,
`name.weight`, `name.bias`, `name.rows` and `name.cols`. `forward` takes a
`[3, height, width]` value (a tape input, or a parameter when the gradient of
the pixels is wanted) and returns `[patches, outputs]`.

## Contract

| Item | Rule |
| --- | --- |
| Patches | Non-overlapping `patch` by `patch` squares. Each side must be a multiple of `patch`. The grid is `height/patch` rows by `width/patch` columns |
| Order | Patch `(row, column)` is row `row*columns + column`: row by row, left to right |
| Flattening | One patch is `3*patch*patch` values, channel first, then row, then column, like the image. The 64 by 64 reference with `patch` 8 gives 64 patches of 192 values |
| Projection | `weight` `[3*patch*patch, outputs]` and `bias` `[outputs]`, initialised like `Linear` (uniform in ±1/√inputs, bias 0) |
| Position | `rows` `[height/patch, outputs]` and `cols` `[width/patch, outputs]`, uniform in ±0.02. Patch `(r, c)` adds `rows[r] + cols[c]`. Both are learned and added, not concatenated |
| Output | `patches·weight + bias + rows[r] + cols[c]`, shape `[patches, outputs]` |
| Limits | `width` and `height` 1 to 256 (`MAX_PAIRED_SIDE`), `patch` at least 1, `outputs` 1 to 16384 (`MAX_PATCH_OUTPUTS`), at most 268435456 weight elements (`MAX_PATCH_WEIGHT`), and at most 268435456 tape elements for one forward pass, as `workspace()` counts them (`MAX_PATCH_WORKSPACE`) |

`new` checks every limit and every name before it allocates or registers
anything, so a refusal leaves the `ParamSet` exactly as it was. `PatchError`
names the cause: `Patch` (zero), `Size` (a side of zero or above 256, including
`u64::MAX`), `Grid` (a side that the patch does not divide, or a patch larger
than the image), `Outputs`, `Oversized` (the weight would be too large), `Workspace` (one forward pass would hold too many tape elements) and
`Param` (a taken name, with the existing `ParamError`). The weight size and the workspace are
checked by division, so no product can wrap. A 256 by 256 image with `patch` 1 and 16384 outputs has a weight of only 49152 elements but needs about 6.4 billion tape elements, so it is refused with `Workspace`; 681 outputs is the largest accepted there. `forward` refuses a value that is
not rank 3 or whose sizes differ from `new`'s, with `TapeError.Tensor` and a
`Rank` or `Length` error, before it pushes a node.

## Size

| Quantity | Formula | 64 by 64, patch 8, 64 outputs |
| --- | --- | --- |
| `trainable()` | `3*patch²*outputs + outputs + (rows + columns)*outputs` | 13376 |
| `workspace()` | `3*3*width*height + 6*patches*outputs` elements the tape holds for one forward pass | 61440 (245760 bytes) |

The workspace is three copies of the pixels (reshape, permute, reshape) and six
results of `[patches, outputs]` (product, bias, row positions, column positions,
their sum, total). A test compares it with the elements the recording tape
holds. The backward pass allocates its own gradients on top. The pixels and the
parameters are not counted.

## Check

Blood tests (`patches_tests.blood`, filter `patch projection`) cover:

- a 4 by 4 image of known values (`100*channel + 10*y + x`) with 2 by 2 patches and an identity weight, against four hand-written patch vectors, and positions and bias added per patch against hand values;
- the reference scene, where every one of 64 by 192 outputs equals the pixel that the formula names;
- the trainable count and the workspace against the parameters and the tape;
- finite differences (`GradCheck` defaults, no tolerance changed) over every pixel, weight, bias and position, on a 4 by 6 image and on the 64 by 64 reference with 2 outputs (the 192 by 64 projection is checked by the exact and reference-scene tests, not differentiated), and a deliberately wrong gradient that the same check rejects;
- exact gradients of a sum: each pixel 1, each bias element 4, each position element 2;
- each refusal above (the workspace limit with its boundary, a non-square layer so height and width are told apart) with a valid control, the parameters and the tape unchanged.

```powershell
pwsh -NoProfile -File verify/vision_patches.ps1
```

The script stages the library with a separate consumer package, needs no GPU,
Python or worker, and writes to a new folder in `runs/`. It pins, in two
processes, the digest of the first reference scene (the
[paired inputs](paired-inputs.md#reproducible-hashes) first example), the
digest of its 64 by 192 output under an identity weight (exact pixel copies, so
it does not depend on float rounding), the gradient of a sum, and the counts.
It accepts two valid cases and refuses 16 with one fault each, checking the
typed error, a nonzero exit and unchanged parameters.

Not covered: CUDA or Vulkan, overlapping patches, non-square patches, a class
token, batches of images, position tables that are interpolated for another
size, and any model that reads the tokens.
