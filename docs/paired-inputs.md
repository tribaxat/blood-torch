# Paired image and text inputs

A host that trains on pictures with questions needs one bounded, checked
representation of the pair. `PairedExample` holds normalized pixels, UTF-8 text
ids, a target mask and a stable identity. It is CPU only and pure Blood. No
model reads it yet (the [patch embedding](patch-embedding.md) takes its pixel
layout), so it does not change training, files or workers
([#116](https://github.com/tribaxat/blood-torch/issues/116)).

BloodTorch has no image decoder. The host chooses the files, decodes them and
passes bytes or floats. Everything below is checked before the example exists.

## Contract

Preprocessing version `PAIRED_VERSION` is 1. It is part of every identity and
digest. A change to any rule below needs a new version.

| Item | Rule |
| --- | --- |
| Channels | Red, green, blue, in that order. Three, always |
| Layout | Channel first, row major: tensor `[3, height, width]`, so `at([c, y, x])`. `from_rgb8` takes the decoder's usual interleaved bytes (red, green, blue of pixel 0, then pixel 1, row by row) and reorders them |
| Size | `width` and `height` each 1 to 256 (`MAX_PAIRED_SIDE`) |
| Normalization | A byte `b` becomes the `f32` `b / 255`. Float input must already lie in 0 to 1, ends included. Mean and standard deviation scaling is not applied, and a model may add it |
| Text | UTF-8, 1 to 512 bytes (`MAX_PAIRED_TEXT`). The ids are the bytes, 0 to 255, which are the base of every BloodTorch vocabulary. Merges are applied by the host's tokenizer, not here |
| Target mask | One byte per id, 0 or 1. A 1 marks an id a loss may score. At least one 1, and the first id is never a target because nothing precedes it. The mask is per byte: the host aligns it to character boundaries, and a target may start inside a multi-byte character |
| Identity | `scene`, `composition` and `question`, three `u64` chosen by the host. `identity()` is FNV-1a 64 over the version and the three |
| Digest | `digest()` is FNV-1a 64 over the identity, the size, every pixel's `f32` bits, and each id with its mask bit. Equal inputs give equal digests on every machine; a changed value changes it, bar a hash collision |

`PairedExample.new` takes a `Vec<f32>` of exactly `3 * height * width` values.
`PairedExample.from_rgb8` takes the byte slice. Both check, in this order,
before they allocate anything:

1. the size, so a width of `u64::MAX` is refused without a multiplication that wraps;
2. the text length and the mask (`Text`, `MaskLength`, `MaskValue`, `MaskTarget`);
3. the pixel count (`Pixels`), so a byte slice that does not fit is never expanded to floats;
4. each pixel: `Nonfinite` for NaN and infinity, `Range` outside 0 to 1.

Each refusal is a `PairedError` naming the position or the length. The fields
of `PairedExample` are private, so every instance passed these checks. Read it
with `pixels()` (a `TensorView`), `ids()`, `mask()`, `width()`, `height()`,
`scene()`, `composition()` and `question()`.

## Scenes and questions

A scene is the underlying picture. A composition is its arrangement of shapes
without their colours, so recolourings share one. A question is one of several
asked about a scene. Several questions share a scene, and the same question
text can be asked about many scenes.

`paired_scenes(count)` returns the reference fixture: the first `count`
distinct scenes drawn from a Park-Miller generator with state 20260101, four
questions each, in scene order. A scene is 64 by 64 pixels on a dark grey
background (16, 16, 16). It holds one to four objects, at most one per quadrant,
each with its own shape (square, circle, triangle, cross) and colour (red,
green, blue, yellow) in a 32 by 32 cell around its centre. The scene id and
the composition id are hashes of the content, so two draws of one arrangement
are one scene. The scene type and its drawing are internal; the public surface is `paired_scenes` and `paired_partition`.

| `question` | Text | Answer |
| --- | --- | --- |
| 0 | `how many objects are there?` (same on every scene) | one, two, three or four |
| 1 | `what shape is the red object?` with the colour of one object | its shape |
| 2 | `what colour is the circle?` with the shape of one object | its colour |
| 3 | `where is the green object?` with the colour of one object | top left, top right, bottom left or bottom right |

The text is the question, a newline and the answer. Only the answer bytes are
masked as target. Question `k` asks about the object `k` modulo the count,
counting in reading order. The colour, shape or place in questions 1 to 3
differs between scenes, so one text recurs on many scenes with different
answers.

## Splitting

`paired_split(composition, salt)` gives `Train` (80 percent), `Validation` (10)
or `Test` (10) from a hash of the composition. The ratios are expected values over compositions, not exact counts, and a composition covers every recolouring and question. The 48-scene fixture gives 156, 28 and 8 examples, so its test side is two scenes. A host chooses the salt and the scene count. A whole composition goes to one
side, and with it every scene, recolouring and question. `paired_partition`
filters a list that way. Decide the split first. Any augmentation the host adds
later must keep the scene and composition of its source, so a variant cannot
cross a partition.

`paired_disjoint(a, b)` refuses two partitions that share a scene
(`DuplicateScene`) or a composition (`DuplicateComposition`). Call it for each
pair of partitions.

## Reproducible hashes

For 48 scenes (192 examples) with salt 1, at `PAIRED_VERSION` 1:

| Set | Examples | `paired_set_digest` |
| --- | --- | --- |
| All | 192 | 7469709063597060430 |
| Train | 156 | 3720285160001718171 |
| Validation | 28 | 1689097575968579940 |
| Test | 8 | 14973882441471197345 |

The first example has identity 9509729423623110540 and digest
312767983229340391. The same values are pinned in
[paired_tests.blood](../paired_tests.blood) and in
[verify/vision_inputs.ps1](../verify/vision_inputs.ps1), which compares them in
two processes.

## Check

Blood tests (`paired_tests.blood`, filters `paired` and `scene fixture`) cover
the channel order and normalization, the identity and digest, each refusal with
a valid control, the refusal before allocation, the fixture and the split.

```powershell
pwsh -NoProfile -File verify/vision_inputs.ps1
```

The script stages the library with a separate consumer package, needs no GPU,
Python or decoder, and writes to a new folder in `runs/`. It checks the pinned
hashes, accepts one valid example and refuses 16 inputs with one fault each
(NaN, infinity, above 1, below 0, too few and too many pixels, width zero,
width and height of 257, width `u64::MAX`, empty and oversized text, a mask of
the wrong length, a mask value of 2, no target, a target first) and two
partitions that share a scene or a composition. Each refusal must match its
error and exit nonzero.

Not covered: files, decoders, batches of mixed sizes, mean and standard
deviation scaling, augmentation, and any model that reads the pair.
