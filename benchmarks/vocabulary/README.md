# Byte-pair training through 32,768 entries

The development worker accepts `merges` from 0 to 32,511. This is a ceiling. Read the opening reply's `vocab` for the learned size. The [CPU](cpu.csv) and [CUDA](cuda.csv) runs below each learned all requested merges, made two AdamW updates, scored a held-out document and replayed the second update after restore. They also reloaded the inference file in a new worker and performed a separate teacher replay check.

## Tokenizer contract

* IDs 0–255 are UTF-8 bytes. ID 256 starts every document, including an empty one, and expands to zero bytes. Merge i has ID 257 + i. Each side must already exist and cannot be 256. Duplicate pairs and unknown decode IDs are invalid. The sum of expanded merge lengths is capped at 4 MiB. One decode call accepts at most 64 MiB of expanded bytes. Text decoding replaces malformed UTF-8.
* The [learner](../../tokenizer.blood) groups words and punctuation with an optional leading space, counts overlapping pairs with word-frequency weights and merges nonoverlapping matches left to right. A pair needs two occurrences. Ties follow first occurrence in the current tokenization of words sorted by decreasing frequency, then first appearance. Document order matters.
* Limits through 767 retain the original top 8,000 distinct words. Larger limits use an indexed heap and update only the adjacent pairs affected by a merge. This path selects the top 65,536 words, allowing up to 2 MiB of distinct multi-byte word input to the pair index. Larger selections fail. Split or sample a smaller training corpus if needed. The worker still encodes all supplied documents with the learned ranks.
* Tokenizer identity consists of the segmentation mode and the entire ordered pair list. Live restore and teacher loading compare these exactly. A fresh process uses the file's ranks. Preserve the source and sampler state separately. The external GPT‑2 tokenizer is for frozen imports only. See the [snapshot layout](../../docs/snapshots.md) for format selection.

## Output layer

The tied embedding has V rows of W weights. Backpropagation adds the input lookup gradients to the output projection gradients. With N targets, one FP32 logits array occupies 4NV bytes before alignment. Cross-entropy turns this array into its gradient in place. The [training guard](../../gpt.blood) limits each array to 1 GiB. The [planner](../../docs/memory.md) also counts the second CUDA array for teacher data. Training plans exclude tokenization, scoring, adapters, file buffers and runtime overhead.

Above 1,024 IDs the [CUDA kernel](../../gpu/vocabulary.blood) uses one warp per row, looping over columns for maximum, shifted exponential sum and output. The same bounded loops support frozen teacher probabilities and KL replay. The CPU accumulates wide denominators in FP64. Both compute the difference between maximum and target logit before adding the log denominator. [Unit tests](../../training_tests.blood) compare wide loss, gradients and sampling to a two-level distribution shifted by 100 million, check a tied high-ID weight by finite differences, and exercise rank-four and recall adapter gradients at the largest ID.

The external concordance index is still limited to 2,048 IDs. Translation adapters restrict the readout to 256 selected targets. Keep adapters paired with their original model and tokenizer, since their files do not verify merge order. Ordinary worker generation and held-out scoring run on CPU even in the CUDA worker.

## Measured sweep

Implementation `9d9acbb76478ef862e2adadcdb70614fd15f06de`, Blood 0.0.25, Ryzen 7 5700X and RTX 3090 (24 GiB, driver 621.14). The [CPU manifest](cpu.json) and [CUDA manifest](cuda.json) record executable and fixture hashes. Each FP32 1×32 model used seed 42, learning rate 0.002, one group, one row, 128 positions and no memory head.

Training used two copies of 35,000 numbered words, 700,000 UTF-8 bytes total. The first window begins one position before the first occurrence of the highest learned ID, or at zero for the byte model. The second uses the worker RNG. Training bytes below count only the 256 predicted targets. The held-out text rearranges known words and adds unseen Unicode. Its 102 UTF-8 bytes are identical across rows. Bits per original byte equal total held-out negative log likelihood in nats divided by ln(2) and the byte count. Scoring includes a final marker target.

| Entries | Parameters | Training bytes | Held-out targets | Bits/byte, CPU and CUDA | CPU peak working set, bytes | CUDA workspace, bytes | Device delta, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 257 | 20,992 | 256 | 103 | 7.675856 | 22,806,528 | 1,486,080 | 235 |
| 4,096 | 143,840 | 1,288 | 37 | 4.361175 | 38,993,920 | 7,383,296 | 275 |
| 8,192 | 274,912 | 1,288 | 36 | 4.598959 | 38,686,720 | 13,674,752 | 281 |
| 32,768 | 1,061,344 | 1,928 | 32 | 4.709327 | 48,078,848 | 51,423,488 | 317 |

The worker process peak was read after step two, including tokenizer construction, the first save and generation. CUDA workspace is the graph allocation checked by the builder. Device delta is the larger of two device-wide readings (after opening and after update two) minus the pre-launch reading. These samples include driver overhead and desktop activity and may miss transient peaks. A separate CPU worker was active during the measurement session. The comparison covers one synthetic run per configuration. The models have different parameter counts and see different training bytes. This exercise establishes no speed or general quality ranking.

CPU replay reproduced the complete second-step BTR3 byte for byte. CUDA replay loss differed by at most 0.000001 nats per target in the printed results, within the 0.0001 tolerance. [Direct checks with memory enabled](parity.log) compared every gradient and updated weight to CPU at 1,025, 4,096, 8,192 and 32,768 entries. Maximum absolute differences were 9.7882e-7 for gradients and 1.870282e-5 for weights. The fixed tolerances are 0.00005 for gradients, 0.0005 for weights and gradient norms, and 0.0001 for loss. An initial development kernel failed PTX loading with status 218. Correcting the PTX literal and label spelling preceded these runs.

## Reproduce

Run from the checkout in PowerShell 7.4 or later, with pinned tools installed. The [worker test](../../verify/vocabulary.ps1) creates a fresh ignored directory under `runs` containing manifests, replies, results and snapshots. Run the GPU commands separately on supported hardware with CUDA 13 and cuBLAS.

```powershell
./build.ps1
./runtime/build.ps1
./verify/snapshots.ps1
./verify/vocabulary.ps1
./runtime/build.ps1 -Gpu
./gpu/build.ps1
foreach ($v in 1025,4096,8192,32768) {
    ./gpu/run.ps1 check-batch 1x32 1 128 $v
}
./verify/vocabulary.ps1 -Gpu
```
