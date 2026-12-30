# BloodTorch v0.6.2 · Correct token IDs for imported GPT-2 models

30 December 2026 · [Changelog](../CHANGELOG.md) · [Changes since v0.6.1](https://github.com/tribaxat/blood-torch/compare/v0.6.1...v0.6.2)

## Since v0.6.1

- **Imported tokenizers.** Text for an [imported GPT-2 model](../runtime/README.md#files-and-recovery) (BTP1) is now split by the Unicode 16 letter and number categories of the GPT-2 pattern. Before, numbers such as `²` and `Ⅷ`, vowel signs and circled letters counted as letters, which could join them to a neighbouring word and give other token IDs than GPT-2 expects.

The library API, training, checkpoint formats and worker requests are unchanged. Tokenizers that BloodTorch trained itself split text as before. ASCII text gives the same token IDs as in v0.6.1.

## Upgrading

Pin the [library dependency](library.md#install-from-github) to `v0.6.2` and commit the updated lockfile. Code written for v0.6.0 or v0.6.1 needs no change. From v0.5.0, follow the [v0.6.0 upgrade notes](release-0.6.0.md#upgrading) first. Rebuild the CPU worker if you use it with imported models.

**Adapters and external indexes for imported models.** If you made one with v0.6.1 or earlier from text with non-ASCII numbers, combining marks or circled letters, retrain or rebuild it. It holds the old token IDs and still loads without an error.

## Check against published GPT-2

The published GPT-2 small files (`openai-community/gpt2` at revision `607a30d`) were converted with [GlyphRaft](https://github.com/tribaxat/glyphraft) and compared with transformers 5.27.1, tokenizers 0.23.3 and PyTorch 2.16.0 on one Windows desktop. This was a single run on the CPU, not a repeated benchmark.

| Compared | Result |
| --- | --- |
| Token IDs | Equal in all 117,435 texts: every Unicode character in several contexts, 100,000 random mixtures, 30 edge cases and 29 source files. v0.6.1 differs in 6,854 of the random mixtures. |
| Greedy text | At every step of four greedy continuations by Hugging Face, each up to 128 tokens in total, BloodTorch prefers the same next token. |
| Logits | 11 sequences of 1 to 128 tokens. The best token agrees at every position. The largest distance to PyTorch in 64-bit is 0.0088, for logits up to 339. PyTorch's own 32-bit result is up to 0.0092 away from it. |
| CPU worker | Token IDs for 3,030 documents are equal to Hugging Face's. Its logits for the last token of seven sequences are bit for bit those of the library. |

The text `<|endoftext|>` inside a document stays ordinary text in BloodTorch, so a document cannot forge a boundary. Hugging Face turns it into the special token by default. The comparison switched that off.

Only the first 128 positions are supported for imported models, and only on the CPU.

Source only. Windows x64 and Blood 0.0.25. CUDA 13 with cuBLAS is optional. No binary, model, data, Python, LibTorch or oneMKL runtime is bundled.
