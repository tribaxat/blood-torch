# Qwen3-4B descriptor and tiny reference

[`qwen3.blood`](../qwen3.blood) pins one dense text architecture, so that an importer and a runtime share a target they can test without downloaded weights ([#155](https://github.com/tribaxat/blood-torch/issues/155)). It holds the configuration, the tensor names and shapes, and a tiny generated model with a float64 reference forward.

**No Qwen3 model loads or runs in BloodTorch yet.** There is no weight reader, tokenizer, FP32 or BF16 forward, CUDA path or worker support here. The reference computes one short sequence in float64 and is for checks only. It is native: no Python or PyTorch is used.

FP32 building blocks for these conventions exist but no model uses them yet: [grouped-query attention](grouped-attention.md) and the [RMS norms and gated feed-forward](qwen3-layers.md).

## Source

`Qwen/Qwen3-4B`, `config.json` at revision `1cfa9a7208912126459214e8b04321603b3df60c`. `Qwen3Config.qwen3_4b()` returns these values.

| Field | Value | Option in `config.json` |
| --- | ---: | --- |
| `vocab` | 151,936 | `vocab_size` |
| `hidden` | 2,560 | `hidden_size` |
| `intermediate` | 9,728 | `intermediate_size` |
| `layers` | 36 | `num_hidden_layers` |
| `heads` | 32 | `num_attention_heads` |
| `kv_heads` | 8 | `num_key_value_heads` |
| `head_dim` | 128 | `head_dim` |
| `context` | 40,960 | `max_position_embeddings` |
| `bos`, `eos` | 151,643 and 151,645 | `bos_token_id`, `eos_token_id` |
| `epsilon` | 1e-6 | `rms_norm_eps` |
| `theta` | 1,000,000 | `rope_theta` |
| `dtype` | BF16 | `torch_dtype` |

The descriptor knows these two special tokens only. Prompts, chat templates and stop rules belong to the host and the tokenizer.

## Options

`Qwen3Config.from_options` takes the decoded entries of a `config.json` as a list of `Qwen3Option`. The importer parses the JSON and passes `architectures` as the text of its only element.

- The options of the table above are required, and so are `architectures` (`Qwen3ForCausalLM`), `hidden_act` (`silu`), `tie_word_embeddings` (true) and `attention_bias` (false). `torch_dtype` may be `bfloat16` or `float32`.
- `model_type` (`qwen3`), `rope_scaling` (null), `sliding_window` (null) and `use_sliding_window` (false) may be absent. Another value is refused.
- `attention_dropout`, `initializer_range`, `max_window_layers`, `transformers_version` and `use_cache` do not change this forward and are accepted unread.
- Every other name is refused. This excludes mixture-of-experts variants (`num_experts` and related options) and multimodal ones (`vision_config`), together with the architecture name.

The result is a valid dense model of any size. `require_4b` accepts the pinned one only.

## Tensors

`Qwen3Config.tensors` lists the names, shapes and dtype. Matrices are `[outputs, inputs]`, row-major, as safetensors stores them, so they are transposed against the weights of [`Gpt2Tape`](gpt2-tape.md). Qwen3-4B has 398 tensors and 4,022,468,096 values.

| Name | Shape | In Qwen3-4B |
| --- | --- | --- |
| `model.embed_tokens.weight` | `[vocab, hidden]` | 151,936 × 2,560 |
| `model.layers.<i>.input_layernorm.weight` | `[hidden]` | 2,560 |
| `model.layers.<i>.self_attn.q_proj.weight` | `[heads * head_dim, hidden]` | 4,096 × 2,560 |
| `model.layers.<i>.self_attn.k_proj.weight` | `[kv_heads * head_dim, hidden]` | 1,024 × 2,560 |
| `model.layers.<i>.self_attn.v_proj.weight` | `[kv_heads * head_dim, hidden]` | 1,024 × 2,560 |
| `model.layers.<i>.self_attn.o_proj.weight` | `[hidden, heads * head_dim]` | 2,560 × 4,096 |
| `model.layers.<i>.self_attn.q_norm.weight` | `[head_dim]` | 128 |
| `model.layers.<i>.self_attn.k_norm.weight` | `[head_dim]` | 128 |
| `model.layers.<i>.post_attention_layernorm.weight` | `[hidden]` | 2,560 |
| `model.layers.<i>.mlp.gate_proj.weight` | `[intermediate, hidden]` | 9,728 × 2,560 |
| `model.layers.<i>.mlp.up_proj.weight` | `[intermediate, hidden]` | 9,728 × 2,560 |
| `model.layers.<i>.mlp.down_proj.weight` | `[hidden, intermediate]` | 2,560 × 9,728 |
| `model.norm.weight` | `[hidden]` | 2,560 |

**Tied embedding.** The output matrix is `model.embed_tokens.weight`. It is stored and counted once. A file that also has `lm_head.weight` is refused, even if the values are equal, because the descriptor cannot tell which one counts.

`Qwen3Config.check_tensors` compares the headers of a file with this list, in any order.

## Conventions

For a sequence of tokens, with `x` starting as the embedding rows and no embedding scale:

1. **Block.** `x = x + attention(norm(x))`, then `x = x + mlp(norm(x))`. After the last block comes one more norm, then the product with the embedding.
2. **Norm.** `x / sqrt(mean(x^2) + epsilon) * gain`. No mean is subtracted and there is no bias.
3. **Heads.** `heads * head_dim` is 4,096 and not `hidden`. Use `head_dim`, never `hidden / heads`.
4. **Query and key norms.** After the projection, each head of `head_dim` values gets its own norm with the shared `q_norm` or `k_norm` gain, before the rotation. Values have no norm.
5. **Rotary positions.** In each head, channel `j` pairs with channel `j + head_dim / 2`, at the angle `position / theta^(2j / head_dim)`, with positions from 0: `a' = a cos - b sin`, `b' = a sin + b cos`. Queries and keys are rotated, values are not. [`GradTape.rotary`](composable-gpt.md) pairs adjacent channels with a theta of 10,000, so it cannot be used unchanged. [Grouped-query attention](grouped-attention.md) implements this layout and the shared key heads in FP32, forward and backward.
6. **Shared key heads.** Query head `h` reads key and value head `h / (heads / kv_heads)`, rounded down. In Qwen3-4B heads 0 to 3 share head 0.
7. **Scores.** `q · k / sqrt(head_dim)` and a softmax over the token itself and the earlier ones.
8. **MLP.** `down(silu(gate(x)) * up(x))` with `silu(z) = z / (1 + exp(-z))`.
9. No projection has a bias. There is no dropout, rotary scaling or sliding window.

## Refusals

Each is a `Qwen3Error` with a `message()`.

| Error | When |
| --- | --- |
| `UnknownOption`, `DuplicateOption`, `MissingOption` | A name outside the lists above, one given twice, a required one absent |
| `Unsupported` | A known option with another value or type |
| `HeadRatio { heads, kv_heads }` | `heads` is not a whole multiple of `kv_heads`. From `require_4b` also any pair other than 32 and 8 |
| `Shape`, `SpecialToken` | A size of zero or past the limits, an odd `head_dim`, an epsilon or theta that is not positive and finite, a dtype other than BF16 and FP32, a special token past the vocabulary |
| `NotPinned` | `require_4b` on another dense model |
| `UnknownTensor`, `DuplicateTensor`, `MissingTensor`, `TensorShape`, `TensorType` | A file header that differs from the list |
| `Count`, `Length`, `Context`, `Token` | Inputs of the reference that do not fit the configuration |

`at` is the position in the caller's list. In `MissingOption` it is a position of `qwen3_option_names()` and in `MissingTensor` one of `tensors()`.

## Tiny fixture, version 1

```blood
let c = bloodtorch.Qwen3Config.tiny()
let w = bloodtorch.qwen3_tiny_weights()
let ids = bloodtorch.qwen3_tiny_ids()
let want = c.reference(w,ids)?        // Qwen3Trace
let name = c.identity(w,ids)?         // 32 bytes
```

| Property | Value |
| --- | --- |
| Sizes | vocabulary 24, hidden 12, intermediate 20, 2 blocks, 4 heads, 2 key heads, `head_dim` 4, context 32 |
| Constants | BOS 1, EOS 2, epsilon 1e-6, theta 1,000,000, FP32 |
| Tokens | 1, 5, 9, 17, 9, 23, 3 |
| Matrix value `i` of tensor `s` | `((37i + 13 floor(i/7) + 101s + 5) mod 127 - 63) / 256` |
| Gain value `i` of tensor `s` | `1 + ((5i + 3s) mod 9 - 4) / 32` |

`s` is the position in `tensors()` and `i` the row-major position in the tensor. All values are exact in FP32, so the weights are the same bits everywhere. The outputs pass through `exp`, `ln`, `sin` and `cos` and may differ in the last digits between math libraries, so compare them with a tolerance.

`Qwen3Trace.layers[i]` is the residual stream `[time, hidden]` after block `i`, `last` the output of the final norm and `logits` the `[time, vocab]` logits of every position.

`identity` hashes the following bytes with BLAKE3. Integers are unsigned 64-bit little-endian. Strings use UTF-8.

1. The four bytes `BTQ3`, then vocabulary size, hidden size, intermediate size, layer count, query heads, key heads, head dimension, context, BOS, EOS and bytes per stored value.
2. Epsilon and theta in that order, each as eight little-endian IEEE 754 bytes. The reference uses FP64 for both. For example, theta values 1000000.0 and 1000000.01 round to the same FP32 value and must give different identities.
3. For each tensor in `tensors()` order, the name length in bytes, name, rank, dimensions, element count and row-major FP32 values as four little-endian bytes each.
4. Token count followed by the token IDs.

Record all 32 digest bytes with each comparison. Change the fixture version if the inputs change.

## Worked example

A smaller case was calculated by hand to ten digits, without running the code. It has one block, hidden and intermediate size 2, two query heads on one key head, `head_dim` 2, tokens 0 and 1 and a negligible epsilon of 1e-12.

The embedding rows are (1, 1), (1, -1) and (0.5, 2). Key and value projections and the gate are identities, and all gains are 1 except the final (2, 1). Query head 0 is the input and head 1 the input with swapped channels. The other matrices, by rows: `o_proj` (0, 1, 0, 0) and (0, 0, 0, 2), `up_proj` (0, 1) and (1, 1), `down_proj` (1, 1) and (0, 1).

| Step | Token 0 | Token 1 |
| --- | --- | --- |
| Share of token 1 in heads 0 and 1 | 0 and 0 | 0.5558148817 and 0.4441851183 |
| Stream after attention | 2, 3 | 0.8883702366, -0.7767404732 |
| Its norm | 0.7844645406, 1.1766968108 | 1.0646506334, -0.9308700389 |
| Stream after the block | 4.3977153205, 4.7638923733 | 0.1162346534, -0.8119517747 |
| Final norm with gain | 1.9185309012, 1.0391389691 | 0.4008162452, -1.3999416360 |
| Logits | 2.9576698703, 0.8793919321, 3.0375433888 | -0.9991253908, 1.8007578812, -2.5994751494 |

For token 1, the scores of head 0 are `sqrt(2) sin(1)` and `sqrt(2)`, and those of head 1 the same with a minus sign.

## Check

[`qwen3_tests.blood`](../qwen3_tests.blood) runs with `build.ps1`. After the [session setup](stack.md#commands), run the build and the focused tests with fresh verdicts.

```powershell
$env:BLOOD_NO_VERDICT_CACHE = '1'
pwsh -NoProfile -File build.ps1
if ($LASTEXITCODE) { throw 'Build failed' }
.tools\bin\blood.exe test --list
if ($LASTEXITCODE) { throw 'Test discovery failed' }
.tools\bin\blood.exe test -k qwen3
if ($LASTEXITCODE) { throw 'Focused Qwen3 tests failed' }
```

| Comparison | Bound, set before the first run |
| --- | --- |
| Reference against the worked example | 1e-6 |
| Both blocks, final norm and all 168 logits against a second formulation (token by token, stored keys, repeated key heads, `rotate_half`) on the tiny fixture | 1e-10 |
| Adjacent rotary pairs, key heads dealt out in turn, or no query and key norms | A logit must move by more than 1e-4 |
| Earlier positions after a shorter input or a changed last token | Equal bits |

Both formulations follow the conventions on this page, so they would share a wrong reading of the architecture. A comparison of the fixture with an independent implementation, such as PyTorch in an optional check under `verify/`, has not been made, and neither has one with real Qwen3-4B weights.

## Build record

These CPU results belong to commit `08cd74c025cda8f28cfd3e6279663a499a778f5d`. Later commits are not covered by them.

| Command | Exit code | Result |
| --- | ---: | --- |
| `pwsh -NoProfile -File build.ps1` | 0 | Built, no failure |
| `pwsh -NoProfile -File coordinator:focused-tests.ps1 qwen3` | 0 | 8 picked, 8 executed, 8 passed, 0 failed, 0 skipped, 0 refused |

The second command is the coordinator's own runner for the tests matching `qwen3`. It is not in this repository. The commands under [Check](#check) run the same selection.

The tiny fixture, version 1, has this BLAKE3 identity:

```text
27416e6a9179f52820e8bb68dd2e22ea86f03858137fab2c7e5b5b88fc84a1f7
```

The `measure qwen3 hand` and `measure qwen3 tiny` lines give the maximum absolute errors:

| Output | `hand`, bound 1e-6 | `tiny`, bound 1e-10 |
| --- | ---: | ---: |
| Block 0 | 4.072110981745425e-10 | 3.3306690738754696e-16 |
| Block 1 | The case has one block | 4.440892098500626e-16 |
| Final norm | 1.392685522461079e-9 | 8.881784197001252e-16 |
| Logits | 1.4267811376811323e-9 | Not recorded in full |

At that commit the test printed all `tiny` values on one line. Its saved copy ends at `logits=6.661`, before the exponent, so the logit error is not known from it. It was within 1e-10, because the test asserts that bound and passed. The test now prints the identity, the block errors, and the norm and logit errors on three shorter lines, so the next recorded run can give the full value.

An earlier build at commit `007631a44729cefb10b5d8d38415899f0ac7d577` also exited 0, without a recorded focused test result. That revision rounded epsilon and theta to FP32 before hashing, so its fixture digest would differ from the one above.
