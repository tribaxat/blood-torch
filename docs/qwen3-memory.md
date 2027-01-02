# Frozen Qwen3-4B memory

On a 24 GiB card, the proposed rank-16 workload with one row of 2,048 tokens needs **10,563,403,008 device bytes** for a BF16 base. Eight rows fit the same budget with BF16. Nine exceed it by **713,473,280 bytes** including driver headroom. These figures describe a buffer layout. Actual peak use depends on the implementation and device.

The internal planner in [qwen3.blood](../qwen3.blood) uses the [pinned dense descriptor](qwen3.md#source). The [full-parameter ladder](memory.md#model-ceiling) retains its own limits. In particular, its [mixed precision](precision.md) keeps FP32 weights. BloodTorch has no Qwen3 training launcher, and the CLI and workers do not take this request.

## Selecting a plan

Within the package, `qwen3_estimate(job)` returns the byte breakdown for a valid shape, including one that exceeds a budget. Read the totals with `qwen3_host_bytes(plan)` and `qwen3_device_bytes(plan)`.

For admission, call `qwen3_preflight(job,limits)` before allocating the model. It recomputes the estimate and returns the plan with the exact job or a `Qwen3PlanError`. The caller supplies the profile. For example, a request for CUDA device 1 requires a profile for device 1 even if device 0 has enough memory. Neither path loads CUDA or reads model data.

| Check | Rule |
| --- | --- |
| Device | The job and profile must name the same CPU or CUDA ordinal. CUDA requires an ordinal that fits a nonnegative signed 32-bit integer and a profile of at least SM 86. |
| Precision | CPU accepts FP32. CUDA accepts FP32 or BF16 with explicit BF16 storage and product support. There is no automatic substitution. FP32 models an expanded copy in place of the BF16 base. |
| Shape | Positive rows and context, at most 40,960 positions per row and 65,536 tokens in all. Rank 1 through 256. Vocabulary tile 1 through 151,936 with at most 4 GiB per FP32 tile. |
| Host | Host staging must fit the host budget. For a CPU job the host also holds every resident byte and the device total is zero. |
| CUDA | Resident bytes must fit the device budget. Free device bytes must cover resident bytes plus the [256 MiB reserve](../budget.blood). Each budget error gives the required and available bytes. Equality passes. |

## Fixture and byte counts

The synthetic fixture `qwen3 memory v1` uses Qwen/Qwen3-4B configuration revision `1cfa9a7208912126459214e8b04321603b3df60c`, CUDA ordinal 0, SM 86, BF16 support, a 1 GiB host budget and 25,769,803,776 bytes each for the device budget and free memory. Each row has 2,048 tokens. LoRA rank is 16 and each output tile covers up to 4,096 vocabulary entries. No token values or weight files enter the arithmetic.

| Planned bytes | BF16, 1 row | BF16, 9 rows |
| --- | ---: | ---: |
| Frozen weights | 8,044,936,192 | 8,044,936,192 |
| Adapters | 132,120,576 | 132,120,576 |
| Adapter gradients | 132,120,576 | 132,120,576 |
| Two AdamW moments | 264,241,152 | 264,241,152 |
| Activations and their gradients | 1,822,162,944 | 16,399,466,496 |
| Attention windows | 67,108,864 | 603,979,776 |
| Output tiles | 67,108,864 | 603,979,776 |
| Workspace | 33,603,840 | 33,997,056 |
| **Device total** | **10,563,403,008** | **26,214,841,600** |
| Free device memory required | 10,831,838,464 | 26,483,277,056 |
| **Host staging** | **67,133,440** | **67,330,048** |

FP32 adds 8,044,936,192 device bytes. At eight rows the BF16 total is 24,258,411,776 and FP32 needs 32,303,347,968 before headroom. The CPU FP32 case with one row needs 18,675,448,064 host bytes.

## Buffer assumptions

All resident buffers coexist. The base stores 4,022,468,096 values including the tied embedding once, without gradients, master weights or optimizer state. Everything else uses four-byte elements. Round each allocation up to 256 bytes.

- Each of the 36 blocks adapts query, key, value, output, gate, up and down. The two factors per matrix have `rank × (inputs + outputs)` elements. The seven width sums total 57,344 per block. One gradient and two moments accompany each trainable value.
- Save one hidden input per block. Replay one block at a time, with matching forward and gradient buffers. Per token and direction reserve eight hidden vectors (three residuals, three norms and two branch outputs), three query-width vectors (raw and rotated queries and attention result), three key-width vectors (raw and rotated keys and values), three intermediate vectors (gate, up and product) and seven rank vectors. Widths are 2,560, 4,096, 1,024 and 9,728 respectively. Normalization and rotation share the transformed output.
- Store attention probabilities and their derivatives for up to 128 queries per row, all 32 heads and every key position. Stream the tied output over vocabulary tiles with one logits tile and one derivative tile across all tokens. Reuse their capacity for the final partial tile.
- Reserve 32 MiB for kernel scratch and 256 bytes for status. Add two separately aligned triples per token batch, one for input IDs, targets and masks and one for running maxima, sums and target scores.
- Stream the base through a reusable 64 MiB host buffer. CUDA also stages one input packet on the host. This assumes no full host mirror, dense adapter merge, offload, checkpoint copies or concurrent jobs. Process overhead and the driver reserve are separate from tensor storage.

## Native checks

After the [session setup](stack.md#commands), run the [five focused tests](../qwen3_tests.blood) with fresh verdicts. All byte comparisons have zero tolerance.

```powershell
$env:BLOOD_NO_VERDICT_CACHE = '1'
pwsh -NoProfile -File build.ps1
if ($LASTEXITCODE) { throw 'Build failed' }
.tools\bin\blood.exe test --list
if ($LASTEXITCODE) { throw 'Discovery failed' }
.tools\bin\blood.exe test -k "qwen3 memory"
if ($LASTEXITCODE) { throw 'Memory tests failed' }
```

Record the clean build revision, fixture version, commands, exit codes, executed counts, failures and complete `measure qwen3 memory` lines. Those lines report calculated bytes.

## Comparing peaks

Use the [measurement rules](../benchmarks/AGENTS.md) on an authorized, idle card with a native implementation of this layout. Record the revision, hardware, driver, input identity, actual free bytes and selected profile. Keep the synthetic 24 GiB test distinct from the live free-memory check.

1. Record a baseline before loading weights. Track simultaneous live bytes separately on host and device through loading, forward, backward, one AdamW update and synchronization. Include temporary allocations and record process and driver overhead separately.
2. For the one-row fixture report both peaks and their signed differences from the table. A positive difference in tracked buffer bytes is an underestimate, with zero bytes of tolerance. Report any use beyond the driver reserve separately.
3. Feed the nine-row case to preflight with the 24 GiB cap. Require a budget refusal with zero model allocations and no launch. Preserve refusals and failures with the record. A successful reservation alone cannot establish a training peak.
