# Gradient accumulation

Enable with `"accumulate":true` in the opening worker object. Leave it off for the original fast path. This is an opt-in FP32 graph, with extra space for one parameter-sized gradient sum and token masks. Query `plan` on the open session for accounting. The row count sets the maximum size of one incoming chunk. All chunks in a single update share one sequence length.

The host sets the schedule once per effective update. It supplies its own packed windows, so the worker sampler stays unchanged. Here two rows form one update. Send each object separately, waiting for the reply before sending more.

```powershell
$windows = @(0..128)
$messages = @(
    @{docs=@();size='1x32';context=128;rows=1;accumulate=$true}
    @{op='begin';targets=256;rate=0.002;ema=0.25}
    @{op='micro';windows=$windows}
    @{op='micro';windows=$windows}
)
$lines = $messages | ForEach-Object { ConvertTo-Json -InputObject $_ -Compress }
($lines+'quit') | ./runs/bloodtorch-cpu.exe
```

- `begin` sets the exact number of valid targets, from 1 through 16,777,216. This bound keeps the FP32 denominator integral. It fixes the learning rate, weight decay (0.05, or 0.1 with `full`) and optional EMA fraction for the whole update.
- `micro` takes one or more complete rows of context + 1 IDs. The optional `mask` has one integer 0 or 1 per prediction, in row-major order. Masking removes a loss term. Earlier inputs remain available as causal context. Short chunks use masked padding. Every packet must contribute at least one valid target and fit the declared remainder. Retry a refused packet or cancel.
- Intermediate replies give `remaining`, valid count and the unchanged optimizer step. Only the last packet returns `committed:true`, loss in nats per valid target, pre-clip norm and the advanced step. The CPU and CUDA implementations sum valid losses and raw gradients, divide by the total valid count, clip once and apply AdamW and the optional EMA once. CUDA keeps the sum on device.
- `cancel` discards progress. The next first packet replaces the stale sum. Save, restore, changes of context and ordinary steps are refused during an open update. On interruption restart from the last completed checkpoint and resend the entire uncommitted update. Advance an external scheduler or cursor only after an acknowledged commit. After an ambiguous transport failure, restore the last known complete model and matching external state.
- Teacher rehearsal and `fit` use the original graph. The accumulating mode accepts ordinary supervised steps and explicit microbatches. Nonfinite rates, malformed JSON and invalid numeric inputs cannot be counted as successful updates. On a fatal worker error discard the session.

[Full versus split tests](../verify/accumulation.ps1) compare two optimizer steps, including a wholly masked row. [Raw measurements and method](../benchmarks/accumulation/README.md) report performance, memory and numerical errors.
