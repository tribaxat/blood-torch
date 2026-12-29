# Streaming UTF-8 training data

Use the [PowerShell 7.4 host](../runtime/stream.ps1) with a built CPU or CUDA worker. The host owns ordering, document loading, file checks, loss masks and progress. The native worker receives only one packed window request at a time. It never opens data shards. The in-memory `docs` interface remains available.

## Dataset contract

Each shard is a single complete UTF-8 document of 1 to 4,194,304 bytes without a BOM. Store shards together using distinct local .txt leaf names. Supply a version 1 JSON manifest with a seed in 1 through 2,147,483,646, `tokenizer` equal to `byte257`, and nonempty `train` and `validation` lists of objects containing `name` and uppercase `sha256`. Use at most 65,536 entries in total. The [test recipe](../verify/stream.ps1) generates an example. Training and validation must have disjoint names and content hashes. Only training entries participate in the shuffle. This host fixes the byte tokenizer, disables BPE fitting and rejects other tokenizer identities.

On open, every shard is checked for existence, size, strict UTF-8 and digest. The host rechecks the file whenever loading a new shard. It holds one document and at most one unacknowledged batch plus metadata and the permutation. Byte indices 0–255 are lossless. Marker 256 precedes each document and is also the final target. Windows may divide a multibyte character between raw byte IDs. Only complete documents are decoded. Every next-token target occurs once per pass, including the final partial row. Padding is masked using the [accumulation protocol](accumulation.md).

Each epoch constructs a Fisher–Yates permutation in manifest order using Park–Miller draws with multiplier 48,271 and modulus 2,147,483,647. Start from 1 + ((seed − 1 + epoch × 104729) mod 2,147,483,646). Rows visit consecutive windows within that document. A batch never crosses a shard boundary.

## Host example

```powershell
$ErrorActionPreference = 'Stop'
. ./runtime/stream.ps1
$manifest = Get-Content -Raw data/manifest.json | ConvertFrom-Json
$stream = Open-BloodStream -Directory data -Manifest $manifest -Rows 4 -Context 128
$worker = Start-BloodStreamWorker -Stream $stream -Size small -Bin "$PWD/runs"
try {
    $batch = Read-BloodBatch $stream
    $reply = Invoke-BloodBatch $worker $batch
    Complete-BloodBatch $stream
    Save-BloodStream $worker $stream "$PWD/runs/new.btr"
} finally { Stop-BloodStreamWorker $worker }
```

The cursor identifies the **next** epoch, shuffled shard ordinal and target offset. Its identity covers both ordered splits, their digests, tokenizer, seed and batch geometry. `Read-BloodBatch` refuses another draw until acknowledgement. Use `Complete-BloodBatch -Discard` only if the worker never committed the batch. On an uncertain result, restore the last complete pair.

`Invoke-BloodBatch` checks the exact target count, a positive integer
step and a finite, nonnegative numeric loss before returning. For a
partial batch it also checks that `begin` accepted the target count
and that one `micro` committed the next step with zero targets remaining.
An incomplete or inconsistent reply leaves the batch outstanding. The
[stream check](../verify/stream.ps1) exercises malformed acknowledgements
and compares the actual worker's replay with uninterrupted training.

```powershell
$path = "$PWD/runs/new.btr"
$pair = Get-Content -Raw "$path.json" | ConvertFrom-Json
$stream = Open-BloodStream -Directory data -Manifest $manifest -Rows 4 -Context 128 -Cursor $pair.cursor
$worker = Start-BloodStreamWorker -Stream $stream -Size small -Bin "$PWD/runs" -Resume $path
```

Pass the original worker count and learning-rate policy. The new process checks the model SHA-256, cursor, geometry and optimizer step. A crash before the JSON sidecar is published leaves an incomplete pair. Retain the previous pair and use a fresh path for each save. Keep the manifest and corpus external to the repository. See [validation and performance data](../benchmarks/stream/README.md).
