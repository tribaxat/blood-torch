# Large continuation file (#134)

Record for issue [#134](https://github.com/tribaxat/blood-torch/issues/134): a generated `24x2048` continuation file written, reloaded in a new process and written again on the CPU worker, with host memory against bounds stated before the run. This is a correctness and memory check with informal times, not a timing benchmark: it has no idle guard and one run.

## Protocol

The driver is [`verify/snapshot_large.ps1`](../../verify/snapshot_large.ps1). Its header and the [snapshot guide](../../docs/snapshots.md#verification) stated the check and both bounds in commit `0d1043e`, before the first run. Commit `de40c49` fixed a script error and changed neither the check nor the bounds.

- The CPU worker opens `24x2048` at vocabulary 257 (1,209,128,960 parameters), context 128, 1 row, 1 worker, seed 42 and one generated document. It trains two steps at rate 0.002 with `ema` 0.5, so the weights, both moments and the average all differ. It then answers `logits` for 8 fixed ids and saves a versioned continuation file: a 52-byte header, four vectors and two counters, 19,346,063,428 bytes.
- A new process opens that file with `resume`, answers the same `logits` request and saves it again.
- Pass: both files are byte-identical, and the two `logits` replies are equal as text.
- Reload bound: the reading worker's peak private bytes are at most 16 × parameters (the four vectors it must hold) plus the peak of a worker that opens the `1x32` control with the same documents, plus 256 MiB.
- Save bound: the reading worker's peak private bytes grow by at most 64 MiB during its save.
- Private bytes are .NET `PeakPagedMemorySize64` of the worker process, read after each reply. The peak working set is recorded and not bounded, because the reader maps the file and mapped pages are file-backed.
- The bigmem lock was held and nothing else of this session ran. Other programs on the machine were running: 30,563,643,392 bytes of 68,638,019,584 were free before the run.

## Result

Measured at revision `de40c49` with worker SHA-256 `0CE4459B…D826AD`, on an AMD Ryzen 7 5700X, Windows NT 10.0.26300, an NTFS volume, Blood 0.0.25 ([`result.json`](result.json)). The checkout was marked dirty: documentation and `verify/worker_errors.ps1` edits were uncommitted, and the run used none of them. The worker was built from the sources of `0d1043e`, which `de40c49` does not change.

| Check | Result | Bound |
| --- | --- | --- |
| First and second file | identical, SHA-256 `34A76F07…8BC95C`, 19,346,063,428 bytes each | identical |
| Logits after the reload | equal to the live logits | equal |
| Reader peak private bytes | 19,425,361,920 | 19,617,161,216 |
| Growth of that peak during the reader's save | 0 bytes | 67,108,864 bytes |
| Reader peak working set | 38,696,013,824 bytes | not bounded |
| Writer peak private bytes | 24,746,196,992 | not bounded |
| Control peak private bytes (`1x32`) | 2,662,400 | - |

The four vectors take 16 × 1,209,128,960 = 19,346,063,360 bytes. The reader held 79,298,560 bytes (75.6 MiB) more than that, within the 256 MiB allowance. Its save added nothing to its peak, as expected from staging one 64 KiB chunk. The writer's peak is about five vectors (24,182,579,200 bytes), the weights, both moments, the gradient and the average, plus 563,617,792 bytes of other data. The reader's working set of about two file sizes is the mapped file next to the vectors it filled.

Times from the same run (informal): the writer took 17.0 s to open, 69.8 s and 65.1 s for the two steps (losses 6.0812397 and 6.2656326) and 10.4 s to save. The reader took 31.8 s to open and 16.1 s to save.

The file crosses four 2^32-byte offsets. Both files being identical, after a reload that had to materialize every vector from its offset, shows that values on both sides of each offset were written and read back unchanged.

A first attempt at `0d1043e` stopped on a script error (`OrderedDictionary` has no `Clone`) before any worker started. [`attempt-1-result.json`](attempt-1-result.json) holds its preconditions only.

## Limits

- The issue's target of host memory "under two vectors" is not met if it means the whole process: the reload holds all four vectors of the file, as the reader materializes every vector it loads. What is bounded is the memory beyond them (75.6 MiB measured on reload, none added by the save). A reader that streams the file without mapping it is not part of this change.
- Vocabulary 257, not the 32,768 planned for [#139](https://github.com/tribaxat/blood-torch/issues/139). That shape has 1,275,711,488 parameters and a file of 20,411,643,960 bytes with the average. Its lengths are checked by a Blood test, not by a run.
- CPU worker only. The CUDA worker shares the save and reload code, but its download of a 24x2048 state to the host was not run.
- No next update after the reload at this size. The identical second file covers the whole saved state (weights, moments, average, step and random state). A replay at scale belongs to [#138](https://github.com/tribaxat/blood-torch/issues/138) and [#139](https://github.com/tribaxat/blood-torch/issues/139).
- No full volume was produced, so the worker's `disk_space` reply is covered only by the [reservation tests](../../runtime/snapshot_file_tests.blood).
- The run used the writer of `de40c49`. After the review, the writer stages the four magic bytes as zeros and writes them last, so an interrupted file is refused by every reader. The finished file has the same bytes, which `verify/snapshot-writers.ps1` checks against the library byte for byte; this large run was not repeated with that writer.
- One machine, one run, one seed.

## Repeat

After `pwsh -NoProfile -File runtime/build.ps1`, hold the bigmem lock, then run the check below. It needs about 43 GB of free disk and 26 GB of free memory and deletes both large files.

```powershell
pwsh -NoProfile -File verify/snapshot_large.ps1
```
