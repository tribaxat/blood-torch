# v0.4.0 file recheck

Raw result of `./verify/v040-checkpoints.ps1` for the [0.5.0 release notes](../../docs/release-0.5.0.md#recheck-v040-files). The files were written by the v0.4.0 tag and read by the current build. It is a compatibility check. It records no timing. The recorded values are the compared JSON text. The worker returns U+FFFD for bytes that are not valid UTF-8, so generated samples show it.

| Item | Value |
| --- | --- |
| Tag | v0.4.0, commit `78e945f70a8cfef61e4a02e851f8f205cb92520f` |
| Current revision | `ad3d05fea556a0916b37f96fe7da4e489c72a2f7`, clean checkout (see [results.json](results.json)) |
| Checks | 30 compared, 30 equal, 0 mismatches ([summary](summary.txt)) |
| Platform | Windows x64, CPU worker with the default group counts of each case |
| Input | The generated text `A little tree. ` repeated 64 times, seed 42, one update at rate 0.002 |

[results.json](results.json) holds every check with the value from the v0.4.0 build and from the current build. They are compared as exact JSON text. The SHA-256 of each file written by the v0.4.0 build, which the current build reproduced byte for byte:

| Case | SHA-256 |
| --- | --- |
| BT01 | `6aa37e617b96008aa56829175c4b9ca09a26819d0c2e073deddc27c2dfd569fd` |
| BT02 | `3791e9326a9fb0689f301c091bb5d11b9f731f5defe3576739865a064d6b7b3e` |
| BTR1 | `9f7c8f8eec45355c02bfbadc7b039d1baf2e65f3f34b85e5f6f5e4549b8f262b` |
| BTR2 | `db17690c64615a8fe0d31b46d514e4b15d87307ca726c661c410dc6de3ed15ec` |
| BT03 | `ab2ec340523814e64e40b3c38d4420d726fb926e57d999e0f9c5f7c96876c366` |
| BTR3 | `7885191b0a07bcade4b3d47b8f1ed9957b4bf893e3c2e6e164844b3ad621bfda` |
| BTR3 with 4 rows | `a4185547f8e741d8a77629fbf1f8a1c50cfc922bf6ae3186842f7276d3e7482c` |
| CLI BT01 (`train small 5`) | `af58c4599ce35a303c060e951c5133459cec5c70a9e1bc4d54b908ccc8c75c01` |
| CLI BT03 (`train-v3 1x32 5`) | `56737547f779baa3b636e1eea11daf1f794ec8e5b55281d32580ada96e3c3b1b` |

The first four match the v0.3.1 hashes that `./verify/snapshots.ps1` checks.

## Limits

The run covers the CPU only, on one machine. It did not load the files on CUDA. The generated text is short, so the scores are not model quality. The revision above is the commit before the one that records this evidence, which changes only files under `benchmarks/v040-checkpoints/`.

## Repeat

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File runtime/build.ps1
pwsh -NoProfile -File verify/v040-checkpoints.ps1
```

The script needs the `v0.4.0` tag in the local clone and writes its files into a new folder under `runs/`.
