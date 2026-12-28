# Single-GPU size ladder

[Predeclared budgets and stop conditions](../../docs/ladder.md) · [Manifest and fixture hashes](manifest.json) · [All update windows](windows.csv) · [Memory samples](memory.csv)

On 28 December 2026, each FP32 byte model ran one smoke step, saved a full BTR3 snapshot, replayed the next step in a new process and completed a total of 32 updates. All three exports independently reloaded on CPU and exactly matched the final held-out score. No stage reached a stop condition. These are short smoke and qualification runs on a single RTX 3090. They do not demonstrate convergence or combined support for every feature.

| Shape | Parameters | Initial → final bits/byte | Step-2 loss error | Training ms | Wall ms | Targets/s | Max worker RAM, bytes | Sampled GPU increase, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [10×512](10x512.json) | 31,656,448 | 8.3258 → 2.0772 | 1.7e-6 | 346.69 | 7,401 | 47,258 | 920,805,376 | 1,243 |
| [12×672](12x672.json) | 65,306,976 | 8.1791 → 2.5669 | 1.4e-6 | 665.16 | 12,486 | 24,632 | 1,728,438,272 | 2,033 |
| [16×800](16x800.json) | 123,253,600 | 8.3026 → 3.5119 | 2.3e-6 | 1,135.98 | 20,774 | 14,423 | 3,119,136,768 | 3,363 |

The final stage qualifies the approximate 125M class at **123,253,600** parameters. Its resume file occupied 1,479,043,268 bytes. No larger model was attempted. This does not establish an upper memory limit.

Each stage used seed 42, rate 0.0003, 4×128 and the same 127 held-out bytes. Count 16,384 targets including the smoke step and resumed step 2, excluding the duplicate control. Timing sums JSON update requests through replies, including sampling, with no warmup. Wall time also includes model initialization, scoring, a control update, two file writes, hashing, restart, memory probes and CPU reload. RAM is the largest process peak working set observed across workers. Device readings are the highest whole-device memory.used samples minus the prelaunch sample. They can miss transient allocations.

Build the CLI and both workers at e31d84a and run `pwsh -NoProfile -File verify/ladder.ps1 -Gpu` on a quiet host. Omit `-Gpu` for the CPU CI fixture. The [script](../../verify/ladder.ps1) generates its two synthetic documents. Models and private logs stay under runs.
