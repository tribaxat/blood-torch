# Benchmark evidence guide

Applies to `benchmarks/`. Follow the [root guide](../AGENTS.md). These files are recorded evidence.

## Rules

- Never edit, regenerate or reformat a recorded CSV, JSON, JSONL or log file. Put a new run in a new directory.
- Keep failed runs, slow outliers and missed targets. State them in the report.
- Write the protocol before measuring. Existing ones are listed in the [documentation index](../docs/README.md#measurement-protocols).
- Run one benchmark at a time, separately from builds and checks. Select the script in the [verification guide](../verify/AGENTS.md). Launch the driver directly and follow its own idle guard. Never bypass it or add another waiting period. Record a refusal, preserve partial results under `runs/` and retry in a fresh run.
- Update the relevant guide with a versioned link to the new report. Leave earlier raw data intact and distinguish a smoke run from measured evidence.
- Each new directory needs a `README.md` that covers the result, its limits and how to repeat it, plus the raw data.
- Record the revision and whether the checkout was clean, GPU and driver, CPU, software versions, input hashes, timing boundaries, every measured window and held-out loss.
- Every number in a report must come from a file in the same directory or a linked one.
- Compare only runs with the same workload, device and timing boundaries. The v0.2 standalone, v0.3 worker and v0.4 matched results use different protocols.
- Report quality next to speed. A fixed-update throughput result does not show time to equal quality.
- Check raw files for usernames, local paths and private text before committing.

After a change here, run `pwsh -NoProfile -File verify/test-baseline.ps1`. It validates the v0.3.1 archive only.
