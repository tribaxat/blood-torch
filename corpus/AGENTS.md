# Corpus record guide

Applies to `corpus/`. Follow the [root guide](../AGENTS.md). The folder holds the [record](README.md) of the training corpus and its [manifest](manifest.json), never corpus text.

- Keep `record.json` and `manifest.json` in step with `README.md`. Fill counts only from a real run and never estimate them.
- A change of corpus, revision, terms or split rule needs the owner's approval first. Record the date the terms pages were read.
- Check with `pwsh -NoProfile -File verify/corpus_record.ps1`. It downloads nothing. Add `-Shards <folder>` after an approved download, and `-Benchmarks <folder>` to re-hash the 13 benchmark files (named `repository__path` with `/` as `_`; without it their hashes are not checked). `verify/corpus_counts.py` fills the counts. It is record-only, needs Python with pyarrow (use what is installed; install nothing without the owner's approval) and must never write corpus text. Repeat the run after any change of split, method or benchmark list.
