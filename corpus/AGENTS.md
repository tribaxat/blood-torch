# Corpus record guide

Applies to `corpus/`. Follow the [root guide](../AGENTS.md). The folder holds the [record](README.md) of the training corpus and its [manifest](manifest.json), never corpus text.

- Keep `record.json` and `manifest.json` in step with `README.md`. Fill counts only from a real run and never estimate them.
- A change of corpus, revision, terms or split rule needs the owner's approval first. Record the date the terms pages were read.
- Check with `pwsh -NoProfile -File verify/corpus_record.ps1`. It downloads nothing.
- Add `-Shards <folder>` after an approved download.
- Add `-Benchmarks <folder>` to re-hash the 13 benchmark files. Name them `repository__path` with `/` as `_`. Without the option their hashes are not checked.
- `verify/corpus_counts.py` fills the counts. It is record-only and must never write corpus text.
- `verify/corpus_counts.py` needs Python with pyarrow. Use what is installed and install nothing without the owner's approval.
- Repeat the run after any change of split, method or benchmark list.
