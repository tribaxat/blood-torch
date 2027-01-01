# Corpus record for the 1B-token run

Record for [#137](https://github.com/tribaxat/blood-torch/issues/137), part of the 1B roadmap. [#136](https://github.com/tribaxat/blood-torch/issues/136) and [#139](https://github.com/tribaxat/blood-torch/issues/139) use it. The machine-readable parts are [record.json](record.json) and [manifest.json](manifest.json). Check them with `pwsh -NoProfile -File verify/corpus_record.ps1`. No corpus text and no download is part of the repository.

Status: the choice, the terms, the split, the methods and the manifest are fixed. The two shards in use were downloaded with the owner's approval, and their hashes match the manifest. The 13 benchmark evaluation files (used for decontamination only) were downloaded with the owner's approval and match their recorded hashes. All counts, including the benchmark step and the final near-duplicate count, come from one run on 2027-01-01. Nothing here is estimated. The owner's choice of corpus and acceptance of the per-page rights risk are recorded in [a comment on the issue](https://github.com/tribaxat/blood-torch/issues/137#issuecomment-8280254779). One upstream licence file was not read, as stated below.

## The corpus

The owner chose (decision of 2026-12-31, [recorded on the issue](https://github.com/tribaxat/blood-torch/issues/137#issuecomment-8280254779)) [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), config `sample-10BT`, at dataset revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (2025-07-11). It holds educational English web pages that FineWeb's classifier scored 3 or more, taken from Common Crawl. The config is a random sample of about 10 billion GPT-2 tokens in 14 Parquet files, 28,518,193,415 bytes. The run uses the first 1,000,000,000 tokens in manifest order, summed from each document's `token_count`. At the dataset's average of about 0.35 tokens per byte, that is all of `sample/10BT/000_00000.parquet` and about a third of `001_00000.parquet`. Both files must be downloaded whole, 4,305,041,546 bytes. The other 12 files are not used.

## Terms

All three pages were read on 2026-12-31. Summaries are in [record.json](record.json).

| Source | What it settles |
| --- | --- |
| [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) | Licenses the database and database rights, with commercial use and derivative databases allowed. Public redistribution needs the licence or its URI and existing notices. A public work made from it needs a notice of the source. It does **not** cover rights in individual contents. |
| [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use) | The crawled pages may carry their owners' terms. Users respect third-party rights and follow the law, and indemnify Common Crawl for claims, including from AI training. It advises counsel before commercial use. |
| Dataset card | Declares ODC-By 1.0 plus the Common Crawl terms. |

Every file of the config falls under the same terms, so no file is excluded for unclear terms. What stays **unclear** are the rights of each web page, which no part of the record clears. The record excludes no page because it carries no per-page licence. The owner accepted this risk on 2027-01-01 ([comment](https://github.com/tribaxat/blood-torch/issues/137#issuecomment-8280254779)), as `risk_acceptance` in the record shows. The acceptance is required before trained weights are published. Redistributing a derived training set needs the ODC-By notice. This is a reading of the pages, not legal advice.

## Benchmark files

The owner approved the download of the evaluation splits of five benchmarks, 13 Parquet files and 18,026,527 bytes, in chat on 2027-01-01. The train splits were not downloaded and are not checked. The text is used only to find and remove training documents. It is never training data, and none of it is committed: [record.json](record.json) holds names, sizes, revisions, row counts and SHA-256 only. Each file was re-hashed against its recorded value before the run.

| Benchmark | Files | Rows | Reference document of a row | Licence as read on 2027-01-01 |
| --- | --- | --- | --- | --- |
| HellaSwag (`Rowan/hellaswag`) | validation, test | 20,045 | `ctx` and the four `endings` | Card says MIT. The upstream LICENSE file was **not read**: GitHub answered HTTP 451 for that repository and the raw file answered 404. |
| ARC (`allenai/ai2_arc`) | Challenge and Easy, validation and test | 4,417 | `question` and the `choices.text` | Card header says CC BY-SA 4.0. Its licensing section is empty and names no upstream. |
| MMLU (`cais/mmlu`, config `all`) | dev, validation, test | 15,858 | `question` and the four `choices` | Card says MIT. The upstream LICENSE file was read: MIT, Dan Hendrycks 2020. |
| PIQA (`ybisk/piqa`) | validation, test | 4,922 | `goal`, `sol1` and `sol2` | Unknown per the card. The card was read on `main`, because its raw file at the pinned revision answered 404. It says the prompts were inspired by instructables.com and gives that site no licence. |
| OpenBookQA (`allenai/openbookqa`, config `main`) | validation, test | 1,000 | `question_stem` and the `choices.text` | Unknown per the card, which leaves the section empty. |

The reference document of a row is the prompt and every answer choice joined by a space, the reading of "question, passage and answer text" that the parquet columns allow (HellaSwag's context is its passage). The answer key is a letter or an index and adds no text. The revision, the exact fields and the wording of each licence are in [record.json](record.json). The licences are those of the benchmarks, not of the training corpus. Their source text may carry terms of its own that no card states. This is a reading of the cards, not legal advice.

## Held-out split

A document is held out when SHA-256 of its UTF-8 `id`, taken as the first 8 bytes in big-endian order modulo 1000, is 0. That is about 0.1 percent of documents, about 1,000,000 tokens. The rule needs no stored list and does not depend on order. No training document may share an id, an exact normalized text or a near-duplicate with a held-out document. Training documents that do are removed. Held-out documents are never removed.

The rule carved 1,034 of the 965,086 documents of the subset (0.107 percent), 1,162,254 tokens. No id occurs twice in the two shards. The method is checked on a synthetic fixture of 19 training documents and on the real shards with planted copies (see [Counts](#counts)). Every training document that matched a held-out document in the run was removed, 80 of them. The isolation holds for the methods above only: a shorter overlap, a translation or a paraphrase is not found.

## Cleaning

The [reference implementation](../verify/corpus_record.ps1) defines the method. Text is lowercased and cut into words of the ASCII letters and digits. A document is its set of 8-word windows, or one shingle if it has fewer than 8 words.

1. **Held-out overlap.** Remove a training document when the windows it shares with a held-out document are 0.5 or more of either document's windows. This finds exact copies, copies with a few words changed and a held-out text embedded in a longer document.
2. **Benchmark text.** The same test against the 46,242 reference documents of the [benchmark files](#benchmark-files): HellaSwag, ARC, MMLU, PIQA and OpenBookQA, evaluation splits only. It runs after the held-out step and before the near-duplicate step.
3. **Near-duplicates within training.** Remove the later of two documents whose window Jaccard similarity is 0.8 or more.

The check [verify/corpus_record.ps1](../verify/corpus_record.ps1) plants a copy, a one-word change and an embedded copy of held-out documents, a benchmark copy, a near-duplicate pair and a short exact copy, into 10 synthetic training documents, plus one document sharing under half of its text with a held-out document. All planted items are found and removed, 13 clean documents stay including the partial overlap, and a control without the held-out set removes nothing. The reference implementation is quadratic. The run on the real shards uses a hashed index, described under [Counts](#counts).

## Counts

Run on 2027-01-01 on the two downloaded shards, 1,455,000 documents, and the 13 benchmark files. The subset is the documents in manifest order while the sum of `token_count` stays at or below 1,000,000,000: the first 965,086 documents, 999,998,963 tokens. Counts are documents.

| Step | Documents before | After | Removed |
| --- | --- | --- | --- |
| First 1,000,000,000 tokens | 1,455,000 | 965,086 | 489,914 not used |
| Held-out carve | 965,086 | 964,052 | 1,034 held out |
| Held-out overlap | 964,052 | 963,972 | 80 |
| Benchmark text | 963,972 | 963,942 | 30 |
| Near-duplicates | 963,942 | 959,232 | 4,710 |

The 959,232 documents that remain hold 993,446,346 tokens, summed from `token_count`. The near-duplicate step ran after the benchmark step. It removed 4,710 documents, the same number as in the earlier run without that step. The check demands that `after` never exceeds `before`, that each step starts where the previous one ended, and that the counts match the run.

How the run was made. [verify/corpus_counts.py](../verify/corpus_counts.py) is a record-only helper outside the training path. It ran with CPython 3.13.14 (`-I`) and pyarrow 27.0.0, taken in place from an unpacked wheel in the machine's uv cache, with nothing installed; a reproducer needs CPython 3.13 and pyarrow 27.0.0 from any source, which this repository neither pins nor installs. The helper output is not committed: `counts_run` holds its counts, and `verify/corpus_record.ps1` ties them to the step counts but cannot re-run the 1,000,000,000-token run, so the 80, 30 and 4,710 removals rest on the 2027-01-01 run. The command is in `counts_run` of [record.json](record.json). The helper finds the held-out documents from the id, tests every training document against an index of the held-out 8-word windows and then an index of the benchmark windows, and finds near-duplicates among the survivors with a prefix filter on 64-bit window hashes (exact for Jaccard 0.8). That gave 2,297,943 candidate pairs, each verified with the exact Jaccard of its two hash sets, of which 4,736 passed. A hash collision could only merge two windows. The later document of a pair is removed only when its partner was kept, as in the reference. A quadratic reference of the same rules and the helper agree on 2,206 real documents (the first 1,500 of the subset, all 80 held-out removals, all 30 benchmark removals, 300 near-duplicate removals and their partners, against all 46,242 references): 80 held-out, 30 benchmark and 300 near-duplicate removals in both.

Isolation check on the real shards. Eight documents were appended to the real training stream and went through the same code. A copy of a real held-out document under a new id, the same copy with one word replaced, and a held-out document inside a longer text were all found and removed at the held-out overlap step. One fifth of a held-out document followed by unrelated text was kept, as it must be. A copy of a real benchmark reference and one inside a longer training text were removed at the benchmark step. One quarter of a benchmark reference followed by unrelated text was kept. A copy of a real training document was removed as a near-duplicate. The planted documents are not in the counts. The helper lowercases with Python's `str.lower` and the PowerShell reference with the invariant culture. They agree on ASCII, and other characters were not compared.

## Manifest

[manifest.json](manifest.json) lists all 14 files with size and SHA-256. The hash is the Hugging Face LFS object id, read from the Hub API without downloading any file. For the two shards in use it was recomputed from the downloaded bytes on 2027-01-01 and matches. The other 12 files are not downloaded, so their hashes are still the Hub's. `verify/corpus_record.ps1 -Shards <folder>` hashes the downloaded files and fails on any difference in size or content. The self-test flips one byte of a synthetic file and requires the failure.
