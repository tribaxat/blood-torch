# Corpus record for the 1B-token run

Record for [#137](https://github.com/tribaxat/blood-torch/issues/137), part of the 1B roadmap. [#136](https://github.com/tribaxat/blood-torch/issues/136) and [#139](https://github.com/tribaxat/blood-torch/issues/139) use it. The machine-readable parts are [record.json](record.json) and [manifest.json](manifest.json). Check them with `pwsh -NoProfile -File verify/corpus_record.ps1`. No corpus text and no download is part of the repository.

Status: the choice, the terms, the split, the methods and the manifest are fixed. The counts before and after each step are **pending**, because they need the corpus text. Nothing here is estimated.

## The corpus

The owner chose (per the owner's instruction for this delivery on 2026-12-31; the issue thread holds no comment, so a link to the owner's approval is **pending** and must be added before merge) [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), config `sample-10BT`, at dataset revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (2025-07-11). It holds educational English web pages that FineWeb's classifier scored 3 or more, taken from Common Crawl. The config is a random sample of about 10 billion GPT-2 tokens in 14 Parquet files, 28,518,193,415 bytes. The run uses the first 1,000,000,000 tokens in manifest order, summed from each document's `token_count`. At the dataset's average of about 0.35 tokens per byte, that is all of `sample/10BT/000_00000.parquet` and about a third of `001_00000.parquet`. Both files must be downloaded whole, 4,305,041,546 bytes. The other 12 files are not used.

## Terms

All three pages were read on 2026-12-31. Summaries are in [record.json](record.json).

| Source | What it settles |
| --- | --- |
| [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) | Licenses the database and database rights, with commercial use and derivative databases allowed. Public redistribution needs the licence or its URI and existing notices. A public work made from it needs a notice of the source. It does **not** cover rights in individual contents. |
| [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use) | The crawled pages may carry their owners' terms. Users respect third-party rights and follow the law, and indemnify Common Crawl for claims, including from AI training. It advises counsel before commercial use. |
| Dataset card | Declares ODC-By 1.0 plus the Common Crawl terms. |

Every file of the config falls under the same terms, so no file is excluded for unclear terms. What stays **unclear** are the rights of each web page, which no part of the record clears. The record excludes no page because it carries no per-page licence. The owner must accept this risk or limit the use of trained weights before they are published; the record keeps `risk_acceptance` as `pending` until then. Redistributing a derived training set needs the ODC-By notice. This is a reading of the pages, not legal advice.

## Held-out split

A document is held out when SHA-256 of its UTF-8 `id`, taken as the first 8 bytes in big-endian order modulo 1000, is 0. That is about 0.1 percent of documents, about 1,000,000 tokens. The rule needs no stored list and does not depend on order. No training document may share an id, an exact normalized text or a near-duplicate with a held-out document. Training documents that do are removed. Held-out documents are never removed.

Only the method is checked so far, on a synthetic fixture of 19 training documents where planted copies are found. That the real training data shares nothing with the real held-out set is **unverified** until the corpus is downloaded and the hashed index reproduces the fixture results.

## Cleaning

The [reference implementation](../verify/corpus_record.ps1) defines the method. Text is lowercased and cut into words of the ASCII letters and digits. A document is its set of 8-word windows, or one shingle if it has fewer than 8 words.

1. **Held-out overlap.** Remove a training document when the windows it shares with a held-out document are 0.5 or more of either document's windows. This finds exact copies, copies with a few words changed and a held-out text embedded in a longer document.
2. **Benchmark text.** The same test against the text of public benchmarks. Proposed: HellaSwag, ARC, MMLU, PIQA and OpenBookQA. Their files are not downloaded yet and each needs the owner's approval with source and size.
3. **Near-duplicates within training.** Remove the later of two documents whose window Jaccard similarity is 0.8 or more.

The check [verify/corpus_record.ps1](../verify/corpus_record.ps1) plants a copy, a one-word change and an embedded copy of held-out documents, a benchmark copy, a near-duplicate pair and a short exact copy, into 10 synthetic training documents, plus one document sharing under half of its text with a held-out document. All planted items are found and removed, 13 clean documents stay including the partial overlap, and a control without the held-out set removes nothing. The reference implementation is quadratic. A run on 1B tokens needs a hashed index and must give the same removals on that fixture.

## Counts

Pending. Fill in `before` and `after` of each step in [record.json](record.json) after the download. The check demands that `after` never exceeds `before` and that each step starts where the previous one ended.

| Step | Documents before | After |
| --- | --- | --- |
| First 1,000,000,000 tokens | pending | pending |
| Held-out carve | pending | pending |
| Held-out overlap | pending | pending |
| Benchmark text | pending | pending |
| Near-duplicates | pending | pending |

## Manifest

[manifest.json](manifest.json) lists all 14 files with size and SHA-256. The hash is the Hugging Face LFS object id, read from the Hub API without downloading any file. It has not yet been recomputed from downloaded bytes. `verify/corpus_record.ps1 -Shards <folder>` hashes the downloaded files and fails on any difference in size or content. The self-test flips one byte of a synthetic file and requires the failure.
