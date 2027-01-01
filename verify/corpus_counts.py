"""Record-only helper for corpus/record.json: counts every cleaning step on the
downloaded FineWeb-Edu shards. It is not part of training or inference and its
output holds counts and document positions only, never corpus text.

Run with an isolated interpreter that can import pyarrow, for example
  py -V:Astral/CPython3.13.14 -I verify/corpus_counts.py --shards <folder> --libs <folder holding pyarrow> --out <json>

Method: the one in corpus/README.md, with a hashed index instead of the
quadratic reference in verify/corpus_record.ps1. The benchmark step uses the
same shingle test against one reference text per benchmark row (see
benchmark_references). --crosscheck N compares the indexed removals of the
first N documents with a quadratic reference written from the same rules;
planted copies of held-out, benchmark and training documents are appended to
the real stream and must be removed.
"""
import argparse, array, bisect, hashlib, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor

M64 = (1 << 64) - 1
PARTS = 64
WORD = re.compile('[a-z0-9]+')
SHARDS = ['000_00000.parquet', '001_00000.parquet']  # manifest order of the run subset
TOKENS = 1_000_000_000


def h64(s):
    # -I ignores PYTHONHASHSEED, so hash() differs between processes; use a fixed hash.
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'little')


def shingles(text):
    w = WORD.findall(text.lower())
    if len(w) < 8:
        return {' '.join(w)}
    return {' '.join(w[i:i + 8]) for i in range(len(w) - 7)}


def is_heldout(doc_id):
    return int.from_bytes(hashlib.sha256(doc_id.encode('utf-8')).digest()[:8], 'big') % 1000 == 0


def benchmark_references(folder):
    """One reference text per benchmark row: the prompt and every answer choice, joined by a space.
    Returns (texts, rows per file name). The answer key is a letter or index, so it adds no text."""
    texts, per = [], {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.parquet'):
            continue
        t = pq.ParquetFile(os.path.join(folder, name)).read().to_pylist()
        cols = set(t[0])
        for r in t:
            if 'endings' in r:                       # HellaSwag
                parts = [r['ctx']] + list(r['endings'])
            elif 'goal' in r:                        # PIQA
                parts = [r['goal'], r['sol1'], r['sol2']]
            elif 'question_stem' in r:               # OpenBookQA
                parts = [r['question_stem']] + list(r['choices']['text'])
            elif isinstance(r.get('choices'), dict):  # ARC
                parts = [r['question']] + list(r['choices']['text'])
            elif 'choices' in r:                     # MMLU
                parts = [r['question']] + list(r['choices'])
            else:
                raise SystemExit(f'unknown benchmark columns in {name}: {sorted(cols)}')
            texts.append(' '.join(parts))
        per[name] = len(t)
    return texts, per


def contained(n, ref_size, doc_size):
    return n > 0 and (n / ref_size >= 0.5 or n / doc_size >= 0.5)


# ---- workers ----
HIDX = HSIZE = BIDX = BSIZE = HELD = None


def build_index(docs):
    idx, size = {}, {}
    for g, t in docs:
        sh = shingles(t)
        size[g] = len(sh)
        for s in sh:
            v = idx.get(s)
            idx[s] = g if v is None else ((v,) if type(v) is int else v) + (g,)
    return idx, size


def init(hdocs, bdocs, held, libs):
    global HIDX, HSIZE, BIDX, BSIZE, HELD, pq
    sys.path.insert(0, libs)
    import pyarrow.parquet as pq
    HELD = held
    HIDX, HSIZE = build_index(hdocs)
    BIDX, BSIZE = build_index(bdocs)


def matches(idx, size, sh):
    cnt = {}
    for s in sh:
        v = idx.get(s)
        if v is None:
            continue
        for g in ((v,) if type(v) is int else v):
            cnt[g] = cnt.get(g, 0) + 1
    return any(contained(n, size[g], len(sh)) for g, n in cnt.items())


def process(task):
    """Stage A: held-out overlap, benchmark text, then prefix entries of the survivors for the near-duplicate join."""
    if task[0] == 'rg':
        _, path, rg, start, take = task
        texts = pq.ParquetFile(path).read_row_group(rg, columns=['text']).column(0).to_pylist()[:take]
        docs = [(start + i, t) for i, t in enumerate(texts) if start + i not in HELD]
    else:
        docs = task[1]
    removed, removed_b, parts, kept = [], [], [array.array('Q') for _ in range(PARTS)], 0
    for g, t in docs:
        sh = shingles(t)
        if matches(HIDX, HSIZE, sh):
            removed.append(g)
            continue
        if matches(BIDX, BSIZE, sh):
            removed_b.append(g)
            continue
        kept += 1
        hs = sorted({h64(s) for s in sh})
        n = len(hs)
        for h in hs[:n - (4 * n + 4) // 5 + 1]:  # prefix filter, exact for Jaccard 0.8
            parts[h % PARTS].extend((h, g << 32 | n))
    return removed, removed_b, kept, [p.tobytes() for p in parts]


def join_partition(path):
    """Stage B: pairs of documents sharing a prefix hash and passing the size filter."""
    a = array.array('Q')
    with open(path, 'rb') as f:
        a.frombytes(f.read())
    H, GN = a[0::2], a[1::2]
    order = sorted(range(len(H)), key=H.__getitem__)
    pairs, biggest, total, i = set(), 0, 0, 0
    while i < len(order):
        j = i
        while j < len(order) and H[order[j]] == H[order[i]]:
            j += 1
        if j - i > 1:
            grp = sorted((GN[k] >> 32, GN[k] & 0xFFFFFFFF) for k in order[i:j])
            biggest = max(biggest, len(grp))
            for x in range(len(grp)):
                gx, nx = grp[x]
                for y in range(x + 1, len(grp)):
                    gy, ny = grp[y]
                    total += 1
                    if gx != gy and 5 * min(nx, ny) >= 4 * max(nx, ny):
                        pairs.add(gx << 32 | gy)
        i = j
    return array.array('Q', pairs).tobytes(), biggest, total


def hash_sets(task):
    """Stage C input: sorted hash set of each wanted document of one row group."""
    if task[0] == 'docs':
        texts = task[1]
    else:
        path, rg, start, take, want = task
        t = pq.ParquetFile(path).read_row_group(rg, columns=['text']).column(0).to_pylist()
        texts = {g: t[g - start] for g in want}
    return {g: array.array('Q', sorted({h64(s) for s in shingles(x)})).tobytes() for g, x in texts.items()}


# ---- main ----
def read_texts(path, rg, start, take, want):
    t = pq.ParquetFile(path).read_row_group(rg, columns=['text']).column(0).to_pylist()
    return {g: t[g - start] for g in want}


def reference(docs, heldout, bench):
    """Quadratic reference for the same rules; docs and heldout are lists of (id, text)."""
    hs = [shingles(t) for _, t in heldout]
    bs = [shingles(t) for _, t in bench]
    steps = {'heldout_overlap': [], 'benchmark': [], 'near_duplicate': []}
    kept = []
    for i, t in docs:
        s = shingles(t)
        if any(contained(len(h & s), len(h), len(s)) for h in hs):
            steps['heldout_overlap'].append(i)
            continue
        if any(contained(len(b & s), len(b), len(s)) for b in bs):
            steps['benchmark'].append(i)
            continue
        dup = False
        for k in kept:
            n = len(k[1] & s)
            if n and n / (len(k[1]) + len(s) - n) >= 0.8:
                dup = True
                break
        if dup:
            steps['near_duplicate'].append(i)
        else:
            kept.append((i, s))
    return steps


def main():
    global LIBS
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', required=True)
    ap.add_argument('--benchmarks', required=True, help='folder of the benchmark Parquet files')
    ap.add_argument('--libs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tmp', required=True, help='new empty folder for hashed partitions; removed at the end')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--crosscheck', type=int, default=0)
    ap.add_argument('--limit-groups', type=int, default=0, help='debug: stop after this many row groups')
    a = ap.parse_args()
    LIBS = a.libs
    sys.path.insert(0, LIBS)
    import pyarrow, pyarrow.parquet as pq_
    global pq
    pq = pq_
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)

    # Pass 0: ids and token counts in manifest order.
    files = [os.path.join(a.shards, s) for s in SHARDS]
    groups, ids, toks, rows = [], [], [], 0  # groups: (file, rg, start, rows)
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=['id', 'token_count'])
            ids += t.column('id').to_pylist()
            toks += t.column('token_count').to_pylist()
            groups.append((f, rg, rows, t.num_rows))
            rows += t.num_rows
    total_rows, run = rows, 0
    n_sub = 0
    for tk in toks:
        if run + tk > TOKENS:
            break
        run += tk
        n_sub += 1
    log(f'rows {total_rows}, subset documents {n_sub}, subset tokens {run}, duplicate ids {total_rows - len(set(ids))}')
    held = {g for g in range(n_sub) if is_heldout(ids[g])}
    held_tokens = sum(toks[g] for g in held)
    log(f'held-out {len(held)} documents, {held_tokens} tokens')

    btexts, bper = benchmark_references(a.benchmarks)
    bdocs = list(enumerate(btexts))
    log(f'benchmark references {len(bdocs)} from {len(bper)} files')

    # Held-out texts.
    hdocs = []
    for f, rg, start, n in groups:
        want = [g for g in range(start, min(start + n, n_sub)) if g in held]
        if want:
            hdocs += sorted(read_texts(f, rg, start, n, want).items())
    tasks = [('rg', f, rg, start, min(n, n_sub - start)) for f, rg, start, n in groups if start < n_sub]
    if a.limit_groups:
        tasks = tasks[:a.limit_groups]
    # Planted documents appended after the real ones (positions n_sub and up); never counted.
    train_g = next(g for g in range(1, n_sub) if g not in held)
    train_text = read_texts(*next((f, rg, s, n) for f, rg, s, n in groups if s <= train_g < s + n), [train_g])[train_g]
    h0, h1, h2 = hdocs[0][1], hdocs[1][1], hdocs[2][1]
    b0, b1, b2 = btexts[0], btexts[len(btexts) // 2], btexts[-1]
    bw = b2.split(' ')
    w0 = h0.split(' ')
    w2 = h2.split(' ')
    plants = {
        'heldout_exact': h0,
        'heldout_one_word_changed': ' '.join(w0[:len(w0) // 2] + ['zzplanted'] + w0[len(w0) // 2 + 1:]),
        'heldout_embedded': train_text[:3000] + ' ' + h1 + ' ' + train_text[3000:6000],
        'heldout_fifth_only': ' '.join(w2[:max(8, len(w2) // 5)]) + ' ' + ' '.join(f'qx{i}' for i in range(4 * len(w2))),
        'training_exact': train_text,
        'benchmark_exact': b0,
        'benchmark_embedded': train_text[:3000] + ' ' + b1 + ' ' + train_text[3000:6000],
        'benchmark_quarter_only': ' '.join(bw[:max(8, len(bw) // 4)]) + ' ' + ' '.join(f'qy{i}' for i in range(4 * len(bw))),
    }
    names = list(plants)
    tasks.append(('docs', [(n_sub + i, plants[k]) for i, k in enumerate(names)]))

    os.makedirs(a.tmp)
    files_out = [open(os.path.join(a.tmp, f'p{p:02d}.bin'), 'wb') for p in range(PARTS)]
    removed_heldout, removed_bench, kept_count = [], [], 0
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(hdocs, bdocs, held, LIBS)) as ex:
        for i, (rem, remb, kept, parts) in enumerate(ex.map(process, tasks, chunksize=1)):
            removed_heldout += rem
            removed_bench += remb
            kept_count += kept
            for fo, b in zip(files_out, parts):
                fo.write(b)
            if i % 100 == 0:
                log(f'stage A {i}/{len(tasks)}')
        for fo in files_out:
            fo.close()
        log(f'stage A done: held-out overlap removed {len(removed_heldout)}, benchmark removed {len(removed_bench)}, survivors {kept_count}')

        # Stage B.
        pairs, biggest, total = set(), 0, 0
        for pb, big, tot in ex.map(join_partition, [os.path.join(a.tmp, f'p{p:02d}.bin') for p in range(PARTS)]):
            arr = array.array('Q')
            arr.frombytes(pb)
            pairs.update(arr)
            biggest, total = max(biggest, big), total + tot
        log(f'stage B done: {len(pairs)} candidate pairs, largest group {biggest}, {total} pair tests')
        for p in range(PARTS):
            os.remove(os.path.join(a.tmp, f'p{p:02d}.bin'))

        # Stage C: exact Jaccard of the candidate pairs.
        docs_needed = sorted({k >> 32 for k in pairs} | {k & 0xFFFFFFFF for k in pairs})
        starts = [s for _, _, s, _ in groups]
        htasks = {}
        for g in docs_needed:
            if g < n_sub:
                htasks.setdefault(bisect.bisect_right(starts, g) - 1, []).append(g)
        plant_text = {n_sub + i: plants[k] for i, k in enumerate(names)}
        sets = {}
        jobs = [(groups[i][0], groups[i][1], groups[i][2], groups[i][3], w) for i, w in htasks.items()] + [('docs', plant_text)]
        for r in ex.map(hash_sets, jobs):
            sets.update(r)
    edges = {}
    by_i = {}
    for k in pairs:
        by_i.setdefault(k >> 32, []).append(k & 0xFFFFFFFF)
    cache = {}
    def arr(g):
        x = array.array('Q')
        x.frombytes(sets[g])
        return x
    for i, js in by_i.items():
        si = set(arr(i))
        for j in js:
            n = len(si.intersection(arr(j)))
            if n and n / (len(si) + len(sets[j]) // 8 - n) >= 0.8:
                edges.setdefault(j, []).append(i)
    removed_dup = set()
    for j in sorted(edges):
        if any(i not in removed_dup for i in edges[j]):
            removed_dup.add(j)
    log(f'stage C done: {sum(len(v) for v in edges.values())} verified pairs, near-duplicates removed {len(removed_dup)}')

    real_heldout_rem = [g for g in removed_heldout if g < n_sub]
    real_bench = [g for g in removed_bench if g < n_sub]
    real_dup = sorted(g for g in removed_dup if g < n_sub)
    planted = {k: ('heldout_overlap' if n_sub + i in removed_heldout else 'benchmark' if n_sub + i in removed_bench else 'near_duplicate' if n_sub + i in removed_dup else 'kept')
               for i, k in enumerate(names)}
    res = {
        'pyarrow': pyarrow.__version__, 'python': sys.version.split()[0],
        'rows_in_shards': total_rows, 'duplicate_ids': total_rows - len(set(ids)),
        'subset_documents': n_sub, 'subset_tokens': run,
        'heldout_documents': len(held), 'heldout_tokens': held_tokens,
        'training_documents': n_sub - len(held),
        'heldout_overlap_removed': len(real_heldout_rem),
        'after_heldout_overlap': n_sub - len(held) - len(real_heldout_rem),
        'benchmark_references': len(bdocs), 'benchmark_rows_per_file': bper,
        'benchmark_removed': len(real_bench),
        'after_benchmark': n_sub - len(held) - len(real_heldout_rem) - len(real_bench),
        'near_duplicate_removed': len(real_dup),
        'after_near_duplicate': n_sub - len(held) - len(real_heldout_rem) - len(real_bench) - len(real_dup),
        'after_near_duplicate_tokens': run - held_tokens - sum(toks[g] for g in real_heldout_rem + real_bench + real_dup),
        'candidate_pairs': len(pairs), 'largest_prefix_group': biggest,
        'planted': planted,
    }
    if a.crosscheck:
        # First N documents, 100 held-out removals, 300 benchmark removals and 300 duplicate removals, plus every document
        # an edge of these reaches, so no omitted document can change a compared status.
        subset = {g for g in range(a.crosscheck) if g not in held}
        subset |= set(sorted(real_heldout_rem)[:100]) | set(sorted(real_bench)[:300]) | set(sorted(g for g in edges if g < n_sub)[:300])
        todo = list(subset)
        while todo:
            for i in edges.get(todo.pop(), ()):
                if i < n_sub and i not in subset:
                    subset.add(i)
                    todo.append(i)
        want_g = sorted(subset)
        texts = {}
        for f, rg, start, n in groups:
            w = [g for g in want_g if start <= g < start + n]
            if w:
                texts.update(read_texts(f, rg, start, n, w))
        ref = reference([(g, texts[g]) for g in want_g], [(g, t) for g, t in hdocs], bdocs)
        got = {'heldout_overlap': sorted(g for g in real_heldout_rem if g in subset), 'benchmark': sorted(g for g in real_bench if g in subset), 'near_duplicate': sorted(g for g in real_dup if g in subset)}
        res['crosscheck'] = {'documents': len(want_g), 'reference': {s: len(v) for s, v in ref.items()},
                             'indexed': {s: len(v) for s, v in got.items()}, 'identical': ref == got}
        log(f"crosscheck {res['crosscheck']}")
    res['removed_positions'] = {'heldout_overlap': sorted(real_heldout_rem), 'benchmark': sorted(real_bench), 'near_duplicate': real_dup}
    with open(a.out, 'w') as f:
        json.dump(res, f)
    log('done ' + json.dumps({k: v for k, v in res.items() if k != 'removed_positions'}))


if __name__ == '__main__':
    main()
