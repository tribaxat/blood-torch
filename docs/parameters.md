# Parameter names

This API is new in 0.5.0. It adds stable names to the `ParamSet` of the [reverse-mode tape](autograd.md). It saves and loads values as bytes (below). It does not freeze or optimize anything.

```blood
let ps = bloodtorch.ParamSet.new()
let w = ps.register("wte",bloodtorch.Tensor.zeros([4,3])?)?
ps.name(w)?                // "wte"
ps.find("wte")             // .Some(w)
ps.ids()                   // every ParamId, in registration order
ps.element_count()         // 12
```

| Function | Contract |
| --- | --- |
| `register(name, value)` | Adds a tensor under `name` and returns its `ParamId`. Fails with a `ParamError` before anything is allocated or stored. |
| `name(id)` | Returns the name. `UnknownParam` for an id the set does not hold. |
| `find(name)` | `Some(id)` or `None`. Exact, case-sensitive match. |
| `ids()` | Every id in registration order. The order never changes, because entries are never removed or reordered. |
| `element_count()` | Total elements over all entries. |
| `max_name_len()` | 128 bytes. |

## Names

A name is a non-empty `str` of at most 128 bytes, unique in its set, and it does not start with `#`. Refusals:

| `ParamError` | Cause |
| --- | --- |
| `EmptyName` | The name has no bytes. |
| `NameTooLong { len }` | More than 128 bytes. |
| `ReservedName` | Starts with `#`. |
| `DuplicateName { id }` | Another entry already has the name. `id` is that entry. |
| `UnknownParam` | `name` got an id from another set. |
| `Tape { error }` | `add` failed, for example on allocation. |

`add` still works and names the entry `#<index>`, such as `#0`. The `#` prefix is reserved, so a default name never collides with a chosen one.

## Tying

A tied parameter is one entry used in several places, such as an embedding reused as the output head. Register it once and pass its `ParamId` to `GradTape.param` for each use. Each use is a leaf of the tape, and all leaves add into the one gradient. Because the set holds one entry, `len`, `ids` and `element_count` count it once. Registering the same tensor twice makes two independent entries, which is not tying.

## Saving and loading

`ps.save()` returns the names, shapes and values as bytes, and `ps.load(bytes)` replaces the values of a set that has the same entries. `ParamSet.load_from` copies between two sets in one process. The two follow `Optimizer.save` and `Optimizer.load` (see [optimizers](optimizers.md)): the sizes come from the receiving set, never from a count in the bytes, and a refusal changes nothing.

`load` checks the whole file in a first pass that writes nothing, and writes only in a second pass. It fails with `ParamBytesError` and leaves every value and edit count as it was on:

| `ParamBytesError` | Cause |
| --- | --- |
| `Malformed { at }` | Wrong magic or version, a short file, trailing bytes, a name that is not UTF-8, or a NaN or infinity. `at` is the position reached. |
| `Mismatch` | Well formed, but another entry count, name, rank or dimension than the set. Same elements in another shape is refused. |
| `NonFinite` | `save` only: a value is NaN or infinite, so no file is written that `load` would refuse. |

A successful load is an edit, so a tape recorded before it is `Stale`. Gradients are not saved or loaded. There is no checksum: a flipped bit in a value that stays finite loads as a different number, so keep a digest beside the file if that matters.

### Byte format, version 1

Little endian. `ParamSet.format_version()` is 1. A reader must reject any other version.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | Magic `42 54 50 53` (`BTPS`) |
| 4 | 4 | Version, 1 |
| 8 | 4 | Entry count, `u32` |

Then for each entry, in registration order: name length `u32`, the name bytes, rank `u8`, each dimension as `u64`, and the values as `f32` bits in storage order. The size is fixed by the set: 12 bytes, plus per entry `4 + name + 1 + 8*rank + 4*elements`. Any other length is refused. `params_tests.blood` checks the bytes of a one-entry set, every prefix, one extra byte, a flipped version, a name of the wrong length, a NaN in the last entry, and other names, shapes and counts.
