# Parameter names

This API is unreleased. It adds stable names to the `ParamSet` of the [reverse-mode tape](autograd.md). It does not load, save, freeze or optimize anything.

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
