# Optimizers and learning-rate schedules

This API is new in 0.5.0. An `Optimizer` updates the entries of a [`ParamSet`](parameters.md) from the gradients that the [tape](autograd.md) left in it. It adds no tape operation.

```blood
let ps = bloodtorch.ParamSet.new()
let w = ps.register("w",bloodtorch.Tensor.zeros([3])?)?
let schedule = bloodtorch.Schedule.Linear { peak: 0.1, warmup: 100, total: 1000, floor: 0.01 }
let opt = bloodtorch.Optimizer.new(ps,.Adamw,schedule,0.05,.Some(1.0),0.95)?
// per batch: build a graph, then
t.backward(mut ps,loss)?
let norm = opt.step(mut ps)?   // global gradient norm before clipping
ps.zero_grad()                 // explicit: step never clears gradients
```

## Settings

`Optimizer.new(ps, kind, schedule, decay, clip, beta2)` fails with `BadConfig` for a negative or nonfinite rate or decay, a clip limit that is not above zero, `warmup > total`, or `beta2` outside `[0, 1)`. The same check runs at every `step`, so a field edited afterwards is refused before anything changes. This includes `kind` (refused with `Mismatch`, because the moments were sized for the kind the optimizer was made with) and a `steps` at 10^12 or more (refused with `BadConfig`, so the counter never passes the limit). `save` applies the same limit as `load`.

| Setting | Meaning |
| --- | --- |
| `kind` | `.Sgd`: `p = p*(1 - rate*decay) - rate*g`. `.Adamw`: the arithmetic of `AdamW.apply` in `adamw.blood`. |
| `schedule` | `.Constant { rate }`, or `.Linear { peak, warmup, total, floor }`. |
| `decay` | Decoupled weight decay, applied as `p*(1 - rate*decay)`. |
| `clip` | `.Some(max_norm)` scales all gradients by `min(1, max_norm/(norm + 1e-6))`, with `norm` the global norm over the entries that are not frozen. `.None` does not clip. |
| `beta2` | Second moment rate of AdamW. Ignored by SGD. The first moment rate 0.9 and epsilon 1e-8 are fixed by `AdamW.apply`. |

`Schedule.rate(step)` is the rate for the update after `step` updates. `Linear` gives `peak*((step+1)/warmup)` while `step < warmup`, then falls in a straight line from `peak` at `step = warmup` to `floor` at `step = total`, and stays at `floor`. `opt.steps` counts completed updates and is the only schedule state.

AdamW is not a second implementation. `step` scales the gradient by the clip factor and calls `AdamW.apply` on each entry with clipping off. Because `g*clip*1.0` equals `g*clip`, the result is bit for bit that of one `AdamW.apply` over the joined vector with clipping on. A test checks this over three updates, with the Um defaults and with other settings.

## Entries without a gradient, frozen entries and shared entries

- An entry that no backward pass reached has a zero gradient. It is updated like any other entry: decay applies and AdamW moments decay, but with decay 0 and zero moments it does not move.
- `opt.freeze(id, true)` leaves an entry out completely: value, moments and its own update count stay as they were, and its gradient (even a nonfinite one) does not enter the clipping norm. `freeze(id, false)` resumes it. Each entry keeps its own AdamW update count, so a thawed entry continues from its own count, not from `opt.steps`.
- A tied entry is one entry of the set, whose gradient is the sum over its uses. It is updated once per `step`.

## Refusals

`step` prepares all new values and moments separately and checks them
before replacing any parameter storage. SGD writes its candidate values
directly. AdamW copies the current values and moments, reads unscaled
gradients directly and reuses one scratch vector when clipping scales
them. A successful step replaces each unfrozen parameter's storage and
counts one edit. A refusal leaves the original storage, edit counts,
moments, counters and settings unchanged.

| `OptimError` | Cause |
| --- | --- |
| `NonFinite` | A gradient that is NaN or infinite, a norm or rate that overflows `f32`, or a new value or second moment that is not finite. |
| `Mismatch` | The set differs from the one the optimizer was made for in count, names, order or shapes. |
| `BadConfig` | See above. |
| `UnknownParam` | `freeze` got an id from another set. |
| `Malformed { at }` | `load` found bad bytes. |

## Saving and restoring

Saving rechecks the current settings and counters. Invalid settings or
a counter above 10¹² return `BadConfig`. At the limit a state can still be
saved and restored. A step that would advance the global counter or an
unfrozen AdamW counter past that limit returns `BadConfig` before any
update. A frozen entry keeps its count. The version 1 layout is unchanged.

`opt.save(ps)` returns the optimizer's settings, its counters and the moments as bytes. Values are not included: save them with the model. `opt.load(ps, bytes)` replaces the whole optimizer, settings included. It fails with `Malformed` or `Mismatch` and leaves `opt` and `ps` unchanged, unless the bytes are complete and name the same entries, shapes and order as `ps`. The sizes it allocates come from `ps`, never from a count in the bytes, and it rejects trailing bytes and any NaN or infinity. After `load`, the next update equals that of the saved optimizer in every bit. `verify/optimizers.ps1` shows this across two processes and shows that a state with a wrong name or a damaged byte is refused.

### Byte format, version 1

Little endian. `Optimizer.format_version()` is 1. A reader must reject any other version.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | Magic `42 54 4f 50` (`BTOP`) |
| 4 | 4 | Version, 1 |
| 8 | 1 | Kind: 0 SGD, 1 AdamW |
| 9 | 1 | Clip present: 0 or 1 |
| 10 | 4 | Clip limit as `f32` bits, 0 when absent |
| 14 | 4 | Decay, `f32` |
| 18 | 4 | `beta2`, `f32` |
| 22 | 1 | Schedule: 0 constant, 1 linear |
| 23 | 4 | Rate or peak, `f32` |
| 27 | 8 | Warmup, `u64`, 0 for constant |
| 35 | 8 | Total, `u64`, 0 for constant |
| 43 | 4 | Floor, `f32`, 0 for constant |
| 47 | 8 | Completed updates, `u64` |
| 55 | 4 | Entry count, `u32` |

Then for each entry, in registration order: name length `u32`, the name bytes, frozen `u8` (0 or 1), rank `u8`, each dimension as `u64`, and for AdamW only the entry's update count `u64`, its first moments, then its second moments, each as `f32` bits in storage order.

Limits:

- Every `f32` must be finite, and every second moment at least 0.
- Update counts are at most 10^12.
- Names are at most 128 bytes, as in `ParamSet`. Ranks and dimensions must equal those of the set.
- Size is fixed by the set: 59 bytes, plus per entry `4 + name + 1 + 1 + 8*rank`, plus for AdamW `8 + 8*elements`. Any other length is refused.
- Not saved: values, gradients, frozen entries' gradients and the identity of the set. Entries added after `Optimizer.new` make `step` refuse until a new optimizer is made.

## Not provided

SGD momentum, other schedules (cosine, step decay), per-entry rates or decay, a reset of a single entry's moments, and any GPU path.
