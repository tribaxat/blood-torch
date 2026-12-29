# Layers, parameters and losses

This API is new in 0.5.0. It builds on the [reverse-mode tape](autograd.md) and is not used by the GPT library, the workers or any file format. It lets a model compose trainable blocks without GPT internals. The code is in `layers.blood`, the tests in `layers_tests.blood`.

```blood
let ps = bloodtorch.ParamSet.new()
let rng = bloodtorch.Random { state: 7 }
let wte = bloodtorch.Embedding.new(mut ps,"wte",50,16,mut rng)?
let ln = bloodtorch.LayerNorm.new(mut ps,"ln",16)?
let head = bloodtorch.Linear.new(mut ps,"head",16,50,mut rng)?
let t = bloodtorch.GradTape.new(true)
let ids: [u64] = [3,1,4,1]
let h = ln.forward(mut t,ps,wte.forward(mut t,ps,ids)?)?
let loss = t.cross_entropy(ps,head.forward(mut t,ps,h)?,[1,4,1,5])?
t.backward(mut ps,loss)?
```

## Tape operations

Each is one node with its own backward rule, not a composition of smaller nodes. A composition would store every intermediate (the exponentials, the centred row, the squared deviations) and could not subtract the peak or take deviations from the mean in the order that keeps digits. Statistics are recomputed in backward rather than stored.

| Call | Result | Backward |
| --- | --- | --- |
| `t.relu(ps,x)` | `x` where `x >= 0`, else 0. NaN passes through. | `g` where `x > 0`, else 0. The gradient at 0 is 0, a valid subgradient. |
| `t.gelu(ps,x)` | `x*Phi(x)`, `Phi(x) = (1+erf(x/sqrt(2)))/2` | `g*(Phi(x) + x*phi(x))`, `phi` the normal density |
| `t.layer_norm(ps,x,gamma,beta)` | over the last axis `(x-mean)/sqrt(var+eps)*gamma+beta`, `eps = 1e-5`, `var` the biased variance | `dx`, `dgamma` (sum of `g*xhat` over rows), `dbeta` (sum of `g`) |
| `t.embedding(ps,table,ids)` | `[ids.len(), width]`, row `i` is `table[ids[i]]` | `g` rows added into the table gradient. A repeated id sums. |
| `t.cross_entropy(ps,logits,labels)` | scalar mean over rows of `-log softmax(logits)[label]` | `(softmax - onehot)/rows` times the incoming scalar |

**Which GELU, and why.** The exact erf form, not the tanh approximation. It is the form of `gelu` in `kernels.blood`, which `GPT.forward` uses, so a model written with these layers computes the same activation as the existing GPT. The two forms differ by up to about 5e-4. The test compares value and slope with the GPT function over `[-8, 8]` to 1e-6, and fails for the tanh form.

**Layer norm.** `eps` is the constant `LAYERS_NORM_EPS = 1e-5` of `normalize` in `kernels.blood`. `x` has rank 1 or more, and `gamma` and `beta` have shape `[width]` exactly. The mean and the sum of squared deviations are two passes in f64, the deviations taken from the mean. A row of 1000 plus a few units in the last place keeps its digits, and a constant row gives `beta` exactly with finite gradients (`dx = inv*(g*gamma - mean(g*gamma))`, `inv = 1/sqrt(eps)`).

**Cross-entropy.** Logits are `[.., classes]`, one label per row. The row loss is `ln(sum exp(x-peak)) - (x[label]-peak)`, with `peak` the largest logit. Every exponent is at most zero. The exponential sum and the mean use FP64. If subtracting the peak from a finite target logit overflows FP32, both the ordinary and fused losses repeat that subtraction in FP64. A row loss above the FP32 range can then contribute to a finite mean. A mean outside that range can still overflow on return.

The operator accepts non-finite inputs. A positive infinite peak leads to `inf - inf` and NaN gradients. A negative infinite logit outside the target contributes zero when the peak and target are finite. The ordinary backward rule recomputes softmax from the logits.

**Refusals.** All before any allocation and before the tape changes. The layer `forward` methods check the width of `x` (and an embedding id against the table) before they call `t.param`, so a refusal there leaves the tape as it was.

| Input | Error |
| --- | --- |
| Label or embedding id not below the class or row count | `TapeError.BadIndex { at, value }`, `at` the position in the list |
| Label count other than the row count | `TapeError.Tensor { Length { expected, actual } }` |
| No rows or no classes (the mean is undefined), empty last axis | `TapeError.Tensor { Length { expected: 1, actual: 0 } }` |
| Scalar logits or `x`, a table that is not a matrix, a `gamma` or `beta` that is not a vector | `TapeError.Tensor { Rank { rank } }` |
| `gamma` or `beta` of the wrong length | `TapeError.Tensor { Length { expected, actual } }` |
| Unknown `Var` | `TapeError.UnknownVar` |

## Layers

A layer is a small `Copy` struct of `ParamId`s and sizes. It owns no tensor: the `ParamSet` does. `new` registers the parameters under `"<name>.<part>"` and `forward(mut t, ps, x)` records the nodes.

| Layer | Parameters, in registration order | Initial values |
| --- | --- | --- |
| `Linear.new(mut ps,name,inputs,outputs,mut rng)` | `weight` `[inputs, outputs]`, `bias` `[outputs]` | weight uniform in +-1/sqrt(inputs), bias 0 |
| `LayerNorm.new(mut ps,name,width)` | `gamma` `[width]`, `beta` `[width]` | 1 and 0 |
| `Embedding.new(mut ps,name,count,width,mut rng)` | `table` `[count, width]` | uniform in +-0.02 |

`Linear.forward` is `x*weight + bias` over the last axis of `x`, which has rank 2 or more (a single example is `[1, inputs]`, rank 1 is refused with `Rank`), with the matrix product and the broadcasting add of the tape. A name already taken by any part of a layer refuses the whole layer with `ParamError.DuplicateName` and registers nothing. Every other `ParamError` of `ParamSet.register` is passed on, and an allocation failure arrives as `ParamError.Tape`.

ReLU and GELU have no parameters and are called on the tape directly.

## Train and evaluation

None of these layers has a stochastic or stateful part: no dropout, no running statistics. Training and evaluation therefore compute the same values, bit for bit, and the only difference is the tape.

| | Training | Evaluation |
| --- | --- | --- |
| Tape | `GradTape.new(true)` | `GradTape.new(false)` |
| Values | as computed | the same bits (tested) |
| Ops, stamps, digests, label and id copies | kept | none kept; `backward` gives `NotRecording` |
| Layer normalization | statistics of the row | statistics of the row, never a running average |

A layer with a mode, such as dropout, would need a flag beside the tape. None exists yet, and these layers do not pretend to have one.

## Names, order, shapes and ties

`ParamSet.ids()` lists the entries in registration order and `ParamSet.name(id)` and `ParamSet.find(name)` map both ways (see `params.blood`). A layer registers its parts in the order of the table above, so a model built by the same calls has the same names, shapes and order. A model that builds `wte`, `ln` and `head` has `wte.table [5,4]`, `ln.gamma [4]`, `ln.beta [4]`, `head.weight [4,5]`, `head.bias [5]`.

**Tied parameters.** A tie is one `ParamId` used in several `t.param` calls. The set holds one entry, `ParamSet.element_count()` counts it once, and its gradient is the sum of every use. The test ties an embedding table to the transposed output projection, checks the tied gradient against the sum of the two gradients of an untied copy to 1e-6, and checks the whole model with `GradCheck`.

**Loading.** `dst.load_from(src)` copies every value of `src` into `dst`. It is refused with `LoadError` unless both sets have the same number of entries and the same names and shapes in the same order:

| Error | Meaning |
| --- | --- |
| `Count { expected, actual }` | The sets differ in length, `expected` being `dst`'s. |
| `Name { at }` | Entry `at` has another name. |
| `Shape { at }` | Entry `at` has another shape. Same element count in another shape is refused. |

Everything is checked before the first value is written, so a refused load changes no value and no edit count (tested with a mismatch only in the last entry). A successful load counts as an edit, so a tape recorded before it is `Stale`. Gradients and names are not loaded.

## Checks

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File verify/tensor.ps1
```

`layers_tests.blood` fixes its tolerances in its first lines: GELU hand values 1e-5, layer norm against the f64 reference 1e-5, cross-entropy against the f64 reference 1e-6 relative, tied against split gradients 1e-6, and the `GradCheck` defaults. It holds hand values for each operation and gradient, repeated embedding ids, logits of 1e4, a row near -1e4 and a shift of 1024, the documented initial bounds, a node whose input feeds an add (relu, gelu, layer norm, cross-entropy), the invalid labels and ids above, normalization of a constant row and of 1000 plus a few units in the last place, `GradCheck` of each gradient alone and of the whole model (linear and tied head), refusals that allocate nothing, the loads above, and bit equality of the recording and inference tapes.

## Limits

- Statistics and softmax are recomputed in backward, so a layer norm backward costs one more pass than storing them would.
- `layer_norm` has no `eps` argument and `Linear` no choice of initialisation.
- Naming is a convention of the constructors. Nothing stops a caller registering `"fc.weight"` by hand.
- Constructors that register several parts are checked for taken names, not for an allocation failure between two parts.
- Not measured: speed. Not run: CUDA and `gpu/`.
