# Extending the library with your own operator and layer

This page is new in 0.5.0 (issue 34). It shows how to add a layer and its backward rule from a package outside the library, without editing the library or the specialized trainer, and which operators a convolutional classifier and a policy network would still need. Everything under "Supported" is built and tested. Everything under "Proposals" is not.

Tested at revision `7ae6e82`, with this file edited afterwards to name it (library, example and checks). The commands are in [Check](#check). They run on the CPU, need no GPU and use no Python.

## What you can add

| You write | The library provides |
| --- | --- |
| A forward function that computes the output tensor from the values of its inputs | `GradTape.custom`, which records it as a node with the inputs as parents |
| A backward rule, a plain `fn(CustomBack) -> Vec<Tensor>` that returns one gradient per input | Accumulation into the parents' gradients, the skip of parents that need none, the shape checks, staleness and unknown-variable checks |
| A `Devices` declaration | `Devices.has` and `Devices.require`, and `GradTape.require` for a whole tape. `CudaTape.custom` is the device-side refusal |

The pieces are in [tape.blood](../tape.blood). `custom` is the one place where a package outside the library puts a node on the tape. The closed `TapeOp` enum is unchanged except for the one `Custom` variant, and the three matches in `backward_parts` name it, so the compiler still rejects a forgotten variant.

## Walkthrough: a scaled softsign

The layer is `y = a * x / (1 + |x|)` with a learnable scale `a` of shape `[1]`. The full program is [examples/custom-layer/main.blood](../examples/custom-layer/main.blood).

### 1. The backward rule

For `s = 1 + |x|`, `dy/dx = a / s^2` and `dy/da = x / s`, summed over every element for `a`.

```blood
fn softsign_rule(b: bloodtorch.CustomBack) -> Vec<bloodtorch.Tensor> {
    let x = b.inputs[0].values()
    let a = b.inputs[1].values()[0]
    let g = b.grad.values()
    let dx = Vec.new<f32>()
    let da: f32 = 0.0
    for i in 0..x.len() {
        let s = 1.0+std.f32.abs(x[i])
        dx.push(g[i]*a/(s*s))
        da = da+g[i]*x[i]/s
    }
    let out = Vec.new<bloodtorch.Tensor>()
    try {
        out.push(bloodtorch.Tensor.from_vec(move dx,b.inputs[0].layout().shape())?)
        out.push(bloodtorch.Tensor.from_vec(Vec.filled<f32>(1,da),[1])?)
    } catch { _ => () }
    out
}
```

`CustomBack` is what the rule may read: `grad` (the gradient of the output), `inputs` (the values of the inputs, in the order given to `custom`), `out` (the output value), `saved` (tensors handed over with the node) and `wants` (`wants[k]` is false when input `k` needs no gradient, so the rule may skip the work). The rule returns one tensor per input, each with the shape of that input. It returns new tensors. The buffers it reads are read-only views, so it cannot write into them.

### 2. The forward function and the node

```blood
fn Softsign.forward(l: Softsign, mut t: bloodtorch.GradTape, ps: bloodtorch.ParamSet, x: bloodtorch.Var) -> bloodtorch.Var fails { bloodtorch.TensorError, bloodtorch.TapeError } {
    let a = t.param(ps,l.scale)?
    let y = Vec.new<f32>()
    let s = t.value(ps,a).values()[0]
    for v in t.value(ps,x).values() { y.push(s*v/(1.0+std.f32.abs(v))) }
    let shape = t.value(ps,x).layout().shape().to_vec()
    t.custom(ps,[x,a],bloodtorch.Tensor.from_vec(move y,shape)?,Vec.new<bloodtorch.Tensor>(),bloodtorch.Devices.cpu_only(),softsign_rule)?
}
```

The forward function computes the output from read views of its inputs and hands the finished tensor to `custom`. The views end before `custom` takes `mut t`. The node takes the output, the `saved` vector (empty here) and the rule. Because the rule is a stored function it cannot capture anything: everything it needs is in `CustomBack`, so state that is not an input goes into `saved`.

### 3. The gradient check

`GradCheck` needs a function that adds the gradient into the set when asked. The layer is used exactly as a built-in one:

```blood
let r = (bloodtorch.GradCheck {}).run(mut ps,{ (mut p: bloodtorch.ParamSet, g: bool) -> f32 => run_loss(mut p,g,m,d) })
```

`run_loss` builds a tape over `Linear(1,8)`, the softsign layer and `Linear(8,1)`, takes the mean squared error against `sin(x)` and runs `backward` when `g` is true. See [Checking a gradient](autograd.md#checking-a-gradient) for the settings and for what a failure reports. The example checks all 26 parameter elements and gets 0 failures. A wrong rule fails here first. In a scratch copy, a tape that adds every returned gradient twice failed `GradCheck` and the exact-value tests.

### 4. Which devices it runs on

```blood
let devices = bloodtorch.Devices.cpu_only()    // or Devices.all(), or Devices { cpu: true, cuda: false }
devices.has(.Cuda)                              // false
devices.require(.Cuda)?                         // fails with TapeError.Unsupported { device: DeviceKind.Cuda }
tape.require(.Cuda)?                            // the same, for every custom node recorded on `tape`
```

The declaration is stored on the node. `GradTape.require(device)` reads it: it refuses the first recorded custom node that did not declare the device, so ask it before moving a tape to that device. It does not check ordinary operators, and a tape that does not record has no nodes to check. `custom` refuses a declaration that leaves out the CPU with `TapeError.Unsupported { device: DeviceKind.Cpu }` and pushes nothing. The device tape cannot take a custom node at all. `CudaTape.custom(tape, devices)` in [gpu/tensor_cuda_tape.blood](../gpu/tensor_cuda_tape.blood) is the refusal a caller reaches for one, before any allocation, and it does not look at a `GradTape`: `TapeError.Unsupported { device: Cuda }` when the declaration lacks CUDA, otherwise `CudaError.Unsupported { op: .Custom }`, because the device tape has no custom kernels. Nothing falls back to the CPU. `cuda_supported()` lists what `CudaTensor` and `CudaTape` run (add, mul, sum and rank 2 matmul), so a layer author can check before choosing a device. A layer made only of those operators needs no custom node. See [CUDA tensors](cuda-tensors.md).

## Ownership rules

The tape validates all the tensors returned by a rule before consuming
any of them. It can reuse the first contribution's storage for a parent.
It still adds positive zero to each element and counts one edit, so a
parent rule sees the same signed zeros and edit count as with a fresh
accumulator. Later contributions add to that buffer in input order.

| Value | Owner and rule |
| --- | --- |
| The output tensor given to `custom` | Moves into the tape. The tape owns it until `clear` or `release`. |
| `saved` | Moves into the node. The rule reads it through `CustomBack.saved` and cannot change it. |
| `CustomBack.grad`, `inputs`, `out`, `saved` | Read views that live for the one call of the rule. They cannot be stored, returned or written. Copy a value if you need it later. |
| The tensors the rule returns | New, owned by the rule until it returns, then by the library. It can adopt the first contribution as its parent's buffer. Other contributions are dropped after accumulation. The rule keeps no alias. |
| A parent's gradient buffer | Owned by the library. A contributing rule cannot write into the running sum. |
| A parameter used by the node | Read from the `ParamSet` like any parameter. Its leaf records the edit count and digest, so a write after recording is `Stale { param }`. |

What the rule must not do: write into any input, allocate a result of another shape, depend on state outside `CustomBack` (a stored function cannot capture), or fail. A stored function cannot name a failure. A rule that cannot allocate returns fewer tensors than inputs, and the library answers with `CustomCount`. Values are not checked for NaN or infinity. They flow on, as in the built-in operators.

Inference works the same as for other operators: a tape made with `GradTape.new(false)` computes the value, keeps no op and no saved data, and `backward` gives `NotRecording`.

## Failure cases

| Case | Result | Tested in |
| --- | --- | --- |
| The rule returns a different number of gradients than inputs | `TapeError.CustomCount { want, got }` | [tape_custom_tests.blood](../tape_custom_tests.blood) |
| A returned gradient has another shape than its input | `TapeError.CustomShape { input }` | same, and the example |
| Either of the two above | Raised before any gradient is added. The `ParamSet` gradients are exactly as before, including those of ordinary operators in the same graph. | same |
| The declaration lacks the CPU | `TapeError.Unsupported { device: Cpu }`, nothing pushed | same |
| An input that is not on the tape | `TapeError.UnknownVar`, nothing pushed | same |
| A parameter edited after recording | `TapeError.Stale { param }`, nothing written | same |
| `backward` on an inference tape | `TapeError.NotRecording` | same |
| A parent that needs no gradient (a constant) | Skipped. No buffer is made. Its returned tensor is dropped. | same, with a heap counter |
| A recorded custom node, and CUDA asked for | `GradTape.require(.Cuda)` gives `TapeError.Unsupported { device: Cuda }`. Tested on the CPU. | same, and the example |
| A custom node given to the device tape | `TapeError.Unsupported { device: Cuda }` or `CudaError.Unsupported { op: .Custom }`, before any allocation | [verify/cuda-tensors.blood.txt](../verify/cuda-tensors.blood.txt), needs a GPU |

The other `TapeError` variants keep their meaning. End a `catch` with a general arm, because the enum grows.

The mathematical claims each have one test: the rule passes `GradCheck`, the gradient adds to the gradient of an ordinary operator that uses the same input (`d/dw` of `sum(0.5*w*w) + sum(3*w)` is `w + 3`), an input used twice gets both contributions (`w*w` gives `2w`), and a constant parent sees `wants == false`.

## API

| Name | File |
| --- | --- |
| `GradTape.custom(mut t, ps, inputs, move out, move saved, devices, rule)` | [tape.blood](../tape.blood) |
| `CustomBack`, `TapeOp.Custom` | same |
| `Devices`, `DeviceKind`, `Devices.cpu_only`, `Devices.all`, `Devices.has`, `Devices.require`, `GradTape.require` | same |
| `TapeError.CustomCount`, `CustomShape`, `Unsupported` | same |
| `GradCheck`, `GradReport` | [gradcheck.blood](../gradcheck.blood) |
| `ParamSet`, `GradTape`, `Var` | [Autograd](autograd.md), [Parameters](parameters.md) |
| `Linear`, `LayerNorm`, `Embedding` and the loss | [Layers](layers.md) |
| `cuda_supported`, `CudaTape.custom`, `CudaOp.Custom` | [gpu/tensor_cuda.blood](../gpu/tensor_cuda.blood), [gpu/tensor_cuda_tape.blood](../gpu/tensor_cuda_tape.blood) |

`custom` takes `inputs` as a slice, `out` and `saved` by move, the `devices` declaration and the rule. It fails with `TapeError`. It does not check the shape of `out`: the output may have any shape, and a later operator checks what it reads.

## Models and operators

The first table is what is supported today. Nothing in the other two tables is built, and nothing there is claimed to work. Each missing operator is a proposal. It can be added in two ways: as a custom node from a package outside the library, which works on the CPU only, or as a library operator with a device kernel, which needs the owner's agreement.

### Supported models

| Model | Where | Evidence |
| --- | --- | --- |
| Multilayer classifier on three concentric rings | [Classifier](classifier.md) | All five declared seeds passed the held-out criterion |
| Byte GPT from tape operators | [Composable GPT](composable-gpt.md) | Matches the specialized trainer under fixed bounds |
| The scaled softsign layer above | [examples/custom-layer](../examples/custom-layer/main.blood) | `verify/custom-layer.ps1`, a toy regression, no claim about quality |

### Existing tape operators

`add`, `sub`, `mul`, `div` (broadcasting), `sum`, `mean`, `max` over chosen axes, batched `matmul`, `reshape`, `permute`, `transpose`, `slice`, `broadcast` (view nodes), `relu`, `gelu`, `layer_norm`, `embedding` (rows by id), `cross_entropy` (mean over rows, integer labels), `softmax` (last axis), `rotary`, and `custom`. The layers are `Linear`, `LayerNorm` and `Embedding`. On CUDA only add, mul, sum and rank 2 matmul exist.

### Proposal: convolutional classifier

A small image classifier: convolution, ReLU, pooling, flatten, linear, cross-entropy. This is a proposal, not a supported model.

| Need | Status | Note |
| --- | --- | --- |
| `Linear`, `relu`, `cross_entropy` for the head | Exists | As in the classifier example |
| Flatten | Exists as `reshape` | A view node that copies, and refuses a noncontiguous input with `NotContiguous`. |
| Max pooling | Missing | A window that does not overlap could be written with `reshape` and `max`, but that is not tested here. Overlapping windows and strides need a new operator. |
| `conv2d` with padding and stride | Missing | No convolution, no unfold and no padding operator. `slice` cuts but does not pad. A custom node could compute it on the CPU. |
| Average pooling | Missing | `mean` over reshaped axes, same caveat as max pooling. |
| Batch normalization | Missing | Needs running statistics as state and square root. `layer_norm` normalizes over the last axis and is not the same. |
| Dropout | Missing | No random mask node. |
| Data format and loader for images | Missing | The library has no image input path. Use generated tensors. |
| CUDA | Missing | `conv2d` has no kernel. Only add, mul, sum and rank 2 matmul run on the device. |

### Proposal: policy network

An MLP policy with a categorical head and a value head, trained with an advantage-weighted loss. This is a proposal, not a supported model.

| Need | Status | Note |
| --- | --- | --- |
| MLP trunk and heads (`Linear`, `relu`) | Exists | |
| Softmax probabilities | Exists | `softmax` over the last axis |
| Log-probability of the chosen action | Partly | `cross_entropy` gives `-log p(action)` averaged over rows, but only as a scalar. A per-row value is missing. |
| Advantage weighting | Missing | It needs the per-row log-probability multiplied by a constant weight per row, so it needs a per-row cross-entropy or a `log` operator. |
| Entropy of the policy | Missing | Needs `log` (or a log-softmax) on the tape. |
| `exp`, `log`, `tanh`, `sqrt`, negation | Missing | None exists as an elementwise tape operator. A custom node can add each on the CPU. |
| Sampling an action | Outside the tape | Draw from `Random` using the values of the probabilities. It needs no gradient. No sampling helper exists. |
| Value head and its loss | Exists | `Linear` then mean squared error from `sub`, `mul` and `mean`, as in the example |
| Environment, rollout buffer, return and advantage estimates | Missing | Not part of the library. They belong to the application. |
| CUDA | Missing | The device has no softmax, no log and no cross-entropy. |

## Check

Run from the repository root in PowerShell 7.4 or later, after `bootstrap.ps1`. None needs a GPU or Python.

```powershell
pwsh -NoProfile -File build.ps1              # all tests, including tape_custom_tests.blood
pwsh -NoProfile -File verify/tensor.ps1      # tape ownership and aliasing, unchanged
pwsh -NoProfile -File verify/custom-layer.ps1
pwsh -NoProfile -File verify/candidate.ps1   # tracked files and links, tests the committed HEAD
```

`verify/custom-layer.ps1` copies the library into a new folder in `runs/`, builds the example as a separate package that uses public functions only, with Python off the path, and checks:

- Positive: the gradient check passes on all 26 elements, the loss falls in 300 steps, the CPU declaration refuses CUDA with `TapeError.Unsupported`, a rule that returns a gradient of the wrong shape is refused with `CustomShape { input: 1 }` and the gradient of the scale is left as it was, and the correct rule is accepted.
- Negative: `custom-layer.exe cuda` and `custom-layer.exe broken` each end in a typed `TapeError` failure with a nonzero exit code and no trap, and an unknown argument is refused.

The script runs in a few seconds and is part of the CI workflow. The library tests run in `build.ps1`. `GradTape.require` is checked by the script and the library tests. `CudaTape.custom` is checked only by `verify/cuda-tensors.ps1`, which needs a GPU and a revision of that script that parses (fixed on the #33 branch).

## Limits

- A custom node runs on the CPU only. There is no way to register a kernel.
- The rule gets the values of its inputs and output as they are. A rule that needs an intermediate of the forward pass must put it in `saved`, which the node then keeps until the tape is cleared.
- The library does not check that the rule is the derivative of the forward function. `GradCheck` does, on the points you give it.
- Non-finite values returned by a rule are not refused.
- Nothing here changes a file format. A model with a custom layer saves its parameters like any other, and the layer itself is code in the package that loads it.
