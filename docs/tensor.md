# CPU tensors

The initial `edits()` count of an operator result is an implementation
detail. Compare counts on the same tensor across writes. See the
[tape's mutation checks](autograd.md#mutation-counter).

This API is new in 0.5.0 and is not part of the v0.4.0 tag. The GPT library, workers and file formats do not use it.

```blood
let a = bloodtorch.Tensor.zeros([2,3])?
a.set([1,2],5.0)
let b = a.clone()
let alias = a.view()
assert alias.at([1,2]) == 5.0
bloodtorch.Tensor.release(move a)
```

[The complete example](../examples/tensor/main.blood) runs in `build.ps1`.

## Shape and layout

| Property | Contract |
| --- | --- |
| Rank | 0 through 8. A scalar has shape `[]`, one element and an empty index. |
| Shape | Unsigned 64-bit axis lengths. An axis may be zero, which gives a tensor with no elements. |
| Order | Row-major. The last axis varies fastest. |
| Strides and offset | Counted in elements, not bytes. A new tensor is contiguous with offset 0. A zero axis counts as one when computing the strides before it. |
| Size | At most 4 GiB (4,294,967,296 bytes) per tensor. The product is checked by division before each multiplication. The product ignores zero axes in any position, so `[0, 2^32, 2^32]` and `[2^32, 0]` are refused although they hold no elements. |
| Dtype | `DType` names F32, BF16, F16 and I64 with their byte widths. Only F32 can be allocated. |
| Alignment | The natural 4-byte alignment of FP32. Do not assume 32-byte alignment. The SIMD kernels use unaligned loads. |

`Layout.position` and element access stop the program on a wrong index length or an index out of range. These are programming errors, unlike a refused shape.

## Ownership and lifetime

- A `Tensor` is the only owner of its storage. Assigning or passing it with `move` transfers ownership. Storage is freed when the owner leaves scope or on `Tensor.release(move t)`.
- `Tensor.from_vec(move data, shape)` adopts the vector without copying it.
- `t.clone()` and `t.to(.Cpu)` return independent storage. Later writes to one are not visible in the other.
- `t.view()` and `t.values()` borrow the storage for reading. `t.values_mut()` borrows it for writing.
- While a view is still used, the compiler rejects writes to its owner and its release. After the last use of the view the owner is writable again. There is no reference counting and no copy on write.

Blood frees a tensor's storage when its owner leaves scope and has no hook that runs code at that moment, so storage cannot be recycled behind the API. Timings suggest that a large block comes back as new pages, so the next one of that size pays a first-touch cost (the allocator source was not read). To reuse storage, keep one `Tensor` and write into it with the [`_into` operators](operators.md#writing-into-a-result-you-own). Their reuse is bounded by the one tensor you keep: they allocate nothing themselves.

## Views, slicing and broadcasting

Operations on a `TensorView` return another view of the same storage. They allocate nothing and copy nothing, and the owner is blocked for writing until the last use of the last view. Only `to_tensor` copies.

```blood
let t = bloodtorch.Tensor.zeros([2,3])?
let w = t.view_mut().permute([1,0])?   // writable, shape [3,2]
w.set([2,1],1.0)                       // t.at([1,2]) is now 1.0
```

| Operation | Result | Refused when |
| --- | --- | --- |
| `v.reshape(shape)` | View. | The layout is not contiguous (`NotContiguous`), or the element count differs (`Reshape`). |
| `v.permute(axes)`, `v.transpose(a, b)` | View. Output axis `i` is input axis `axes[i]`. Only strides change. | Wrong length or a repeated axis (`Permutation`), an axis not below the rank (`Axis`). |
| `v.slice(axis, start, end)` | View of indices `start..end`. Changes one length and the offset. | An axis not below the rank (`Axis`), `start > end` or `end` above the length (`Range`). An empty slice at the end is valid. |
| `v.broadcast(shape)` | View. NumPy rules: align from the last axis, a missing or length-1 axis stretches with stride 0. | An axis that is neither equal nor 1 (`Broadcast`), more than 8 axes (`Rank`), more than 4 GiB of elements (`Oversized`). |
| `v.to_tensor()` | Always a copy: new contiguous storage at offset 0, independent of the source. | Only as `Tensor.zeros`. |

Reshape of a noncontiguous view is refused, never copied silently. Call `to_tensor()` first, then reshape the new tensor's view. Axes of length 1 are ignored by the contiguity test, so `[1, 3]` transposed to `[3, 1]` still reshapes.

`Tensor.view_mut` returns a `TensorViewMut` with `at`, `set`, `storage`, `layout`, `reshape`, `permute`, `transpose` and `slice`. `storage` hands out the raw slice for an operator that walks `layout()` itself; it is the caller's job to stay inside the layout. It takes its slice from `Tensor.values_mut`, so every write goes through the owner's normal write path. Each derived writable view consumes the one before. The built-in `.clone()` cannot be turned off for a struct, so a program can still copy a writable view: both copies share the storage and each one alone still never overlaps itself. Do not clone writable views; the compiler does not stop it. While one is live, the compiler rejects any use of the owner, also reads. A writable view never overlaps itself: `TensorViewMut.broadcast` fails with `Overlap` when it would stretch an axis, and there is no way to write through a read-only view. A broadcast view of a tensor is read-only.

Every error is a `TensorError` returned before a view is built, so a refusal changes and allocates nothing. For reshape the order is shape and rank, then element count, then contiguity.

For an operator, `v.layout()` gives `shape()`, `strides()`, `offset()`, `len()`, `is_contiguous()` and `overlaps()`, `v.storage()` the whole storage slice, and `layout.position(index)` the storage position of an element. An element is `storage[offset + sum(index[i] * strides[i])]`. The layout cannot be built or changed outside this package. Strides of broadcast axes are 0, so an operator that writes must write to a fresh `Tensor`, not to a broadcast view.

## Devices

`TensorDevice` names the CPU and a numbered CUDA device. This package allocates on the CPU only. A CUDA request fails, also on a machine with a GPU, and never falls back to the CPU silently. The CUDA trainer keeps its own buffers.

## Refusals

`Tensor.allocate`, `zeros`, `from_vec`, `to` and the view operations fail with a `TensorError` before they allocate storage. The dtype is checked first, then the device, the shape and the data length.

| Error | Cause |
| --- | --- |
| `UnsupportedDType` | A dtype other than F32 |
| `UnavailableDevice` | Any CUDA device |
| `Rank` | More than 8 axes |
| `Oversized` | More than 4 GiB |
| `Length` | The data does not match the shape |
| `Axis`, `Permutation`, `Range` | A view operation with a bad axis, permutation or slice range |
| `Reshape`, `NotContiguous` | A reshape with another element count, or of a noncontiguous view |
| `Broadcast`, `Overlap` | Incompatible broadcast shapes, or a writable view that would overlap itself |
| `OutputShape` | The result tensor given to an [`_into` operator](operators.md#writing-into-a-result-you-own) has another shape than the operator returns |

A valid request can still exceed the free memory of the machine. That is not a `TensorError`, and the behavior of the Blood allocator in that case has not been tested. Later versions can add error cases, so end a `catch` with a general arm.

## Checks

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File verify/tensor.ps1
```

The second command builds the example in a new directory with Python absent from the search path. It also confirms that the compiler rejects a write or read of the owner under a live read-only or writable view, a release under a live view, use after release, a write through a read-only view, direct field changes and construction of a tensor, view or layout from raw fields. A wrong index must end the program with exit code 101.
