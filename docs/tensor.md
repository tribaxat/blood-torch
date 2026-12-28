# CPU tensors

This API is unreleased. It is on `main` after v0.4.0 and is not part of the v0.4.0 tag. The GPT library, workers and file formats do not use it.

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

## Devices

`TensorDevice` names the CPU and a numbered CUDA device. This package allocates on the CPU only. A CUDA request fails, also on a machine with a GPU, and never falls back to the CPU silently. The CUDA trainer keeps its own buffers.

## Refusals

`Tensor.allocate`, `zeros`, `from_vec` and `to` fail with a `TensorError` before they allocate storage. The dtype is checked first, then the device, the shape and the data length.

| Error | Cause |
| --- | --- |
| `UnsupportedDType` | A dtype other than F32 |
| `UnavailableDevice` | Any CUDA device |
| `Rank` | More than 8 axes |
| `Oversized` | More than 4 GiB |
| `Length` | The data does not match the shape |

A valid request can still exceed the free memory of the machine. That is not a `TensorError`, and the behavior of the Blood allocator in that case has not been tested. Later versions can add error cases, so end a `catch` with a general arm.

## Checks

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File verify/tensor.ps1
```

The second command builds the example in a new directory with Python absent from the search path. It also confirms that the compiler rejects a write under a live view, a release under a live view, use after release, direct field changes and construction from raw fields. A wrong index must end the program with exit code 101.
