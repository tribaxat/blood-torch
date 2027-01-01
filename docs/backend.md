# Backend contract

New in the next release ([#54](https://github.com/tribaxat/blood-torch/issues/54)). This page says what a compute backend promises to the portable tensor API, and how a caller names a device and sees where work ran. Two adapters implement it: `CpuBackend` in [backend_contract.blood](../backend_contract.blood) and `CudaBackend` in [gpu/backend_cuda.blood](../gpu/backend_cuda.blood), which wraps the [CUDA tensors](cuda-tensors.md). Nothing existing changes: `Tensor`, the operators, the tape, the trainers and the [workers](../runtime/README.md) behave as before, and the workers still pick CPU or CUDA when they are built. The adapters are an additional entry point. The workers accept a `device` in the opening request that they check against the device they were built for ([below](#worker-option)).

```blood
let cpu = bloodtorch.CpuBackend.open(.Auto)?            // Auto and Cpu mean the CPU
let a = bloodtorch.CpuBackend.upload(mut cpu,x.view())?
let s = bloodtorch.CpuBackend.binary(mut cpu,a,a,.Add)?
std.sys.Stdio.write_out("${cpu.diagnostic()}\n")?       // device=cpu requested=auto live=.. peak=.. add=1 ...
```

## The contract

Both adapters have the same method names, the same errors and the same accounting. Each has its own tensor handle (`Tensor` and `CudaTensor`), because Blood has no trait to put a handle behind. A handle of one adapter is never accepted by another and never converted silently.

| Area | Promise | CPU | CUDA |
| --- | --- | --- | --- |
| Allocation | `zeros(shape, dtype)` and `upload(view)` check dtype, shape and the memory limit before they take memory. A refusal allocates nothing and counts nothing. | Host vectors. | Driver blocks of one `CudaContext`, with its 32 MiB reuse cache. |
| Transfer | `upload` copies the whole logical contents into storage the adapter owns. `download` returns independent host storage. Neither aliases the source. | Copies. | `cuMemcpyHtoD` and `cuMemcpyDtoH`, one call each. |
| Synchronization | `sync()` returns when every earlier call has finished. | A no-op: every call is synchronous. | Every `CudaContext` call waits for the device, so `sync()` is only a fence on the default stream. |
| Stream ordering | `caps().ordered` is true when calls take effect in program order with no fence between them. Both adapters are ordered. A backend with asynchronous queues must report `false` and honor `sync()`. | Program order. | One default stream, so launches and copies run in call order. The trainer's own streams and graph replays are outside this contract. |
| Kernel dispatch | `binary(x, y, op)`, `reduce(x, axes, keep, op)` and `matmul(x, y)`. An operation outside `caps().ops` is `BackendError.Unsupported`. It is never emulated and never moved to another device. | All eight `BackendOp`s. | Add, Mul, Sum and Matmul. Sub, Div, Mean and Max are `Unsupported`. |
| Capabilities | `caps()` returns the device, the operations as a bit mask (`supports(op)`), the largest tensor in bytes, `ordered`, and whether BF16 and FP16 storage exist. | Device `Cpu`. | Device `Cuda { index }`. |
| Precision | Storage and compute are FP32. BF16, FP16 and I64 are `Tensor { UnsupportedDType }`. The trainers' opt-in BF16 and FP16 projections ([precision](precision.md)) are not part of this contract. | FP32. | FP32. Sums accumulate in FP64 as in [CUDA tensors](cuda-tensors.md#supported-subset). |
| Memory reporting | `live()` is the bytes of tensors the adapter owns. `peak()` is the largest `live()` seen after a call. `limit(bytes)` refuses what would pass it. `backend_estimate(shape)` is the size of a tensor before it is made. | Counted by the adapter. An operator result is charged after it is computed, so a refused result is dropped and uncounted. | Counted by the context. The limit is checked before the driver is asked. `free_bytes()` reads the driver. The reuse cache is not in `live()`. |
| Diagnostics | `dispatched(op)` counts successful operations. `diagnostic()` prints one line with the device that ran them. | `device=cpu` | `device=cuda:N`. `launched(op)` reads the context's own launch counter for comparison. |

## Choosing the device

`DeviceRequest` is `Auto`, `Cpu` or `Cuda { index }`. `DeviceRequest.parse` accepts `auto`, `cpu`, `cuda` and `cuda:N` so that a flag or a configuration value can override the default, and answers anything else with `BackendError.Request`.

| Request | `CpuBackend.open` | `CudaBackend.open` |
| --- | --- | --- |
| `Auto` | Opens. `Auto` is the public default and means the CPU, as `TensorSpec` does. A CUDA device is never picked without being named. | `Request` |
| `Cpu` | Opens. | `Request` |
| `Cuda { index }` | `Unavailable { device }`: the root package links no accelerator, also on a machine with a GPU. | Opens, or `Unavailable { device }` without a driver or at a missing index. |

An adapter that fails to open returns no value, so no state is left behind. `CpuBackend` is in the root package. `CudaBackend` is in the CUDA build only, like `CudaContext`.

## Worker option

The opening request of a [worker](../runtime/README.md) may carry `"device":"auto"|"cpu"|"cuda"|"cuda:N"`. It is parsed with `DeviceRequest.parse` and checked before anything else is read or opened. Each worker serves only its own device and never falls back:

| Request | CPU worker | CUDA worker |
| --- | --- | --- |
| none | As before | As before |
| `auto`, `cpu` | Opens | Refused |
| `cuda`, `cuda:0` | Refused | Opens |
| `cuda:N`, N above 0 | Refused | Refused: the worker trains on device 0 |
| anything else | Refused | Refused |

A refusal is `open_failed` and exit status 1, with no file and no session, and the next session behaves as without it. The opening reply shows `requested`, `device` and `device_info`, so the dispatch is visible. The CPU worker is built with the modules `backend_contract`, `tensor`, `views` and `operators` for `DeviceRequest`.

## Refusals

| Case | Error | State after |
| --- | --- | --- |
| No driver or no such device | `Unavailable { device }` | No adapter exists. |
| Allocation above `limit` or refused by the driver | `OutOfMemory { bytes, limit }` | `live`, `peak` and the counters unchanged. |
| Operation outside `caps().ops`, or the wrong kind for the call | `Unsupported { op, device }` | Unchanged. |
| Dtype other than F32, an oversized or malformed shape, incompatible operands | `Tensor { error }` | Unchanged. |
| Tensor from another adapter (CUDA) | `Foreign` | Unchanged. |
| Any other driver status | `Driver { status }` | The failed call counted nothing. |

## Check

```powershell
pwsh -NoProfile -File verify/backend.ps1          # the 8 CPU adapter tests; each must run and pass
pwsh -NoProfile -File verify/backend.ps1 -Gpu     # also 32 CUDA cases on the local GPU, alone
```

The CPU tests are in [backend_contract_tests.blood](../backend_contract_tests.blood) and run in CI through `build.ps1`. The CUDA fixture is [verify/backend-cuda.blood.txt](../verify/backend-cuda.blood.txt). It compares the CUDA adapter with the CPU adapter on quarter-valued inputs, where every result must match bit for bit, and compares live bytes and counters before and after each refusal. CI has no GPU, so the CUDA cases never run there.

## Limits

- One entry point passes a `DeviceRequest`: the optional `device` of the [worker's opening request](../runtime/README.md#session-protocol). The workers check it with `DeviceRequest.parse` and their own device, and show it as `requested` next to `device` and `device_info` in the opening reply. They do not use `CpuBackend` or `CudaBackend` and keep no per-operation counts, so `diagnostic()` still covers the adapters only. No command-line flag or environment variable passes a request.
- Only a tensor from `zeros`, `upload`, `binary`, `reduce` or `matmul` of the same adapter may be released through it. The CPU adapter does not track ownership, so releasing another tensor, such as one from `download`, lowers `live()` (not below 0) without a refusal. The CUDA adapter answers `Foreign`.
- The `Driver` refusal and a machine with no driver are not tested: the fixture cannot make a driver call fail, and CI has no GPU. Unavailable is tested at indexes that do not exist. `CudaBackend.free_bytes` and `sync` are not in the fixture. A CUDA upload cannot meet an unsupported layout, since it copies the whole storage. A matmul beyond rank 2 is the tested layout refusal, and an error from a device other than index 0 is mapped with the adapter's own index but only index 0 was run.
- The adapters cover the tensor operations of [CUDA tensors](cuda-tensors.md): there are no model, tape or trainer entry points. The worker `Backend` struct of `runtime/` still selects CPU or CUDA at build time and takes no `DeviceRequest`; only the opening request is checked.
- There is no automatic choice of a device and no fallback between devices. Neither is built. The [conformance suite](conformance.md) ([#55](https://github.com/tribaxat/blood-torch/issues/55)) checks the CUDA trainer against the CPU reference, not the adapters' choice of device.
- No other device is implemented. The contract was written from the CPU and CUDA code only. A later backend can show that a method needs to change.
- `peak()` of the CUDA adapter is sampled after each call, so it can miss a temporary inside one.
