# Licences and notices of the workers

A record for [#150](https://github.com/tribaxat/blood-torch/issues/150), not legal advice. It lists what `bloodtorch-cpu.exe` and `bloodtorch-cuda.exe` contain or need beside them, so the distribution check of [#77](https://github.com/tribaxat/blood-torch/issues/77) starts from a known list. Every licence term below is **unverified**: the text of the exact version was not confirmed by a lawyer or from the vendor's own page. Dataset and model rights are out of scope. BloodTorch ships no binary today (source only, see [release 0.4.0](release-0.4.0.md)); a host that ships a worker takes on every item here.

Check it with `pwsh -NoProfile -File verify/worker_notices.ps1`. It builds both workers and compares this page with them: the DLL names in each executable, DLLs beside them, the listed notice files, and the sizes and SHA-256 of the executables, the two cuBLAS DLLs and the `.tools` notice files, the Blood version, the cuBLAS file version and the cuBLAS library version that the DLL itself reports. It does not compare the MSVC, SDK, compiler or `cuda.lib` rows, or the source revision. For the CUDA Toolkit row it checks only that it exists and is marked unidentified (an identified toolkit claim is refused, because no file in `.tools/cu13` shows one). When CUDA Toolkit 13.5 is installed in the default place it also checks the recorded 13.5 hashes of the two cuBLAS DLLs and that the `.tools/cu13` DLLs differ from them; otherwise it prints "not tested" for that. See [verification](../verify/AGENTS.md) and the [worker guide](../runtime/README.md).

## Inspected build

| Item | Value |
| --- | --- |
| Source revision | `d2ac2fa`, the source of the integrated worker changes (#140, #145, #146, #131, #132) before this hash update, built by `runtime/build.ps1` and `runtime/build.ps1 -Gpu` on 1 January 2027 |
| Blood | 0.0.25 (`#02fef4fd`), archive pinned by SHA-256 in `bootstrap.ps1` |
| C compiler and linker | LLVM-MinGW 20261215 (clang 23, lld), pinned in `bootstrap.ps1` |
| MSVC libraries and SDK | MSVC 14.44.35207, Windows SDK 10.0.26100.0 (link inputs, found by `scripts/windows.ps1`) |
| CUDA | cuBLAS 13, file version `6,14,11,1341` for both DLLs, whose own description reads "NVIDIA CUDA BLAS Library, Version 13.4.1", from `.tools/cu13` (placed by hand, not by `bootstrap.ps1`). |
| CUDA Toolkit | **Unidentified.** `.tools/cu13` holds only the two DLLs, `cuda.lib` and the licence text, with no version file. The DLLs are not from CUDA Toolkit 13.5, see [toolkit comparison](#toolkit-comparison). The DLL description names the cuBLAS library version 13.4.1, and no source read for this record maps that to a toolkit release. |
| `bloodtorch-cpu.exe` | 1,081,856 bytes, SHA-256 `E8481A4CD6869E41C2E281623DEA70D9C115E9BD8213C6EBDBD95517196A92DC` |
| `bloodtorch-cuda.exe` | 1,379,840 bytes, SHA-256 `D9AAAC4ED245E790B6D6D0375410D82767396BD27C22B5BB04094C481D73DC2E` |
| `cublas64_13.dll` | 51,572,848 bytes, SHA-256 `91200C2FF57B8477E94254A4501030D75E1BB35A2DE3A476E7AB66DF897CB046` |
| `cublasLt64_13.dll` | 455,685,232 bytes, SHA-256 `8F54D7B3E5173BF2659F45BAD6AE789FFEF8218AB6254F10C0CC0CC5E3EC874C` |
| `cuda.lib` (link input only) | 824,626 bytes, SHA-256 `A04F39CC51CFF314ED64892E5DCF49D9DC7601D50B6538A981AE74E787233AA9` |

The script compares the sizes and hashes of the first four files and of the `.tools` notice files below; the rest are recorded for the reader. The hashes identify the inspected files. Two builds on this machine, one by hand and one by the script, gave these same hashes. That is no promise for another machine. The script prints the hashes of its own build.

## Components

| Component | CPU | CUDA | In the file or beside it | Licence and what to ship |
| --- | --- | --- | --- | --- |
| BloodTorch library, workers and CLI sources | yes | yes | In the file | MIT, [LICENSE](../LICENSE). Keep the copyright and permission notice with every copy. |
| Blood runtime and standard library (0.0.25) | yes | yes | Statically linked into the file | MIT, Copyright (c) 2026 Anomaly, `.tools/LICENSE`. Ship it with `.tools/THIRD-PARTY-NOTICES.md`. The notice file lists third-party works by source file of the standard library and its packages. It does not say which of them this worker links, so the whole file is the safe list. **Unverified** which entries apply. |
| Unicode character tables | yes | yes | In the file: BloodTorch's letter and number ranges in `tokenizer.blood`, generated from Unicode 16.0.0 by `verify/categories.py`; the Blood standard library has its own tables | Unicode License V3, `.tools/UNICODE-LICENSE.txt`. Ship it. **Unverified** whether the generated ranges need it; it is cheap to include. |
| Story templates in `stories.blood` | yes | yes | In the file | Written for this repository, MIT. No third-party data table. |
| Compiler support code from the LLVM-MinGW toolchain (for example compiler-rt builtins, libunwind) | maybe | maybe | Possibly statically linked | LLVM licence (Apache 2.0 with LLVM exceptions). `bootstrap.ps1` extracts only a few binaries and `lib/clang`, no licence text, so the toolchain's notices are absent from `.tools`. Finding, see [findings](#findings). **Unverified** whether any of it is linked. |
| Microsoft Visual C++ runtime (`vcruntime140.dll`) | yes | yes | Loaded at start; not in the file, not beside it | Microsoft Visual C++ Redistributable. The host must require it or ship the Redistributable under Microsoft's terms. **Unverified**. |
| Universal C runtime (`api-ms-win-crt-*.dll`) | yes | yes | Loaded at start; part of Windows 10 and later | Windows component. Do not ship. **Unverified** for older systems. |
| Windows system libraries (`kernel32.dll`, `ws2_32.dll`, `bcrypt.dll`, `dbghelp.dll`, `api-ms-win-core-synch-l1-2-0.dll`) | yes | yes | Loaded at start or on demand; part of Windows | Windows components. Do not ship. |
| NVIDIA driver interface (`nvcuda.dll`) | no | yes | Named in the file, loaded on demand | Part of the NVIDIA display driver, installed with the GPU driver. The host must require a driver, not ship it. |
| cuBLAS (`cublas64_13.dll`) | no | yes | Imported by the file at load time; not beside it | NVIDIA CUDA Toolkit licence. Needs a decision, see [CUDA DLLs](#cuda-dlls). |
| cuBLAS LT (`cublasLt64_13.dll`) | no | yes | Not named in the file; `cublas64_13.dll` loads it | Same licence. Needs the same decision. |

## DLL names in the executables

The script reads every name ending in `.dll` from each file. It also checks that no DLL sits beside a freshly built worker: today none does, so the CUDA worker finds cuBLAS only through `PATH` or its own folder, as the [worker guide](../runtime/README.md) says. The names are compared in lower case.

| DLL | CPU | CUDA | How | Owner |
| --- | --- | --- | --- | --- |
| `api-ms-win-core-synch-l1-2-0.dll` | yes | yes | Import | Windows |
| `api-ms-win-crt-environment-l1-1-0.dll` | yes | yes | Import | Windows (UCRT) |
| `api-ms-win-crt-heap-l1-1-0.dll` | yes | yes | Import | Windows (UCRT) |
| `api-ms-win-crt-locale-l1-1-0.dll` | yes | yes | Import | Windows (UCRT) |
| `api-ms-win-crt-math-l1-1-0.dll` | yes | yes | Import | Windows (UCRT) |
| `api-ms-win-crt-runtime-l1-1-0.dll` | yes | yes | Import | Windows (UCRT) |
| `api-ms-win-crt-stdio-l1-1-0.dll` | yes | yes | Import | Windows (UCRT) |
| `api-ms-win-crt-string-l1-1-0.dll` | yes | yes | Import | Windows (UCRT) |
| `bcrypt.dll` | yes | yes | Import | Windows |
| `cublas64_13.dll` | no | yes | Import | NVIDIA |
| `dbghelp.dll` | yes | yes | Name in the file, loaded on demand | Windows |
| `kernel32.dll` | yes | yes | Import | Windows |
| `nvcuda.dll` | no | yes | Name in the file, loaded on demand | NVIDIA driver |
| `vcruntime140.dll` | yes | yes | Import | Microsoft Visual C++ runtime |
| `ws2_32.dll` | yes | yes | Import | Windows |

## Notice files

The host must ship these with a worker. A file that is listed but absent is a finding, and the script fails on it. `.tools/` is ignored by Git and filled by `bootstrap.ps1`.

| File | Needed by | Source and how it was produced |
| --- | --- | --- |
| `LICENSE` | always | BloodTorch's own MIT text, tracked in this repository. |
| `.tools/LICENSE` | always | Extracted by `bootstrap.ps1` (`tar -xf` of the pinned `blood-0.0.25-windows-x86_64.zip`), together with the two files below. SHA-256 `B1FE69AFE2F6FE0884EFC8936DAB69BBDF3A319B3828A965EE1304FBD6A60021`. |
| `.tools/THIRD-PARTY-NOTICES.md` | always | The same archive, written by the Blood authors. SHA-256 `CD28D853C550438C5D757680E8DB4DC43F82980D161C6E20EF9489913110EAAB`. 534 lines, 20 works. |
| `.tools/UNICODE-LICENSE.txt` | always | The same archive. SHA-256 `E7A93B009565CFCE55919A381437AC4DB883E9DA2126FA28B91D12732BC53D96`. |
| `.tools/cu13/licenses/License.txt` | cuda | NVIDIA's licence text as found next to the local CUDA files, which `bootstrap.ps1` does not place. SHA-256 `AD6F5853FBA0CA0D159D0F58D49AE49830C2F8C93F7A92648B9CE90ADB4C6CCD`. Read, not copied here. |

`.tools/cu13/licenses/CUDA-runtime.txt` is byte-identical to `License.txt`. No LLVM-MinGW, Microsoft Visual C++ Redistributable or Windows notice file exists in `.tools`, see [findings](#findings).

## CUDA DLLs

The question is whether the host may ship `cublas64_13.dll` and `cublasLt64_13.dll` or must require a CUDA install. This is the reading of the local copy of NVIDIA's text (`.tools/cu13/licenses/License.txt`), which the [NVIDIA CUDA EULA page](https://docs.nvidia.com/cuda/eula/index.html) is expected to match. The page was opened on 1 January 2027, and only the points named below were read from it. The word-level comparison that was measured is between the local `License.txt` and the `EULA.txt` of toolkit 13.5. The toolkit the DLLs came from is not known (cuBLAS 13.4.1, toolkit release unidentified), so the terms are **unverified** for them.

- Measured: the local `License.txt` (SHA-256 `AD6F5853FBA0CA0D159D0F58D49AE49830C2F8C93F7A92648B9CE90ADB4C6CCD`) carries no date, and differs from the `EULA.txt` of toolkit 13.5 (SHA-256 `47168F0A8DBFBBBFB80FAAB15D6DCFBB3D0DEEED8F9B15B0F8C4635BD778BD6A`, whose body carries "Last updated: January 26, 2026"). The local text has a shorter distribution list (no `nvJitLink`, `cuda_bf16.h` or Jetson entry; each is found in the `EULA.txt`), and the `EULA.txt` differs in the critical-applications clause, section 1.1.6 on components under other licences, the samples paragraph and an added part on components of the driver and compiler. The local text is therefore an older or otherwise different revision whose date is unknown.
- Observed on the page, not measured: its footer says "Last updated on Dec 03, 2026", and no hash or saved copy of the page is recorded. Whether the page equals the toolkit 13.5 `EULA.txt` was not checked word by word, so the page is not claimed to match it.
- The page still lists the CUDA BLAS Library for Windows as `cublas.dll, cublasLt.dll`, not `cublas64_13.dll` and `cublasLt64_13.dll`. Only this list row was read on the page; no other term of the page was read closely enough to mark verified.
- The local `License.txt` is not a safe stand-in for the terms of the DLLs used.

- The local text grants distribution of the portions "identified in this Agreement as distributable", inside an application that meets its requirements (section 1.1.1 and 1.1.2).
- Its attachment A lists, under CUDA BLAS Library for Windows, `cublas.dll, cublasLt.dll`. The files here are named `cublas64_13.dll` and `cublasLt64_13.dll`. The text does not say these are the same components, so the safe answer is: **require a CUDA install** until NVIDIA confirms the names, or ask NVIDIA at the contact address in section 2.5 of that text.
- The driver (`nvcuda.dll`) is not in the Windows part of attachment A. The only driver libraries it lists are Linux ones, distributable only from a CUDA container. The host must require a driver install and never ship `nvcuda.dll`.
- Section 1.1.2 asks for "material additional functionality" beyond the SDK, that the DLLs are "only accessed by your application", and that the host's own terms be consistent with the agreement. A host that shipped the DLLs would have to meet these and keep the notices below.
- Later sections of the same text carry third-party notices for cuBLAS routines (BSD-style licences that require the notice in binary distributions). They would travel with the DLLs.

If the host requires an install, it ships none of NVIDIA's files and only needs to say so in its own documentation. BloodTorch does not copy or redistribute any NVIDIA file.

## Toolkit comparison

On 1 January 2027 CUDA Toolkit 13.5 (`nvcc` release 13.5, V13.5.79; `version.json` lists CUDA SDK 13.5.1 and libcublas 13.11.0.59) was installed with winget on the inspection machine and its files were compared with `.tools/cu13`, read in place and not copied.

| File | `.tools/cu13` (the shipped worker's DLL) | Toolkit 13.5 |
| --- | --- | --- |
| `cublas64_13.dll` | 51,572,848 bytes, file version `6,14,11,1341`, description "Version 13.4.1", SHA-256 `91200C2F...`  | 45,290,096 bytes, file version `6,14,11,13110`, description "Version 13.11.0", SHA-256 `5ADD17CA3A604BC2AB87DAE529BFEEE92D03FF02D080356A8A063C8CDA59D935` |
| `cublasLt64_13.dll` | 455,685,232 bytes, file version `6,14,11,1341`, SHA-256 `8F54D7B3...` | 462,043,760 bytes, file version `6,14,11,13110`, SHA-256 `B956F770FEB0005A087A7C8F7BECF0C2F51496997DC4BBC3080F4A4FEEE16A03` |

Sizes, hashes and versions all differ, so the DLLs in `.tools/cu13` are not those of toolkit 13.5. What the evidence shows is the cuBLAS library version, 13.4.1, read from the DLL. Which CUDA Toolkit release contained cuBLAS 13.4.1 is not shown by any file or page read here, so the toolkit release stays unidentified. Installing a toolkit with a matching `version.json` beside `.tools/cu13`, or the provenance of the hand-placed files, would close this.

## Licence terms

| Term | Subject | Status and where to read it |
| --- | --- | --- |
| T1 | BloodTorch MIT: keep the notice in copies | **unverified** by counsel; text in `LICENSE` of this repository, read. |
| T2 | Blood runtime and library MIT: keep the notice | **unverified**; text in `.tools/LICENSE`, read. Which third-party entries of `.tools/THIRD-PARTY-NOTICES.md` apply is not known. |
| T3 | Unicode License V3 for generated tables | **unverified**; text in `.tools/UNICODE-LICENSE.txt`, not read in full for this record. |
| T4 | LLVM-MinGW runtime pieces, if linked | **unverified**; no text is present locally. The release page of LLVM-MinGW 20261215 was not read. |
| T5 | Microsoft Visual C++ runtime redistribution | **unverified**; no text read. |
| T6 | NVIDIA: distributing `cublas64_13.dll` and `cublasLt64_13.dll` | **unverified**; local text above, and the [EULA page](https://docs.nvidia.com/cuda/eula/index.html) read on 1 January 2027, which was not compared with the local text. Both list `cublas.dll, cublasLt.dll`, not the two names used. |
| T7 | NVIDIA: the driver is never shipped | **unverified**; same text, attachment A lists no Windows driver library. |
| T8 | cuBLAS third-party notices travel with the DLLs | **unverified**; same text, sections that name cuBLAS routines. |
| T9 | Windows components are not redistributed | **unverified**; no Microsoft text read. |
| T10 | The current [NVIDIA CUDA EULA page](https://docs.nvidia.com/cuda/eula/index.html) applies to the DLLs used | **unverified**; opened on 1 January 2027 with only the cuBLAS list row read, the local `License.txt` differs from the toolkit 13.5 `EULA.txt`, and the toolkit release of the DLLs is unidentified. |

## Findings

- The CUDA toolkit (`.tools/cu13`) and its licence text are not placed by `bootstrap.ps1`, so a clean checkout has neither and its provenance is not recorded. The DLLs report cuBLAS 13.4.1 and differ from toolkit 13.5, but the toolkit release stays unidentified and the text of the EULA for them is unconfirmed. The local `License.txt` carries no date and differs from the toolkit 13.5 `EULA.txt`.
- Attachment A names `cublas.dll, cublasLt.dll`; the files used are `cublas64_13.dll` and `cublasLt64_13.dll`.
- `bootstrap.ps1` extracts no LLVM-MinGW licence text, so the pinned compiler's notices are not available locally.
- Blood's `THIRD-PARTY-NOTICES.md` is not mapped to the modules a worker links, so it cannot be trimmed.
- The Visual C++ runtime is needed by both workers and is not covered by any file in `.tools`.
- No worker build places a DLL beside the executable.

## Not checked

The clean-install and release checks stay in [#77](https://github.com/tribaxat/blood-torch/issues/77) and [#53](https://github.com/tribaxat/blood-torch/issues/53). Reproducibility of the executables, Linux and macOS builds, the Vulkan backend (not in the workers yet) and the GPU run of the CUDA worker are not covered here.
