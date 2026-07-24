# Phase 0 toolchain probe

Probe date: 2026-07-24

Source: `src/compute/cuda/cuda_backend.cu`

CUDA: 12.6.20

Target architecture: `sm_89`

## VS 2026 / MSVC 19.50

Command path: `tools/toolchain_probe.ps1 -Toolchain vs2026`

Result: **expected failure**. CUDA 12.6 rejected the VS 2026 host compiler:

```text
host_config.h(170): fatal error C1189: #error:
-- unsupported Microsoft Visual Studio version!
Only the versions between 2017 and 2022 (inclusive) are supported!
```

No unsupported-host override was used.

## VS 2022 / MSVC 14.44

Command path: `tools/toolchain_probe.ps1 -Toolchain vs2022-14.44`

Result: **pass**. `nvcc` compiled the CUDA translation unit for `sm_89` with the
VS 2022 x64 host environment. The normal CMake build additionally verifies link
and execution.

MSVC 14.38 remains an installed fallback and was not needed.
