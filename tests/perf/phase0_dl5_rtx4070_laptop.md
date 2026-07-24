# Phase 0 DL-5 pure-distance baseline

Captured on 2026-07-24 with:

- Native core commit: `4ac739dc0268602ddbf26c1bba282f26dfdc68f0`
- Benchmark harness commit: `833ab03760805ba3f6f07ca354cd42c0e12fa091`

## Workload

| Field | Value |
|---|---:|
| Particles | 100,000 (400 x 250) |
| Distance constraints | 199,350 |
| Fixed particles | Top row |
| Fixed dt | 1/120 s |
| Substeps per frame | 2 |
| Solver iterations | 8 |
| Collision | Disabled |
| Warmup / samples | 120 / 600 frames |

The timed interval is `CudaDistancePipeline::step` plus
`CudaDistancePipeline::sync` for each frame. It includes integration, lambda
clear, distance solving, velocity update, synchronization, and the sticky
numerical-status check. World/pipeline initialization and the final full-state
readback are outside the timed interval.

## Reference machine and result

| Field | Value |
|---|---:|
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB) |
| Driver / CUDA / compute capability | 596.49 / 12.6.20 / 8.9 |
| Build | Release, MSVC 19.44.35226, CMake 3.30.2, Ninja 1.12.1, sm_89 |
| Median | **0.6701 ms** |
| p95 (nearest rank) | **1.5376 ms** |
| Median FPS | **1492.4259** |
| DL-5 gate | **PASS** (median <= 8 ms, p95 < 16.667 ms) |

The machine-readable record is
[`phase0_dl5_rtx4070_laptop.json`](phase0_dl5_rtx4070_laptop.json).
