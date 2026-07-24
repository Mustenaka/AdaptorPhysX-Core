# Phase 0 DL-5 pure-distance baseline

Captured on 2026-07-24 from seven traceable benchmark windows on the same
machine and unchanged DL-5 workload. The record includes the P0-9 stored
capture, its final merged-gate rerun, and five independent-process P0-10
windows. The conservative selection is the maximum per-window median.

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
| Warmup / samples per window | 120 / 600 frames |
| Windows | 7 |

The timed interval is `CudaDistancePipeline::step` plus
`CudaDistancePipeline::sync` for each frame. It includes integration, lambda
clear, distance solving, velocity update, synchronization, and the sticky
numerical-status check. World/pipeline initialization and the final full-state
readback are outside the timed interval.

## Reference machine and conservative result

| Field | Value |
|---|---:|
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB) |
| Driver / CUDA / compute capability | 596.49 / 12.6.20 / 8.9 |
| Build | Release, MSVC 19.44.35226, CMake 3.30.2, Ninja 1.12.1, sm_89 |
| Selected window | P0-9 final merged-gate rerun (maximum median) |
| Conservative median | **0.9538 ms** |
| Paired p95 (nearest rank) | **1.8102 ms** |
| Conservative median FPS | **1048.4378** |
| DL-5 gate | **PASS** (median <= 8 ms, p95 < 16.667 ms) |

The stored 0.6701 ms result and final 0.9538 ms rerun differed by 42.34%.
Across all seven observations, median spread was 54.46% relative to the
minimum. Laptop baseline percentages are informational only; ROADMAP DL-5's
absolute thresholds are the authoritative pass/fail criteria.

The machine-readable record is
[`phase0_dl5_rtx4070_laptop.json`](phase0_dl5_rtx4070_laptop.json). Detailed
capture and variability guidance is in [`README.md`](README.md).
