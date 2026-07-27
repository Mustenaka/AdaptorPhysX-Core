# Performance tests

Phase 0 stores reproducible benchmark methodology and hardware-specific
observations here. Generated build output remains outside the source tree.

## Authoritative gate

ROADMAP DL-5 is the only performance hard gate for the pure-distance workload:

- median <= 8 ms;
- nearest-rank p95 < 16.667 ms.

`cuda_distance_100k_benchmark_test.cpp` enforces those absolute thresholds.
`tools/ci_local.ps1` runs that test but does not read a baseline file or perform
a percentage comparison. Hardware baseline percentages are therefore
informational and must not fail CI.

This distinction matters on laptop GPUs, where thermal state, boost clocks,
power policy, and concurrent system load cause substantially more variation
than a desktop benchmark host. ARCHITECTURE section 8's 10% review signal still
requires investigation and a written explanation, but it is not a suitable
automatic hard-fail threshold on this machine.

## Baseline capture method

Keep the DL-5 workload unchanged for every window:

- 400 x 250 = 100,000 particles and 199,350 distance constraints;
- fixed top row, fixed dt 1/120 s;
- two substeps per frame and eight solver iterations;
- collision disabled and GPU-resident state;
- 120 warmup frames followed by 600 measured frames;
- timing scope is `CudaDistancePipeline::step` plus
  `CudaDistancePipeline::sync`.

Capture at least five windows in separate benchmark processes. Retain every
window in the machine-readable record rather than keeping only the fastest
result. The conservative baseline is the maximum per-window median; its p95 is
taken from the same selected window. Regardless of that selected observation,
the absolute DL-5 thresholds above remain authoritative.

## RTX 4070 Laptop observations

The current record contains seven traceable windows: the original P0-9
baseline, the final merged-gate rerun, and five consecutive independent-process
P0-10 captures.

| Window | Median (ms) | p95 (ms) | Median FPS |
|---|---:|---:|---:|
| P0-9 stored baseline | 0.6701 | 1.5376 | 1492.4259 |
| P0-9 final gate rerun | **0.9538** | **1.8102** | **1048.4378** |
| P0-10 K5 #1 | 0.6475 | 1.3293 | 1544.5208 |
| P0-10 K5 #2 | 0.6354 | 1.3871 | 1573.8118 |
| P0-10 K5 #3 | 0.6224 | 1.3641 | 1606.6838 |
| P0-10 K5 #4 | 0.6458 | 1.3806 | 1548.4670 |
| P0-10 K5 #5 | 0.6175 | 1.3117 | 1619.4332 |

The five consecutive P0-10 windows varied by 4.86% from their fastest median.
Across all recorded windows, medians ranged from 0.6175 to 0.9538 ms, a 54.46%
peak-to-peak spread relative to the minimum. The previously stored 0.6701 ms
value to the final 0.9538 ms rerun is a 42.34% increase. This observed
thermal/boost variability is why the conservative baseline is 0.9538 ms and
why percentage deltas on this laptop are review context only.

See `phase0_dl5_rtx4070_laptop.json` for raw observations, provenance, and the
selection rule.

## Phase 1 cloth and bend workload

`cuda_cloth_bend_100k_benchmark_test.cpp` uses a separate fixed Phase 1
workload. It does not replace or relax the DL-5 pure-distance gate:

- 400 x 250 = 100,000 particles;
- 298,701 cloth distance constraints (warp, weft, and both shear diagonals);
- 297,405 isometric bend constraints;
- fixed top row, fixed dt 1/120 s;
- two substeps per frame and eight solver iterations;
- collision disabled and GPU-resident state;
- 120 warmup frames followed by 600 measured frames;
- construction and uploads excluded; timing covers `step` plus `sync`.

The benchmark independently enforces median <= 8 ms and nearest-rank
p95 < 16.667 ms. Capture at least five separate processes and retain all
windows in `phase1_cloth_bend_rtx4070_laptop.json`; the conservative reported
observation is the maximum per-window median and the p95 from that same window.

## Phase 1 Unity exit workload

`phase1_exit_unity_100k` 是独立的 Phase 1 收官条目，不替代或修改上面的
DL-5 pure-distance 与 P1-1 cloth+bend 基线。权威测试位于 Unity
`Assets/Plugins/AdaptorPhysX/Tests/EditMode/PhaseOneDemoEditModeTests.cs`，
结果记录在 `phase1_exit_unity_rtx4070_laptop.json`：

- 400 × 250 = 100,000 initial particles，切割后激活 250 个 stable split
  particles，共 100,250 active particles；
- 199,350 warp/weft cloth constraints、100,000 render bindings、
  198,702 render triangles、particle radius 0.006；
- cut 后 249 个 broken constraint IDs，升序且由数值门精确检查；
- fixed dt 1/120 s，每 Unity frame 两个 substeps、两个 solver iterations，
  self-collision 开启；
- 120 warm-up + 600 measured frames；
- timing 包含 `Step(1/60)`、100k position/normal direct `NativeArray`
  readback 与 `Mesh` upload；world construction、initial upload 与一次性
  cut event 不计入 steady-state，但 cut 耗时单独记录；
- 五个独立 Unity batchmode 进程，取最大 per-window median 及同窗 p95；
- 绝对门为 median ≤ 16.667 ms、p95 ≤ 33.334 ms、steady managed
  allocation = 0 B。

2026-07-27 RTX 4070 Laptop 记录的保守窗口为 K2：median 8.3839 ms、
p95 9.5666 ms（约 119.28 FPS），通过绝对门；五窗最大一次性 cut event
为 159.2044 ms。该 topology event 不被混入 steady-state 60+FPS 数字。
