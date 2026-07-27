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
