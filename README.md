# AdaptorPhysX Native

Engine-independent C++17 XPBD core for AdaptorPhysX. The CPU reference backend is
always available. CUDA is optional at configure time and mandatory for the Phase 0
CUDA validation lane.

## Windows toolchain

- CMake 3.30+
- Ninja
- MSVC activated through `vcvarsall.bat`
- CUDA 12.6 for the CUDA backend

Use `tools/ci_local.ps1` for the supported local build and test flow. Visual Studio
generators and unsupported-host overrides are intentionally not used.
The bare command defaults to the CUDA Release lane so it enforces the Phase 0
DL-5 performance gate; pass `-Backend` or `-Configuration` explicitly for other
local lanes.

The authoritative requirements live in the superproject `docs/` directory.
