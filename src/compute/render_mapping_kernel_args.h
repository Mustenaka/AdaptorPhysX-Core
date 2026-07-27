#pragma once

#include <cstdint>

#include "compute/backend.h"

namespace apx::compute {

struct EvaluateRenderBindingsKernelArgs final {
  Buffer positions{};
  Buffer particleAIds{};
  Buffer particleBIds{};
  Buffer particleCIds{};
  Buffer weightsA{};
  Buffer weightsB{};
  Buffer weightsC{};
  Buffer renderPositions{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  std::uint32_t bindingCount = 0;
};

struct RebuildRenderNormalsKernelArgs final {
  Buffer renderPositions{};
  Buffer triangleVertexIds{};
  Buffer vertexTriangleOffsets{};
  Buffer vertexTriangleIds{};
  Buffer renderNormals{};
  Buffer numericalStatus{};
  std::uint32_t renderVertexCount = 0;
  std::uint32_t triangleCount = 0;
};

}  // namespace apx::compute
