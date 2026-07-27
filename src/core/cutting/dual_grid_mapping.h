#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/math_types.h"
#include "core/particles.h"

namespace apx {

using RenderVertexId = std::uint32_t;

struct RenderVertexBindingDesc final {
  ParticleId particleA = 0;
  ParticleId particleB = 0;
  ParticleId particleC = 0;
  float weightA = 0.0F;
  float weightB = 0.0F;
  float weightC = 0.0F;
};

class World;

class RenderVertexBindingSet final {
 public:
  [[nodiscard]] std::size_t size() const noexcept { return particleAIds_.size(); }
  [[nodiscard]] bool empty() const noexcept { return particleAIds_.empty(); }
  [[nodiscard]] const std::vector<ParticleId>& particleAIds() const noexcept {
    return particleAIds_;
  }
  [[nodiscard]] const std::vector<ParticleId>& particleBIds() const noexcept {
    return particleBIds_;
  }
  [[nodiscard]] const std::vector<ParticleId>& particleCIds() const noexcept {
    return particleCIds_;
  }
  [[nodiscard]] const std::vector<float>& weightsA() const noexcept { return weightsA_; }
  [[nodiscard]] const std::vector<float>& weightsB() const noexcept { return weightsB_; }
  [[nodiscard]] const std::vector<float>& weightsC() const noexcept { return weightsC_; }

 private:
  friend class World;

  std::vector<ParticleId> particleAIds_;
  std::vector<ParticleId> particleBIds_;
  std::vector<ParticleId> particleCIds_;
  std::vector<float> weightsA_;
  std::vector<float> weightsB_;
  std::vector<float> weightsC_;
};

class RenderTriangleSet final {
 public:
  [[nodiscard]] std::size_t triangleCount() const noexcept {
    return triangleVertexIds_.size() / 3U;
  }
  [[nodiscard]] const std::vector<RenderVertexId>& triangleVertexIds() const noexcept {
    return triangleVertexIds_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& vertexTriangleOffsets() const noexcept {
    return vertexTriangleOffsets_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& vertexTriangleIds() const noexcept {
    return vertexTriangleIds_;
  }

 private:
  friend class World;

  std::vector<RenderVertexId> triangleVertexIds_;
  std::vector<std::uint32_t> vertexTriangleOffsets_;
  std::vector<std::uint32_t> vertexTriangleIds_;
};

}  // namespace apx
