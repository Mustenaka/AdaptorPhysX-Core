#include "core/cutting/dual_grid_mapping.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#include "core/world.h"

namespace apx {
namespace {

[[nodiscard]] bool evaluateBinding(const ParticleSoA& particles, ParticleId particleA,
                                   ParticleId particleB, ParticleId particleC, float weightA,
                                   float weightB, float weightC, Vec3* outPosition) noexcept {
  const Vec3& positionA = particles.positions()[particleA];
  const Vec3& positionB = particles.positions()[particleB];
  const Vec3& positionC = particles.positions()[particleC];
  const Vec3 position{
      positionA.x * weightA + positionB.x * weightB + positionC.x * weightC,
      positionA.y * weightA + positionB.y * weightB + positionC.y * weightC,
      positionA.z * weightA + positionB.z * weightB + positionC.z * weightC,
  };
  if (!isFinite(position)) {
    return false;
  }
  *outPosition = position;
  return true;
}

[[nodiscard]] Vec3 subtract(const Vec3& left, const Vec3& right) noexcept {
  return Vec3{left.x - right.x, left.y - right.y, left.z - right.z};
}

[[nodiscard]] float dot(const Vec3& left, const Vec3& right) noexcept {
  return (left.x * right.x + left.y * right.y) + left.z * right.z;
}

[[nodiscard]] Vec3 cross(const Vec3& left, const Vec3& right) noexcept {
  return Vec3{
      left.y * right.z - left.z * right.y,
      left.z * right.x - left.x * right.z,
      left.x * right.y - left.y * right.x,
  };
}

[[nodiscard]] float lengthSquared(const Vec3& value) noexcept { return dot(value, value); }

struct ClosestPointResult final {
  Vec3 point{};
  float weightA = 0.0F;
  float weightB = 0.0F;
  float weightC = 0.0F;
};

// Fixed Ericson-region order is part of the deterministic authoring contract.
[[nodiscard]] ClosestPointResult closestPointOnTriangle(const Vec3& point, const Vec3& a,
                                                        const Vec3& b, const Vec3& c) noexcept {
  const Vec3 ab = subtract(b, a);
  const Vec3 ac = subtract(c, a);
  const Vec3 ap = subtract(point, a);
  const float d1 = dot(ab, ap);
  const float d2 = dot(ac, ap);
  if (d1 <= 0.0F && d2 <= 0.0F) {
    return ClosestPointResult{a, 1.0F, 0.0F, 0.0F};
  }

  const Vec3 bp = subtract(point, b);
  const float d3 = dot(ab, bp);
  const float d4 = dot(ac, bp);
  if (d3 >= 0.0F && d4 <= d3) {
    return ClosestPointResult{b, 0.0F, 1.0F, 0.0F};
  }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0F && d1 >= 0.0F && d3 <= 0.0F) {
    const float weightB = d1 / (d1 - d3);
    return ClosestPointResult{
        Vec3{a.x + weightB * ab.x, a.y + weightB * ab.y, a.z + weightB * ab.z},
        1.0F - weightB,
        weightB,
        0.0F,
    };
  }

  const Vec3 cp = subtract(point, c);
  const float d5 = dot(ab, cp);
  const float d6 = dot(ac, cp);
  if (d6 >= 0.0F && d5 <= d6) {
    return ClosestPointResult{c, 0.0F, 0.0F, 1.0F};
  }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0F && d2 >= 0.0F && d6 <= 0.0F) {
    const float weightC = d2 / (d2 - d6);
    return ClosestPointResult{
        Vec3{a.x + weightC * ac.x, a.y + weightC * ac.y, a.z + weightC * ac.z},
        1.0F - weightC,
        0.0F,
        weightC,
    };
  }

  const float va = d3 * d6 - d5 * d4;
  const float d43 = d4 - d3;
  const float d56 = d5 - d6;
  if (va <= 0.0F && d43 >= 0.0F && d56 >= 0.0F) {
    const float weightC = d43 / (d43 + d56);
    const Vec3 bc = subtract(c, b);
    return ClosestPointResult{
        Vec3{b.x + weightC * bc.x, b.y + weightC * bc.y, b.z + weightC * bc.z},
        0.0F,
        1.0F - weightC,
        weightC,
    };
  }

  const float inverseDenominator = 1.0F / (va + vb + vc);
  const float weightB = vb * inverseDenominator;
  const float weightC = vc * inverseDenominator;
  return ClosestPointResult{
      Vec3{a.x + ab.x * weightB + ac.x * weightC, a.y + ab.y * weightB + ac.y * weightC,
           a.z + ab.z * weightB + ac.z * weightC},
      1.0F - weightB - weightC,
      weightB,
      weightC,
  };
}

}  // namespace

WorldResult World::setRenderVertexBindings(const RenderVertexBindingDesc* bindings,
                                           std::size_t count) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if (bindings == nullptr && count != 0) {
    return WorldResult::kInvalidArgument;
  }
  if (count > std::numeric_limits<RenderVertexId>::max()) {
    return WorldResult::kCapacityExceeded;
  }

  RenderVertexBindingSet replacement;
  std::vector<Vec3> replacementPositions;
  replacement.particleAIds_.reserve(count);
  replacement.particleBIds_.reserve(count);
  replacement.particleCIds_.reserve(count);
  replacement.weightsA_.reserve(count);
  replacement.weightsB_.reserve(count);
  replacement.weightsC_.reserve(count);
  replacementPositions.reserve(count);

  for (std::size_t index = 0; index < count; ++index) {
    const RenderVertexBindingDesc& binding = bindings[index];
    if (binding.particleA >= particles_.size() || binding.particleB >= particles_.size() ||
        binding.particleC >= particles_.size() || binding.particleA == binding.particleB ||
        binding.particleA == binding.particleC || binding.particleB == binding.particleC ||
        !std::isfinite(binding.weightA) || !std::isfinite(binding.weightB) ||
        !std::isfinite(binding.weightC) || binding.weightA < 0.0F || binding.weightB < 0.0F ||
        binding.weightC < 0.0F) {
      return WorldResult::kInvalidArgument;
    }

    const float weightSum = (binding.weightA + binding.weightB) + binding.weightC;
    if (!std::isfinite(weightSum) || weightSum <= 0.0F) {
      return WorldResult::kInvalidArgument;
    }
    const float inverseWeightSum = 1.0F / weightSum;
    const float weightA = binding.weightA * inverseWeightSum;
    const float weightB = binding.weightB * inverseWeightSum;
    const float weightC = binding.weightC * inverseWeightSum;
    if (!std::isfinite(weightA) || !std::isfinite(weightB) || !std::isfinite(weightC)) {
      return WorldResult::kInvalidArgument;
    }

    Vec3 position{};
    if (!evaluateBinding(particles_, binding.particleA, binding.particleB, binding.particleC,
                         weightA, weightB, weightC, &position)) {
      return WorldResult::kInvalidArgument;
    }
    replacement.particleAIds_.push_back(binding.particleA);
    replacement.particleBIds_.push_back(binding.particleB);
    replacement.particleCIds_.push_back(binding.particleC);
    replacement.weightsA_.push_back(weightA);
    replacement.weightsB_.push_back(weightB);
    replacement.weightsC_.push_back(weightC);
    replacementPositions.push_back(position);
  }

  renderVertexBindings_ = std::move(replacement);
  renderVertexPositions_ = std::move(replacementPositions);
  renderTriangles_ = {};
  renderVertexNormals_.assign(count, Vec3{});
  return WorldResult::kSuccess;
}

WorldResult World::bindRenderVertices(const Vec3* renderRestPositions,
                                      std::size_t renderVertexCount,
                                      const ParticleId* simulationTriangleParticleIds,
                                      std::size_t simulationTriangleCount) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if ((renderRestPositions == nullptr && renderVertexCount != 0) ||
      (simulationTriangleParticleIds == nullptr && simulationTriangleCount != 0)) {
    return WorldResult::kInvalidArgument;
  }
  if (renderVertexCount > std::numeric_limits<RenderVertexId>::max() ||
      simulationTriangleCount > std::numeric_limits<std::uint32_t>::max() ||
      simulationTriangleCount > std::numeric_limits<std::size_t>::max() / 3U) {
    return WorldResult::kCapacityExceeded;
  }
  if (renderVertexCount != 0 && simulationTriangleCount == 0) {
    return WorldResult::kInvalidArgument;
  }

  std::vector<RenderVertexBindingDesc> bindings;
  bindings.reserve(renderVertexCount);
  for (std::size_t triangleIndex = 0; triangleIndex < simulationTriangleCount; ++triangleIndex) {
    const ParticleId particleA = simulationTriangleParticleIds[triangleIndex * 3U];
    const ParticleId particleB = simulationTriangleParticleIds[triangleIndex * 3U + 1U];
    const ParticleId particleC = simulationTriangleParticleIds[triangleIndex * 3U + 2U];
    if (particleA >= particles_.size() || particleB >= particles_.size() ||
        particleC >= particles_.size() || particleA == particleB || particleA == particleC ||
        particleB == particleC) {
      return WorldResult::kInvalidArgument;
    }
    const Vec3& a = particles_.positions()[particleA];
    const Vec3& b = particles_.positions()[particleB];
    const Vec3& c = particles_.positions()[particleC];
    const float areaSquared = lengthSquared(cross(subtract(b, a), subtract(c, a)));
    if (!isFinite(a) || !isFinite(b) || !isFinite(c) || !std::isfinite(areaSquared) ||
        areaSquared <= 0.0F) {
      return WorldResult::kInvalidArgument;
    }
  }

  for (std::size_t vertexIndex = 0; vertexIndex < renderVertexCount; ++vertexIndex) {
    const Vec3& renderPosition = renderRestPositions[vertexIndex];
    if (!isFinite(renderPosition)) {
      return WorldResult::kInvalidArgument;
    }
    float bestDistanceSquared = std::numeric_limits<float>::infinity();
    RenderVertexBindingDesc best{};
    for (std::size_t triangleIndex = 0; triangleIndex < simulationTriangleCount; ++triangleIndex) {
      const ParticleId particleA = simulationTriangleParticleIds[triangleIndex * 3U];
      const ParticleId particleB = simulationTriangleParticleIds[triangleIndex * 3U + 1U];
      const ParticleId particleC = simulationTriangleParticleIds[triangleIndex * 3U + 2U];
      const ClosestPointResult closest = closestPointOnTriangle(
          renderPosition, particles_.positions()[particleA], particles_.positions()[particleB],
          particles_.positions()[particleC]);
      const float distanceSquared = lengthSquared(subtract(renderPosition, closest.point));
      if (!std::isfinite(distanceSquared) || !std::isfinite(closest.weightA) ||
          !std::isfinite(closest.weightB) || !std::isfinite(closest.weightC)) {
        return WorldResult::kInvalidArgument;
      }
      // Strict replacement makes exact ties retain the lower stable triangle ID.
      if (distanceSquared < bestDistanceSquared) {
        bestDistanceSquared = distanceSquared;
        best = RenderVertexBindingDesc{particleA,       particleB,       particleC,
                                       closest.weightA, closest.weightB, closest.weightC};
      }
    }
    bindings.push_back(best);
  }
  return setRenderVertexBindings(bindings.empty() ? nullptr : bindings.data(), bindings.size());
}

WorldResult World::setRenderTriangles(const RenderVertexId* triangleVertexIds,
                                      std::size_t triangleCount) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if ((triangleVertexIds == nullptr && triangleCount != 0) ||
      triangleCount > std::numeric_limits<std::uint32_t>::max() ||
      triangleCount > std::numeric_limits<std::size_t>::max() / 3U) {
    return triangleVertexIds == nullptr && triangleCount != 0 ? WorldResult::kInvalidArgument
                                                              : WorldResult::kCapacityExceeded;
  }

  RenderTriangleSet replacement;
  if (triangleCount != 0) {
    replacement.triangleVertexIds_.assign(triangleVertexIds,
                                          triangleVertexIds + triangleCount * 3U);
  }
  replacement.vertexTriangleOffsets_.assign(renderVertexBindings_.size() + 1U, 0U);
  for (std::size_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex) {
    const RenderVertexId vertexA = triangleVertexIds[triangleIndex * 3U];
    const RenderVertexId vertexB = triangleVertexIds[triangleIndex * 3U + 1U];
    const RenderVertexId vertexC = triangleVertexIds[triangleIndex * 3U + 2U];
    if (vertexA >= renderVertexBindings_.size() || vertexB >= renderVertexBindings_.size() ||
        vertexC >= renderVertexBindings_.size() || vertexA == vertexB || vertexA == vertexC ||
        vertexB == vertexC) {
      return WorldResult::kInvalidArgument;
    }
    const float areaSquared = lengthSquared(
        cross(subtract(renderVertexPositions_[vertexB], renderVertexPositions_[vertexA]),
              subtract(renderVertexPositions_[vertexC], renderVertexPositions_[vertexA])));
    if (!std::isfinite(areaSquared) || areaSquared <= 0.0F) {
      return WorldResult::kInvalidArgument;
    }
    ++replacement.vertexTriangleOffsets_[vertexA + 1U];
    ++replacement.vertexTriangleOffsets_[vertexB + 1U];
    ++replacement.vertexTriangleOffsets_[vertexC + 1U];
  }
  for (std::size_t index = 1; index < replacement.vertexTriangleOffsets_.size(); ++index) {
    replacement.vertexTriangleOffsets_[index] += replacement.vertexTriangleOffsets_[index - 1U];
  }
  replacement.vertexTriangleIds_.resize(triangleCount * 3U);
  std::vector<std::uint32_t> cursors = replacement.vertexTriangleOffsets_;
  for (std::uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex) {
    for (std::size_t corner = 0; corner < 3U; ++corner) {
      const RenderVertexId vertex = triangleVertexIds[triangleIndex * 3U + corner];
      replacement.vertexTriangleIds_[cursors[vertex]++] = triangleIndex;
    }
  }
  renderTriangles_ = std::move(replacement);
  renderVertexNormals_.assign(renderVertexBindings_.size(), Vec3{});
  return rebuildRenderVertexNormalsCpu();
}

WorldResult World::evaluateRenderVertexBindingsCpu() noexcept {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  for (std::size_t index = 0; index < renderVertexBindings_.size(); ++index) {
    Vec3 position{};
    if (!evaluateBinding(
            particles_, renderVertexBindings_.particleAIds_[index],
            renderVertexBindings_.particleBIds_[index], renderVertexBindings_.particleCIds_[index],
            renderVertexBindings_.weightsA_[index], renderVertexBindings_.weightsB_[index],
            renderVertexBindings_.weightsC_[index], &position)) {
      return poisonNumerically();
    }
    renderVertexPositions_[index] = position;
  }
  return WorldResult::kSuccess;
}

WorldResult World::rebuildRenderVertexNormalsCpu() noexcept {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if (renderVertexNormals_.size() != renderVertexBindings_.size()) {
    return poisonNumerically();
  }
  const auto& triangles = renderTriangles_.triangleVertexIds_;
  const auto& offsets = renderTriangles_.vertexTriangleOffsets_;
  const auto& adjacency = renderTriangles_.vertexTriangleIds_;
  if (triangles.empty()) {
    std::fill(renderVertexNormals_.begin(), renderVertexNormals_.end(), Vec3{});
    return WorldResult::kSuccess;
  }
  if (offsets.size() != renderVertexBindings_.size() + 1U) {
    return poisonNumerically();
  }
  for (std::size_t vertexIndex = 0; vertexIndex < renderVertexBindings_.size(); ++vertexIndex) {
    Vec3 sum{};
    for (std::uint32_t adjacencyIndex = offsets[vertexIndex];
         adjacencyIndex < offsets[vertexIndex + 1U]; ++adjacencyIndex) {
      const std::uint32_t triangleIndex = adjacency[adjacencyIndex];
      const RenderVertexId vertexA = triangles[triangleIndex * 3U];
      const RenderVertexId vertexB = triangles[triangleIndex * 3U + 1U];
      const RenderVertexId vertexC = triangles[triangleIndex * 3U + 2U];
      const Vec3 faceNormal =
          cross(subtract(renderVertexPositions_[vertexB], renderVertexPositions_[vertexA]),
                subtract(renderVertexPositions_[vertexC], renderVertexPositions_[vertexA]));
      sum = Vec3{sum.x + faceNormal.x, sum.y + faceNormal.y, sum.z + faceNormal.z};
    }
    const float squaredLength = lengthSquared(sum);
    if (!std::isfinite(squaredLength)) {
      return poisonNumerically();
    }
    if (squaredLength == 0.0F) {
      // A deformed triangle may collapse; the finite zero normal is deterministic and harmless.
      renderVertexNormals_[vertexIndex] = Vec3{};
    } else {
      const float inverseLength = 1.0F / std::sqrt(squaredLength);
      renderVertexNormals_[vertexIndex] =
          Vec3{sum.x * inverseLength, sum.y * inverseLength, sum.z * inverseLength};
    }
  }
  return WorldResult::kSuccess;
}

}  // namespace apx
