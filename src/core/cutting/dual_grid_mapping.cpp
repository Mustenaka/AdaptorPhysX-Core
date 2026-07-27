#include "core/cutting/dual_grid_mapping.h"

#include <cmath>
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
  return WorldResult::kSuccess;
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

}  // namespace apx
