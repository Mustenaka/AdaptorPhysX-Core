#pragma once

#include <cstdint>
#include <vector>

#include "core/particles.h"

namespace apx {

using SelfCollisionPairKey = std::uint64_t;

[[nodiscard]] constexpr SelfCollisionPairKey makeSelfCollisionPairKey(
    ParticleId particleA, ParticleId particleB) noexcept {
  const ParticleId minimum = particleA < particleB ? particleA : particleB;
  const ParticleId maximum = particleA < particleB ? particleB : particleA;
  return (static_cast<SelfCollisionPairKey>(minimum) << 32U) | maximum;
}

// Cloth endpoint keys are rebuilt only while topology is being built or
// committed at a cut boundary. Activity remains dynamic: collision queries
// read the current stable constraint-ID flag without rebuilding. Legacy
// DistanceConstraint pairs intentionally retain their frozen P0 collision
// behavior and are not part of this cloth-topology filter.
class SelfCollisionFilter final {
 public:
  void rebuild(const std::vector<ParticleId>& clothParticleAIds,
               const std::vector<ParticleId>& clothParticleBIds);

  [[nodiscard]] bool excludes(ParticleId particleA, ParticleId particleB,
                              const std::vector<std::uint32_t>& clothActiveFlags) const noexcept;

  [[nodiscard]] const std::vector<SelfCollisionPairKey>& clothPairKeys() const noexcept {
    return clothPairKeys_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& clothConstraintIds() const noexcept {
    return clothConstraintIds_;
  }

 private:
  std::vector<SelfCollisionPairKey> clothPairKeys_;
  std::vector<std::uint32_t> clothConstraintIds_;
};

}  // namespace apx
