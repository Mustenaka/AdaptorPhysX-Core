#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/math_types.h"

namespace apx {

using ParticleId = std::uint32_t;

struct ParticleDesc final {
  Vec3 position{};
  Vec3 velocity{};
  float invMass = 1.0F;
};

class World;

// Particle state uses one array per field so CPU and device backends can consume
// contiguous, deterministic insertion-order data without layout translation.
class ParticleSoA final {
 public:
  [[nodiscard]] std::size_t size() const noexcept { return positions_.size(); }
  [[nodiscard]] bool empty() const noexcept { return positions_.empty(); }
  [[nodiscard]] std::size_t capacity() const noexcept { return positions_.capacity(); }

  [[nodiscard]] const std::vector<Vec3>& positions() const noexcept { return positions_; }
  [[nodiscard]] const std::vector<Vec3>& previousPositions() const noexcept {
    return previousPositions_;
  }
  [[nodiscard]] const std::vector<Vec3>& velocities() const noexcept { return velocities_; }
  [[nodiscard]] const std::vector<float>& invMasses() const noexcept { return invMasses_; }
  [[nodiscard]] const std::vector<std::uint32_t>& activeFlags() const noexcept {
    return activeFlags_;
  }

 private:
  friend class World;

  [[nodiscard]] bool canAppend(std::size_t count) const noexcept {
    if (count > static_cast<std::size_t>(std::numeric_limits<ParticleId>::max()) - size()) {
      return false;
    }

    return count <= positions_.max_size() - size() &&
           count <= previousPositions_.max_size() - size() &&
           count <= velocities_.max_size() - size() && count <= invMasses_.max_size() - size();
  }

  // World validates the complete batch first. Reserving every array before the
  // first insertion gives invalid inputs and allocation failures a strong
  // no-partial-state-mutation guarantee with the default allocator.
  void appendValidated(const ParticleDesc* particles, std::size_t count) {
    const std::size_t newSize = size() + count;
    positions_.reserve(newSize);
    previousPositions_.reserve(newSize);
    velocities_.reserve(newSize);
    invMasses_.reserve(newSize);

    for (std::size_t index = 0; index < count; ++index) {
      const ParticleDesc& particle = particles[index];
      positions_.push_back(particle.position);
      previousPositions_.push_back(particle.position);
      velocities_.push_back(particle.velocity);
      invMasses_.push_back(particle.invMass);
    }
  }

  std::vector<Vec3> positions_;
  std::vector<Vec3> previousPositions_;
  std::vector<Vec3> velocities_;
  std::vector<float> invMasses_;
  // Slots beyond size() are the sealed runtime activation pool. Active IDs
  // always form a prefix, so solver dispatch can keep using size() while this
  // mask makes the inactive->active state transition explicit and auditable.
  std::vector<std::uint32_t> activeFlags_;
};

}  // namespace apx
