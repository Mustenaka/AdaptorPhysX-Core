#include "core/world.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace apx {
namespace {

[[nodiscard]] bool isValidParticle(const ParticleDesc& particle) noexcept {
  return isFinite(particle.position) && isFinite(particle.velocity) &&
         std::isfinite(particle.invMass) && particle.invMass >= 0.0F;
}

}  // namespace

bool isValidWorldConfig(const WorldConfig& config) noexcept {
  return std::isfinite(config.fixedTimeStep) && config.fixedTimeStep > 0.0F &&
         config.solverIterations > 0 && isFinite(config.gravity) &&
         config.initialParticleCapacity <=
             static_cast<std::size_t>(std::numeric_limits<ParticleId>::max());
}

World::World(WorldConfig config) : config_(config) {
  if (!isValidWorldConfig(config_)) {
    throw std::invalid_argument("invalid AdaptorPhysX world configuration");
  }

  if (config_.initialParticleCapacity > 0) {
    particles_.positions_.reserve(config_.initialParticleCapacity);
    particles_.previousPositions_.reserve(config_.initialParticleCapacity);
    particles_.velocities_.reserve(config_.initialParticleCapacity);
    particles_.invMasses_.reserve(config_.initialParticleCapacity);
  }
}

WorldResult World::addParticles(const ParticleDesc* particles, std::size_t count,
                                ParticleId* outFirstParticleId) {
  if (outFirstParticleId == nullptr || (particles == nullptr && count != 0)) {
    return WorldResult::kInvalidArgument;
  }

  if (!particles_.canAppend(count)) {
    return WorldResult::kCapacityExceeded;
  }

  for (std::size_t index = 0; index < count; ++index) {
    if (!isValidParticle(particles[index])) {
      return WorldResult::kInvalidArgument;
    }
  }

  const auto firstParticleId = static_cast<ParticleId>(particles_.size());
  particles_.appendValidated(particles, count);
  *outFirstParticleId = firstParticleId;
  return WorldResult::kSuccess;
}

}  // namespace apx
