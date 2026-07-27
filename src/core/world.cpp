#include "core/world.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
  const float fixedTimeStepSquared = config.fixedTimeStep * config.fixedTimeStep;
  const float particleDiameter = config.particleRadius + config.particleRadius;
  const float particleDiameterSquared = particleDiameter * particleDiameter;
  const float inverseCellWidth = config.particleRadius > 0.0F ? 1.0F / particleDiameter : 0.0F;
  const bool collisionConfigValid =
      std::isfinite(config.particleRadius) && config.particleRadius >= 0.0F &&
      (config.particleRadius == 0.0F ||
       (std::isfinite(particleDiameter) && particleDiameter > 0.0F &&
        std::isfinite(particleDiameterSquared) && particleDiameterSquared > 0.0F &&
        std::isfinite(inverseCellWidth) && inverseCellWidth > 0.0F));
  return std::isfinite(config.fixedTimeStep) && config.fixedTimeStep > 0.0F &&
         std::isfinite(fixedTimeStepSquared) && fixedTimeStepSquared > 0.0F &&
         config.solverIterations > 0 && isFinite(config.gravity) && collisionConfigValid &&
         config.initialParticleCapacity <=
             static_cast<std::size_t>(std::numeric_limits<ParticleId>::max()) &&
         config.maximumParticleCapacity <=
             static_cast<std::size_t>(std::numeric_limits<ParticleId>::max()) &&
         (config.maximumParticleCapacity == 0 ||
          config.initialParticleCapacity <= config.maximumParticleCapacity);
}

World::World(WorldConfig config) : config_(config) {
  if (!isValidWorldConfig(config_)) {
    throw std::invalid_argument("invalid AdaptorPhysX world configuration");
  }

  const std::size_t allocationCapacity = config_.maximumParticleCapacity != 0
                                             ? config_.maximumParticleCapacity
                                             : config_.initialParticleCapacity;
  if (allocationCapacity > 0) {
    particles_.positions_.reserve(allocationCapacity);
    particles_.previousPositions_.reserve(allocationCapacity);
    particles_.velocities_.reserve(allocationCapacity);
    particles_.invMasses_.reserve(allocationCapacity);
    kinematicTargetPositions_.reserve(allocationCapacity);
    kinematicTargetActiveFlags_.reserve(allocationCapacity);
    if (config_.maximumParticleCapacity != 0) {
      particles_.activeFlags_.assign(config_.maximumParticleCapacity, 0U);
      kinematicTargetPositions_.assign(config_.maximumParticleCapacity, Vec3{});
      kinematicTargetActiveFlags_.assign(config_.maximumParticleCapacity, 0U);
    } else {
      particles_.activeFlags_.reserve(allocationCapacity);
    }
    if (config_.particleRadius > 0.0F) {
      collisionPositionScratch_.reserve(allocationCapacity);
      collisionSpatialHashEntries_.reserve(allocationCapacity);
    }
  }

  if (config_.particleRadius > 0.0F) {
    const float cellWidth = config_.particleRadius + config_.particleRadius;
    collisionInverseCellWidth_ = 1.0F / cellWidth;
  }
}

WorldResult World::addParticles(const ParticleDesc* particles, std::size_t count,
                                ParticleId* outFirstParticleId) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if (outFirstParticleId == nullptr || (particles == nullptr && count != 0)) {
    return WorldResult::kInvalidArgument;
  }

  if (!particles_.canAppend(count) ||
      (config_.maximumParticleCapacity != 0 &&
       count > config_.maximumParticleCapacity - particles_.size())) {
    return WorldResult::kCapacityExceeded;
  }

  for (std::size_t index = 0; index < count; ++index) {
    if (!isValidParticle(particles[index])) {
      return WorldResult::kInvalidArgument;
    }
  }

  const std::size_t newSize = particles_.size() + count;
  if (config_.particleRadius > 0.0F) {
    collisionPositionScratch_.reserve(newSize);
    collisionSpatialHashEntries_.reserve(newSize);
  }

  const auto firstParticleId = static_cast<ParticleId>(particles_.size());
  particles_.appendValidated(particles, count);
  if (config_.maximumParticleCapacity == 0) {
    kinematicTargetPositions_.resize(newSize);
    kinematicTargetActiveFlags_.resize(newSize, 0U);
  } else {
    std::fill(kinematicTargetActiveFlags_.begin() + firstParticleId,
              kinematicTargetActiveFlags_.begin() + newSize, 0U);
  }
  if (config_.maximumParticleCapacity == 0) {
    particles_.activeFlags_.resize(newSize, 1U);
  } else {
    std::fill(particles_.activeFlags_.begin() + firstParticleId,
              particles_.activeFlags_.begin() + newSize, 1U);
  }
  if (config_.particleRadius > 0.0F) {
    collisionPositionScratch_.resize(newSize);
    collisionSpatialHashEntries_.resize(newSize);
  }
  *outFirstParticleId = firstParticleId;
  return WorldResult::kSuccess;
}

WorldResult World::setKinematicTargets(const KinematicTarget* targets, std::size_t count) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if (targets == nullptr && count != 0) {
    return WorldResult::kInvalidArgument;
  }

  ParticleId previousId = 0;
  for (std::size_t index = 0; index < count; ++index) {
    const KinematicTarget& target = targets[index];
    if (target.particleId >= particles_.size() ||
        particles_.activeFlags_[target.particleId] == 0U || target.active > 1U ||
        !isFinite(target.position) || (index != 0 && target.particleId <= previousId)) {
      return WorldResult::kInvalidArgument;
    }
    previousId = target.particleId;
  }

  for (std::size_t index = 0; index < count; ++index) {
    const KinematicTarget& target = targets[index];
    kinematicTargetPositions_[target.particleId] = target.position;
    kinematicTargetActiveFlags_[target.particleId] = target.active;
    if (target.active == 0U) {
      // Release does not inherit a stale drag velocity. The next substep
      // resumes ordinary gravity/integration from the released position.
      particles_.velocities_[target.particleId] = Vec3{};
    }
  }
  return WorldResult::kSuccess;
}

WorldResult World::setColliderProxies(const ColliderProxy* proxies, std::size_t count) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if ((proxies == nullptr && count != 0) || (count != 0 && config_.particleRadius == 0.0F)) {
    return WorldResult::kInvalidArgument;
  }
  if (count > std::numeric_limits<ColliderProxyId>::max()) {
    return WorldResult::kCapacityExceeded;
  }

  std::vector<ColliderProxy> canonical;
  canonical.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    ColliderProxy proxy{};
    if (!canonicalizeColliderProxy(proxies[index], &proxy)) {
      return WorldResult::kInvalidArgument;
    }
    if (proxy.type == ColliderProxyType::kSphere || proxy.type == ColliderProxyType::kCapsule) {
      const float targetDistance = config_.particleRadius + proxy.data0.w;
      const float targetDistanceSquared = targetDistance * targetDistance;
      if (!std::isfinite(targetDistance) || !std::isfinite(targetDistanceSquared) ||
          targetDistanceSquared <= 0.0F) {
        return WorldResult::kInvalidArgument;
      }
    }
    canonical.push_back(proxy);
  }
  colliderProxies_.swap(canonical);
  return WorldResult::kSuccess;
}

WorldResult World::poisonNumerically() noexcept {
  numericallyValid_ = false;
  return WorldResult::kNumericalFailure;
}

WorldResult World::integrateParticlesCpu() noexcept {
  const float deltaTime = config_.fixedTimeStep;
  for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex) {
    if (particles_.invMasses_[particleIndex] == 0.0F) {
      continue;
    }

    const Vec3 previousPosition = particles_.positions_[particleIndex];
    const Vec3 previousVelocity = particles_.velocities_[particleIndex];
    const Vec3 nextVelocity{
        previousVelocity.x + config_.gravity.x * deltaTime,
        previousVelocity.y + config_.gravity.y * deltaTime,
        previousVelocity.z + config_.gravity.z * deltaTime,
    };
    const Vec3 nextPosition{
        previousPosition.x + nextVelocity.x * deltaTime,
        previousPosition.y + nextVelocity.y * deltaTime,
        previousPosition.z + nextVelocity.z * deltaTime,
    };
    if (!isFinite(nextVelocity) || !isFinite(nextPosition)) {
      return poisonNumerically();
    }

    particles_.previousPositions_[particleIndex] = previousPosition;
    particles_.velocities_[particleIndex] = nextVelocity;
    particles_.positions_[particleIndex] = nextPosition;
  }

  return WorldResult::kSuccess;
}

WorldResult World::updateVelocitiesCpu() noexcept {
  const float inverseDeltaTime = 1.0F / config_.fixedTimeStep;
  if (!std::isfinite(inverseDeltaTime)) {
    return poisonNumerically();
  }

  for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex) {
    if (particles_.invMasses_[particleIndex] == 0.0F) {
      continue;
    }

    const Vec3& position = particles_.positions_[particleIndex];
    const Vec3& previousPosition = particles_.previousPositions_[particleIndex];
    const Vec3 nextVelocity{
        (position.x - previousPosition.x) * inverseDeltaTime,
        (position.y - previousPosition.y) * inverseDeltaTime,
        (position.z - previousPosition.z) * inverseDeltaTime,
    };
    if (!isFinite(nextVelocity)) {
      return poisonNumerically();
    }

    particles_.velocities_[particleIndex] = nextVelocity;
  }

  return WorldResult::kSuccess;
}

WorldResult World::applyKinematicTargetsCpu() noexcept {
  for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex) {
    if (kinematicTargetActiveFlags_[particleIndex] == 0U) {
      continue;
    }
    const Vec3 target = kinematicTargetPositions_[particleIndex];
    if (!isFinite(target)) {
      return poisonNumerically();
    }
    // Stable particle-ID scan gives every position exactly one writer.
    particles_.positions_[particleIndex] = target;
  }
  return WorldResult::kSuccess;
}

WorldResult World::runFixedSubstepCpu() noexcept {
  beginDistanceConstraintSubstep();

  WorldResult result = integrateParticlesCpu();
  if (result != WorldResult::kSuccess) {
    return result;
  }

  result = applyKinematicTargetsCpu();
  if (result != WorldResult::kSuccess) {
    return result;
  }

  result = classifyClothTearsCpu();
  if (result != WorldResult::kSuccess) {
    return result;
  }

  for (std::uint32_t iteration = 0; iteration < config_.solverIterations; ++iteration) {
    result = solveDistanceConstraintsCpu();
    if (result != WorldResult::kSuccess) {
      return result;
    }
    result = solveClothDistanceConstraintsCpu();
    if (result != WorldResult::kSuccess) {
      return result;
    }
    result = solveBendConstraintsCpu();
    if (result != WorldResult::kSuccess) {
      return result;
    }
    result = solveCollisionsCpu();
    if (result != WorldResult::kSuccess) {
      return result;
    }
    result = applyKinematicTargetsCpu();
    if (result != WorldResult::kSuccess) {
      return result;
    }
  }

  result = updateVelocitiesCpu();
  if (result != WorldResult::kSuccess) {
    return result;
  }
  result = evaluateRenderVertexBindingsCpu();
  if (result != WorldResult::kSuccess) {
    return result;
  }
  return rebuildRenderVertexNormalsCpu();
}

WorldResult World::step(float frameDeltaTime, std::uint32_t* outCompletedSubsteps) noexcept {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if (!std::isfinite(frameDeltaTime) || frameDeltaTime < 0.0F) {
    return WorldResult::kInvalidArgument;
  }
  if (frameDeltaTime == 0.0F) {
    if (outCompletedSubsteps != nullptr) {
      *outCompletedSubsteps = 0;
    }
    return WorldResult::kSuccess;
  }

  const float pendingTime = accumulatedTime_ + frameDeltaTime;
  if (!std::isfinite(pendingTime)) {
    return poisonNumerically();
  }

  const float substepQuotient = pendingTime / config_.fixedTimeStep;
  constexpr float kUint32ExclusiveUpperBound = 4294967296.0F;
  if (!std::isfinite(substepQuotient) || substepQuotient >= kUint32ExclusiveUpperBound) {
    return WorldResult::kCapacityExceeded;
  }

  std::uint32_t substepCount = static_cast<std::uint32_t>(substepQuotient);
  float remainder = pendingTime - static_cast<float>(substepCount) * config_.fixedTimeStep;

  while (remainder < 0.0F && substepCount > 0) {
    --substepCount;
    remainder += config_.fixedTimeStep;
  }
  while (remainder >= config_.fixedTimeStep) {
    if (substepCount == std::numeric_limits<std::uint32_t>::max()) {
      return WorldResult::kCapacityExceeded;
    }
    ++substepCount;
    remainder -= config_.fixedTimeStep;
  }
  if (!std::isfinite(remainder) || remainder < 0.0F) {
    return poisonNumerically();
  }
  // Do not remove: -0.0F/+0.0F have distinct bits and would change deterministic state hashes.
  if (remainder == 0.0F) {
    remainder = 0.0F;
  }
  if (substepCount > std::numeric_limits<std::uint64_t>::max() - completedSubstepCount_) {
    return WorldResult::kCapacityExceeded;
  }

  for (std::uint32_t substep = 0; substep < substepCount; ++substep) {
    const WorldResult result = runFixedSubstepCpu();
    if (result != WorldResult::kSuccess) {
      return result;
    }
  }

  accumulatedTime_ = remainder;
  completedSubstepCount_ += substepCount;
  if (outCompletedSubsteps != nullptr) {
    *outCompletedSubsteps = substepCount;
  }
  return WorldResult::kSuccess;
}

}  // namespace apx
