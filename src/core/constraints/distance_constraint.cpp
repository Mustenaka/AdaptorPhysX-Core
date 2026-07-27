#include "core/constraints/distance_constraint.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "core/world.h"

namespace apx {
namespace {

[[nodiscard]] bool isValidConstraint(const DistanceConstraintDesc& constraint,
                                     std::size_t particleCount) noexcept {
  const auto particleA = static_cast<std::size_t>(constraint.particleA);
  const auto particleB = static_cast<std::size_t>(constraint.particleB);
  return particleA < particleCount && particleB < particleCount &&
         constraint.particleA != constraint.particleB && std::isfinite(constraint.restLength) &&
         constraint.restLength >= 0.0F && std::isfinite(constraint.compliance) &&
         constraint.compliance >= 0.0F;
}

}  // namespace

void DistanceConstraintSet::appendValidated(const DistanceConstraintDesc* constraints,
                                            std::size_t count) {
  const std::size_t newSize = size() + count;
  particleAIds_.reserve(newSize);
  particleBIds_.reserve(newSize);
  restLengths_.reserve(newSize);
  compliances_.reserve(newSize);
  lambdas_.reserve(newSize);

  for (std::size_t index = 0; index < count; ++index) {
    const DistanceConstraintDesc& constraint = constraints[index];
    particleAIds_.push_back(constraint.particleA);
    particleBIds_.push_back(constraint.particleB);
    restLengths_.push_back(constraint.restLength);
    compliances_.push_back(constraint.compliance);
    lambdas_.push_back(0.0F);
  }
}

void DistanceConstraintSet::resetLambdas() noexcept {
  std::fill(lambdas_.begin(), lambdas_.end(), 0.0F);
}

WorldResult World::addDistanceConstraints(const DistanceConstraintDesc* constraints,
                                          std::size_t count,
                                          DistanceConstraintId* outFirstConstraintId) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if (outFirstConstraintId == nullptr || (constraints == nullptr && count != 0)) {
    return WorldResult::kInvalidArgument;
  }

  if (!distanceConstraints_.canAppend(count)) {
    return WorldResult::kCapacityExceeded;
  }

  for (std::size_t index = 0; index < count; ++index) {
    if (!isValidConstraint(constraints[index], particles_.size())) {
      return WorldResult::kInvalidArgument;
    }
  }

  const auto firstConstraintId = static_cast<DistanceConstraintId>(distanceConstraints_.size());
  if (count == 0) {
    *outFirstConstraintId = firstConstraintId;
    return WorldResult::kSuccess;
  }

  // Build both coupled structures off to the side. A schedule allocation
  // failure must not leave appended constraints paired with the old schedule.
  DistanceConstraintSet nextConstraints = distanceConstraints_;
  nextConstraints.appendValidated(constraints, count);
  std::vector<std::vector<ParticleId>> participants(nextConstraints.size());
  for (std::size_t index = 0; index < nextConstraints.size(); ++index) {
    participants[index] = {
        nextConstraints.particleAIds()[index],
        nextConstraints.particleBIds()[index],
    };
  }
  DistanceConstraintSchedule nextSchedule;
  nextSchedule.rebuild(participants, particles_.size());

  distanceConstraints_ = std::move(nextConstraints);
  distanceConstraintSchedule_ = std::move(nextSchedule);
  *outFirstConstraintId = firstConstraintId;
  return WorldResult::kSuccess;
}

void World::beginDistanceConstraintSubstep() noexcept {
  if (numericallyValid_) {
    distanceConstraints_.resetLambdas();
    clothDistanceConstraints_.resetLambdas();
    bendConstraints_.resetLambdas();
  }
}

WorldResult World::solveDistanceConstraintCpu(DistanceConstraintId constraintId) noexcept {
  const std::size_t index = static_cast<std::size_t>(constraintId);
  return solveDistanceXpbdCpu(
      distanceConstraints_.particleAIds_[index], distanceConstraints_.particleBIds_[index],
      distanceConstraints_.restLengths_[index], distanceConstraints_.compliances_[index],
      &distanceConstraints_.lambdas_[index]);
}

WorldResult World::solveDistanceXpbdCpu(ParticleId particleAId, ParticleId particleBId,
                                        float restLength, float compliance,
                                        float* lambda) noexcept {
  const float deltaTimeSquared = config_.fixedTimeStep * config_.fixedTimeStep;
  const auto particleA = static_cast<std::size_t>(particleAId);
  const auto particleB = static_cast<std::size_t>(particleBId);
  Vec3& positionA = particles_.positions_[particleA];
  Vec3& positionB = particles_.positions_[particleB];

  const Vec3 delta{positionA.x - positionB.x, positionA.y - positionB.y, positionA.z - positionB.z};
  const float distanceSquared = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
  if (!std::isfinite(distanceSquared)) {
    return poisonNumerically();
  }

  // Coincident particles have no well-defined constraint gradient. Skipping
  // the constraint is deterministic and avoids introducing an arbitrary axis.
  if (distanceSquared == 0.0F) {
    return WorldResult::kSuccess;
  }

  const float distance = std::sqrt(distanceSquared);
  const Vec3 normal{delta.x / distance, delta.y / distance, delta.z / distance};
  const float inverseMassA = particles_.invMasses_[particleA];
  const float inverseMassB = particles_.invMasses_[particleB];
  const float alphaTilde = compliance / deltaTimeSquared;
  const float denominator = inverseMassA + inverseMassB + alphaTilde;
  if (!std::isfinite(alphaTilde) || !std::isfinite(denominator)) {
    return poisonNumerically();
  }

  if (denominator == 0.0F) {
    return WorldResult::kSuccess;
  }

  const float constraintValue = distance - restLength;
  const float previousLambda = *lambda;
  // clang-format off
  // NOTE(needs-decision): 遗留 job 质量约定与标准 XPBD 不一致,native 采用标准 invMass 公式,详见 kickoff
  // clang-format on
  const float deltaLambda = (-constraintValue - alphaTilde * previousLambda) / denominator;
  const float nextLambda = previousLambda + deltaLambda;
  const Vec3 nextPositionA{
      positionA.x + inverseMassA * deltaLambda * normal.x,
      positionA.y + inverseMassA * deltaLambda * normal.y,
      positionA.z + inverseMassA * deltaLambda * normal.z,
  };
  const Vec3 nextPositionB{
      positionB.x - inverseMassB * deltaLambda * normal.x,
      positionB.y - inverseMassB * deltaLambda * normal.y,
      positionB.z - inverseMassB * deltaLambda * normal.z,
  };

  if (!std::isfinite(nextLambda) || !isFinite(nextPositionA) || !isFinite(nextPositionB)) {
    return poisonNumerically();
  }

  *lambda = nextLambda;
  if (inverseMassA > 0.0F) {
    positionA = nextPositionA;
  }
  if (inverseMassB > 0.0F) {
    positionB = nextPositionB;
  }

  return WorldResult::kSuccess;
}

WorldResult World::solveDistanceConstraintsCpu() noexcept {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  for (const DistanceConstraintColorGroup& colorGroup : distanceConstraintSchedule_.colorGroups()) {
    for (const DistanceConstraintId constraintId : colorGroup) {
      const WorldResult result = solveDistanceConstraintCpu(constraintId);
      if (result != WorldResult::kSuccess) {
        return result;
      }
    }
  }

  return WorldResult::kSuccess;
}

}  // namespace apx
