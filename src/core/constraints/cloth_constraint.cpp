#include "core/constraints/cloth_constraint.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "core/constraints/constraint_graph.h"
#include "core/world.h"

namespace apx {
namespace {

[[nodiscard]] bool isValidDirection(ClothDirection direction) noexcept {
  return direction == ClothDirection::kWarp || direction == ClothDirection::kWeft ||
         direction == ClothDirection::kShear;
}

[[nodiscard]] bool isValidConstraint(const ClothDistanceConstraintDesc& constraint,
                                     std::size_t particleCount) noexcept {
  const float restLengthSquared = constraint.restLength * constraint.restLength;
  const float breakLength = constraint.breakThreshold * constraint.restLength;
  const float breakLengthSquared = breakLength * breakLength;
  return static_cast<std::size_t>(constraint.particleA) < particleCount &&
         static_cast<std::size_t>(constraint.particleB) < particleCount &&
         constraint.particleA != constraint.particleB && std::isfinite(constraint.restLength) &&
         constraint.restLength > 0.0F && std::isfinite(constraint.compliance) &&
         constraint.compliance >= 0.0F && std::isfinite(constraint.breakThreshold) &&
         constraint.breakThreshold > 1.0F && isValidDirection(constraint.direction) &&
         std::isfinite(restLengthSquared) && std::isfinite(breakLength) &&
         std::isfinite(breakLengthSquared) && breakLengthSquared > restLengthSquared;
}

}  // namespace

bool ClothDistanceConstraintSet::canAppend(std::size_t count) const noexcept {
  if (size() > kMaxClothDistanceConstraintCount ||
      count > kMaxClothDistanceConstraintCount - size()) {
    return false;
  }
  return count <= particleAIds_.max_size() - size() && count <= particleBIds_.max_size() - size() &&
         count <= restLengths_.max_size() - size() &&
         count <= restLengthSquared_.max_size() - size() &&
         count <= compliances_.max_size() - size() &&
         count <= breakThresholds_.max_size() - size() &&
         count <= breakLengthSquared_.max_size() - size() &&
         count <= directions_.max_size() - size() && count <= lambdas_.max_size() - size() &&
         count <= activeFlags_.max_size() - size();
}

void ClothDistanceConstraintSet::appendValidated(const ClothDistanceConstraintDesc* constraints,
                                                 std::size_t count) {
  const std::size_t newSize = size() + count;
  particleAIds_.reserve(newSize);
  particleBIds_.reserve(newSize);
  restLengths_.reserve(newSize);
  restLengthSquared_.reserve(newSize);
  compliances_.reserve(newSize);
  breakThresholds_.reserve(newSize);
  breakLengthSquared_.reserve(newSize);
  directions_.reserve(newSize);
  lambdas_.reserve(newSize);
  activeFlags_.reserve(newSize);
  for (std::size_t index = 0; index < count; ++index) {
    const ClothDistanceConstraintDesc& constraint = constraints[index];
    const float restLengthSquared = constraint.restLength * constraint.restLength;
    const float breakLength = constraint.breakThreshold * constraint.restLength;
    particleAIds_.push_back(constraint.particleA);
    particleBIds_.push_back(constraint.particleB);
    restLengths_.push_back(constraint.restLength);
    restLengthSquared_.push_back(restLengthSquared);
    compliances_.push_back(constraint.compliance);
    breakThresholds_.push_back(constraint.breakThreshold);
    breakLengthSquared_.push_back(breakLength * breakLength);
    directions_.push_back(static_cast<std::uint32_t>(constraint.direction));
    lambdas_.push_back(0.0F);
    activeFlags_.push_back(1);
  }
}

void ClothDistanceConstraintSet::resetLambdas() noexcept {
  std::fill(lambdas_.begin(), lambdas_.end(), 0.0F);
}

WorldResult World::addClothDistanceConstraints(const ClothDistanceConstraintDesc* constraints,
                                               std::size_t count,
                                               ClothDistanceConstraintId* outFirstConstraintId) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if (outFirstConstraintId == nullptr || (constraints == nullptr && count != 0)) {
    return WorldResult::kInvalidArgument;
  }
  if (!clothDistanceConstraints_.canAppend(count)) {
    return WorldResult::kCapacityExceeded;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!isValidConstraint(constraints[index], particles_.size())) {
      return WorldResult::kInvalidArgument;
    }
  }

  const auto firstId = static_cast<ClothDistanceConstraintId>(clothDistanceConstraints_.size());
  if (count == 0) {
    *outFirstConstraintId = firstId;
    return WorldResult::kSuccess;
  }

  ClothDistanceConstraintSet nextConstraints = clothDistanceConstraints_;
  nextConstraints.appendValidated(constraints, count);
  std::vector<std::vector<ParticleId>> participants(nextConstraints.size());
  for (std::size_t index = 0; index < nextConstraints.size(); ++index) {
    participants[index] = {
        nextConstraints.particleAIds()[index],
        nextConstraints.particleBIds()[index],
    };
  }
  ClothDistanceConstraintSchedule nextSchedule;
  nextSchedule.rebuild(participants, particles_.size());
  SelfCollisionFilter nextSelfCollisionFilter;
  if (config_.particleRadius > 0.0F) {
    nextSelfCollisionFilter.rebuild(nextConstraints.particleAIds(), nextConstraints.particleBIds());
  }
  clothDistanceConstraints_ = std::move(nextConstraints);
  clothDistanceConstraintSchedule_ = std::move(nextSchedule);
  selfCollisionFilter_ = std::move(nextSelfCollisionFilter);
  *outFirstConstraintId = firstId;
  return WorldResult::kSuccess;
}

WorldResult World::solveClothDistanceConstraintCpu(
    ClothDistanceConstraintId constraintId) noexcept {
  const std::size_t index = static_cast<std::size_t>(constraintId);
  if (clothDistanceConstraints_.activeFlags_[index] == 0) {
    return WorldResult::kSuccess;
  }
  return solveDistanceXpbdCpu(
      clothDistanceConstraints_.particleAIds_[index],
      clothDistanceConstraints_.particleBIds_[index], clothDistanceConstraints_.restLengths_[index],
      clothDistanceConstraints_.compliances_[index], &clothDistanceConstraints_.lambdas_[index]);
}

WorldResult World::classifyClothTearsCpu() noexcept {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }

  for (std::size_t index = 0; index < clothDistanceConstraints_.size(); ++index) {
    if (clothDistanceConstraints_.activeFlags_[index] == 0) {
      continue;
    }

    const Vec3& positionA = particles_.positions_[clothDistanceConstraints_.particleAIds_[index]];
    const Vec3& positionB = particles_.positions_[clothDistanceConstraints_.particleBIds_[index]];
    const float deltaX = positionA.x - positionB.x;
    const float deltaY = positionA.y - positionB.y;
    const float deltaZ = positionA.z - positionB.z;
    const float currentLengthSquared = deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ;
    if (!std::isfinite(currentLengthSquared)) {
      return poisonNumerically();
    }

    if (currentLengthSquared < clothDistanceConstraints_.restLengthSquared_[index]) {
      continue;
    }
    if (currentLengthSquared >= clothDistanceConstraints_.breakLengthSquared_[index]) {
      clothDistanceConstraints_.activeFlags_[index] = 0;
    }
  }
  return WorldResult::kSuccess;
}

WorldResult World::solveClothDistanceConstraintsCpu() noexcept {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  for (const ConstraintColorGroup& colorGroup : clothDistanceConstraintSchedule_.colorGroups()) {
    for (const ConstraintId constraintId : colorGroup) {
      const WorldResult result = solveClothDistanceConstraintCpu(constraintId);
      if (result != WorldResult::kSuccess) {
        return result;
      }
    }
  }
  return WorldResult::kSuccess;
}

std::vector<ClothDistanceConstraintId> World::brokenClothDistanceConstraintIds() const {
  std::vector<ClothDistanceConstraintId> broken;
  for (std::size_t index = 0; index < clothDistanceConstraints_.size(); ++index) {
    if (clothDistanceConstraints_.activeFlags_[index] == 0) {
      broken.push_back(static_cast<ClothDistanceConstraintId>(index));
    }
  }
  return broken;
}

}  // namespace apx
