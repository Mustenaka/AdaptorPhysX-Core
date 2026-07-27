#include "core/constraints/bend_constraint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include "core/constraints/cloth_constraint.h"
#include "core/constraints/constraint_graph.h"
#include "core/math_types.h"
#include "core/world.h"

namespace apx {
namespace {

constexpr float kBendRelativeSinSquaredEpsilon = 1.0e-12F;

[[nodiscard]] Vec3 subtract(Vec3 left, Vec3 right) noexcept {
  return {left.x - right.x, left.y - right.y, left.z - right.z};
}
[[nodiscard]] Vec3 cross(Vec3 left, Vec3 right) noexcept {
  return {left.y * right.z - left.z * right.y, left.z * right.x - left.x * right.z,
          left.x * right.y - left.y * right.x};
}
[[nodiscard]] float dot(Vec3 left, Vec3 right) noexcept {
  return left.x * right.x + left.y * right.y + left.z * right.z;
}
[[nodiscard]] bool triangleDegenerate(Vec3 left, Vec3 right) noexcept {
  const float leftSquared = dot(left, left);
  const float rightSquared = dot(right, right);
  const Vec3 areaVector = cross(left, right);
  const float crossSquared = dot(areaVector, areaVector);
  return leftSquared == 0.0F || rightSquared == 0.0F ||
         crossSquared <= kBendRelativeSinSquaredEpsilon * leftSquared * rightSquared;
}
[[nodiscard]] bool samePosition(Vec3 left, Vec3 right) noexcept {
  const Vec3 delta = subtract(left, right);
  return dot(delta, delta) == 0.0F;
}
[[nodiscard]] float cotangent(Vec3 left, Vec3 right) noexcept {
  return dot(left, right) / std::sqrt(dot(cross(left, right), cross(left, right)));
}

struct BendRestData final {
  float k0 = 0.0F;
  float k1 = 0.0F;
  float k2 = 0.0F;
  float k3 = 0.0F;
  float qScale = 0.0F;
  float restEnergy = 0.0F;
  std::uint32_t valid = 0;
};

[[nodiscard]] bool computeRestData(const std::array<Vec3, 4>& positions,
                                   BendRestData* outData) noexcept {
  for (const Vec3 position : positions) {
    if (!isFinite(position)) {
      return false;
    }
  }
  const Vec3 e0 = subtract(positions[1], positions[0]);
  const Vec3 e1 = subtract(positions[2], positions[0]);
  const Vec3 e2 = subtract(positions[3], positions[0]);
  const Vec3 e3 = subtract(positions[2], positions[1]);
  const Vec3 e4 = subtract(positions[3], positions[1]);
  if (dot(e0, e0) == 0.0F) {
    *outData = {};
    return true;
  }
  constexpr std::array<std::array<std::size_t, 2>, 6> kPairs{{
      {{0, 1}},
      {{0, 2}},
      {{0, 3}},
      {{1, 2}},
      {{1, 3}},
      {{2, 3}},
  }};
  for (const auto& pair : kPairs) {
    if (samePosition(positions[pair[0]], positions[pair[1]])) {
      *outData = {};
      return true;
    }
  }
  if (triangleDegenerate(e0, e1) || triangleDegenerate(e0, e2)) {
    *outData = {};
    return true;
  }

  const float c01 = cotangent(e0, e1);
  const float c02 = cotangent(e0, e2);
  const Vec3 negativeE0{-e0.x, -e0.y, -e0.z};
  const float c03 = cotangent(negativeE0, e3);
  const float c04 = cotangent(negativeE0, e4);
  BendRestData data{
      c03 + c04,
      c01 + c02,
      -c01 - c03,
      -c02 - c04,
  };
  const float areaA = 0.5F * std::sqrt(dot(cross(e0, e1), cross(e0, e1)));
  const float areaB = 0.5F * std::sqrt(dot(cross(e0, e2), cross(e0, e2)));
  data.qScale = 3.0F / (areaA + areaB);
  const Vec3 h{
      data.k1 * e0.x + data.k2 * e1.x + data.k3 * e2.x,
      data.k1 * e0.y + data.k2 * e1.y + data.k3 * e2.y,
      data.k1 * e0.z + data.k2 * e1.z + data.k3 * e2.z,
  };
  data.restEnergy = 0.5F * data.qScale * dot(h, h);
  data.valid = 1;
  const std::array<float, 7> scalars{
      data.k0,
      data.k1,
      data.k2,
      data.k3,
      data.qScale,
      data.restEnergy,
      data.qScale * data.k0 * data.k0,
  };
  for (const float scalar : scalars) {
    if (!std::isfinite(scalar)) {
      return false;
    }
  }
  for (const float left : {data.k0, data.k1, data.k2, data.k3}) {
    for (const float right : {data.k0, data.k1, data.k2, data.k3}) {
      if (!std::isfinite(data.qScale * left * right)) {
        return false;
      }
    }
  }
  *outData = data;
  return true;
}

}  // namespace

bool BendConstraintSet::canAppend(std::size_t count) const noexcept {
  if (count > static_cast<std::size_t>(std::numeric_limits<BendConstraintId>::max()) - size()) {
    return false;
  }
  return count <= oppositeAIds_.max_size() - size() && count <= oppositeBIds_.max_size() - size() &&
         count <= edgeAIds_.max_size() - size() && count <= edgeBIds_.max_size() - size() &&
         count <= supportingClothConstraintIds_.max_size() - size() &&
         count <= k0_.max_size() - size() && count <= k1_.max_size() - size() &&
         count <= k2_.max_size() - size() && count <= k3_.max_size() - size() &&
         count <= qScales_.max_size() - size() && count <= restEnergies_.max_size() - size() &&
         count <= restGeometryValidFlags_.max_size() - size() &&
         count <= compliances_.max_size() - size() && count <= lambdas_.max_size() - size();
}

void BendConstraintSet::resetLambdas() noexcept {
  std::fill(lambdas_.begin(), lambdas_.end(), 0.0F);
}

WorldResult World::addBendConstraints(const BendConstraintDesc* constraints, std::size_t count,
                                      BendConstraintId* outFirstConstraintId) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if (outFirstConstraintId == nullptr || (constraints == nullptr && count != 0)) {
    return WorldResult::kInvalidArgument;
  }
  if (!bendConstraints_.canAppend(count)) {
    return WorldResult::kCapacityExceeded;
  }

  std::vector<BendRestData> restData(count);
  for (std::size_t index = 0; index < count; ++index) {
    const BendConstraintDesc& constraint = constraints[index];
    const std::array<ParticleId, 4> ids{constraint.edgeA, constraint.edgeB, constraint.oppositeA,
                                        constraint.oppositeB};
    for (std::size_t left = 0; left < ids.size(); ++left) {
      if (static_cast<std::size_t>(ids[left]) >= particles_.size()) {
        return WorldResult::kInvalidArgument;
      }
      for (std::size_t right = left + 1; right < ids.size(); ++right) {
        if (ids[left] == ids[right]) {
          return WorldResult::kInvalidArgument;
        }
      }
    }
    if (!std::isfinite(constraint.compliance) || constraint.compliance < 0.0F) {
      return WorldResult::kInvalidArgument;
    }
    if (constraint.supportingClothConstraint != kNoSupportingClothConstraint) {
      const std::size_t support = constraint.supportingClothConstraint;
      if (support >= clothDistanceConstraints_.size()) {
        return WorldResult::kInvalidArgument;
      }
      const ParticleId supportA = clothDistanceConstraints_.particleAIds()[support];
      const ParticleId supportB = clothDistanceConstraints_.particleBIds()[support];
      if (!((supportA == constraint.edgeA && supportB == constraint.edgeB) ||
            (supportA == constraint.edgeB && supportB == constraint.edgeA))) {
        return WorldResult::kInvalidArgument;
      }
    }
    const std::array<Vec3, 4> positions{
        particles_.positions()[constraint.edgeA],
        particles_.positions()[constraint.edgeB],
        particles_.positions()[constraint.oppositeA],
        particles_.positions()[constraint.oppositeB],
    };
    if (!computeRestData(positions, &restData[index])) {
      return WorldResult::kInvalidArgument;
    }
  }

  const auto firstId = static_cast<BendConstraintId>(bendConstraints_.size());
  if (count == 0) {
    *outFirstConstraintId = firstId;
    return WorldResult::kSuccess;
  }

  BendConstraintSet next = bendConstraints_;
  const std::size_t newSize = next.size() + count;
  next.oppositeAIds_.reserve(newSize);
  next.oppositeBIds_.reserve(newSize);
  next.edgeAIds_.reserve(newSize);
  next.edgeBIds_.reserve(newSize);
  next.supportingClothConstraintIds_.reserve(newSize);
  next.k0_.reserve(newSize);
  next.k1_.reserve(newSize);
  next.k2_.reserve(newSize);
  next.k3_.reserve(newSize);
  next.qScales_.reserve(newSize);
  next.restEnergies_.reserve(newSize);
  next.restGeometryValidFlags_.reserve(newSize);
  next.compliances_.reserve(newSize);
  next.lambdas_.reserve(newSize);
  for (std::size_t index = 0; index < count; ++index) {
    const BendConstraintDesc& constraint = constraints[index];
    const BendRestData& rest = restData[index];
    next.oppositeAIds_.push_back(constraint.oppositeA);
    next.oppositeBIds_.push_back(constraint.oppositeB);
    next.edgeAIds_.push_back(constraint.edgeA);
    next.edgeBIds_.push_back(constraint.edgeB);
    next.supportingClothConstraintIds_.push_back(constraint.supportingClothConstraint);
    next.k0_.push_back(rest.k0);
    next.k1_.push_back(rest.k1);
    next.k2_.push_back(rest.k2);
    next.k3_.push_back(rest.k3);
    next.qScales_.push_back(rest.qScale);
    next.restEnergies_.push_back(rest.restEnergy);
    next.restGeometryValidFlags_.push_back(rest.valid);
    next.compliances_.push_back(constraint.compliance);
    next.lambdas_.push_back(0.0F);
  }

  std::vector<std::vector<ParticleId>> participants(next.size());
  for (std::size_t index = 0; index < next.size(); ++index) {
    participants[index] = {next.edgeAIds_[index], next.edgeBIds_[index], next.oppositeAIds_[index],
                           next.oppositeBIds_[index]};
  }
  BendConstraintSchedule nextSchedule;
  nextSchedule.rebuild(participants, particles_.size());
  bendConstraints_ = std::move(next);
  bendConstraintSchedule_ = std::move(nextSchedule);
  *outFirstConstraintId = firstId;
  return WorldResult::kSuccess;
}

WorldResult World::solveBendConstraintCpu(BendConstraintId constraintId) noexcept {
  const std::size_t index = static_cast<std::size_t>(constraintId);
  if (bendConstraints_.restGeometryValidFlags_[index] == 0) {
    return WorldResult::kSuccess;
  }
  const std::uint32_t support = bendConstraints_.supportingClothConstraintIds_[index];
  if (support != kNoSupportingClothConstraint &&
      clothDistanceConstraints_.activeFlags_[support] == 0) {
    return WorldResult::kSuccess;
  }

  const std::array<ParticleId, 4> ids{
      bendConstraints_.edgeAIds_[index], bendConstraints_.edgeBIds_[index],
      bendConstraints_.oppositeAIds_[index], bendConstraints_.oppositeBIds_[index]};
  const std::array<Vec3, 4> positions{particles_.positions_[ids[0]], particles_.positions_[ids[1]],
                                      particles_.positions_[ids[2]], particles_.positions_[ids[3]]};
  for (const Vec3 position : positions) {
    if (!isFinite(position)) {
      return poisonNumerically();
    }
  }

  // Rest validation owns every division, square root, and normalization.
  // Runtime energy and gradients are polynomial in the current stencil, so
  // coincident/flat current positions remain well-defined and must not skip a
  // valid projection. The finite checks and denominator guard below are the
  // complete solve-time safety boundary.
  const Vec3 d1 = subtract(positions[1], positions[0]);
  const Vec3 d2 = subtract(positions[2], positions[0]);
  const Vec3 d3 = subtract(positions[3], positions[0]);

  const float k1 = bendConstraints_.k1_[index];
  const float k2 = bendConstraints_.k2_[index];
  const float k3 = bendConstraints_.k3_[index];
  const float qScale = bendConstraints_.qScales_[index];
  const Vec3 h{
      k1 * d1.x + k2 * d2.x + k3 * d3.x,
      k1 * d1.y + k2 * d2.y + k3 * d3.y,
      k1 * d1.z + k2 * d2.z + k3 * d3.z,
  };
  const float energy = 0.5F * qScale * dot(h, h);
  const float constraintValue = energy - bendConstraints_.restEnergies_[index];
  std::array<Vec3, 4> gradients{};
  gradients[1] = {qScale * k1 * h.x, qScale * k1 * h.y, qScale * k1 * h.z};
  gradients[2] = {qScale * k2 * h.x, qScale * k2 * h.y, qScale * k2 * h.z};
  gradients[3] = {qScale * k3 * h.x, qScale * k3 * h.y, qScale * k3 * h.z};
  gradients[0] = {
      -(gradients[1].x + gradients[2].x + gradients[3].x),
      -(gradients[1].y + gradients[2].y + gradients[3].y),
      -(gradients[1].z + gradients[2].z + gradients[3].z),
  };

  const float inverseMass0 = particles_.invMasses_[ids[0]];
  const float inverseMass1 = particles_.invMasses_[ids[1]];
  const float inverseMass2 = particles_.invMasses_[ids[2]];
  const float inverseMass3 = particles_.invMasses_[ids[3]];
  const float weightedGradientSquared = inverseMass0 * dot(gradients[0], gradients[0]) +
                                        inverseMass1 * dot(gradients[1], gradients[1]) +
                                        inverseMass2 * dot(gradients[2], gradients[2]) +
                                        inverseMass3 * dot(gradients[3], gradients[3]);
  const float deltaTimeSquared = config_.fixedTimeStep * config_.fixedTimeStep;
  const float alphaTilde = bendConstraints_.compliances_[index] / deltaTimeSquared;
  const float denominator = weightedGradientSquared + alphaTilde;
  if (!std::isfinite(energy) || !std::isfinite(constraintValue) ||
      !std::isfinite(weightedGradientSquared) || !std::isfinite(alphaTilde) ||
      !std::isfinite(denominator)) {
    return poisonNumerically();
  }
  for (const Vec3 gradient : gradients) {
    if (!isFinite(gradient)) {
      return poisonNumerically();
    }
  }
  // A flattened curved-rest stencil can sit at h=gradient=0 while C=-E0.
  // Rigid constraints no-op at denominator zero; compliant constraints may
  // accumulate finite lambda without motion. This stationary point is
  // deterministic and harmless.
  if (denominator == 0.0F) {
    return WorldResult::kSuccess;
  }

  const float previousLambda = bendConstraints_.lambdas_[index];
  const float deltaLambda = (-constraintValue - alphaTilde * previousLambda) / denominator;
  const float nextLambda = previousLambda + deltaLambda;
  const std::array<float, 4> inverseMasses{inverseMass0, inverseMass1, inverseMass2, inverseMass3};
  std::array<Vec3, 4> candidates{};
  for (std::size_t participant = 0; participant < candidates.size(); ++participant) {
    candidates[participant] = {
        positions[participant].x +
            inverseMasses[participant] * deltaLambda * gradients[participant].x,
        positions[participant].y +
            inverseMasses[participant] * deltaLambda * gradients[participant].y,
        positions[participant].z +
            inverseMasses[participant] * deltaLambda * gradients[participant].z,
    };
  }
  if (!std::isfinite(nextLambda)) {
    return poisonNumerically();
  }
  for (const Vec3 candidate : candidates) {
    if (!isFinite(candidate)) {
      return poisonNumerically();
    }
  }

  bendConstraints_.lambdas_[index] = nextLambda;
  for (std::size_t participant = 0; participant < candidates.size(); ++participant) {
    if (inverseMasses[participant] > 0.0F) {
      particles_.positions_[ids[participant]] = candidates[participant];
    }
  }
  return WorldResult::kSuccess;
}

WorldResult World::solveBendConstraintsCpu() noexcept {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  for (const ConstraintColorGroup& colorGroup : bendConstraintSchedule_.colorGroups()) {
    for (const ConstraintId constraintId : colorGroup) {
      const WorldResult result = solveBendConstraintCpu(constraintId);
      if (result != WorldResult::kSuccess) {
        return result;
      }
    }
  }
  return WorldResult::kSuccess;
}

}  // namespace apx
