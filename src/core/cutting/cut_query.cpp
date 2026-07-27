#include "core/cutting/cut_query.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "core/constraints/constraint_graph.h"
#include "core/world.h"

namespace apx {
namespace {

[[nodiscard]] float dot(Vec3 a, Vec3 b) noexcept { return (a.x * b.x + a.y * b.y) + a.z * b.z; }

[[nodiscard]] Vec3 subtract(Vec3 a, Vec3 b) noexcept {
  return Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

[[nodiscard]] Vec3 addScaled(Vec3 value, Vec3 direction, float scale) noexcept {
  return Vec3{
      value.x + direction.x * scale,
      value.y + direction.y * scale,
      value.z + direction.z * scale,
  };
}

[[nodiscard]] float clampUnit(float value) noexcept {
  return std::max(0.0F, std::min(1.0F, value));
}

[[nodiscard]] float pointSegmentDistanceSquared(Vec3 point, Vec3 start, Vec3 end) noexcept {
  const Vec3 segment = subtract(end, start);
  const float segmentLengthSquared = dot(segment, segment);
  const float parameter = clampUnit(dot(subtract(point, start), segment) / segmentLengthSquared);
  const Vec3 closest = addScaled(start, segment, parameter);
  const Vec3 delta = subtract(point, closest);
  return dot(delta, delta);
}

// Closest-distance implementation uses a fixed branch and arithmetic order.
// Degenerate blade segments are rejected before this helper is reached.
[[nodiscard]] float segmentDistanceSquared(Vec3 firstStart, Vec3 firstEnd, Vec3 secondStart,
                                           Vec3 secondEnd) noexcept {
  const Vec3 first = subtract(firstEnd, firstStart);
  const Vec3 second = subtract(secondEnd, secondStart);
  const Vec3 offset = subtract(firstStart, secondStart);
  const float firstLengthSquared = dot(first, first);
  const float secondLengthSquared = dot(second, second);
  const float firstSecond = dot(first, second);
  const float firstOffset = dot(first, offset);
  const float secondOffset = dot(second, offset);
  if (firstLengthSquared <= 0.0F) {
    return pointSegmentDistanceSquared(firstStart, secondStart, secondEnd);
  }
  const float denominator = firstLengthSquared * secondLengthSquared - firstSecond * firstSecond;

  float firstParameter = 0.0F;
  if (denominator > 0.0F) {
    firstParameter =
        clampUnit((firstSecond * secondOffset - firstOffset * secondLengthSquared) / denominator);
  }
  float secondParameter =
      clampUnit((firstSecond * firstParameter + secondOffset) / secondLengthSquared);
  firstParameter = clampUnit((firstSecond * secondParameter - firstOffset) / firstLengthSquared);

  const Vec3 firstClosest = addScaled(firstStart, first, firstParameter);
  const Vec3 secondClosest = addScaled(secondStart, second, secondParameter);
  const Vec3 delta = subtract(firstClosest, secondClosest);
  return dot(delta, delta);
}

[[nodiscard]] float signedSide(Vec3 position, const CutQuery& query) noexcept {
  return dot(subtract(position, query.start), query.sideNormal);
}

[[nodiscard]] bool vectorsHaveConsistentSizes(const RuntimeCutState& state) noexcept {
  const std::size_t particleCount = state.positions.size();
  const std::size_t clothCount = state.clothParticleAIds.size();
  const std::size_t bendCount = state.bendOppositeAIds.size();
  const std::size_t renderCount = state.renderParticleAIds.size();
  return state.previousPositions.size() == particleCount &&
         state.velocities.size() == particleCount && state.inverseMasses.size() == particleCount &&
         state.maximumParticleCount >= particleCount &&
         state.particleActiveFlags.size() == state.maximumParticleCount &&
         state.clothParticleBIds.size() == clothCount &&
         state.clothActiveFlags.size() == clothCount &&
         state.bendOppositeBIds.size() == bendCount && state.bendEdgeAIds.size() == bendCount &&
         state.bendEdgeBIds.size() == bendCount && state.renderParticleBIds.size() == renderCount &&
         state.renderParticleCIds.size() == renderCount &&
         state.splitFlags.size() == state.initialParticleCount &&
         particleCount >= state.initialParticleCount &&
         std::all_of(state.particleActiveFlags.begin(),
                     state.particleActiveFlags.begin() + particleCount,
                     [](std::uint32_t flag) { return flag == 1U; }) &&
         std::all_of(state.particleActiveFlags.begin() + particleCount,
                     state.particleActiveFlags.end(),
                     [](std::uint32_t flag) { return flag == 0U; });
}

[[nodiscard]] bool particleIdsAreValid(const RuntimeCutState& state) noexcept {
  const std::size_t particleCount = state.positions.size();
  const auto valid = [particleCount](ParticleId id) {
    return static_cast<std::size_t>(id) < particleCount;
  };
  for (std::size_t index = 0; index < state.clothParticleAIds.size(); ++index) {
    if (!valid(state.clothParticleAIds[index]) || !valid(state.clothParticleBIds[index]) ||
        state.clothActiveFlags[index] > 1) {
      return false;
    }
  }
  for (std::size_t index = 0; index < state.bendOppositeAIds.size(); ++index) {
    if (!valid(state.bendOppositeAIds[index]) || !valid(state.bendOppositeBIds[index]) ||
        !valid(state.bendEdgeAIds[index]) || !valid(state.bendEdgeBIds[index])) {
      return false;
    }
  }
  for (std::size_t index = 0; index < state.renderParticleAIds.size(); ++index) {
    if (!valid(state.renderParticleAIds[index]) || !valid(state.renderParticleBIds[index]) ||
        !valid(state.renderParticleCIds[index])) {
      return false;
    }
  }
  return true;
}

void replaceIfPositive(ParticleId source, ParticleId duplicate, float side,
                       ParticleId* participant) noexcept {
  if (*participant == source && side > 0.0F) {
    *participant = duplicate;
  }
}

void rebindBendsAndRender(RuntimeCutState* state, ParticleId source, ParticleId duplicate,
                          const CutQuery& query) noexcept {
  for (std::size_t index = 0; index < state->bendOppositeAIds.size(); ++index) {
    ParticleId* participants[] = {
        &state->bendOppositeAIds[index],
        &state->bendOppositeBIds[index],
        &state->bendEdgeAIds[index],
        &state->bendEdgeBIds[index],
    };
    for (std::size_t participantIndex = 0; participantIndex < 4; ++participantIndex) {
      if (*participants[participantIndex] != source) {
        continue;
      }
      float sideSum = 0.0F;
      for (std::size_t other = 0; other < 4; ++other) {
        if (other != participantIndex) {
          sideSum += signedSide(state->positions[*participants[other]], query);
        }
      }
      replaceIfPositive(source, duplicate, sideSum, participants[participantIndex]);
    }
  }

  for (std::size_t index = 0; index < state->renderParticleAIds.size(); ++index) {
    ParticleId* participants[] = {
        &state->renderParticleAIds[index],
        &state->renderParticleBIds[index],
        &state->renderParticleCIds[index],
    };
    for (std::size_t participantIndex = 0; participantIndex < 3; ++participantIndex) {
      if (*participants[participantIndex] != source) {
        continue;
      }
      float sideSum = 0.0F;
      for (std::size_t other = 0; other < 3; ++other) {
        if (other != participantIndex) {
          sideSum += signedSide(state->positions[*participants[other]], query);
        }
      }
      replaceIfPositive(source, duplicate, sideSum, participants[participantIndex]);
    }
  }
}

}  // namespace

bool canonicalizeCutQuery(const CutQuery& query, CutQuery* outCanonical) noexcept {
  if (outCanonical == nullptr || !isFinite(query.start) || !isFinite(query.end) ||
      !isFinite(query.sideNormal) || !std::isfinite(query.radius) || query.radius < 0.0F) {
    return false;
  }
  const Vec3 segment = subtract(query.end, query.start);
  const float segmentLengthSquared = dot(segment, segment);
  const float normalLengthSquared = dot(query.sideNormal, query.sideNormal);
  const float radiusSquared = query.radius * query.radius;
  if (!std::isfinite(segmentLengthSquared) || segmentLengthSquared <= 0.0F ||
      !std::isfinite(normalLengthSquared) || normalLengthSquared <= 0.0F ||
      !std::isfinite(radiusSquared)) {
    return false;
  }
  const float inverseNormalLength = 1.0F / std::sqrt(normalLengthSquared);
  CutQuery canonical = query;
  canonical.sideNormal = Vec3{
      query.sideNormal.x * inverseNormalLength,
      query.sideNormal.y * inverseNormalLength,
      query.sideNormal.z * inverseNormalLength,
  };
  if (!isFinite(canonical.sideNormal)) {
    return false;
  }
  *outCanonical = canonical;
  return true;
}

CutApplyResult applyCutQuery(const CutQuery& query, std::uint32_t cutId, RuntimeCutState* state,
                             CutResult* outResult, CutDetails* outDetails) {
  if (state == nullptr || outResult == nullptr || !vectorsHaveConsistentSizes(*state) ||
      !particleIdsAreValid(*state)) {
    return CutApplyResult::kInvalidArgument;
  }
  CutQuery canonical;
  if (!canonicalizeCutQuery(query, &canonical)) {
    return CutApplyResult::kInvalidArgument;
  }

  RuntimeCutState replacement = *state;
  const std::size_t maximumParticleCount = replacement.maximumParticleCount;
  replacement.positions.reserve(maximumParticleCount);
  replacement.previousPositions.reserve(maximumParticleCount);
  replacement.velocities.reserve(maximumParticleCount);
  replacement.inverseMasses.reserve(maximumParticleCount);
  CutDetails details;
  const float radiusSquared = canonical.radius * canonical.radius;
  std::vector<ParticleId> splitCandidates;
  splitCandidates.reserve(replacement.initialParticleCount);
  for (ParticleId particle = 0; particle < replacement.initialParticleCount; ++particle) {
    const float distanceSquared = pointSegmentDistanceSquared(replacement.positions[particle],
                                                              canonical.start, canonical.end);
    if (!std::isfinite(distanceSquared)) {
      return CutApplyResult::kNumericalFailure;
    }
    if (distanceSquared <= radiusSquared) {
      splitCandidates.push_back(particle);
    }
  }

  std::uint32_t cutConstraintCount = 0;
  for (std::size_t constraint = 0; constraint < replacement.clothParticleAIds.size();
       ++constraint) {
    if (replacement.clothActiveFlags[constraint] == 0) {
      continue;
    }
    const ParticleId particleA = replacement.clothParticleAIds[constraint];
    const ParticleId particleB = replacement.clothParticleBIds[constraint];
    const Vec3 positionA = replacement.positions[particleA];
    const Vec3 positionB = replacement.positions[particleB];
    const float distanceSquared =
        segmentDistanceSquared(positionA, positionB, canonical.start, canonical.end);
    const float sideA = signedSide(positionA, canonical);
    const float sideB = signedSide(positionB, canonical);
    const float endpointDistanceA =
        pointSegmentDistanceSquared(positionA, canonical.start, canonical.end);
    const float endpointDistanceB =
        pointSegmentDistanceSquared(positionB, canonical.start, canonical.end);
    if (!std::isfinite(distanceSquared) || !std::isfinite(sideA) || !std::isfinite(sideB) ||
        !std::isfinite(endpointDistanceA) || !std::isfinite(endpointDistanceB)) {
      return CutApplyResult::kNumericalFailure;
    }
    const bool crossesSides = (sideA < 0.0F && sideB > 0.0F) || (sideA > 0.0F && sideB < 0.0F);
    const bool liesAlongBlade =
        endpointDistanceA <= radiusSquared && endpointDistanceB <= radiusSquared;
    if (distanceSquared <= radiusSquared && (crossesSides || liesAlongBlade)) {
      replacement.clothActiveFlags[constraint] = 0;
      details.deactivatedConstraintIds.push_back(
          static_cast<ClothDistanceConstraintId>(constraint));
      details.affectedParticleIds.push_back(particleA);
      details.affectedParticleIds.push_back(particleB);
      ++cutConstraintCount;
    }
  }

  const ParticleId firstSplitParticle =
      replacement.positions.size() <= std::numeric_limits<ParticleId>::max()
          ? static_cast<ParticleId>(replacement.positions.size())
          : UINT32_MAX;
  std::uint32_t splitParticleCount = 0;
  for (const ParticleId source : splitCandidates) {
    if (replacement.splitFlags[source] != 0) {
      continue;
    }
    bool hasPositive = false;
    bool hasNegative = false;
    for (std::size_t constraint = 0; constraint < replacement.clothParticleAIds.size();
         ++constraint) {
      if (replacement.clothActiveFlags[constraint] == 0) {
        continue;
      }
      ParticleId other = UINT32_MAX;
      if (replacement.clothParticleAIds[constraint] == source) {
        other = replacement.clothParticleBIds[constraint];
      } else if (replacement.clothParticleBIds[constraint] == source) {
        other = replacement.clothParticleAIds[constraint];
      }
      if (other == UINT32_MAX) {
        continue;
      }
      const float side = signedSide(replacement.positions[other], canonical);
      if (!std::isfinite(side)) {
        return CutApplyResult::kNumericalFailure;
      }
      hasPositive = hasPositive || side > 0.0F;
      hasNegative = hasNegative || side <= 0.0F;
    }
    if (!hasPositive || !hasNegative) {
      continue;
    }
    if (replacement.positions.size() >= maximumParticleCount ||
        replacement.positions.size() >= std::numeric_limits<ParticleId>::max()) {
      return CutApplyResult::kCapacityExceeded;
    }

    const auto duplicate = static_cast<ParticleId>(replacement.positions.size());
    if (replacement.particleActiveFlags[duplicate] != 0U) {
      return CutApplyResult::kInvalidArgument;
    }
    replacement.positions.push_back(replacement.positions[source]);
    replacement.previousPositions.push_back(replacement.previousPositions[source]);
    replacement.velocities.push_back(replacement.velocities[source]);
    replacement.inverseMasses.push_back(replacement.inverseMasses[source]);
    replacement.particleActiveFlags[duplicate] = 1U;
    replacement.splitFlags[source] = 1;
    details.affectedParticleIds.push_back(source);
    details.activatedParticleIds.push_back(duplicate);
    ++splitParticleCount;

    for (std::size_t constraint = 0; constraint < replacement.clothParticleAIds.size();
         ++constraint) {
      if (replacement.clothActiveFlags[constraint] == 0) {
        continue;
      }
      if (replacement.clothParticleAIds[constraint] == source) {
        const float side =
            signedSide(replacement.positions[replacement.clothParticleBIds[constraint]], canonical);
        replaceIfPositive(source, duplicate, side, &replacement.clothParticleAIds[constraint]);
      } else if (replacement.clothParticleBIds[constraint] == source) {
        const float side =
            signedSide(replacement.positions[replacement.clothParticleAIds[constraint]], canonical);
        replaceIfPositive(source, duplicate, side, &replacement.clothParticleBIds[constraint]);
      }
    }
    rebindBendsAndRender(&replacement, source, duplicate, canonical);
  }

  CutResult result{
      cutId,
      cutConstraintCount,
      splitParticleCount,
      splitParticleCount == 0 ? UINT32_MAX : firstSplitParticle,
  };
  std::sort(details.affectedParticleIds.begin(), details.affectedParticleIds.end());
  details.affectedParticleIds.erase(
      std::unique(details.affectedParticleIds.begin(), details.affectedParticleIds.end()),
      details.affectedParticleIds.end());
  *state = std::move(replacement);
  *outResult = result;
  if (outDetails != nullptr) {
    *outDetails = std::move(details);
  }
  return CutApplyResult::kSuccess;
}

WorldResult World::cut(const CutQuery& query, CutResult* outResult) {
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }
  if (outResult == nullptr || nextCutId_ > std::numeric_limits<std::uint32_t>::max()) {
    return outResult == nullptr ? WorldResult::kInvalidArgument : WorldResult::kCapacityExceeded;
  }

  RuntimeCutState state;
  state.positions = particles_.positions_;
  state.previousPositions = particles_.previousPositions_;
  state.velocities = particles_.velocities_;
  state.inverseMasses = particles_.invMasses_;
  state.particleActiveFlags = particles_.activeFlags_;
  state.clothParticleAIds = clothDistanceConstraints_.particleAIds_;
  state.clothParticleBIds = clothDistanceConstraints_.particleBIds_;
  state.clothActiveFlags = clothDistanceConstraints_.activeFlags_;
  state.bendOppositeAIds = bendConstraints_.oppositeAIds_;
  state.bendOppositeBIds = bendConstraints_.oppositeBIds_;
  state.bendEdgeAIds = bendConstraints_.edgeAIds_;
  state.bendEdgeBIds = bendConstraints_.edgeBIds_;
  state.renderParticleAIds = renderVertexBindings_.particleAIds_;
  state.renderParticleBIds = renderVertexBindings_.particleBIds_;
  state.renderParticleCIds = renderVertexBindings_.particleCIds_;
  if (!cutTopologySealed_) {
    state.initialParticleCount = static_cast<std::uint32_t>(particles_.size());
    state.splitFlags.resize(state.initialParticleCount, 0);
  } else {
    state.initialParticleCount = cutInitialParticleCount_;
    state.splitFlags = cutSplitFlags_;
  }
  state.maximumParticleCount = static_cast<std::uint32_t>(
      config_.maximumParticleCapacity != 0 ? config_.maximumParticleCapacity : particles_.size());

  CutResult result;
  CutDetails details;
  const CutApplyResult applyResult =
      applyCutQuery(query, static_cast<std::uint32_t>(nextCutId_), &state, &result, &details);
  switch (applyResult) {
    case CutApplyResult::kInvalidArgument:
      return WorldResult::kInvalidArgument;
    case CutApplyResult::kCapacityExceeded:
      return WorldResult::kCapacityExceeded;
    case CutApplyResult::kNumericalFailure:
      return poisonNumerically();
    case CutApplyResult::kSuccess:
      break;
  }

  std::vector<std::vector<ParticleId>> clothParticipants(state.clothParticleAIds.size());
  for (std::size_t index = 0; index < clothParticipants.size(); ++index) {
    clothParticipants[index] = {
        state.clothParticleAIds[index],
        state.clothParticleBIds[index],
    };
  }
  ClothDistanceConstraintSchedule nextClothSchedule;
  nextClothSchedule.rebuild(clothParticipants, state.positions.size());

  std::vector<std::vector<ParticleId>> bendParticipants(state.bendOppositeAIds.size());
  for (std::size_t index = 0; index < bendParticipants.size(); ++index) {
    bendParticipants[index] = {
        state.bendOppositeAIds[index],
        state.bendOppositeBIds[index],
        state.bendEdgeAIds[index],
        state.bendEdgeBIds[index],
    };
  }
  BendConstraintSchedule nextBendSchedule;
  nextBendSchedule.rebuild(bendParticipants, state.positions.size());
  SelfCollisionFilter nextSelfCollisionFilter;
  if (config_.particleRadius > 0.0F) {
    nextSelfCollisionFilter.rebuild(state.clothParticleAIds, state.clothParticleBIds);
  }

  // These are the sealed simulation buffers reserved at world construction.
  // Resize stays within maximumParticleCapacity, then deterministic copies
  // activate the new prefix without replacing or reallocating those buffers.
  particles_.positions_.resize(state.positions.size());
  particles_.previousPositions_.resize(state.previousPositions.size());
  particles_.velocities_.resize(state.velocities.size());
  particles_.invMasses_.resize(state.inverseMasses.size());
  std::copy(state.positions.begin(), state.positions.end(), particles_.positions_.begin());
  std::copy(state.previousPositions.begin(), state.previousPositions.end(),
            particles_.previousPositions_.begin());
  std::copy(state.velocities.begin(), state.velocities.end(), particles_.velocities_.begin());
  std::copy(state.inverseMasses.begin(), state.inverseMasses.end(), particles_.invMasses_.begin());
  std::copy(state.particleActiveFlags.begin(), state.particleActiveFlags.end(),
            particles_.activeFlags_.begin());
  clothDistanceConstraints_.particleAIds_ = std::move(state.clothParticleAIds);
  clothDistanceConstraints_.particleBIds_ = std::move(state.clothParticleBIds);
  clothDistanceConstraints_.activeFlags_ = std::move(state.clothActiveFlags);
  clothDistanceConstraintSchedule_ = std::move(nextClothSchedule);
  bendConstraints_.oppositeAIds_ = std::move(state.bendOppositeAIds);
  bendConstraints_.oppositeBIds_ = std::move(state.bendOppositeBIds);
  bendConstraints_.edgeAIds_ = std::move(state.bendEdgeAIds);
  bendConstraints_.edgeBIds_ = std::move(state.bendEdgeBIds);
  bendConstraintSchedule_ = std::move(nextBendSchedule);
  selfCollisionFilter_ = std::move(nextSelfCollisionFilter);
  renderVertexBindings_.particleAIds_ = std::move(state.renderParticleAIds);
  renderVertexBindings_.particleBIds_ = std::move(state.renderParticleBIds);
  renderVertexBindings_.particleCIds_ = std::move(state.renderParticleCIds);
  cutInitialParticleCount_ = state.initialParticleCount;
  cutSplitFlags_ = std::move(state.splitFlags);
  lastCutDetails_ = std::move(details);
  cutTopologySealed_ = true;
  if (config_.particleRadius > 0.0F) {
    collisionPositionScratch_.resize(particles_.size());
    collisionSpatialHashEntries_.resize(particles_.size());
  }
  ++nextCutId_;
  *outResult = result;
  return WorldResult::kSuccess;
}

}  // namespace apx
