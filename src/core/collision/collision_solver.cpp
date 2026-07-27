#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "core/world.h"

namespace apx {
namespace {

[[nodiscard]] Vec3 subtract(Vec3 left, Vec3 right) noexcept {
  return Vec3{left.x - right.x, left.y - right.y, left.z - right.z};
}

[[nodiscard]] Vec3 add(Vec3 left, Vec3 right) noexcept {
  return Vec3{left.x + right.x, left.y + right.y, left.z + right.z};
}

[[nodiscard]] Vec3 scale(Vec3 value, float factor) noexcept {
  return Vec3{value.x * factor, value.y * factor, value.z * factor};
}

[[nodiscard]] float dot(Vec3 left, Vec3 right) noexcept {
  return left.x * right.x + left.y * right.y + left.z * right.z;
}

[[nodiscard]] Vec3 xyz(Vec4 value) noexcept { return Vec3{value.x, value.y, value.z}; }

[[nodiscard]] bool accumulateCorrection(Vec3 correction, Vec3* accumulator) noexcept {
  const Vec3 next = add(*accumulator, correction);
  if (!isFinite(next)) {
    return false;
  }
  *accumulator = next;
  return true;
}

[[nodiscard]] bool sphereCorrection(Vec3 position, Vec3 center, float targetDistance,
                                    Vec3* outCorrection) noexcept {
  const Vec3 delta = subtract(position, center);
  const float distanceSquared = dot(delta, delta);
  const float targetDistanceSquared = targetDistance * targetDistance;
  if (!std::isfinite(targetDistanceSquared) || std::isnan(distanceSquared) ||
      distanceSquared < 0.0F) {
    return false;
  }
  if (distanceSquared >= targetDistanceSquared) {
    *outCorrection = {};
    return true;
  }

  Vec3 normal{1.0F, 0.0F, 0.0F};
  float distance = 0.0F;
  if (distanceSquared > 0.0F) {
    distance = std::sqrt(distanceSquared);
    normal = scale(delta, 1.0F / distance);
  }
  const Vec3 correction = scale(normal, targetDistance - distance);
  if (!isFinite(correction)) {
    return false;
  }
  *outCorrection = correction;
  return true;
}

[[nodiscard]] bool proxyCorrection(Vec3 position, float particleRadius, const ColliderProxy& proxy,
                                   Vec3* outCorrection) noexcept {
  switch (proxy.type) {
    case ColliderProxyType::kSphere:
      return sphereCorrection(position, xyz(proxy.data0), particleRadius + proxy.data0.w,
                              outCorrection);

    case ColliderProxyType::kCapsule: {
      const Vec3 pointA = xyz(proxy.data0);
      const Vec3 pointB = xyz(proxy.data1);
      const Vec3 axis = subtract(pointB, pointA);
      const float axisLengthSquared = dot(axis, axis);
      if (!std::isfinite(axisLengthSquared)) {
        return false;
      }

      Vec3 closest = pointA;
      if (axisLengthSquared > 0.0F) {
        const float projection = dot(subtract(position, pointA), axis);
        if (std::isnan(projection)) {
          return false;
        }
        float parameter = 0.0F;
        if (projection == std::numeric_limits<float>::infinity()) {
          parameter = 1.0F;
        } else if (projection != -std::numeric_limits<float>::infinity()) {
          parameter = projection / axisLengthSquared;
        }
        parameter = std::max(0.0F, std::min(1.0F, parameter));
        closest = add(pointA, scale(axis, parameter));
        if (!isFinite(closest)) {
          return false;
        }
      }
      return sphereCorrection(position, closest, particleRadius + proxy.data0.w, outCorrection);
    }

    case ColliderProxyType::kPlane: {
      const Vec3 normal = xyz(proxy.data0);
      const float signedDistance = dot(normal, position) - proxy.data0.w;
      if (std::isnan(signedDistance)) {
        return false;
      }
      if (signedDistance >= particleRadius) {
        *outCorrection = {};
        return true;
      }
      if (!std::isfinite(signedDistance)) {
        return false;
      }
      const Vec3 correction = scale(normal, particleRadius - signedDistance);
      if (!isFinite(correction)) {
        return false;
      }
      *outCorrection = correction;
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool pairCorrection(Vec3 position, Vec3 neighborPosition, float inverseMass,
                                  float neighborInverseMass, float particleDiameter,
                                  ParticleId particleId, ParticleId neighborId,
                                  Vec3* outCorrection) noexcept {
  const Vec3 delta = subtract(position, neighborPosition);
  const float distanceSquared = dot(delta, delta);
  const float diameterSquared = particleDiameter * particleDiameter;
  if (!std::isfinite(diameterSquared) || std::isnan(distanceSquared) || distanceSquared < 0.0F) {
    return false;
  }
  if (distanceSquared >= diameterSquared) {
    *outCorrection = {};
    return true;
  }

  Vec3 normal{};
  float distance = 0.0F;
  if (distanceSquared == 0.0F) {
    normal.x = particleId < neighborId ? 1.0F : -1.0F;
  } else {
    distance = std::sqrt(distanceSquared);
    normal = scale(delta, 1.0F / distance);
  }

  const float denominator = inverseMass + neighborInverseMass;
  if (!std::isfinite(denominator)) {
    return false;
  }
  if (denominator == 0.0F) {
    *outCorrection = {};
    return true;
  }

  const float constraintValue = distance - particleDiameter;
  const float deltaLambda = -constraintValue / denominator;
  const Vec3 correction = scale(normal, inverseMass * deltaLambda);
  if (!std::isfinite(deltaLambda) || !isFinite(correction)) {
    return false;
  }
  *outCorrection = correction;
  return true;
}

[[nodiscard]] bool sameCell(const SpatialHashValue& left, const SpatialHashValue& right) noexcept {
  return left.x == right.x && left.y == right.y && left.z == right.z;
}

}  // namespace

WorldResult World::solveCollisionsCpu() noexcept {
  if (config_.particleRadius == 0.0F || particles_.empty()) {
    return WorldResult::kSuccess;
  }

  const float particleDiameter = config_.particleRadius + config_.particleRadius;
  if (!std::isfinite(particleDiameter) || particleDiameter <= 0.0F ||
      !std::isfinite(collisionInverseCellWidth_) || collisionInverseCellWidth_ <= 0.0F ||
      collisionPositionScratch_.size() != particles_.size() ||
      collisionSpatialHashEntries_.size() != particles_.size()) {
    return poisonNumerically();
  }

  for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex) {
    SpatialHashValue cell{};
    if (!positionToSpatialCell(particles_.positions_[particleIndex], collisionInverseCellWidth_,
                               &cell)) {
      return poisonNumerically();
    }
    cell.objectId = static_cast<ParticleId>(particleIndex);
    collisionSpatialHashEntries_[particleIndex] =
        SpatialHashEntry{spatialCellHash(cell.x, cell.y, cell.z), cell};
  }

  sortSpatialHashEntries(collisionSpatialHashEntries_.data(), collisionSpatialHashEntries_.size());

  for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex) {
    const Vec3 position = particles_.positions_[particleIndex];
    const float inverseMass = particles_.invMasses_[particleIndex];
    if (!isFinite(position) || !std::isfinite(inverseMass) || inverseMass < 0.0F) {
      return poisonNumerically();
    }
    if (inverseMass == 0.0F) {
      collisionPositionScratch_[particleIndex] = position;
      continue;
    }

    SpatialHashValue particleCell{};
    if (!positionToSpatialCell(position, collisionInverseCellWidth_, &particleCell)) {
      return poisonNumerically();
    }

    Vec3 accumulatedCorrection{};
    for (std::int32_t deltaX = -1; deltaX <= 1; ++deltaX) {
      for (std::int32_t deltaY = -1; deltaY <= 1; ++deltaY) {
        for (std::int32_t deltaZ = -1; deltaZ <= 1; ++deltaZ) {
          SpatialHashValue neighborCell{};
          if (!offsetSpatialCell(particleCell, deltaX, deltaY, deltaZ, &neighborCell)) {
            continue;
          }
          const std::uint64_t key = spatialCellHash(neighborCell.x, neighborCell.y, neighborCell.z);
          const auto begin = std::lower_bound(
              collisionSpatialHashEntries_.begin(), collisionSpatialHashEntries_.end(), key,
              [](const SpatialHashEntry& entry, std::uint64_t value) { return entry.key < value; });
          const auto end = std::upper_bound(
              begin, collisionSpatialHashEntries_.end(), key,
              [](std::uint64_t value, const SpatialHashEntry& entry) { return value < entry.key; });

          for (auto entry = begin; entry != end; ++entry) {
            if (!sameCell(entry->value, neighborCell) || entry->value.objectId == particleIndex) {
              continue;
            }
            const ParticleId neighborId = entry->value.objectId;
            if (neighborId >= particles_.size()) {
              return poisonNumerically();
            }
            if (selfCollisionFilter_.excludes(static_cast<ParticleId>(particleIndex), neighborId,
                                              clothDistanceConstraints_.activeFlags())) {
              continue;
            }

            Vec3 correction{};
            if (!pairCorrection(position, particles_.positions_[neighborId], inverseMass,
                                particles_.invMasses_[neighborId], particleDiameter,
                                static_cast<ParticleId>(particleIndex), neighborId, &correction) ||
                !accumulateCorrection(correction, &accumulatedCorrection)) {
              return poisonNumerically();
            }
          }
        }
      }
    }

    for (const ColliderProxy& proxy : colliderProxies_) {
      Vec3 correction{};
      if (!proxyCorrection(position, config_.particleRadius, proxy, &correction) ||
          !accumulateCorrection(correction, &accumulatedCorrection)) {
        return poisonNumerically();
      }
    }

    const Vec3 nextPosition = add(position, accumulatedCorrection);
    if (!isFinite(nextPosition)) {
      return poisonNumerically();
    }
    collisionPositionScratch_[particleIndex] = nextPosition;
  }

  particles_.positions_.swap(collisionPositionScratch_);
  return WorldResult::kSuccess;
}

}  // namespace apx
