#include "core/collision/collision_diagnostics.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/collision/collider_proxy.h"
#include "core/collision/spatial_hash.h"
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

[[nodiscard]] bool sphereContact(Vec3 position, Vec3 center, float targetDistance,
                                 bool* outContact) noexcept {
  const Vec3 delta = subtract(position, center);
  const float distanceSquared = dot(delta, delta);
  const float targetDistanceSquared = targetDistance * targetDistance;
  if (!std::isfinite(targetDistanceSquared) || std::isnan(distanceSquared) ||
      distanceSquared < 0.0F) {
    return false;
  }
  *outContact = distanceSquared < targetDistanceSquared;
  return true;
}

[[nodiscard]] bool proxyContact(Vec3 position, float particleRadius, const ColliderProxy& proxy,
                                bool* outContact) noexcept {
  switch (proxy.type) {
    case ColliderProxyType::kSphere:
      return sphereContact(position, xyz(proxy.data0), particleRadius + proxy.data0.w, outContact);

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
      return sphereContact(position, closest, particleRadius + proxy.data0.w, outContact);
    }

    case ColliderProxyType::kPlane: {
      const float signedDistance = dot(xyz(proxy.data0), position) - proxy.data0.w;
      if (std::isnan(signedDistance)) {
        return false;
      }
      if (signedDistance >= particleRadius) {
        *outContact = false;
        return true;
      }
      if (!std::isfinite(signedDistance)) {
        return false;
      }
      *outContact = true;
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool pairContact(Vec3 positionA, Vec3 positionB, float diameterSquared,
                               bool* outContact) noexcept {
  const Vec3 delta = subtract(positionA, positionB);
  const float distanceSquared = dot(delta, delta);
  if (!std::isfinite(diameterSquared) || std::isnan(distanceSquared) || distanceSquared < 0.0F) {
    return false;
  }
  *outContact = distanceSquared < diameterSquared;
  return true;
}

[[nodiscard]] bool sameCell(const SpatialHashValue& left, const SpatialHashValue& right) noexcept {
  return left.x == right.x && left.y == right.y && left.z == right.z;
}

}  // namespace

WorldResult World::collectCollisionDiagnostics(CollisionDiagnostics* outDiagnostics) const {
  if (outDiagnostics == nullptr) {
    return WorldResult::kInvalidArgument;
  }
  if (!numericallyValid_) {
    return WorldResult::kNumericalFailure;
  }

  CollisionDiagnostics diagnostics;
  if (config_.particleRadius == 0.0F || particles_.empty()) {
    *outDiagnostics = std::move(diagnostics);
    return WorldResult::kSuccess;
  }

  std::vector<SpatialHashEntry> entries(particles_.size());
  for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex) {
    SpatialHashValue cell{};
    if (!positionToSpatialCell(particles_.positions_[particleIndex], collisionInverseCellWidth_,
                               &cell)) {
      return WorldResult::kNumericalFailure;
    }
    cell.objectId = static_cast<ParticleId>(particleIndex);
    entries[particleIndex] = SpatialHashEntry{spatialCellHash(cell.x, cell.y, cell.z), cell};
  }
  sortSpatialHashEntries(entries.data(), entries.size());

  const float particleDiameter = config_.particleRadius + config_.particleRadius;
  const float diameterSquared = particleDiameter * particleDiameter;
  for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex) {
    const Vec3 position = particles_.positions_[particleIndex];
    SpatialHashValue particleCell{};
    if (!positionToSpatialCell(position, collisionInverseCellWidth_, &particleCell)) {
      return WorldResult::kNumericalFailure;
    }

    for (std::int32_t deltaX = -1; deltaX <= 1; ++deltaX) {
      for (std::int32_t deltaY = -1; deltaY <= 1; ++deltaY) {
        for (std::int32_t deltaZ = -1; deltaZ <= 1; ++deltaZ) {
          SpatialHashValue neighborCell{};
          if (!offsetSpatialCell(particleCell, deltaX, deltaY, deltaZ, &neighborCell)) {
            continue;
          }
          const std::uint64_t key = spatialCellHash(neighborCell.x, neighborCell.y, neighborCell.z);
          const auto begin = std::lower_bound(
              entries.begin(), entries.end(), key,
              [](const SpatialHashEntry& entry, std::uint64_t value) { return entry.key < value; });
          const auto end = std::upper_bound(
              begin, entries.end(), key,
              [](std::uint64_t value, const SpatialHashEntry& entry) { return value < entry.key; });
          for (auto entry = begin; entry != end; ++entry) {
            if (!sameCell(entry->value, neighborCell) || entry->value.objectId <= particleIndex) {
              continue;
            }
            if (selfCollisionFilter_.excludes(static_cast<ParticleId>(particleIndex),
                                              entry->value.objectId,
                                              clothDistanceConstraints_.activeFlags())) {
              continue;
            }
            bool contact = false;
            if (!pairContact(position, particles_.positions_[entry->value.objectId],
                             diameterSquared, &contact)) {
              return WorldResult::kNumericalFailure;
            }
            if (contact) {
              diagnostics.particlePairIds.push_back(makeParticlePairContactId(
                  static_cast<ParticleId>(particleIndex), entry->value.objectId));
            }
          }
        }
      }
    }

    for (std::size_t proxyIndex = 0; proxyIndex < colliderProxies_.size(); ++proxyIndex) {
      bool contact = false;
      if (!proxyContact(position, config_.particleRadius, colliderProxies_[proxyIndex], &contact)) {
        return WorldResult::kNumericalFailure;
      }
      if (contact) {
        diagnostics.particleProxyIds.push_back(makeParticleProxyContactId(
            static_cast<ParticleId>(particleIndex), static_cast<ColliderProxyId>(proxyIndex)));
      }
    }
  }

  std::sort(diagnostics.particlePairIds.begin(), diagnostics.particlePairIds.end());
  std::sort(diagnostics.particleProxyIds.begin(), diagnostics.particleProxyIds.end());
  *outDiagnostics = std::move(diagnostics);
  return WorldResult::kSuccess;
}

}  // namespace apx
