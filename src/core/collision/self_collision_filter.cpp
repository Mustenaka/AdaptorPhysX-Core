#include "core/collision/self_collision_filter.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

namespace apx {

void SelfCollisionFilter::rebuild(const std::vector<ParticleId>& clothParticleAIds,
                                  const std::vector<ParticleId>& clothParticleBIds) {
  std::vector<std::uint32_t> order(clothParticleAIds.size());
  std::iota(order.begin(), order.end(), 0U);
  std::sort(order.begin(), order.end(), [&](std::uint32_t left, std::uint32_t right) {
    const SelfCollisionPairKey leftKey =
        makeSelfCollisionPairKey(clothParticleAIds[left], clothParticleBIds[left]);
    const SelfCollisionPairKey rightKey =
        makeSelfCollisionPairKey(clothParticleAIds[right], clothParticleBIds[right]);
    return leftKey < rightKey || (leftKey == rightKey && left < right);
  });

  std::vector<SelfCollisionPairKey> nextClothPairKeys;
  std::vector<std::uint32_t> nextClothConstraintIds;
  nextClothPairKeys.reserve(order.size());
  nextClothConstraintIds.reserve(order.size());
  for (const std::uint32_t constraintId : order) {
    nextClothPairKeys.push_back(
        makeSelfCollisionPairKey(clothParticleAIds[constraintId], clothParticleBIds[constraintId]));
    nextClothConstraintIds.push_back(constraintId);
  }

  clothPairKeys_ = std::move(nextClothPairKeys);
  clothConstraintIds_ = std::move(nextClothConstraintIds);
}

bool SelfCollisionFilter::excludes(
    ParticleId particleA, ParticleId particleB,
    const std::vector<std::uint32_t>& clothActiveFlags) const noexcept {
  const SelfCollisionPairKey key = makeSelfCollisionPairKey(particleA, particleB);
  auto entry = std::lower_bound(clothPairKeys_.begin(), clothPairKeys_.end(), key);
  while (entry != clothPairKeys_.end() && *entry == key) {
    const std::size_t recordIndex = static_cast<std::size_t>(entry - clothPairKeys_.begin());
    const std::uint32_t constraintId = clothConstraintIds_[recordIndex];
    if (constraintId < clothActiveFlags.size() && clothActiveFlags[constraintId] != 0U) {
      return true;
    }
    ++entry;
  }
  return false;
}

}  // namespace apx
