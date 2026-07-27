#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/world.h"

namespace apx {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void hashBytes(std::uint64_t& hash, const void* data, std::size_t size) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= kFnvPrime;
  }
}

template <typename Element>
void hashVector(std::uint64_t& hash, const std::vector<Element>& values) {
  const std::size_t size = values.size();
  hashBytes(hash, &size, sizeof(size));
  if (!values.empty()) {
    hashBytes(hash, values.data(), values.size() * sizeof(Element));
  }
}

void hashSchedule(std::uint64_t& hash, const ConstraintSchedule& schedule) {
  for (const ConstraintColorGroup& group : schedule.colorGroups()) {
    hashVector(hash, group);
  }
}

[[nodiscard]] std::uint64_t hashState(const World& world) {
  std::uint64_t hash = kFnvOffsetBasis;
  const ParticleSoA& particles = world.particles();
  hashVector(hash, particles.positions());
  hashVector(hash, particles.previousPositions());
  hashVector(hash, particles.velocities());
  hashVector(hash, particles.invMasses());
  hashVector(hash, world.distanceConstraints().lambdas());

  const ClothDistanceConstraintSet& cloth = world.clothDistanceConstraints();
  hashVector(hash, cloth.particleAIds());
  hashVector(hash, cloth.particleBIds());
  hashVector(hash, cloth.restLengths());
  hashVector(hash, cloth.restLengthSquared());
  hashVector(hash, cloth.compliances());
  hashVector(hash, cloth.breakThresholds());
  hashVector(hash, cloth.breakLengthSquared());
  hashVector(hash, cloth.directions());
  hashVector(hash, cloth.lambdas());
  hashVector(hash, cloth.activeFlags());
  hashSchedule(hash, world.clothDistanceConstraintSchedule());

  const BendConstraintSet& bend = world.bendConstraints();
  hashVector(hash, bend.oppositeAIds());
  hashVector(hash, bend.oppositeBIds());
  hashVector(hash, bend.edgeAIds());
  hashVector(hash, bend.edgeBIds());
  hashVector(hash, bend.supportingClothConstraintIds());
  hashVector(hash, bend.k0());
  hashVector(hash, bend.k1());
  hashVector(hash, bend.k2());
  hashVector(hash, bend.k3());
  hashVector(hash, bend.qScales());
  hashVector(hash, bend.restEnergies());
  hashVector(hash, bend.restGeometryValidFlags());
  hashVector(hash, bend.compliances());
  hashVector(hash, bend.lambdas());
  hashSchedule(hash, world.bendConstraintSchedule());
  const float accumulatedTime = world.accumulatedTime();
  const std::uint64_t completedSubsteps = world.completedSubstepCount();
  hashBytes(hash, &accumulatedTime, sizeof(accumulatedTime));
  hashBytes(hash, &completedSubsteps, sizeof(completedSubsteps));
  return hash;
}

[[nodiscard]] std::vector<std::uint64_t> runTrace() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = {0.125F, -1.5F, -0.0625F};
  World world(config);
  constexpr std::uint32_t kColumns = 3;
  constexpr std::uint32_t kRows = 3;
  std::vector<ParticleDesc> particles;
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t column = 0; column < kColumns; ++column) {
      particles.push_back({
          {static_cast<float>(column), 2.0F - static_cast<float>(row),
           0.025F * static_cast<float>((row * 7 + column * 3) % 5)},
          {0.01F * static_cast<float>(column), 0.0F, -0.005F * static_cast<float>(row)},
          row == 0 ? -0.0F : 1.0F,
      });
    }
  }
  ParticleId firstParticle = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);

  std::vector<ClothDistanceConstraintDesc> cloth;
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t column = 0; column + 1 < kColumns; ++column) {
      cloth.push_back({row * kColumns + column, row * kColumns + column + 1, 1.0F, 1.0e-6F, 8.0F,
                       ClothDirection::kWarp});
    }
  }
  for (std::uint32_t row = 0; row + 1 < kRows; ++row) {
    for (std::uint32_t column = 0; column < kColumns; ++column) {
      cloth.push_back({row * kColumns + column, (row + 1) * kColumns + column, 1.0F, 2.0e-6F, 9.0F,
                       ClothDirection::kWeft});
    }
  }
  for (std::uint32_t row = 0; row + 1 < kRows; ++row) {
    for (std::uint32_t column = 0; column + 1 < kColumns; ++column) {
      cloth.push_back({row * kColumns + column, (row + 1) * kColumns + column + 1, std::sqrt(2.0F),
                       3.0e-6F, 10.0F, ClothDirection::kShear});
    }
  }
  ClothDistanceConstraintId firstCloth = UINT32_MAX;
  EXPECT_EQ(world.addClothDistanceConstraints(cloth.data(), cloth.size(), &firstCloth),
            WorldResult::kSuccess);

  std::vector<BendConstraintDesc> bends;
  for (std::uint32_t row = 0; row + 1 < kRows; ++row) {
    for (std::uint32_t column = 0; column + 1 < kColumns; ++column) {
      bends.push_back({
          row * kColumns + column + 1,
          (row + 1) * kColumns + column,
          row * kColumns + column,
          (row + 1) * kColumns + column + 1,
          static_cast<std::uint32_t>(12 + row * (kColumns - 1) + column),
          1.0e-4F,
      });
    }
  }
  bends.push_back({0, 1, 2, 5, kNoSupportingClothConstraint, 1.0e-4F});
  BendConstraintId firstBend = UINT32_MAX;
  EXPECT_EQ(world.addBendConstraints(bends.data(), bends.size(), &firstBend),
            WorldResult::kSuccess);

  std::vector<std::uint64_t> hashes;
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    EXPECT_EQ(world.step(config.fixedTimeStep * 2.0F), WorldResult::kSuccess);
    hashes.push_back(hashState(world));
  }
  return hashes;
}

TEST(ClothBendDeterminism, CpuRepeatedRunsMatchEveryFrameForSixtyFrames) {
  const std::vector<std::uint64_t> first = runTrace();
  const std::vector<std::uint64_t> second = runTrace();
  ASSERT_EQ(first.size(), 60U);
  EXPECT_EQ(first, second);
}

}  // namespace
}  // namespace apx
