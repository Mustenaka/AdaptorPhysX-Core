#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/world.h"

namespace apx {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::uint64_t kNeverBrokenSubstep = UINT64_MAX;

void hashBytes(std::uint64_t& hash, const void* data, std::size_t size) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= kFnvPrime;
  }
}

template <typename Element>
void hashVector(std::uint64_t& hash, const std::vector<Element>& values) {
  const std::size_t count = values.size();
  hashBytes(hash, &count, sizeof(count));
  if (!values.empty()) {
    hashBytes(hash, values.data(), values.size() * sizeof(Element));
  }
}

void hashSchedule(std::uint64_t& hash, const ConstraintSchedule& schedule) {
  for (const ConstraintColorGroup& group : schedule.colorGroups()) {
    hashVector(hash, group);
  }
}

void recordFirstBrokenSubsteps(const std::vector<ClothDistanceConstraintId>& cumulativeBrokenIds,
                               std::uint64_t completedSubsteps,
                               std::vector<std::uint64_t>* firstBrokenSubsteps) {
  ASSERT_NE(firstBrokenSubsteps, nullptr);
  for (const ClothDistanceConstraintId constraintId : cumulativeBrokenIds) {
    ASSERT_LT(static_cast<std::size_t>(constraintId), firstBrokenSubsteps->size());
    std::uint64_t& firstBrokenSubstep = (*firstBrokenSubsteps)[constraintId];
    if (firstBrokenSubstep == kNeverBrokenSubstep) {
      firstBrokenSubstep = completedSubsteps;
    }
  }
}

[[nodiscard]] World makePropagationWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F;
  config.solverIterations = 1;
  config.gravity = {};
  World world(config);
  const std::array<ParticleDesc, 3> particles{{
      {{0.0F, 0.0F, 0.0F}, {}, 0.0F},
      {{1.0F, 0.0F, 0.0F}, {0.5F, 0.0F, 0.0F}, 1.0F},
      {{1.0F, 1.0F, 0.0F}, {}, 0.0F},
  }};
  ParticleId firstParticle = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  const std::array<ClothDistanceConstraintDesc, 2> constraints{{
      {0, 1, 1.0F, 1.0e6F, 1.05F, ClothDirection::kWarp},
      {1, 2, 1.0F, 1.0e6F, 1.28F, ClothDirection::kWeft},
  }};
  ClothDistanceConstraintId firstConstraint = UINT32_MAX;
  EXPECT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  return world;
}

[[nodiscard]] std::uint64_t completeStateHash(
    const World& world, const std::vector<std::uint64_t>& firstBrokenSubsteps,
    const std::vector<ClothDistanceConstraintId>& cumulativeBrokenIds) {
  std::uint64_t hash = kFnvOffsetBasis;
  hashVector(hash, world.particles().positions());
  hashVector(hash, world.particles().previousPositions());
  hashVector(hash, world.particles().velocities());
  hashVector(hash, world.particles().invMasses());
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
  // These two trace vectors are explicit determinism state: active flags alone
  // cannot prove the first substep at which each stable constraint ID broke.
  hashVector(hash, firstBrokenSubsteps);
  hashVector(hash, cumulativeBrokenIds);
  const float accumulatedTime = world.accumulatedTime();
  const std::uint64_t completedSubsteps = world.completedSubstepCount();
  hashBytes(hash, &accumulatedTime, sizeof(accumulatedTime));
  hashBytes(hash, &completedSubsteps, sizeof(completedSubsteps));
  return hash;
}

[[nodiscard]] std::vector<std::uint64_t> runTrace() {
  World world = makePropagationWorld();
  std::vector<std::uint64_t> trace;
  trace.reserve(60);
  std::vector<std::uint64_t> firstBrokenSubsteps(2, kNeverBrokenSubstep);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    EXPECT_EQ(world.step(1.0F), WorldResult::kSuccess);
    const std::uint64_t expectedCompletedSubsteps = static_cast<std::uint64_t>(frame) + 1U;
    EXPECT_EQ(world.completedSubstepCount(), expectedCompletedSubsteps);
    const std::vector<ClothDistanceConstraintId> expectedCumulativeBrokenIds =
        frame == 0 ? std::vector<ClothDistanceConstraintId>{0}
                   : std::vector<ClothDistanceConstraintId>{0, 1};
    const std::vector<ClothDistanceConstraintId> cumulativeBrokenIds =
        world.brokenClothDistanceConstraintIds();
    EXPECT_EQ(cumulativeBrokenIds, expectedCumulativeBrokenIds);
    EXPECT_EQ(world.brokenClothDistanceConstraintIds(), expectedCumulativeBrokenIds);
    recordFirstBrokenSubsteps(cumulativeBrokenIds, world.completedSubstepCount(),
                              &firstBrokenSubsteps);
    const std::vector<std::uint64_t> expectedFirstBrokenSubsteps =
        frame == 0 ? std::vector<std::uint64_t>{1, kNeverBrokenSubstep}
                   : std::vector<std::uint64_t>{1, 2};
    EXPECT_EQ(firstBrokenSubsteps, expectedFirstBrokenSubsteps);
    trace.push_back(completeStateHash(world, firstBrokenSubsteps, cumulativeBrokenIds));
  }
  return trace;
}

TEST(TearDeterminism, RepeatedRunsMatchCompleteStateForSixtyFrames) {
  EXPECT_EQ(runTrace(), runTrace());
}

}  // namespace
}  // namespace apx
