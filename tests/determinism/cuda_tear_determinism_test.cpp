#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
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

[[nodiscard]] std::vector<std::uint32_t> brokenIdsFromActiveFlags(
    const std::vector<std::uint32_t>& activeFlags) {
  std::vector<std::uint32_t> cumulativeBrokenIds;
  for (std::size_t index = 0; index < activeFlags.size(); ++index) {
    if (activeFlags[index] == 0) {
      cumulativeBrokenIds.push_back(static_cast<std::uint32_t>(index));
    }
  }
  return cumulativeBrokenIds;
}

void recordFirstBrokenSubsteps(const std::vector<std::uint32_t>& cumulativeBrokenIds,
                               std::uint64_t completedSubsteps,
                               std::vector<std::uint64_t>* firstBrokenSubsteps) {
  ASSERT_NE(firstBrokenSubsteps, nullptr);
  for (const std::uint32_t constraintId : cumulativeBrokenIds) {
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
    const DistancePipelineSnapshot& snapshot, const CudaDistancePipeline& pipeline,
    const std::vector<std::uint64_t>& firstBrokenSubsteps,
    const std::vector<std::uint32_t>& cumulativeBrokenIds) {
  std::uint64_t hash = kFnvOffsetBasis;
  hashVector(hash, snapshot.positions);
  hashVector(hash, snapshot.previousPositions);
  hashVector(hash, snapshot.velocities);
  hashVector(hash, snapshot.inverseMasses);
  hashVector(hash, snapshot.clothParticleAIds);
  hashVector(hash, snapshot.clothParticleBIds);
  hashVector(hash, snapshot.clothRestLengths);
  hashVector(hash, snapshot.clothRestLengthSquared);
  hashVector(hash, snapshot.clothCompliances);
  hashVector(hash, snapshot.clothBreakThresholds);
  hashVector(hash, snapshot.clothBreakLengthSquared);
  hashVector(hash, snapshot.clothDirections);
  hashVector(hash, snapshot.clothLambdas);
  hashVector(hash, snapshot.clothActiveFlags);
  hashVector(hash, snapshot.clothConstraintOrder);
  hashVector(hash, pipeline.clothConstraintOrder());
  hashVector(hash, pipeline.clothColorOffsets());
  hashVector(hash, firstBrokenSubsteps);
  hashVector(hash, cumulativeBrokenIds);
  const float accumulatedTime = pipeline.accumulatedTime();
  const std::uint64_t completedSubsteps = pipeline.completedSubstepCount();
  hashBytes(hash, &accumulatedTime, sizeof(accumulatedTime));
  hashBytes(hash, &completedSubsteps, sizeof(completedSubsteps));
  return hash;
}

TEST(TearCudaDeterminism, RepeatedRunsMatchCompleteStateForSixtyFrames) {
  World source = makePropagationWorld();
  std::unique_ptr<CudaDistancePipeline> first;
  std::unique_ptr<CudaDistancePipeline> second;
  ASSERT_EQ(CudaDistancePipeline::create(source, &first), Result::kSuccess);
  ASSERT_EQ(CudaDistancePipeline::create(source, &second), Result::kSuccess);
  std::vector<std::uint64_t> firstRunFirstBrokenSubsteps(2, kNeverBrokenSubstep);
  std::vector<std::uint64_t> secondRunFirstBrokenSubsteps(2, kNeverBrokenSubstep);

  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    ASSERT_EQ(first->step(1.0F), Result::kSuccess);
    ASSERT_EQ(second->step(1.0F), Result::kSuccess);
    DistancePipelineSnapshot firstSnapshot;
    DistancePipelineSnapshot secondSnapshot;
    ASSERT_EQ(first->download(&firstSnapshot), Result::kSuccess);
    ASSERT_EQ(second->download(&secondSnapshot), Result::kSuccess);
    const std::vector<std::uint32_t> expected =
        frame == 0 ? std::vector<std::uint32_t>{0, 1} : std::vector<std::uint32_t>{0, 0};
    EXPECT_EQ(firstSnapshot.clothActiveFlags, expected);
    EXPECT_EQ(secondSnapshot.clothActiveFlags, expected);
    const std::vector<std::uint32_t> expectedCumulativeBrokenIds =
        frame == 0 ? std::vector<std::uint32_t>{0} : std::vector<std::uint32_t>{0, 1};
    const std::vector<std::uint32_t> firstCumulativeBrokenIds =
        brokenIdsFromActiveFlags(firstSnapshot.clothActiveFlags);
    const std::vector<std::uint32_t> secondCumulativeBrokenIds =
        brokenIdsFromActiveFlags(secondSnapshot.clothActiveFlags);
    EXPECT_EQ(firstCumulativeBrokenIds, expectedCumulativeBrokenIds);
    EXPECT_EQ(secondCumulativeBrokenIds, expectedCumulativeBrokenIds);
    EXPECT_EQ(brokenIdsFromActiveFlags(firstSnapshot.clothActiveFlags),
              expectedCumulativeBrokenIds);
    EXPECT_EQ(brokenIdsFromActiveFlags(secondSnapshot.clothActiveFlags),
              expectedCumulativeBrokenIds);

    const std::uint64_t expectedCompletedSubsteps = static_cast<std::uint64_t>(frame) + 1U;
    EXPECT_EQ(first->completedSubstepCount(), expectedCompletedSubsteps);
    EXPECT_EQ(second->completedSubstepCount(), expectedCompletedSubsteps);
    recordFirstBrokenSubsteps(firstCumulativeBrokenIds, first->completedSubstepCount(),
                              &firstRunFirstBrokenSubsteps);
    recordFirstBrokenSubsteps(secondCumulativeBrokenIds, second->completedSubstepCount(),
                              &secondRunFirstBrokenSubsteps);
    const std::vector<std::uint64_t> expectedFirstBrokenSubsteps =
        frame == 0 ? std::vector<std::uint64_t>{1, kNeverBrokenSubstep}
                   : std::vector<std::uint64_t>{1, 2};
    EXPECT_EQ(firstRunFirstBrokenSubsteps, expectedFirstBrokenSubsteps);
    EXPECT_EQ(secondRunFirstBrokenSubsteps, expectedFirstBrokenSubsteps);
    EXPECT_EQ(completeStateHash(firstSnapshot, *first, firstRunFirstBrokenSubsteps,
                                firstCumulativeBrokenIds),
              completeStateHash(secondSnapshot, *second, secondRunFirstBrokenSubsteps,
                                secondCumulativeBrokenIds));
  }
}

}  // namespace
}  // namespace apx::compute
