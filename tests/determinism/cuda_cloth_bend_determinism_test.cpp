#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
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
  const std::size_t count = values.size();
  hashBytes(hash, &count, sizeof(count));
  if (!values.empty()) {
    hashBytes(hash, values.data(), values.size() * sizeof(Element));
  }
}

[[nodiscard]] std::uint64_t snapshotHash(const DistancePipelineSnapshot& snapshot,
                                         const CudaDistancePipeline& pipeline) {
  std::uint64_t hash = kFnvOffsetBasis;
  hashVector(hash, snapshot.positions);
  hashVector(hash, snapshot.previousPositions);
  hashVector(hash, snapshot.velocities);
  hashVector(hash, snapshot.inverseMasses);
  hashVector(hash, snapshot.lambdas);
  hashVector(hash, snapshot.clothLambdas);
  hashVector(hash, snapshot.clothParticleAIds);
  hashVector(hash, snapshot.clothParticleBIds);
  hashVector(hash, snapshot.clothRestLengths);
  hashVector(hash, snapshot.clothRestLengthSquared);
  hashVector(hash, snapshot.clothCompliances);
  hashVector(hash, snapshot.clothBreakThresholds);
  hashVector(hash, snapshot.clothBreakLengthSquared);
  hashVector(hash, snapshot.clothDirections);
  hashVector(hash, snapshot.clothActiveFlags);
  hashVector(hash, snapshot.clothConstraintOrder);
  hashVector(hash, snapshot.bendLambdas);
  hashVector(hash, snapshot.bendOppositeAIds);
  hashVector(hash, snapshot.bendOppositeBIds);
  hashVector(hash, snapshot.bendEdgeAIds);
  hashVector(hash, snapshot.bendEdgeBIds);
  hashVector(hash, snapshot.bendSupportingClothConstraintIds);
  hashVector(hash, snapshot.bendK0);
  hashVector(hash, snapshot.bendK1);
  hashVector(hash, snapshot.bendK2);
  hashVector(hash, snapshot.bendK3);
  hashVector(hash, snapshot.bendQScales);
  hashVector(hash, snapshot.bendRestEnergies);
  hashVector(hash, snapshot.bendRestGeometryValidFlags);
  hashVector(hash, snapshot.bendCompliances);
  hashVector(hash, snapshot.bendConstraintOrder);
  hashVector(hash, pipeline.constraintOrder());
  hashVector(hash, pipeline.colorOffsets());
  hashVector(hash, pipeline.clothConstraintOrder());
  hashVector(hash, pipeline.clothColorOffsets());
  hashVector(hash, pipeline.bendConstraintOrder());
  hashVector(hash, pipeline.bendColorOffsets());
  const float accumulatedTime = pipeline.accumulatedTime();
  const std::uint64_t completedSubsteps = pipeline.completedSubstepCount();
  hashBytes(hash, &accumulatedTime, sizeof(accumulatedTime));
  hashBytes(hash, &completedSubsteps, sizeof(completedSubsteps));
  return hash;
}

[[nodiscard]] World makeSource() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = {0.125F, -0.75F, 0.0625F};
  World world(config);
  const std::vector<ParticleDesc> particles{
      {{0.0F, 1.0F, 0.0F}, {}, -0.0F},
      {{1.0F, 1.0F, 0.01F}, {}, -0.0F},
      {{2.0F, 1.0F, -0.01F}, {}, -0.0F},
      {{0.0F, 0.0F, 0.02F}, {0.01F, 0.0F, 0.0F}, 1.0F},
      {{1.0F, 0.0F, -0.02F}, {0.0F, 0.0F, 0.01F}, 1.0F},
      {{2.0F, 0.0F, 0.03F}, {-0.01F, 0.0F, 0.0F}, 1.0F},
  };
  ParticleId firstParticle = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  const std::vector<ClothDistanceConstraintDesc> cloth{
      {0, 1, 1.0F, 1.0e-6F, 10.0F, ClothDirection::kWarp},
      {1, 2, 1.0F, 1.0e-6F, 10.0F, ClothDirection::kWarp},
      {3, 4, 1.0F, 1.0e-6F, 10.0F, ClothDirection::kWarp},
      {4, 5, 1.0F, 1.0e-6F, 10.0F, ClothDirection::kWarp},
      {0, 3, 1.0F, 2.0e-6F, 10.0F, ClothDirection::kWeft},
      {1, 4, 1.0F, 2.0e-6F, 10.0F, ClothDirection::kWeft},
      {2, 5, 1.0F, 2.0e-6F, 10.0F, ClothDirection::kWeft},
      {0, 4, std::sqrt(2.0F), 3.0e-6F, 10.0F, ClothDirection::kShear},
      {1, 5, std::sqrt(2.0F), 3.0e-6F, 10.0F, ClothDirection::kShear},
  };
  ClothDistanceConstraintId firstCloth = UINT32_MAX;
  EXPECT_EQ(world.addClothDistanceConstraints(cloth.data(), cloth.size(), &firstCloth),
            WorldResult::kSuccess);
  const std::vector<BendConstraintDesc> bends{
      {1, 3, 0, 4, 7, 1.0e-4F},
      {2, 4, 1, 5, 8, 1.0e-4F},
      {0, 1, 2, 5, kNoSupportingClothConstraint, 1.0e-4F},
  };
  BendConstraintId firstBend = UINT32_MAX;
  EXPECT_EQ(world.addBendConstraints(bends.data(), bends.size(), &firstBend),
            WorldResult::kSuccess);
  return world;
}

TEST(ClothBendCudaDeterminism, RepeatedRunsMatchEveryCompleteStateHashForSixtyFrames) {
  World source = makeSource();
  std::unique_ptr<CudaDistancePipeline> first;
  std::unique_ptr<CudaDistancePipeline> second;
  ASSERT_EQ(CudaDistancePipeline::create(source, &first), Result::kSuccess);
  ASSERT_EQ(CudaDistancePipeline::create(source, &second), Result::kSuccess);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    ASSERT_EQ(first->step(source.config().fixedTimeStep * 2.0F), Result::kSuccess);
    ASSERT_EQ(second->step(source.config().fixedTimeStep * 2.0F), Result::kSuccess);
    DistancePipelineSnapshot firstSnapshot;
    DistancePipelineSnapshot secondSnapshot;
    ASSERT_EQ(first->download(&firstSnapshot), Result::kSuccess);
    ASSERT_EQ(second->download(&secondSnapshot), Result::kSuccess);
    EXPECT_EQ(snapshotHash(firstSnapshot, *first), snapshotHash(secondSnapshot, *second));
  }
}

}  // namespace
}  // namespace apx::compute
