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

[[nodiscard]] World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = {0.0F, -0.25F, 0.0F};
  World world(config);
  const std::array<ParticleDesc, 5> particles{{
      {{0.0F, 0.0F, 0.0F}, {0.125F, 0.0F, 0.0F}, 1.0F},
      {{1.0F, 0.0F, 0.0F}, {0.25F, 0.0F, 0.0F}, 1.0F},
      {{-1.0F, 0.0F, 0.0F}, {}, 0.0F},
      {{0.0F, 1.0F, 0.0F}, {}, 0.0F},
      {{0.0F, -1.0F, 0.0F}, {}, 0.0F},
  }};
  ParticleId firstParticle = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  const std::array<ClothDistanceConstraintDesc, 4> constraints{{
      {0, 1, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
      {0, 2, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
      {0, 3, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWeft},
      {0, 4, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWeft},
  }};
  ClothDistanceConstraintId firstConstraint = UINT32_MAX;
  EXPECT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  return world;
}

[[nodiscard]] CutQuery cutQuery() {
  return CutQuery{
      {0.0F, -2.0F, 0.0F},
      {0.0F, 2.0F, 0.0F},
      {2.0F, 0.0F, 0.0F},
      0.1F,
  };
}

[[nodiscard]] std::uint64_t stateHash(const DistancePipelineSnapshot& state, const CutResult& cut) {
  std::uint64_t hash = kFnvOffsetBasis;
  hashVector(hash, state.positions);
  hashVector(hash, state.previousPositions);
  hashVector(hash, state.velocities);
  hashVector(hash, state.inverseMasses);
  hashVector(hash, state.clothParticleAIds);
  hashVector(hash, state.clothParticleBIds);
  hashVector(hash, state.clothActiveFlags);
  hashVector(hash, state.clothLambdas);
  hashVector(hash, state.clothConstraintOrder);
  hashBytes(hash, &cut.cutId, sizeof(cut.cutId));
  hashBytes(hash, &cut.cutConstraintCount, sizeof(cut.cutConstraintCount));
  hashBytes(hash, &cut.splitParticleCount, sizeof(cut.splitParticleCount));
  hashBytes(hash, &cut.firstSplitParticleId, sizeof(cut.firstSplitParticleId));
  return hash;
}

TEST(CutQueryCudaDeterminism, RepeatedPipelinesMatchEveryFrameForSixtyFrames) {
  World source = makeWorld();
  std::unique_ptr<CudaDistancePipeline> first;
  std::unique_ptr<CudaDistancePipeline> second;
  ASSERT_EQ(CudaDistancePipeline::create(source, &first), Result::kSuccess);
  ASSERT_EQ(CudaDistancePipeline::create(source, &second), Result::kSuccess);
  CutResult firstCut{};
  CutResult secondCut{};
  ASSERT_EQ(first->cut(cutQuery(), &firstCut), Result::kSuccess);
  ASSERT_EQ(second->cut(cutQuery(), &secondCut), Result::kSuccess);
  EXPECT_EQ(firstCut.cutId, secondCut.cutId);
  EXPECT_EQ(firstCut.cutConstraintCount, secondCut.cutConstraintCount);
  EXPECT_EQ(firstCut.splitParticleCount, secondCut.splitParticleCount);
  EXPECT_EQ(firstCut.firstSplitParticleId, secondCut.firstSplitParticleId);
  ASSERT_EQ(first->particleCount(), 6U);
  ASSERT_EQ(second->particleCount(), 6U);

  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    ASSERT_EQ(first->step(1.0F / 60.0F), Result::kSuccess);
    ASSERT_EQ(second->step(1.0F / 60.0F), Result::kSuccess);
    DistancePipelineSnapshot firstState;
    DistancePipelineSnapshot secondState;
    ASSERT_EQ(first->download(&firstState), Result::kSuccess);
    ASSERT_EQ(second->download(&secondState), Result::kSuccess);
    EXPECT_EQ(stateHash(firstState, firstCut), stateHash(secondState, secondCut));
  }
}

}  // namespace
}  // namespace apx::compute
