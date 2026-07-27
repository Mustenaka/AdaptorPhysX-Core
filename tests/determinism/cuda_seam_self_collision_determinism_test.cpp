#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/collision/collision_diagnostics.h"
#include "core/world.h"

namespace apx::compute {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void hashBytes(std::uint64_t* hash, const void* data, std::size_t byteCount) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < byteCount; ++index) {
    *hash ^= bytes[index];
    *hash *= kFnvPrime;
  }
}

template <typename Element>
void hashVector(std::uint64_t* hash, const std::vector<Element>& values) {
  const std::size_t count = values.size();
  hashBytes(hash, &count, sizeof(count));
  if (!values.empty()) {
    hashBytes(hash, values.data(), values.size() * sizeof(Element));
  }
}

[[nodiscard]] World sourceWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = Vec3{0.0F, -0.25F, 0.0F};
  config.particleRadius = 0.1F;
  config.maximumParticleCapacity = 4;
  World world(config);
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{0.0F, 0.0F, 0.125F}, 1.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{-1.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
  }};
  ParticleId first = std::numeric_limits<ParticleId>::max();
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  const std::array<ClothDistanceConstraintDesc, 2> constraints{{
      {0, 1, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
      {0, 2, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
  }};
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  EXPECT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  return world;
}

[[nodiscard]] CutQuery query() {
  return CutQuery{
      Vec3{0.0F, -0.5F, 0.0F},
      Vec3{0.0F, 0.5F, 0.0F},
      Vec3{1.0F, 0.0F, 0.0F},
      0.01F,
  };
}

[[nodiscard]] std::uint64_t hashState(const DistancePipelineSnapshot& state,
                                      const CollisionDiagnostics& contacts) {
  std::uint64_t hash = kFnvOffset;
  hashVector(&hash, state.positions);
  hashVector(&hash, state.previousPositions);
  hashVector(&hash, state.velocities);
  hashVector(&hash, state.inverseMasses);
  hashVector(&hash, state.clothParticleAIds);
  hashVector(&hash, state.clothParticleBIds);
  hashVector(&hash, state.clothActiveFlags);
  hashVector(&hash, state.clothLambdas);
  hashVector(&hash, state.clothConstraintOrder);
  hashVector(&hash, contacts.particlePairIds);
  hashVector(&hash, contacts.particleProxyIds);
  return hash;
}

TEST(CudaSeamSelfCollisionDeterminism, RepeatedPipelinesMatchEveryFrameForSixtyFrames) {
  World source = sourceWorld();
  std::unique_ptr<CudaDistancePipeline> first;
  std::unique_ptr<CudaDistancePipeline> second;
  ASSERT_EQ(CudaDistancePipeline::create(source, &first), Result::kSuccess);
  ASSERT_EQ(CudaDistancePipeline::create(source, &second), Result::kSuccess);
  CutResult firstCut{};
  CutResult secondCut{};
  ASSERT_EQ(first->cut(query(), &firstCut), Result::kSuccess);
  ASSERT_EQ(second->cut(query(), &secondCut), Result::kSuccess);
  EXPECT_EQ(firstCut.cutId, secondCut.cutId);
  EXPECT_EQ(firstCut.cutConstraintCount, secondCut.cutConstraintCount);
  EXPECT_EQ(firstCut.splitParticleCount, secondCut.splitParticleCount);
  EXPECT_EQ(firstCut.firstSplitParticleId, secondCut.firstSplitParticleId);

  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    ASSERT_EQ(first->step(1.0F / 60.0F), Result::kSuccess);
    ASSERT_EQ(second->step(1.0F / 60.0F), Result::kSuccess);
    DistancePipelineSnapshot firstState;
    DistancePipelineSnapshot secondState;
    ASSERT_EQ(first->download(&firstState), Result::kSuccess);
    ASSERT_EQ(second->download(&secondState), Result::kSuccess);
    CollisionDiagnostics firstContacts;
    CollisionDiagnostics secondContacts;
    ASSERT_EQ(first->collectCollisionDiagnostics(&firstContacts), Result::kSuccess);
    ASSERT_EQ(second->collectCollisionDiagnostics(&secondContacts), Result::kSuccess);
    EXPECT_EQ(hashState(firstState, firstContacts), hashState(secondState, secondContacts));
  }
}

TEST(CudaSelfCollisionNeighborFilterDeterminism, BrokenEdgePipelinesMatchEveryFrameForSixtyFrames) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = Vec3{};
  config.particleRadius = 0.1F;
  World source(config);
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{0.05F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(source.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  const ClothDistanceConstraintDesc constraint{0, 1, 0.01F, 0.0F, 2.0F, ClothDirection::kWarp};
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  ASSERT_EQ(source.addClothDistanceConstraints(&constraint, 1, &firstConstraint),
            WorldResult::kSuccess);
  ASSERT_GT(0.05F, 0.01F * 2.0F);

  std::unique_ptr<CudaDistancePipeline> first;
  std::unique_ptr<CudaDistancePipeline> second;
  ASSERT_EQ(CudaDistancePipeline::create(source, &first), Result::kSuccess);
  ASSERT_EQ(CudaDistancePipeline::create(source, &second), Result::kSuccess);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    ASSERT_EQ(first->step(1.0F / 60.0F), Result::kSuccess);
    ASSERT_EQ(second->step(1.0F / 60.0F), Result::kSuccess);
    DistancePipelineSnapshot firstState;
    DistancePipelineSnapshot secondState;
    ASSERT_EQ(first->download(&firstState), Result::kSuccess);
    ASSERT_EQ(second->download(&secondState), Result::kSuccess);
    CollisionDiagnostics firstContacts;
    CollisionDiagnostics secondContacts;
    ASSERT_EQ(first->collectCollisionDiagnostics(&firstContacts), Result::kSuccess);
    ASSERT_EQ(second->collectCollisionDiagnostics(&secondContacts), Result::kSuccess);
    EXPECT_EQ(hashState(firstState, firstContacts), hashState(secondState, secondContacts));
  }
}

}  // namespace
}  // namespace apx::compute
