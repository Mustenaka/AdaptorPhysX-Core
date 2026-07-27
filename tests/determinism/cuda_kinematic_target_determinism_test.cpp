#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = Vec3{0.0F, -9.81F, 0.0F};
  World world(config);
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{}, Vec3{}, 1.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  ParticleId first = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  const DistanceConstraintDesc constraint{0U, 1U, 1.0F, 1.0e-5F};
  DistanceConstraintId firstConstraint = UINT32_MAX;
  EXPECT_EQ(world.addDistanceConstraints(&constraint, 1, &firstConstraint), WorldResult::kSuccess);
  return world;
}

void expectBitsEqual(const DistancePipelineSnapshot& first,
                     const DistancePipelineSnapshot& second) {
  ASSERT_EQ(first.positions.size(), second.positions.size());
  for (std::size_t index = 0; index < first.positions.size(); ++index) {
    EXPECT_EQ(floatBits(first.positions[index].x), floatBits(second.positions[index].x));
    EXPECT_EQ(floatBits(first.positions[index].y), floatBits(second.positions[index].y));
    EXPECT_EQ(floatBits(first.positions[index].z), floatBits(second.positions[index].z));
    EXPECT_EQ(floatBits(first.velocities[index].x), floatBits(second.velocities[index].x));
    EXPECT_EQ(floatBits(first.velocities[index].y), floatBits(second.velocities[index].y));
    EXPECT_EQ(floatBits(first.velocities[index].z), floatBits(second.velocities[index].z));
  }
}

TEST(CudaKinematicTargetDeterminism, RecordedSixtyTickSequenceIsBitReproducible) {
  World source = makeWorld();
  std::unique_ptr<CudaDistancePipeline> first;
  std::unique_ptr<CudaDistancePipeline> second;
  ASSERT_EQ(CudaDistancePipeline::create(source, &first), Result::kSuccess);
  ASSERT_EQ(CudaDistancePipeline::create(source, &second), Result::kSuccess);

  for (std::uint32_t tick = 1; tick <= 60; ++tick) {
    const KinematicTarget command{
        0U,
        tick <= 50U ? 1U : 0U,
        Vec3{0.01F * static_cast<float>(tick), 0.25F, -0.125F},
    };
    ASSERT_EQ(first->setKinematicTargets(&command, 1), Result::kSuccess);
    ASSERT_EQ(second->setKinematicTargets(&command, 1), Result::kSuccess);
    ASSERT_EQ(first->step(1.0F / 60.0F), Result::kSuccess);
    ASSERT_EQ(second->step(1.0F / 60.0F), Result::kSuccess);
    DistancePipelineSnapshot firstSnapshot;
    DistancePipelineSnapshot secondSnapshot;
    ASSERT_EQ(first->download(&firstSnapshot), Result::kSuccess);
    ASSERT_EQ(second->download(&secondSnapshot), Result::kSuccess);
    expectBitsEqual(firstSnapshot, secondSnapshot);
  }
}

}  // namespace
}  // namespace apx::compute
