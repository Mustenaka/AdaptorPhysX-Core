#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

constexpr float kMustBreakMargin = 1.21F;
constexpr float kMustNotBreakMargin = 0.81F;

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

[[nodiscard]] float squaredDistance(Vec3 left, Vec3 right) {
  const Vec3 delta{left.x - right.x, left.y - right.y, left.z - right.z};
  return delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
}

void expectScalarWithin(float actual, float expected, float tolerance) {
  const float scale = std::max(std::abs(actual), std::abs(expected));
  EXPECT_LE(std::abs(actual - expected), tolerance + tolerance * scale);
}

void expectMatches(const DistancePipelineSnapshot& gpu, const World& cpu, float tolerance) {
  ASSERT_EQ(gpu.positions.size(), cpu.particles().size());
  for (std::size_t index = 0; index < gpu.positions.size(); ++index) {
    expectScalarWithin(gpu.positions[index].x, cpu.particles().positions()[index].x, tolerance);
    expectScalarWithin(gpu.positions[index].y, cpu.particles().positions()[index].y, tolerance);
    expectScalarWithin(gpu.positions[index].z, cpu.particles().positions()[index].z, tolerance);
    expectScalarWithin(gpu.previousPositions[index].x, cpu.particles().previousPositions()[index].x,
                       tolerance);
    expectScalarWithin(gpu.previousPositions[index].y, cpu.particles().previousPositions()[index].y,
                       tolerance);
    expectScalarWithin(gpu.previousPositions[index].z, cpu.particles().previousPositions()[index].z,
                       tolerance);
    expectScalarWithin(gpu.velocities[index].x, cpu.particles().velocities()[index].x, tolerance);
    expectScalarWithin(gpu.velocities[index].y, cpu.particles().velocities()[index].y, tolerance);
    expectScalarWithin(gpu.velocities[index].z, cpu.particles().velocities()[index].z, tolerance);
  }
  EXPECT_EQ(gpu.clothParticleAIds, cpu.clothDistanceConstraints().particleAIds());
  EXPECT_EQ(gpu.clothParticleBIds, cpu.clothDistanceConstraints().particleBIds());
  EXPECT_EQ(gpu.clothDirections, cpu.clothDistanceConstraints().directions());
  EXPECT_EQ(gpu.clothActiveFlags, cpu.clothDistanceConstraints().activeFlags());
  ASSERT_EQ(gpu.clothLambdas.size(), cpu.clothDistanceConstraints().lambdas().size());
  for (std::size_t index = 0; index < gpu.clothLambdas.size(); ++index) {
    expectScalarWithin(gpu.clothLambdas[index], cpu.clothDistanceConstraints().lambdas()[index],
                       tolerance);
  }
}

[[nodiscard]] Vec3 predictedIntegratedPosition(const World& world, ParticleId particleId) {
  const Vec3 position = world.particles().positions()[particleId];
  const Vec3 velocity = world.particles().velocities()[particleId];
  return {position.x + velocity.x * world.config().fixedTimeStep,
          position.y + velocity.y * world.config().fixedTimeStep,
          position.z + velocity.z * world.config().fixedTimeStep};
}

TEST(TearCpuCudaCrosscheck, PropagatesFromLiteralNotchWithExactDiscreteState) {
  World cpu = makePropagationWorld();
  World cudaSource = makePropagationWorld();
  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cudaSource, &gpu), Result::kSuccess);

  const Vec3 frameOnePosition = predictedIntegratedPosition(cpu, 1);
  const float frameOneNotchSquared =
      squaredDistance(cpu.particles().positions()[0], frameOnePosition);
  const float frameOneNeighborSquared =
      squaredDistance(frameOnePosition, cpu.particles().positions()[2]);
  const auto& breakSquared = cpu.clothDistanceConstraints().breakLengthSquared();
  ASSERT_GE(frameOneNotchSquared, kMustBreakMargin * breakSquared[0]);
  ASSERT_LE(frameOneNeighborSquared, kMustNotBreakMargin * breakSquared[1]);

  ASSERT_EQ(cpu.step(1.0F), WorldResult::kSuccess);
  ASSERT_EQ(gpu->step(1.0F), Result::kSuccess);
  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  EXPECT_EQ(cpu.brokenClothDistanceConstraintIds(), std::vector<ClothDistanceConstraintId>({0}));
  EXPECT_EQ(snapshot.clothActiveFlags, std::vector<std::uint32_t>({0, 1}));
  expectMatches(snapshot, cpu, 1.0e-5F);

  const Vec3 frameTwoPosition = predictedIntegratedPosition(cpu, 1);
  const float frameTwoNeighborSquared =
      squaredDistance(frameTwoPosition, cpu.particles().positions()[2]);
  ASSERT_GE(frameTwoNeighborSquared, kMustBreakMargin * breakSquared[1]);

  ASSERT_EQ(cpu.step(1.0F), WorldResult::kSuccess);
  ASSERT_EQ(gpu->step(1.0F), Result::kSuccess);
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  EXPECT_EQ(cpu.brokenClothDistanceConstraintIds(), std::vector<ClothDistanceConstraintId>({0, 1}));
  EXPECT_EQ(snapshot.clothActiveFlags, std::vector<std::uint32_t>({0, 0}));
  expectMatches(snapshot, cpu, 1.0e-4F);

  for (std::uint32_t frame = 2; frame < 60; ++frame) {
    ASSERT_EQ(cpu.step(1.0F), WorldResult::kSuccess);
    ASSERT_EQ(gpu->step(1.0F), Result::kSuccess);
  }
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  EXPECT_EQ(cpu.brokenClothDistanceConstraintIds(), std::vector<ClothDistanceConstraintId>({0, 1}));
  EXPECT_EQ(snapshot.clothActiveFlags, std::vector<std::uint32_t>({0, 0}));
  expectMatches(snapshot, cpu, 1.0e-4F);
}

}  // namespace
}  // namespace apx::compute
