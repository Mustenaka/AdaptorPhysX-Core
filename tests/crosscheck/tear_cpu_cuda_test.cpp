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
constexpr std::uint32_t kNotchConstraintId = 0;
constexpr std::uint32_t kNeighborConstraintId = 1;
constexpr std::uint64_t kNotchBrokenSubstep = 1;
constexpr std::uint64_t kNeighborBrokenSubstep = 2;
constexpr std::uint64_t kNeverBrokenSubstep = UINT64_MAX;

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
  std::vector<std::uint64_t> cpuFirstBrokenSubsteps(2, kNeverBrokenSubstep);
  std::vector<std::uint64_t> gpuFirstBrokenSubsteps(2, kNeverBrokenSubstep);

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
  const std::vector<ClothDistanceConstraintId> expectedFirstFrameBrokenIds{kNotchConstraintId};
  const std::vector<ClothDistanceConstraintId> cpuFirstFrameBrokenIds =
      cpu.brokenClothDistanceConstraintIds();
  EXPECT_EQ(cpuFirstFrameBrokenIds, expectedFirstFrameBrokenIds);
  EXPECT_EQ(cpu.brokenClothDistanceConstraintIds(), expectedFirstFrameBrokenIds);
  EXPECT_EQ(snapshot.clothActiveFlags, std::vector<std::uint32_t>({0, 1}));
  const std::vector<std::uint32_t> gpuFirstFrameBrokenIds =
      brokenIdsFromActiveFlags(snapshot.clothActiveFlags);
  EXPECT_EQ(gpuFirstFrameBrokenIds, expectedFirstFrameBrokenIds);
  EXPECT_EQ(cpu.completedSubstepCount(), kNotchBrokenSubstep);
  EXPECT_EQ(gpu->completedSubstepCount(), kNotchBrokenSubstep);
  recordFirstBrokenSubsteps(cpuFirstFrameBrokenIds, cpu.completedSubstepCount(),
                            &cpuFirstBrokenSubsteps);
  recordFirstBrokenSubsteps(gpuFirstFrameBrokenIds, gpu->completedSubstepCount(),
                            &gpuFirstBrokenSubsteps);
  const std::vector<std::uint64_t> expectedFirstFrameSubsteps{kNotchBrokenSubstep,
                                                              kNeverBrokenSubstep};
  EXPECT_EQ(cpuFirstBrokenSubsteps, expectedFirstFrameSubsteps);
  EXPECT_EQ(gpuFirstBrokenSubsteps, expectedFirstFrameSubsteps);
  expectMatches(snapshot, cpu, 1.0e-5F);

  const Vec3 frameTwoPosition = predictedIntegratedPosition(cpu, 1);
  const float frameTwoNeighborSquared =
      squaredDistance(frameTwoPosition, cpu.particles().positions()[2]);
  ASSERT_GE(frameTwoNeighborSquared, kMustBreakMargin * breakSquared[1]);

  ASSERT_EQ(cpu.step(1.0F), WorldResult::kSuccess);
  ASSERT_EQ(gpu->step(1.0F), Result::kSuccess);
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  const std::vector<ClothDistanceConstraintId> expectedCumulativeBrokenIds{kNotchConstraintId,
                                                                           kNeighborConstraintId};
  const std::vector<ClothDistanceConstraintId> cpuCumulativeBrokenIds =
      cpu.brokenClothDistanceConstraintIds();
  EXPECT_EQ(cpuCumulativeBrokenIds, expectedCumulativeBrokenIds);
  EXPECT_EQ(cpu.brokenClothDistanceConstraintIds(), expectedCumulativeBrokenIds);
  EXPECT_EQ(snapshot.clothActiveFlags, std::vector<std::uint32_t>({0, 0}));
  const std::vector<std::uint32_t> gpuCumulativeBrokenIds =
      brokenIdsFromActiveFlags(snapshot.clothActiveFlags);
  EXPECT_EQ(gpuCumulativeBrokenIds, expectedCumulativeBrokenIds);
  EXPECT_EQ(cpu.completedSubstepCount(), kNeighborBrokenSubstep);
  EXPECT_EQ(gpu->completedSubstepCount(), kNeighborBrokenSubstep);
  recordFirstBrokenSubsteps(cpuCumulativeBrokenIds, cpu.completedSubstepCount(),
                            &cpuFirstBrokenSubsteps);
  recordFirstBrokenSubsteps(gpuCumulativeBrokenIds, gpu->completedSubstepCount(),
                            &gpuFirstBrokenSubsteps);
  const std::vector<std::uint64_t> expectedFirstBrokenSubsteps{kNotchBrokenSubstep,
                                                               kNeighborBrokenSubstep};
  EXPECT_EQ(cpuFirstBrokenSubsteps, expectedFirstBrokenSubsteps);
  EXPECT_EQ(gpuFirstBrokenSubsteps, expectedFirstBrokenSubsteps);
  EXPECT_EQ(cpuFirstBrokenSubsteps, gpuFirstBrokenSubsteps);
  expectMatches(snapshot, cpu, 1.0e-4F);

  for (std::uint32_t frame = 2; frame < 60; ++frame) {
    ASSERT_EQ(cpu.step(1.0F), WorldResult::kSuccess);
    ASSERT_EQ(gpu->step(1.0F), Result::kSuccess);
    ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
    EXPECT_EQ(cpu.brokenClothDistanceConstraintIds(), expectedCumulativeBrokenIds);
    EXPECT_EQ(cpu.brokenClothDistanceConstraintIds(), expectedCumulativeBrokenIds);
    EXPECT_EQ(brokenIdsFromActiveFlags(snapshot.clothActiveFlags), expectedCumulativeBrokenIds);
    recordFirstBrokenSubsteps(expectedCumulativeBrokenIds, cpu.completedSubstepCount(),
                              &cpuFirstBrokenSubsteps);
    recordFirstBrokenSubsteps(brokenIdsFromActiveFlags(snapshot.clothActiveFlags),
                              gpu->completedSubstepCount(), &gpuFirstBrokenSubsteps);
    EXPECT_EQ(cpuFirstBrokenSubsteps, expectedFirstBrokenSubsteps);
    EXPECT_EQ(gpuFirstBrokenSubsteps, expectedFirstBrokenSubsteps);
    EXPECT_EQ(cpuFirstBrokenSubsteps, gpuFirstBrokenSubsteps);
    expectMatches(snapshot, cpu, 1.0e-4F);
  }
}

}  // namespace
}  // namespace apx::compute
