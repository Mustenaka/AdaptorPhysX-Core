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

[[nodiscard]] World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = {0.0F, -0.25F, 0.0F};
  config.maximumParticleCapacity = 6;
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
  constexpr float kRadius = 0.1F;
  constexpr float kRadiusSquared = kRadius * kRadius;
  constexpr float kHitDistanceSquared = 0.0F;
  constexpr float kMissDistanceSquared = 1.0F;
  static_assert(kHitDistanceSquared <= kRadiusSquared - 0.005F);
  static_assert(kMissDistanceSquared >= kRadiusSquared + 0.5F);
  return CutQuery{
      {0.0F, -2.0F, 0.0F},
      {0.0F, 2.0F, 0.0F},
      {2.0F, 0.0F, 0.0F},
      kRadius,
  };
}

void expectScalarWithin(float actual, float expected, float tolerance) {
  const float scale = std::max(std::abs(actual), std::abs(expected));
  EXPECT_LE(std::abs(actual - expected), tolerance + tolerance * scale);
}

void expectStateMatches(const DistancePipelineSnapshot& gpu, const World& cpu, float tolerance) {
  ASSERT_EQ(gpu.positions.size(), cpu.particles().positions().size());
  ASSERT_EQ(gpu.previousPositions.size(), cpu.particles().previousPositions().size());
  ASSERT_EQ(gpu.velocities.size(), cpu.particles().velocities().size());
  EXPECT_EQ(gpu.inverseMasses, cpu.particles().invMasses());
  EXPECT_EQ(gpu.particleActiveFlags, cpu.particles().activeFlags());
  EXPECT_EQ(gpu.clothParticleAIds, cpu.clothDistanceConstraints().particleAIds());
  EXPECT_EQ(gpu.clothParticleBIds, cpu.clothDistanceConstraints().particleBIds());
  EXPECT_EQ(gpu.clothActiveFlags, cpu.clothDistanceConstraints().activeFlags());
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

  std::vector<std::uint32_t> cpuOrder;
  for (const ConstraintColorGroup& group : cpu.clothDistanceConstraintSchedule().colorGroups()) {
    cpuOrder.insert(cpuOrder.end(), group.begin(), group.end());
  }
  EXPECT_EQ(gpu.clothConstraintOrder, cpuOrder);
}

TEST(CutQueryCpuCudaCrosscheck, MatchesCutTopologyStepOneAndSixtyFrames) {
  World cpu = makeWorld();
  World cudaSource = makeWorld();
  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cudaSource, &gpu), Result::kSuccess);

  CutResult cpuCut{};
  CutResult cudaCut{};
  ASSERT_EQ(cpu.cut(cutQuery(), &cpuCut), WorldResult::kSuccess);
  ASSERT_EQ(gpu->cut(cutQuery(), &cudaCut), Result::kSuccess);
  EXPECT_EQ(cudaCut.cutId, cpuCut.cutId);
  EXPECT_EQ(cudaCut.cutConstraintCount, cpuCut.cutConstraintCount);
  EXPECT_EQ(cudaCut.splitParticleCount, cpuCut.splitParticleCount);
  EXPECT_EQ(cudaCut.firstSplitParticleId, cpuCut.firstSplitParticleId);
  EXPECT_EQ(cpuCut.cutConstraintCount, 2U);
  EXPECT_EQ(cpuCut.splitParticleCount, 1U);
  EXPECT_EQ(gpu->lastCutDetails().deactivatedConstraintIds,
            cpu.lastCutDetails().deactivatedConstraintIds);
  EXPECT_EQ(gpu->lastCutDetails().affectedParticleIds, cpu.lastCutDetails().affectedParticleIds);
  EXPECT_EQ(gpu->lastCutDetails().activatedParticleIds, cpu.lastCutDetails().activatedParticleIds);

  ASSERT_EQ(cpu.step(1.0F / 120.0F), WorldResult::kSuccess);
  ASSERT_EQ(gpu->step(1.0F / 120.0F), Result::kSuccess);
  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectStateMatches(snapshot, cpu, 1.0e-5F);

  for (std::uint32_t frame = 1; frame < 60; ++frame) {
    ASSERT_EQ(cpu.step(1.0F / 120.0F), WorldResult::kSuccess);
    ASSERT_EQ(gpu->step(1.0F / 120.0F), Result::kSuccess);
  }
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectStateMatches(snapshot, cpu, 1.0e-4F);
}

}  // namespace
}  // namespace apx::compute
