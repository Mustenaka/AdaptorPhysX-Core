#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/collision/collision_diagnostics.h"
#include "core/world.h"

namespace apx::compute {
namespace {

[[nodiscard]] World makeWorld() {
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

[[nodiscard]] bool near(float expected, float actual, float tolerance) {
  return std::fabs(expected - actual) <=
         tolerance + tolerance * std::max(std::fabs(expected), std::fabs(actual));
}

void expectStateNear(const World& cpu, const DistancePipelineSnapshot& gpu, float tolerance) {
  ASSERT_EQ(gpu.positions.size(), cpu.particles().size());
  ASSERT_EQ(gpu.previousPositions.size(), cpu.particles().size());
  ASSERT_EQ(gpu.velocities.size(), cpu.particles().size());
  ASSERT_EQ(gpu.inverseMasses.size(), cpu.particles().size());
  for (std::size_t index = 0; index < cpu.particles().size(); ++index) {
    const Vec3 cpuPosition = cpu.particles().positions()[index];
    const Vec3 gpuPosition = gpu.positions[index];
    const Vec3 cpuPrevious = cpu.particles().previousPositions()[index];
    const Vec3 gpuPrevious = gpu.previousPositions[index];
    const Vec3 cpuVelocity = cpu.particles().velocities()[index];
    const Vec3 gpuVelocity = gpu.velocities[index];
    if (cpu.particles().invMasses()[index] == 0.0F) {
      EXPECT_EQ(std::memcmp(&cpuPosition, &gpuPosition, sizeof(Vec3)), 0);
      EXPECT_EQ(std::memcmp(&cpuPrevious, &gpuPrevious, sizeof(Vec3)), 0);
      EXPECT_EQ(std::memcmp(&cpuVelocity, &gpuVelocity, sizeof(Vec3)), 0);
    } else {
      EXPECT_TRUE(near(cpuPosition.x, gpuPosition.x, tolerance));
      EXPECT_TRUE(near(cpuPosition.y, gpuPosition.y, tolerance));
      EXPECT_TRUE(near(cpuPosition.z, gpuPosition.z, tolerance));
      EXPECT_TRUE(near(cpuPrevious.x, gpuPrevious.x, tolerance));
      EXPECT_TRUE(near(cpuPrevious.y, gpuPrevious.y, tolerance));
      EXPECT_TRUE(near(cpuPrevious.z, gpuPrevious.z, tolerance));
      EXPECT_TRUE(near(cpuVelocity.x, gpuVelocity.x, tolerance));
      EXPECT_TRUE(near(cpuVelocity.y, gpuVelocity.y, tolerance));
      EXPECT_TRUE(near(cpuVelocity.z, gpuVelocity.z, tolerance));
    }
    EXPECT_EQ(gpu.inverseMasses[index], cpu.particles().invMasses()[index]);
  }
  EXPECT_EQ(gpu.clothParticleAIds, cpu.clothDistanceConstraints().particleAIds());
  EXPECT_EQ(gpu.clothParticleBIds, cpu.clothDistanceConstraints().particleBIds());
  EXPECT_EQ(gpu.clothActiveFlags, cpu.clothDistanceConstraints().activeFlags());
}

void expectContactsEqual(World* cpu, CudaDistancePipeline* gpu) {
  CollisionDiagnostics cpuContacts;
  CollisionDiagnostics gpuContacts;
  ASSERT_EQ(cpu->collectCollisionDiagnostics(&cpuContacts), WorldResult::kSuccess);
  ASSERT_EQ(gpu->collectCollisionDiagnostics(&gpuContacts), Result::kSuccess);
  EXPECT_EQ(gpuContacts.particlePairIds, cpuContacts.particlePairIds);
  EXPECT_EQ(gpuContacts.particleProxyIds, cpuContacts.particleProxyIds);
}

TEST(SeamSelfCollisionCpuCudaCrosscheck, TopologyContactsAndDl4FloatStateMatch) {
  World cpu = makeWorld();
  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cpu, &gpu), Result::kSuccess);
  const CutQuery cutQuery = query();
  ASSERT_GT(1.0F, cutQuery.radius + 0.5F);
  CutResult cpuCut{};
  CutResult gpuCut{};
  ASSERT_EQ(cpu.cut(cutQuery, &cpuCut), WorldResult::kSuccess);
  ASSERT_EQ(gpu->cut(cutQuery, &gpuCut), Result::kSuccess);
  EXPECT_EQ(gpuCut.cutId, cpuCut.cutId);
  EXPECT_EQ(gpuCut.cutConstraintCount, cpuCut.cutConstraintCount);
  EXPECT_EQ(gpuCut.splitParticleCount, cpuCut.splitParticleCount);
  EXPECT_EQ(gpuCut.firstSplitParticleId, cpuCut.firstSplitParticleId);
  ASSERT_EQ(cpuCut.splitParticleCount, 1U);
  expectContactsEqual(&cpu, gpu.get());

  DistancePipelineSnapshot snapshot;
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    ASSERT_EQ(cpu.step(cpu.config().fixedTimeStep), WorldResult::kSuccess);
    ASSERT_EQ(gpu->step(cpu.config().fixedTimeStep), Result::kSuccess);
    ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
    expectStateNear(cpu, snapshot, frame == 0 ? 1.0e-5F : 1.0e-4F);
    expectContactsEqual(&cpu, gpu.get());
  }
}

TEST(SelfCollisionNeighborFilterCpuCudaCrosscheck,
     BrokenFixedEdgeRestoresExactContactPairAndFlags) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 1;
  config.gravity = Vec3{};
  config.particleRadius = 0.1F;
  World cpu(config);
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{0.05F, 0.0F, 0.0F}, Vec3{}, 0.0F},
  }};
  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(cpu.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  const ClothDistanceConstraintDesc constraint{0, 1, 0.01F, 0.0F, 2.0F, ClothDirection::kWarp};
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  ASSERT_EQ(cpu.addClothDistanceConstraints(&constraint, 1, &firstConstraint),
            WorldResult::kSuccess);
  ASSERT_GT(0.05F, 0.01F * 2.0F);
  ASSERT_LT(0.05F, config.particleRadius * 2.0F);

  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cpu, &gpu), Result::kSuccess);
  expectContactsEqual(&cpu, gpu.get());
  CollisionDiagnostics before;
  ASSERT_EQ(cpu.collectCollisionDiagnostics(&before), WorldResult::kSuccess);
  ASSERT_TRUE(before.particlePairIds.empty());

  ASSERT_EQ(cpu.step(config.fixedTimeStep), WorldResult::kSuccess);
  ASSERT_EQ(gpu->step(config.fixedTimeStep), Result::kSuccess);
  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectStateNear(cpu, snapshot, 1.0e-5F);
  EXPECT_EQ(snapshot.clothActiveFlags, (std::vector<std::uint32_t>{0U}));
  expectContactsEqual(&cpu, gpu.get());

  CollisionDiagnostics after;
  ASSERT_EQ(cpu.collectCollisionDiagnostics(&after), WorldResult::kSuccess);
  EXPECT_EQ(after.particlePairIds,
            (std::vector<ParticlePairContactId>{makeParticlePairContactId(0, 1)}));
}

TEST(SelfCollisionNeighborFilterCpuCudaCrosscheck, CutEndpointRebuildHasExactContactIds) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 1;
  config.gravity = Vec3{};
  config.particleRadius = 0.1F;
  config.maximumParticleCapacity = 4;
  World cpu(config);
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{0.05F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{-0.05F, 0.0F, 0.0F}, Vec3{}, 0.0F},
  }};
  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(cpu.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  const std::array<ClothDistanceConstraintDesc, 2> constraints{{
      {0, 1, 0.05F, 0.0F, 100.0F, ClothDirection::kWarp},
      {0, 2, 0.05F, 0.0F, 100.0F, ClothDirection::kWeft},
  }};
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  ASSERT_EQ(
      cpu.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cpu, &gpu), Result::kSuccess);
  const CutQuery cutQuery = query();
  ASSERT_GT(0.05F, cutQuery.radius);
  CutResult cpuCut{};
  CutResult gpuCut{};
  ASSERT_EQ(cpu.cut(cutQuery, &cpuCut), WorldResult::kSuccess);
  ASSERT_EQ(gpu->cut(cutQuery, &gpuCut), Result::kSuccess);
  EXPECT_EQ(std::memcmp(&cpuCut, &gpuCut, sizeof(CutResult)), 0);
  expectContactsEqual(&cpu, gpu.get());

  CollisionDiagnostics contacts;
  ASSERT_EQ(cpu.collectCollisionDiagnostics(&contacts), WorldResult::kSuccess);
  EXPECT_EQ(contacts.particlePairIds, (std::vector<ParticlePairContactId>{
                                          makeParticlePairContactId(0, 1),
                                          makeParticlePairContactId(0, 3),
                                          makeParticlePairContactId(1, 2),
                                          makeParticlePairContactId(2, 3),
                                      }));
}

}  // namespace
}  // namespace apx::compute
