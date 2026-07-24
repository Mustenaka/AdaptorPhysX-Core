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
#include "core/collision/collider_proxy.h"
#include "core/collision/collision_diagnostics.h"
#include "core/world.h"

namespace apx::compute {
namespace {

[[nodiscard]] WorldConfig collisionConfig() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 2;
  config.gravity = Vec3{};
  config.particleRadius = 0.1F;
  return config;
}

[[nodiscard]] ColliderProxy sphere(Vec3 center, float radius) {
  ColliderProxy proxy{};
  proxy.type = ColliderProxyType::kSphere;
  proxy.data0 = Vec4{center.x, center.y, center.z, radius};
  return proxy;
}

[[nodiscard]] ColliderProxy capsule(Vec3 pointA, Vec3 pointB, float radius) {
  ColliderProxy proxy{};
  proxy.type = ColliderProxyType::kCapsule;
  proxy.data0 = Vec4{pointA.x, pointA.y, pointA.z, radius};
  proxy.data1 = Vec4{pointB.x, pointB.y, pointB.z, 0.0F};
  return proxy;
}

[[nodiscard]] ColliderProxy plane(Vec3 normal, float offset) {
  ColliderProxy proxy{};
  proxy.type = ColliderProxyType::kPlane;
  proxy.data0 = Vec4{normal.x, normal.y, normal.z, offset};
  return proxy;
}

void populateSolverScene(World* world) {
  const float negativeZero = -0.0F;
  const std::array<ParticleDesc, 6> particles{{
      {Vec3{-3.0F, -1.05F, negativeZero}, Vec3{}, 0.0F},
      {Vec3{-0.05F, 1.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{0.05F, 1.0F, 0.0F}, Vec3{}, 2.0F},
      {Vec3{2.0F, 1.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{4.0F, 1.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{6.0F, -1.05F, 0.0F}, Vec3{}, 1.0F},
  }};
  ParticleId first = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world->addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  const DistanceConstraintDesc constraint{1, 2, 0.05F, 0.0F};
  DistanceConstraintId firstConstraint = std::numeric_limits<DistanceConstraintId>::max();
  ASSERT_EQ(world->addDistanceConstraints(&constraint, 1, &firstConstraint), WorldResult::kSuccess);
  const std::array<ColliderProxy, 3> proxies{{
      sphere(Vec3{2.0F, 1.0F, 0.0F}, 0.2F),
      capsule(Vec3{4.0F, 0.5F, 0.0F}, Vec3{4.0F, 1.5F, 0.0F}, 0.1F),
      plane(Vec3{0.0F, 1.0F, 0.0F}, -1.0F),
  }};
  ASSERT_EQ(world->setColliderProxies(proxies.data(), proxies.size()), WorldResult::kSuccess);
}

[[nodiscard]] bool withinTolerance(float expected, float actual, float tolerance) {
  return std::fabs(expected - actual) <=
         tolerance + tolerance * std::max(std::fabs(expected), std::fabs(actual));
}

void expectSnapshotNear(const World& cpu, const DistancePipelineSnapshot& gpu, float tolerance) {
  ASSERT_EQ(gpu.positions.size(), cpu.particles().size());
  ASSERT_EQ(gpu.velocities.size(), cpu.particles().size());
  for (std::size_t index = 0; index < cpu.particles().size(); ++index) {
    const Vec3 expectedPosition = cpu.particles().positions()[index];
    const Vec3 actualPosition = gpu.positions[index];
    const Vec3 expectedVelocity = cpu.particles().velocities()[index];
    const Vec3 actualVelocity = gpu.velocities[index];
    if (cpu.particles().invMasses()[index] == 0.0F) {
      EXPECT_EQ(std::memcmp(&expectedPosition, &actualPosition, sizeof(Vec3)), 0);
      EXPECT_EQ(std::memcmp(&expectedVelocity, &actualVelocity, sizeof(Vec3)), 0);
    } else {
      EXPECT_TRUE(withinTolerance(expectedPosition.x, actualPosition.x, tolerance));
      EXPECT_TRUE(withinTolerance(expectedPosition.y, actualPosition.y, tolerance));
      EXPECT_TRUE(withinTolerance(expectedPosition.z, actualPosition.z, tolerance));
      EXPECT_TRUE(withinTolerance(expectedVelocity.x, actualVelocity.x, tolerance));
      EXPECT_TRUE(withinTolerance(expectedVelocity.y, actualVelocity.y, tolerance));
      EXPECT_TRUE(withinTolerance(expectedVelocity.z, actualVelocity.z, tolerance));
    }
  }
}

TEST(CollisionCpuCudaCrosscheck, ContactCountsAndEncodedIdsMatchExactlyIncludingFixed) {
  World cpu(collisionConfig());
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{0.05F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{0.2F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  ParticleId first = 0;
  ASSERT_EQ(cpu.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  const std::array<ColliderProxy, 2> proxies{{
      sphere(Vec3{}, 0.05F),
      plane(Vec3{0.0F, 1.0F, 0.0F}, 0.0F),
  }};
  ASSERT_EQ(cpu.setColliderProxies(proxies.data(), proxies.size()), WorldResult::kSuccess);

  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cpu, &gpu), Result::kSuccess);
  CollisionDiagnostics cpuDiagnostics;
  CollisionDiagnostics gpuDiagnostics;
  ASSERT_EQ(cpu.collectCollisionDiagnostics(&cpuDiagnostics), WorldResult::kSuccess);
  ASSERT_EQ(gpu->collectCollisionDiagnostics(&gpuDiagnostics), Result::kSuccess);
  EXPECT_EQ(gpuDiagnostics.particlePairIds.size(), cpuDiagnostics.particlePairIds.size());
  EXPECT_EQ(gpuDiagnostics.particleProxyIds.size(), cpuDiagnostics.particleProxyIds.size());
  EXPECT_EQ(gpuDiagnostics.particlePairIds, cpuDiagnostics.particlePairIds);
  EXPECT_EQ(gpuDiagnostics.particleProxyIds, cpuDiagnostics.particleProxyIds);
}

TEST(CollisionCpuCudaCrosscheck, MatchesStepOneAndSixtyFramesWithinDl4Tolerance) {
  World cpu(collisionConfig());
  populateSolverScene(&cpu);
  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cpu, &gpu), Result::kSuccess);

  ASSERT_EQ(cpu.step(cpu.config().fixedTimeStep), WorldResult::kSuccess);
  ASSERT_EQ(gpu->step(cpu.config().fixedTimeStep), Result::kSuccess);
  ASSERT_EQ(gpu->sync(), Result::kSuccess);
  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectSnapshotNear(cpu, snapshot, 1.0e-5F);

  CollisionDiagnostics cpuDiagnostics;
  CollisionDiagnostics gpuDiagnostics;
  ASSERT_EQ(cpu.collectCollisionDiagnostics(&cpuDiagnostics), WorldResult::kSuccess);
  ASSERT_EQ(gpu->collectCollisionDiagnostics(&gpuDiagnostics), Result::kSuccess);
  EXPECT_NE(std::find(cpuDiagnostics.particleProxyIds.begin(),
                      cpuDiagnostics.particleProxyIds.end(), makeParticleProxyContactId(0, 2)),
            cpuDiagnostics.particleProxyIds.end());
  EXPECT_EQ(gpuDiagnostics.particlePairIds, cpuDiagnostics.particlePairIds);
  EXPECT_EQ(gpuDiagnostics.particleProxyIds, cpuDiagnostics.particleProxyIds);

  for (std::uint32_t frame = 1; frame < 60; ++frame) {
    ASSERT_EQ(cpu.step(cpu.config().fixedTimeStep), WorldResult::kSuccess);
    ASSERT_EQ(gpu->step(cpu.config().fixedTimeStep), Result::kSuccess);
  }
  ASSERT_EQ(gpu->sync(), Result::kSuccess);
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectSnapshotNear(cpu, snapshot, 1.0e-4F);
  ASSERT_EQ(cpu.collectCollisionDiagnostics(&cpuDiagnostics), WorldResult::kSuccess);
  ASSERT_EQ(gpu->collectCollisionDiagnostics(&gpuDiagnostics), Result::kSuccess);
  EXPECT_EQ(gpuDiagnostics.particlePairIds, cpuDiagnostics.particlePairIds);
  EXPECT_EQ(gpuDiagnostics.particleProxyIds, cpuDiagnostics.particleProxyIds);
}

}  // namespace
}  // namespace apx::compute
