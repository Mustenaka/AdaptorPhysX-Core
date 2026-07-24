#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/collision/collider_proxy.h"
#include "core/world.h"

namespace apx::compute {
namespace {

[[nodiscard]] std::uint64_t appendHash(std::uint64_t hash, const void* data,
                                       std::size_t sizeBytes) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < sizeBytes; ++index) {
    hash ^= bytes[index];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

[[nodiscard]] std::uint64_t runCollisionPipeline() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 3;
  config.gravity = Vec3{0.0F, -1.0F, 0.0F};
  config.particleRadius = 0.1F;
  World world(config);

  std::array<ParticleDesc, 16> particles{};
  for (std::size_t index = 0; index < particles.size(); ++index) {
    particles[index].position = Vec3{-0.7F + 0.09F * static_cast<float>(index), 0.25F, 0.0F};
    particles[index].velocity = Vec3{};
    particles[index].invMass = index == 0 ? 0.0F : 1.0F;
  }
  ParticleId first = std::numeric_limits<ParticleId>::max();
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  const std::array<ColliderProxy, 3> proxies{{
      {ColliderProxyType::kSphere, {}, Vec4{-0.3F, 0.0F, 0.0F, 0.2F}, {}},
      {ColliderProxyType::kCapsule,
       {},
       Vec4{0.3F, -0.2F, 0.0F, 0.1F},
       Vec4{0.3F, 0.4F, 0.0F, 0.0F}},
      {ColliderProxyType::kPlane, {}, Vec4{0.0F, 1.0F, 0.0F, -0.2F}, {}},
  }};
  EXPECT_EQ(world.setColliderProxies(proxies.data(), proxies.size()), WorldResult::kSuccess);

  std::unique_ptr<CudaDistancePipeline> pipeline;
  EXPECT_EQ(CudaDistancePipeline::create(world, &pipeline), Result::kSuccess);
  if (pipeline == nullptr) {
    return 0;
  }
  CollisionDiagnostics initialDiagnostics;
  EXPECT_EQ(pipeline->collectCollisionDiagnostics(&initialDiagnostics), Result::kSuccess);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    EXPECT_EQ(pipeline->step(1.0F / 60.0F), Result::kSuccess);
  }
  EXPECT_EQ(pipeline->sync(), Result::kSuccess);

  DistancePipelineSnapshot snapshot;
  EXPECT_EQ(pipeline->download(&snapshot), Result::kSuccess);
  CollisionDiagnostics finalDiagnostics;
  EXPECT_EQ(pipeline->collectCollisionDiagnostics(&finalDiagnostics), Result::kSuccess);

  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (const Vec3& position : snapshot.positions) {
    hash = appendHash(hash, &position, sizeof(position));
  }
  for (const Vec3& velocity : snapshot.velocities) {
    hash = appendHash(hash, &velocity, sizeof(velocity));
  }
  for (ParticlePairContactId id : initialDiagnostics.particlePairIds) {
    hash = appendHash(hash, &id, sizeof(id));
  }
  for (ParticleProxyContactId id : initialDiagnostics.particleProxyIds) {
    hash = appendHash(hash, &id, sizeof(id));
  }
  for (ParticlePairContactId id : finalDiagnostics.particlePairIds) {
    hash = appendHash(hash, &id, sizeof(id));
  }
  for (ParticleProxyContactId id : finalDiagnostics.particleProxyIds) {
    hash = appendHash(hash, &id, sizeof(id));
  }
  const std::uint64_t substeps = pipeline->completedSubstepCount();
  hash = appendHash(hash, &substeps, sizeof(substeps));
  return hash;
}

TEST(CollisionCudaDeterminism, RepeatedRunsProduceBitExactStateAndContactHash) {
  EXPECT_EQ(runCollisionPipeline(), runCollisionPipeline());
}

}  // namespace
}  // namespace apx::compute
