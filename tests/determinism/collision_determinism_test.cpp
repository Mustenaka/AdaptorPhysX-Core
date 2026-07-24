#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/collision/collider_proxy.h"
#include "core/world.h"

namespace apx {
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

[[nodiscard]] std::uint64_t runCollisionScene() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = Vec3{0.0F, -9.81F, 0.0F};
  config.particleRadius = 0.2F;
  World world(config);

  std::array<ParticleDesc, 12> particles{};
  for (std::size_t index = 0; index < particles.size(); ++index) {
    particles[index].position = Vec3{-0.9F + 0.18F * static_cast<float>(index), 0.3F, 0.0F};
    particles[index].velocity = Vec3{0.0F, -0.1F, 0.0F};
    particles[index].invMass = index == 0 ? 0.0F : 1.0F;
  }
  ParticleId first = std::numeric_limits<ParticleId>::max();
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);

  const std::array<ColliderProxy, 3> proxies{{
      {ColliderProxyType::kSphere, {}, Vec4{-0.5F, 0.0F, 0.0F, 0.25F}, {}},
      {ColliderProxyType::kCapsule,
       {},
       Vec4{0.3F, -0.2F, 0.0F, 0.15F},
       Vec4{0.3F, 0.6F, 0.0F, 0.0F}},
      {ColliderProxyType::kPlane, {}, Vec4{0.0F, 2.0F, 0.0F, -0.4F}, {}},
  }};
  EXPECT_EQ(world.setColliderProxies(proxies.data(), proxies.size()), WorldResult::kSuccess);

  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    EXPECT_EQ(world.step(1.0F / 60.0F), WorldResult::kSuccess);
  }

  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (const Vec3& position : world.particles().positions()) {
    hash = appendHash(hash, &position, sizeof(position));
  }
  for (const Vec3& velocity : world.particles().velocities()) {
    hash = appendHash(hash, &velocity, sizeof(velocity));
  }
  return hash;
}

TEST(CollisionDeterminism, RepeatedCpuRunsProduceBitExactHash) {
  EXPECT_EQ(runCollisionScene(), runCollisionScene());
}

}  // namespace
}  // namespace apx
