#include <gtest/gtest.h>

#include <array>

#include "core/collision/collider_proxy.h"
#include "core/constraints/distance_constraint.h"
#include "core/world.h"

namespace apx {
namespace {

TEST(PhaseOneLegacyCollisionRegression, CpuFallingPairRemainsNumericallyValid) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = Vec3{0.0F, -9.81F, 0.0F};
  config.initialParticleCapacity = 2;
  config.particleRadius = 0.1F;
  World world(config);

  const std::array<ParticleDesc, 2> particles{{
      {Vec3{-0.5F, 2.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{0.5F, 2.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  ParticleId firstParticle = 0;
  ASSERT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);

  const DistanceConstraintDesc constraint{0, 1, 1.0F, 0.0F};
  DistanceConstraintId firstConstraint = 0;
  ASSERT_EQ(world.addDistanceConstraints(&constraint, 1, &firstConstraint), WorldResult::kSuccess);

  ColliderProxy plane{};
  plane.type = ColliderProxyType::kPlane;
  plane.data0 = Vec4{0.0F, 1.0F, 0.0F, 0.0F};
  ASSERT_EQ(world.setColliderProxies(&plane, 1), WorldResult::kSuccess);

  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    ASSERT_EQ(world.step(1.0F / 60.0F), WorldResult::kSuccess) << "frame " << frame;
  }
}

}  // namespace
}  // namespace apx
