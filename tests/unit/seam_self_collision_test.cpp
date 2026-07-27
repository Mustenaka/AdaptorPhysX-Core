#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "core/collision/collision_diagnostics.h"
#include "core/world.h"

namespace apx {
namespace {

[[nodiscard]] World makeSeamWorld(float particleRadius) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = Vec3{};
  config.particleRadius = particleRadius;
  config.maximumParticleCapacity = 4;
  World world(config);
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{-1.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
  }};
  ParticleId first = std::numeric_limits<ParticleId>::max();
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  EXPECT_EQ(first, 0U);
  const std::array<ClothDistanceConstraintDesc, 2> constraints{{
      {0, 1, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
      {0, 2, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
  }};
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  EXPECT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  EXPECT_EQ(firstConstraint, 0U);
  return world;
}

[[nodiscard]] CutQuery seamQuery() {
  return CutQuery{
      Vec3{0.0F, -0.5F, 0.0F},
      Vec3{0.0F, 0.5F, 0.0F},
      Vec3{1.0F, 0.0F, 0.0F},
      0.01F,
  };
}

[[nodiscard]] float distance(Vec3 a, Vec3 b) {
  const float dx = a.x - b.x;
  const float dy = a.y - b.y;
  const float dz = a.z - b.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

TEST(SeamSelfCollision, RuntimeSplitEntersCanonicalCollisionAndSeparates) {
  World world = makeSeamWorld(0.1F);
  const CutQuery query = seamQuery();
  ASSERT_GT(1.0F, query.radius + 0.5F);

  CutResult cut{};
  ASSERT_EQ(world.cut(query, &cut), WorldResult::kSuccess);
  EXPECT_EQ(cut.cutId, 0U);
  EXPECT_EQ(cut.cutConstraintCount, 0U);
  EXPECT_EQ(cut.splitParticleCount, 1U);
  EXPECT_EQ(cut.firstSplitParticleId, 3U);
  ASSERT_EQ(world.particles().size(), 4U);

  CollisionDiagnostics contacts;
  ASSERT_EQ(world.collectCollisionDiagnostics(&contacts), WorldResult::kSuccess);
  EXPECT_EQ(contacts.particlePairIds,
            (std::vector<ParticlePairContactId>{makeParticlePairContactId(0, 3)}));
  EXPECT_TRUE(contacts.particleProxyIds.empty());

  ASSERT_EQ(world.step(world.config().fixedTimeStep), WorldResult::kSuccess);
  EXPECT_GT(distance(world.particles().positions()[0], world.particles().positions()[3]), 0.15F);
  for (std::uint32_t frame = 1; frame < 60; ++frame) {
    ASSERT_EQ(world.step(world.config().fixedTimeStep), WorldResult::kSuccess);
  }
  for (const Vec3& position : world.particles().positions()) {
    EXPECT_TRUE(isFinite(position));
  }
  EXPECT_GT(distance(world.particles().positions()[0], world.particles().positions()[3]), 0.15F);
}

TEST(SeamSelfCollision, CollisionDisabledSplitDoesNotRequireScratchStorage) {
  World world = makeSeamWorld(0.0F);
  CutResult cut{};
  ASSERT_EQ(world.cut(seamQuery(), &cut), WorldResult::kSuccess);
  EXPECT_EQ(cut.splitParticleCount, 1U);
  EXPECT_EQ(world.particles().size(), 4U);
  EXPECT_EQ(world.step(world.config().fixedTimeStep), WorldResult::kSuccess);
}

TEST(SeamSelfCollision, InvalidQueryPreservesWorldAndDoesNotPoisonLaterSplit) {
  World world = makeSeamWorld(0.1F);
  CutQuery invalid = seamQuery();
  invalid.radius = std::numeric_limits<float>::quiet_NaN();
  CutResult output{77U, 88U, 99U, 111U};
  EXPECT_EQ(world.cut(invalid, &output), WorldResult::kInvalidArgument);
  EXPECT_EQ(output.cutId, 77U);
  EXPECT_EQ(world.particles().size(), 3U);

  ASSERT_EQ(world.cut(seamQuery(), &output), WorldResult::kSuccess);
  EXPECT_EQ(output.splitParticleCount, 1U);
  EXPECT_EQ(world.step(world.config().fixedTimeStep), WorldResult::kSuccess);
}

}  // namespace
}  // namespace apx
