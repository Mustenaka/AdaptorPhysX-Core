#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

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

[[nodiscard]] World makeNeighborFilterWorld(
    const std::vector<ClothDistanceConstraintDesc>& constraints) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 1;
  config.gravity = Vec3{};
  config.particleRadius = 0.1F;
  World world(config);
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{0.05F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  EXPECT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  return world;
}

[[nodiscard]] std::vector<ParticlePairContactId> contactPairs(const World& world) {
  CollisionDiagnostics contacts;
  EXPECT_EQ(world.collectCollisionDiagnostics(&contacts), WorldResult::kSuccess);
  return contacts.particlePairIds;
}

TEST(SelfCollisionNeighborFilter, ActiveClothEdgeIsExcludedWithoutMovingItsEndpoints) {
  const std::vector<ClothDistanceConstraintDesc> constraints{
      {0, 1, 0.05F, 0.0F, 2.0F, ClothDirection::kWarp},
  };
  World world = makeNeighborFilterWorld(constraints);
  ASSERT_LT(0.05F, world.config().particleRadius * 2.0F);
  EXPECT_TRUE(contactPairs(world).empty());

  const std::vector<Vec3> beforePositions = world.particles().positions();
  ASSERT_EQ(world.step(world.config().fixedTimeStep), WorldResult::kSuccess);
  ASSERT_EQ(world.particles().positions().size(), beforePositions.size());
  EXPECT_EQ(std::memcmp(world.particles().positions().data(), beforePositions.data(),
                        beforePositions.size() * sizeof(Vec3)),
            0);
}

TEST(SelfCollisionNeighborFilter, BrokenClothEdgeRestoresTheCanonicalPair) {
  const std::vector<ClothDistanceConstraintDesc> constraints{
      {0, 1, 0.01F, 0.0F, 2.0F, ClothDirection::kWarp},
  };
  World world = makeNeighborFilterWorld(constraints);
  ASSERT_GT(0.05F, 0.01F * 2.0F);
  EXPECT_TRUE(contactPairs(world).empty());

  ASSERT_EQ(world.classifyClothTearsCpu(), WorldResult::kSuccess);
  ASSERT_EQ(world.clothDistanceConstraints().activeFlags(), (std::vector<std::uint32_t>{0U}));
  EXPECT_EQ(contactPairs(world),
            (std::vector<ParticlePairContactId>{makeParticlePairContactId(0, 1)}));
}

TEST(SelfCollisionNeighborFilter, ParallelEdgesExcludeUntilEveryConstraintIsBroken) {
  const std::vector<ClothDistanceConstraintDesc> oneActive{
      {0, 1, 0.01F, 0.0F, 2.0F, ClothDirection::kWarp},
      {1, 0, 0.01F, 0.0F, 10.0F, ClothDirection::kWeft},
  };
  World partlyBroken = makeNeighborFilterWorld(oneActive);
  ASSERT_LT(0.05F, 0.01F * 10.0F);
  ASSERT_EQ(partlyBroken.classifyClothTearsCpu(), WorldResult::kSuccess);
  ASSERT_EQ(partlyBroken.clothDistanceConstraints().activeFlags(),
            (std::vector<std::uint32_t>{0U, 1U}));
  EXPECT_TRUE(contactPairs(partlyBroken).empty());

  const std::vector<ClothDistanceConstraintDesc> allBroken{
      {0, 1, 0.01F, 0.0F, 2.0F, ClothDirection::kWarp},
      {1, 0, 0.01F, 0.0F, 3.0F, ClothDirection::kWeft},
  };
  World fullyBroken = makeNeighborFilterWorld(allBroken);
  ASSERT_GT(0.05F, 0.01F * 3.0F);
  ASSERT_EQ(fullyBroken.classifyClothTearsCpu(), WorldResult::kSuccess);
  ASSERT_EQ(fullyBroken.clothDistanceConstraints().activeFlags(),
            (std::vector<std::uint32_t>{0U, 0U}));
  EXPECT_EQ(contactPairs(fullyBroken),
            (std::vector<ParticlePairContactId>{makeParticlePairContactId(0, 1)}));
}

TEST(SelfCollisionNeighborFilter, DenseOverlapStaysFiniteAndFixedParticleIsBitExact) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = Vec3{0.0F, -0.5F, 0.0F};
  config.particleRadius = 0.1F;
  World world(config);
  const std::array<ParticleDesc, 5> particles{{
      {Vec3{}, Vec3{}, 1.0F},
      {Vec3{}, Vec3{}, 1.0F},
      {Vec3{}, Vec3{}, 1.0F},
      {Vec3{}, Vec3{}, 1.0F},
      {Vec3{-0.0F, 0.0F, -0.0F}, Vec3{-0.0F, 0.0F, -0.0F}, 0.0F},
  }};
  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  const std::array<ClothDistanceConstraintDesc, 2> constraints{{
      {0, 1, 0.01F, 0.0F, 100.0F, ClothDirection::kWarp},
      {1, 2, 0.01F, 0.0F, 100.0F, ClothDirection::kWeft},
  }};
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  ASSERT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);

  const Vec3 fixedPosition = world.particles().positions()[4];
  const Vec3 fixedPrevious = world.particles().previousPositions()[4];
  const Vec3 fixedVelocity = world.particles().velocities()[4];
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    ASSERT_EQ(world.step(world.config().fixedTimeStep), WorldResult::kSuccess);
  }
  for (const Vec3& position : world.particles().positions()) {
    EXPECT_TRUE(isFinite(position));
  }
  EXPECT_EQ(std::memcmp(&world.particles().positions()[4], &fixedPosition, sizeof(Vec3)), 0);
  EXPECT_EQ(std::memcmp(&world.particles().previousPositions()[4], &fixedPrevious, sizeof(Vec3)),
            0);
  EXPECT_EQ(std::memcmp(&world.particles().velocities()[4], &fixedVelocity, sizeof(Vec3)), 0);
}

TEST(SelfCollisionNeighborFilter, CutRebuildsCanonicalEndpointRecordsBeforePublishingTopology) {
  WorldConfig config{};
  config.gravity = Vec3{};
  config.particleRadius = 0.1F;
  config.maximumParticleCapacity = 4;
  World world(config);
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{0.05F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{-0.05F, 0.0F, 0.0F}, Vec3{}, 0.0F},
  }};
  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  const std::array<ClothDistanceConstraintDesc, 2> constraints{{
      {0, 1, 0.05F, 0.0F, 100.0F, ClothDirection::kWarp},
      {0, 2, 0.05F, 0.0F, 100.0F, ClothDirection::kWeft},
  }};
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  ASSERT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  const CutQuery query = seamQuery();
  ASSERT_GT(0.05F, query.radius);
  CutResult cut{};
  ASSERT_EQ(world.cut(query, &cut), WorldResult::kSuccess);
  ASSERT_EQ(cut.splitParticleCount, 1U);
  ASSERT_EQ(cut.firstSplitParticleId, 3U);
  EXPECT_EQ(world.clothDistanceConstraints().particleAIds(), (std::vector<ParticleId>{3U, 0U}));
  EXPECT_EQ(world.clothDistanceConstraints().particleBIds(), (std::vector<ParticleId>{1U, 2U}));
  EXPECT_EQ(contactPairs(world), (std::vector<ParticlePairContactId>{
                                     makeParticlePairContactId(0, 1),
                                     makeParticlePairContactId(0, 3),
                                     makeParticlePairContactId(1, 2),
                                     makeParticlePairContactId(2, 3),
                                 }));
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
