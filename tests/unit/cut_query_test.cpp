#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "core/world.h"

namespace apx {
namespace {

[[nodiscard]] World makeSplitWorld(std::size_t maximumParticleCapacity = 6) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = {};
  config.maximumParticleCapacity = maximumParticleCapacity;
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
      {0, 1, 1.0F, 0.0F, 100.0F, ClothDirection::kWarp},
      {0, 2, 1.0F, 0.0F, 100.0F, ClothDirection::kWarp},
      {0, 3, 1.0F, 0.0F, 100.0F, ClothDirection::kWeft},
      {0, 4, 1.0F, 0.0F, 100.0F, ClothDirection::kWeft},
  }};
  ClothDistanceConstraintId firstConstraint = UINT32_MAX;
  EXPECT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  const BendConstraintDesc bend{
      0, 1, 3, 4, kNoSupportingClothConstraint, 1.0e-5F,
  };
  BendConstraintId firstBend = UINT32_MAX;
  EXPECT_EQ(world.addBendConstraints(&bend, 1, &firstBend), WorldResult::kSuccess);
  const RenderVertexBindingDesc binding{0, 1, 3, 1.0F, 1.0F, 1.0F};
  EXPECT_EQ(world.setRenderVertexBindings(&binding, 1), WorldResult::kSuccess);
  return world;
}

[[nodiscard]] CutQuery seamThroughCenter() {
  return CutQuery{
      {0.0F, -2.0F, 0.0F},
      {0.0F, 2.0F, 0.0F},
      {2.0F, 0.0F, 0.0F},
      0.0F,
  };
}

TEST(CutQuery, CutsStableBondsSplitsSharedParticleAndRebuildsSchedule) {
  World world = makeSplitWorld();
  const Vec3 sourcePosition = world.particles().positions()[0];
  const Vec3 sourcePrevious = world.particles().previousPositions()[0];
  const Vec3 sourceVelocity = world.particles().velocities()[0];
  const float sourceInverseMass = world.particles().invMasses()[0];

  CutResult result{};
  ASSERT_EQ(world.cut(seamThroughCenter(), &result), WorldResult::kSuccess);
  EXPECT_EQ(result.cutId, 0U);
  EXPECT_EQ(result.cutConstraintCount, 2U);
  EXPECT_EQ(result.splitParticleCount, 1U);
  EXPECT_EQ(result.firstSplitParticleId, 5U);
  ASSERT_EQ(world.particles().size(), 6U);
  EXPECT_EQ(world.particles().activeFlags(), (std::vector<std::uint32_t>{1, 1, 1, 1, 1, 1}));
  EXPECT_EQ(std::memcmp(&world.particles().positions()[5], &sourcePosition, sizeof(Vec3)), 0);
  EXPECT_EQ(std::memcmp(&world.particles().previousPositions()[5], &sourcePrevious, sizeof(Vec3)),
            0);
  EXPECT_EQ(std::memcmp(&world.particles().velocities()[5], &sourceVelocity, sizeof(Vec3)), 0);
  EXPECT_EQ(std::memcmp(&world.particles().invMasses()[5], &sourceInverseMass, sizeof(float)), 0);

  EXPECT_EQ(world.clothDistanceConstraints().activeFlags(),
            (std::vector<std::uint32_t>{1, 1, 0, 0}));
  EXPECT_EQ(world.clothDistanceConstraints().particleAIds(), (std::vector<ParticleId>{5, 0, 0, 0}));
  EXPECT_EQ(world.clothDistanceConstraints().particleBIds(), (std::vector<ParticleId>{1, 2, 3, 4}));
  EXPECT_EQ(world.bendConstraints().oppositeAIds()[0], 5U);
  EXPECT_EQ(world.renderVertexBindings().particleAIds()[0], 5U);

  for (const ConstraintColorGroup& group : world.clothDistanceConstraintSchedule().colorGroups()) {
    std::vector<std::uint32_t> owners(world.particles().size(), 0);
    for (const ConstraintId constraint : group) {
      const ParticleId a = world.clothDistanceConstraints().particleAIds()[constraint];
      const ParticleId b = world.clothDistanceConstraints().particleBIds()[constraint];
      EXPECT_EQ(owners[a]++, 0U);
      EXPECT_EQ(owners[b]++, 0U);
    }
  }

  CutResult repeated{};
  ASSERT_EQ(world.cut(seamThroughCenter(), &repeated), WorldResult::kSuccess);
  EXPECT_EQ(repeated.cutId, 1U);
  EXPECT_EQ(repeated.cutConstraintCount, 0U);
  EXPECT_EQ(repeated.splitParticleCount, 0U);
  EXPECT_EQ(repeated.firstSplitParticleId, UINT32_MAX);
  EXPECT_EQ(world.particles().size(), 6U);
}

TEST(CutQuery, CapacityExhaustionPreservesTopologySlotMaskAndOutput) {
  World world = makeSplitWorld(5);
  const std::vector<std::uint32_t> activeBefore = world.clothDistanceConstraints().activeFlags();
  const std::vector<ParticleId> endpointsBefore = world.clothDistanceConstraints().particleAIds();
  const std::vector<std::uint32_t> slotsBefore = world.particles().activeFlags();
  CutResult output{77U, 88U, 99U, 111U};

  EXPECT_EQ(world.cut(seamThroughCenter(), &output), WorldResult::kCapacityExceeded);
  EXPECT_EQ(output.cutId, 77U);
  EXPECT_EQ(world.particles().size(), 5U);
  EXPECT_EQ(world.particles().activeFlags(), slotsBefore);
  EXPECT_EQ(world.clothDistanceConstraints().activeFlags(), activeBefore);
  EXPECT_EQ(world.clothDistanceConstraints().particleAIds(), endpointsBefore);
}

TEST(CutQuery, InvalidAndNoHitQueriesPreserveTopologyAndOutputs) {
  World world = makeSplitWorld();
  const std::vector<std::uint32_t> activeBefore = world.clothDistanceConstraints().activeFlags();
  const std::vector<ParticleId> endpointsBefore = world.clothDistanceConstraints().particleAIds();
  CutResult output{77, 88, 99, 111};
  const std::array<CutQuery, 5> invalid{{
      {{}, {}, {1.0F, 0.0F, 0.0F}, 0.0F},
      {{0.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, {}, 0.0F},
      {{0.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, -1.0F},
      {{std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F},
       {1.0F, 0.0F, 0.0F},
       {1.0F, 0.0F, 0.0F},
       0.0F},
      {{0.0F, 0.0F, 0.0F},
       {std::numeric_limits<float>::infinity(), 0.0F, 0.0F},
       {1.0F, 0.0F, 0.0F},
       0.0F},
  }};
  for (const CutQuery& query : invalid) {
    EXPECT_EQ(world.cut(query, &output), WorldResult::kInvalidArgument);
    EXPECT_EQ(world.clothDistanceConstraints().activeFlags(), activeBefore);
    EXPECT_EQ(world.clothDistanceConstraints().particleAIds(), endpointsBefore);
    EXPECT_EQ(output.cutId, 77U);
  }
  EXPECT_EQ(world.cut(seamThroughCenter(), nullptr), WorldResult::kInvalidArgument);

  const CutQuery noHit{
      {10.0F, -2.0F, 0.0F},
      {10.0F, 2.0F, 0.0F},
      {1.0F, 0.0F, 0.0F},
      0.1F,
  };
  ASSERT_EQ(world.cut(noHit, &output), WorldResult::kSuccess);
  EXPECT_EQ(output.cutId, 0U);
  EXPECT_EQ(output.cutConstraintCount, 0U);
  EXPECT_EQ(output.splitParticleCount, 0U);
  EXPECT_EQ(world.clothDistanceConstraints().activeFlags(), activeBefore);
  EXPECT_EQ(world.clothDistanceConstraints().particleAIds(), endpointsBefore);
}

TEST(CutQuery, SplitSidesEvolveIndependentlyAfterBoundaryCommit) {
  World world = makeSplitWorld();
  CutResult result{};
  ASSERT_EQ(world.cut(seamThroughCenter(), &result), WorldResult::kSuccess);
  ASSERT_EQ(world.step(1.0F / 60.0F), WorldResult::kSuccess);
  const Vec3& negativeSide = world.particles().positions()[0];
  const Vec3& positiveSide = world.particles().positions()[5];
  EXPECT_NE(negativeSide.x, positiveSide.x);
}

TEST(CutQuery, CoincidentBondUsesPointDistanceWithoutNonFiniteArithmetic) {
  RuntimeCutState state;
  state.positions = {{0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F}};
  state.previousPositions = state.positions;
  state.velocities.resize(2);
  state.inverseMasses = {1.0F, 1.0F};
  state.particleActiveFlags = {1, 1};
  state.clothParticleAIds = {0};
  state.clothParticleBIds = {1};
  state.clothActiveFlags = {1};
  state.splitFlags = {0, 0};
  state.initialParticleCount = 2;
  state.maximumParticleCount = 2;
  CutResult result{};
  EXPECT_EQ(applyCutQuery(seamThroughCenter(), 7, &state, &result), CutApplyResult::kSuccess);
  EXPECT_EQ(result.cutId, 7U);
  EXPECT_EQ(result.cutConstraintCount, 1U);
  EXPECT_EQ(state.clothActiveFlags[0], 0U);
}

}  // namespace
}  // namespace apx
