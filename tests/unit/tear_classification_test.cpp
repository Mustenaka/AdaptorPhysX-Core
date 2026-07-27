#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/constraints/bend_constraint.h"
#include "core/constraints/cloth_constraint.h"
#include "core/world.h"

namespace apx {
namespace {

[[nodiscard]] std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

[[nodiscard]] World makeWorld(std::uint32_t iterations = 1) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F;
  config.solverIterations = iterations;
  config.gravity = Vec3{};
  return World(config);
}

void addParticles(World* world, const ParticleDesc* particles, std::size_t count) {
  ParticleId first = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world->addParticles(particles, count, &first), WorldResult::kSuccess);
  ASSERT_EQ(first, 0U);
}

TEST(TearClassification, EqualityBreaksAndQueryIsStableNonConsuming) {
  World world = makeWorld();
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{2.5F, 0.0F, 0.0F}, Vec3{}, 0.0F},
  }};
  addParticles(&world, particles.data(), particles.size());

  const ClothDistanceConstraintDesc constraint{0, 1, 2.0F, 0.0F, 1.25F, ClothDirection::kWarp};
  ClothDistanceConstraintId first = UINT32_MAX;
  ASSERT_EQ(world.addClothDistanceConstraints(&constraint, 1, &first), WorldResult::kSuccess);
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);

  EXPECT_EQ(world.completedSubstepCount(), 1U);
  EXPECT_EQ(world.clothDistanceConstraints().activeFlags(), std::vector<std::uint32_t>({0}));
  EXPECT_EQ(world.brokenClothDistanceConstraintIds(), std::vector<ClothDistanceConstraintId>({0}));
  EXPECT_EQ(world.brokenClothDistanceConstraintIds(), std::vector<ClothDistanceConstraintId>({0}));
  EXPECT_EQ(floatBits(world.clothDistanceConstraints().lambdas()[0]), floatBits(0.0F));

  const auto orderBefore = world.clothDistanceConstraintSchedule().colorGroups();
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_EQ(world.clothDistanceConstraintSchedule().colorGroups(), orderBefore);
  EXPECT_EQ(world.brokenClothDistanceConstraintIds(), std::vector<ClothDistanceConstraintId>({0}));
}

TEST(TearClassification, BelowThresholdAndExtremeCompressionRemainActive) {
  {
    World world = makeWorld();
    const std::array<ParticleDesc, 2> particles{{
        {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
        {Vec3{2.49F, 0.0F, 0.0F}, Vec3{}, 0.0F},
    }};
    addParticles(&world, particles.data(), particles.size());
    const ClothDistanceConstraintDesc constraint{0, 1, 2.0F, 0.0F, 1.25F, ClothDirection::kWeft};
    ClothDistanceConstraintId first = UINT32_MAX;
    ASSERT_EQ(world.addClothDistanceConstraints(&constraint, 1, &first), WorldResult::kSuccess);
    ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
    EXPECT_EQ(world.clothDistanceConstraints().activeFlags()[0], 1U);
  }

  {
    World world = makeWorld();
    const std::array<ParticleDesc, 2> particles{{
        {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
        {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
    }};
    addParticles(&world, particles.data(), particles.size());
    const ClothDistanceConstraintDesc constraint{0, 1, 2.0F, 0.0F, 1.25F, ClothDirection::kShear};
    ClothDistanceConstraintId first = UINT32_MAX;
    ASSERT_EQ(world.addClothDistanceConstraints(&constraint, 1, &first), WorldResult::kSuccess);
    ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
    EXPECT_TRUE(world.isNumericallyValid());
    EXPECT_EQ(world.clothDistanceConstraints().activeFlags()[0], 1U);
  }
}

TEST(TearClassification, BrokenSupportingEdgeDisablesBendInTheSameSubstep) {
  World world = makeWorld(2);
  const std::array<ParticleDesc, 4> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{1.5F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{0.0F, 1.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{0.0F, 0.0F, 1.0F}, Vec3{0.0F, 0.0F, 0.25F}, 1.0F},
  }};
  addParticles(&world, particles.data(), particles.size());

  const ClothDistanceConstraintDesc cloth{0, 1, 1.0F, 0.0F, 1.5F, ClothDirection::kWarp};
  ClothDistanceConstraintId firstCloth = UINT32_MAX;
  ASSERT_EQ(world.addClothDistanceConstraints(&cloth, 1, &firstCloth), WorldResult::kSuccess);
  const BendConstraintDesc bend{2, 3, 0, 1, firstCloth, 0.0F};
  BendConstraintId firstBend = UINT32_MAX;
  ASSERT_EQ(world.addBendConstraints(&bend, 1, &firstBend), WorldResult::kSuccess);

  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_EQ(world.clothDistanceConstraints().activeFlags()[0], 0U);
  EXPECT_EQ(floatBits(world.bendConstraints().lambdas()[0]), floatBits(0.0F));
  EXPECT_FLOAT_EQ(world.particles().positions()[3].z, 1.25F);
}

TEST(TearClassification, FiniteCoordinatesWhoseSquaredDistanceOverflowsPoisonWorld) {
  World world = makeWorld();
  constexpr float kLarge = std::numeric_limits<float>::max() * 0.25F;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{-kLarge, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{kLarge, 0.0F, 0.0F}, Vec3{}, 0.0F},
  }};
  addParticles(&world, particles.data(), particles.size());
  const ClothDistanceConstraintDesc constraint{0, 1, 1.0F, 0.0F, 2.0F, ClothDirection::kWarp};
  ClothDistanceConstraintId first = UINT32_MAX;
  ASSERT_EQ(world.addClothDistanceConstraints(&constraint, 1, &first), WorldResult::kSuccess);
  EXPECT_EQ(world.step(1.0F), WorldResult::kNumericalFailure);
  EXPECT_FALSE(world.isNumericallyValid());
}

}  // namespace
}  // namespace apx
