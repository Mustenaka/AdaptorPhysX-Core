#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "core/world.h"

namespace apx {
namespace {

void addParticleBatch(World& world, const ParticleDesc* particles, std::size_t count) {
  ParticleId firstParticleId = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world.addParticles(particles, count, &firstParticleId), WorldResult::kSuccess);
  ASSERT_EQ(firstParticleId, 0U);
}

void addSingleConstraint(World& world, const DistanceConstraintDesc& constraint) {
  DistanceConstraintId firstConstraintId = std::numeric_limits<DistanceConstraintId>::max();
  ASSERT_EQ(world.addDistanceConstraints(&constraint, 1, &firstConstraintId),
            WorldResult::kSuccess);
  ASSERT_EQ(firstConstraintId, 0U);
}

std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

TEST(DistanceConstraintStorage, AppendsValidatedBatchesInStableOrder) {
  World world;
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 0.5F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());

  const std::array<DistanceConstraintDesc, 2> constraints{{
      {0, 1, 0.75F, 0.0F},
      {1, 2, 1.25F, 0.125F},
  }};
  DistanceConstraintId firstConstraintId = 99;
  ASSERT_EQ(
      world.addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraintId),
      WorldResult::kSuccess);
  EXPECT_EQ(firstConstraintId, 0U);

  const DistanceConstraintDesc finalConstraint{0, 2, 2.0F, 0.25F};
  ASSERT_EQ(world.addDistanceConstraints(&finalConstraint, 1, &firstConstraintId),
            WorldResult::kSuccess);
  EXPECT_EQ(firstConstraintId, 2U);

  const DistanceConstraintSet& stored = world.distanceConstraints();
  ASSERT_EQ(stored.size(), 3U);
  EXPECT_EQ(stored.particleAIds(), (std::vector<ParticleId>{0, 1, 0}));
  EXPECT_EQ(stored.particleBIds(), (std::vector<ParticleId>{1, 2, 2}));
  EXPECT_EQ(stored.restLengths(), (std::vector<float>{0.75F, 1.25F, 2.0F}));
  EXPECT_EQ(stored.compliances(), (std::vector<float>{0.0F, 0.125F, 0.25F}));
  EXPECT_EQ(stored.lambdas(), (std::vector<float>{0.0F, 0.0F, 0.0F}));
}

TEST(DistanceConstraintStorage, RejectsInvalidInputWithoutPartialMutation) {
  World world;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{}, Vec3{}, 1.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());

  DistanceConstraintId firstConstraintId = 37;
  const DistanceConstraintDesc valid{0, 1, 1.0F, 0.0F};
  EXPECT_EQ(world.addDistanceConstraints(nullptr, 1, &firstConstraintId),
            WorldResult::kInvalidArgument);
  EXPECT_EQ(world.addDistanceConstraints(&valid, 1, nullptr), WorldResult::kInvalidArgument);

  std::array<DistanceConstraintDesc, 2> batch{{valid, {1, 2, 1.0F, 0.0F}}};
  EXPECT_EQ(world.addDistanceConstraints(batch.data(), batch.size(), &firstConstraintId),
            WorldResult::kInvalidArgument);
  EXPECT_TRUE(world.distanceConstraints().empty());
  EXPECT_EQ(firstConstraintId, 37U);

  const std::array<DistanceConstraintDesc, 5> invalidConstraints{{
      {0, 0, 1.0F, 0.0F},
      {0, 1, -1.0F, 0.0F},
      {0, 1, std::numeric_limits<float>::infinity(), 0.0F},
      {0, 1, 1.0F, -0.5F},
      {0, 1, 1.0F, std::numeric_limits<float>::quiet_NaN()},
  }};
  for (const DistanceConstraintDesc& constraint : invalidConstraints) {
    EXPECT_EQ(world.addDistanceConstraints(&constraint, 1, &firstConstraintId),
              WorldResult::kInvalidArgument);
    EXPECT_TRUE(world.distanceConstraints().empty());
    EXPECT_EQ(firstConstraintId, 37U);
  }

  EXPECT_EQ(world.addDistanceConstraints(nullptr, 0, &firstConstraintId), WorldResult::kSuccess);
  EXPECT_EQ(firstConstraintId, 0U);
}

TEST(DistanceConstraintSolver, AppliesStandardXpbdFormulaWithInverseMasses) {
  World world;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 2.0F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 0.5F},
  }};
  addParticleBatch(world, particles.data(), particles.size());
  addSingleConstraint(world, DistanceConstraintDesc{0, 1, 1.0F, 0.0F});

  world.beginDistanceConstraintSubstep();
  ASSERT_EQ(world.solveDistanceConstraintsCpu(1.0F), WorldResult::kSuccess);

  ASSERT_EQ(world.particles().positions().size(), 2U);
  EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 0.8F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].x, 1.8F);
  EXPECT_FLOAT_EQ(world.distanceConstraints().lambdas()[0], -0.4F);
}

TEST(DistanceConstraintSolver, PreservesFixedParticleExactly) {
  World world;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 1.0F, -2.0F}, Vec3{}, 0.0F},
      {Vec3{2.0F, 1.0F, -2.0F}, Vec3{}, 1.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());
  addSingleConstraint(world, DistanceConstraintDesc{0, 1, 1.0F, 0.0F});

  world.beginDistanceConstraintSubstep();
  ASSERT_EQ(world.solveDistanceConstraintsCpu(1.0F), WorldResult::kSuccess);

  EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 0.0F);
  EXPECT_FLOAT_EQ(world.particles().positions()[0].y, 1.0F);
  EXPECT_FLOAT_EQ(world.particles().positions()[0].z, -2.0F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].x, 1.0F);
}

TEST(DistanceConstraintSolver, NeverWritesFixedParticleBitPatterns) {
  World world;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{-0.0F, -0.0F, -0.0F}, Vec3{}, 0.0F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());
  addSingleConstraint(world, DistanceConstraintDesc{0, 1, 1.0F, 0.0F});

  const Vec3 before = world.particles().positions()[0];
  world.beginDistanceConstraintSubstep();
  ASSERT_EQ(world.solveDistanceConstraintsCpu(1.0F), WorldResult::kSuccess);
  const Vec3 after = world.particles().positions()[0];

  EXPECT_EQ(floatBits(after.x), floatBits(before.x));
  EXPECT_EQ(floatBits(after.y), floatBits(before.y));
  EXPECT_EQ(floatBits(after.z), floatBits(before.z));
}

TEST(DistanceConstraintSolver, AppliesComplianceOverPersistentSubstepLambda) {
  World world;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());
  addSingleConstraint(world, DistanceConstraintDesc{0, 1, 1.0F, 0.25F});

  world.beginDistanceConstraintSubstep();
  ASSERT_EQ(world.solveDistanceConstraintsCpu(0.5F), WorldResult::kSuccess);
  EXPECT_NEAR(world.particles().positions()[0].x, 1.0F / 3.0F, 1.0e-6F);
  EXPECT_NEAR(world.particles().positions()[1].x, 5.0F / 3.0F, 1.0e-6F);
  EXPECT_NEAR(world.distanceConstraints().lambdas()[0], -1.0F / 3.0F, 1.0e-6F);

  ASSERT_EQ(world.solveDistanceConstraintsCpu(0.5F), WorldResult::kSuccess);
  EXPECT_NEAR(world.particles().positions()[0].x, 1.0F / 3.0F, 1.0e-6F);
  EXPECT_NEAR(world.particles().positions()[1].x, 5.0F / 3.0F, 1.0e-6F);
  EXPECT_NEAR(world.distanceConstraints().lambdas()[0], -1.0F / 3.0F, 1.0e-6F);
}

TEST(DistanceConstraintSolver, SkipsCoincidentParticlesWithoutNonFiniteState) {
  World world;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{3.0F, -4.0F, 5.0F}, Vec3{}, 1.0F},
      {Vec3{3.0F, -4.0F, 5.0F}, Vec3{}, 1.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());
  addSingleConstraint(world, DistanceConstraintDesc{0, 1, 1.0F, 0.0F});

  world.beginDistanceConstraintSubstep();
  ASSERT_EQ(world.solveDistanceConstraintsCpu(1.0F / 120.0F), WorldResult::kSuccess);

  for (const Vec3& position : world.particles().positions()) {
    EXPECT_TRUE(isFinite(position));
    EXPECT_FLOAT_EQ(position.x, 3.0F);
    EXPECT_FLOAT_EQ(position.y, -4.0F);
    EXPECT_FLOAT_EQ(position.z, 5.0F);
  }
  EXPECT_FLOAT_EQ(world.distanceConstraints().lambdas()[0], 0.0F);
}

TEST(DistanceConstraintSolver, ClearsLambdaAtEveryExplicitSubstepBoundary) {
  World world;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());
  addSingleConstraint(world, DistanceConstraintDesc{0, 1, 1.0F, 0.25F});

  world.beginDistanceConstraintSubstep();
  ASSERT_EQ(world.solveDistanceConstraintsCpu(0.5F), WorldResult::kSuccess);
  ASSERT_NE(world.distanceConstraints().lambdas()[0], 0.0F);

  world.beginDistanceConstraintSubstep();
  EXPECT_FLOAT_EQ(world.distanceConstraints().lambdas()[0], 0.0F);
}

TEST(DistanceConstraintSolver, RejectsInvalidTimeStepWithoutMutation) {
  World world;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());
  addSingleConstraint(world, DistanceConstraintDesc{0, 1, 1.0F, 0.0F});

  EXPECT_EQ(world.solveDistanceConstraintsCpu(0.0F), WorldResult::kInvalidArgument);
  EXPECT_EQ(world.solveDistanceConstraintsCpu(-1.0F), WorldResult::kInvalidArgument);
  EXPECT_EQ(world.solveDistanceConstraintsCpu(std::numeric_limits<float>::quiet_NaN()),
            WorldResult::kInvalidArgument);
  EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 0.0F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].x, 2.0F);
  EXPECT_FLOAT_EQ(world.distanceConstraints().lambdas()[0], 0.0F);
}

TEST(DistanceConstraintSolver, NumericalFailurePoisonsWorldAndPreventsFurtherSolves) {
  World world;
  const float maximum = std::numeric_limits<float>::max();
  const std::array<ParticleDesc, 4> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{maximum, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{-maximum, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());
  const std::array<DistanceConstraintDesc, 2> constraints{{
      {0, 1, 1.0F, 0.0F},
      {2, 3, 1.0F, 0.0F},
  }};
  DistanceConstraintId firstConstraintId = 99;
  ASSERT_EQ(
      world.addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraintId),
      WorldResult::kSuccess);

  world.beginDistanceConstraintSubstep();
  EXPECT_EQ(world.solveDistanceConstraintsCpu(1.0F), WorldResult::kNumericalFailure);
  EXPECT_FALSE(world.isNumericallyValid());
  EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 0.5F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].x, 1.5F);

  const std::vector<Vec3> positionsAfterFailure = world.particles().positions();
  EXPECT_EQ(world.solveDistanceConstraintsCpu(1.0F), WorldResult::kNumericalFailure);
  ASSERT_EQ(world.particles().positions().size(), positionsAfterFailure.size());
  for (std::size_t index = 0; index < positionsAfterFailure.size(); ++index) {
    EXPECT_EQ(floatBits(world.particles().positions()[index].x),
              floatBits(positionsAfterFailure[index].x));
    EXPECT_EQ(floatBits(world.particles().positions()[index].y),
              floatBits(positionsAfterFailure[index].y));
    EXPECT_EQ(floatBits(world.particles().positions()[index].z),
              floatBits(positionsAfterFailure[index].z));
  }
}

TEST(DistanceConstraintLegacySanity, HomogeneousUnitMassMatchesLegacyJobOutcome) {
  World world;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticleBatch(world, particles.data(), particles.size());
  addSingleConstraint(world, DistanceConstraintDesc{0, 1, 1.0F, 0.0F});

  world.beginDistanceConstraintSubstep();
  ASSERT_EQ(world.solveDistanceConstraintsCpu(1.0F), WorldResult::kSuccess);

  // XDistanceConstraintJob.cs reaches this analytical result for its only
  // compatible convention: homogeneous unit values. No legacy mass rule is
  // reused here; native remains the standard inverse-mass XPBD authority.
  EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 0.5F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].x, 1.5F);
  EXPECT_FLOAT_EQ(world.distanceConstraints().lambdas()[0], -0.5F);
}

}  // namespace
}  // namespace apx
