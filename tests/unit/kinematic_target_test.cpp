#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>

#include "core/world.h"

namespace apx {
namespace {

World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F;
  config.solverIterations = 4;
  config.gravity = Vec3{0.0F, -1.0F, 0.0F};
  World world(config);
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  ParticleId first = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  EXPECT_EQ(first, 0U);
  const DistanceConstraintDesc constraint{0U, 1U, 1.0F, 0.0F};
  DistanceConstraintId firstConstraint = UINT32_MAX;
  EXPECT_EQ(world.addDistanceConstraints(&constraint, 1, &firstConstraint), WorldResult::kSuccess);
  return world;
}

TEST(KinematicTarget, AppliesAfterEverySolverIterationAndReleasesWithZeroVelocity) {
  World world = makeWorld();
  const KinematicTarget begin{1U, 1U, Vec3{2.0F, 3.0F, 4.0F}};
  ASSERT_EQ(world.setKinematicTargets(&begin, 1), WorldResult::kSuccess);
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].x, 2.0F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].y, 3.0F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].z, 4.0F);

  const KinematicTarget move{1U, 1U, Vec3{3.0F, 5.0F, 7.0F}};
  ASSERT_EQ(world.setKinematicTargets(&move, 1), WorldResult::kSuccess);
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].x, 3.0F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].y, 5.0F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].z, 7.0F);

  const KinematicTarget release{1U, 0U, Vec3{3.0F, 5.0F, 7.0F}};
  ASSERT_EQ(world.setKinematicTargets(&release, 1), WorldResult::kSuccess);
  EXPECT_FLOAT_EQ(world.particles().velocities()[1].x, 0.0F);
  EXPECT_FLOAT_EQ(world.particles().velocities()[1].y, 0.0F);
  EXPECT_FLOAT_EQ(world.particles().velocities()[1].z, 0.0F);
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_LT(world.particles().positions()[1].y, 5.0F);
}

TEST(KinematicTarget, RejectsInvalidBatchesWithoutPartialMutation) {
  World world = makeWorld();
  const KinematicTarget valid{1U, 1U, Vec3{2.0F, 3.0F, 4.0F}};
  ASSERT_EQ(world.setKinematicTargets(&valid, 1), WorldResult::kSuccess);

  const std::array<KinematicTarget, 2> duplicate{{
      {0U, 1U, Vec3{}},
      {0U, 0U, Vec3{}},
  }};
  EXPECT_EQ(world.setKinematicTargets(duplicate.data(), duplicate.size()),
            WorldResult::kInvalidArgument);
  const KinematicTarget invalidActive{0U, 2U, Vec3{}};
  EXPECT_EQ(world.setKinematicTargets(&invalidActive, 1), WorldResult::kInvalidArgument);
  const KinematicTarget outOfBounds{2U, 1U, Vec3{}};
  EXPECT_EQ(world.setKinematicTargets(&outOfBounds, 1), WorldResult::kInvalidArgument);
  const KinematicTarget nonFinite{0U, 1U,
                                  Vec3{std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F}};
  EXPECT_EQ(world.setKinematicTargets(&nonFinite, 1), WorldResult::kInvalidArgument);
  EXPECT_EQ(world.setKinematicTargets(nullptr, 1), WorldResult::kInvalidArgument);
  EXPECT_EQ(world.setKinematicTargets(nullptr, 0), WorldResult::kSuccess);

  EXPECT_EQ(world.kinematicTargetActiveFlags()[0], 0U);
  EXPECT_EQ(world.kinematicTargetActiveFlags()[1], 1U);
  EXPECT_FLOAT_EQ(world.kinematicTargetPositions()[1].x, 2.0F);
  EXPECT_FLOAT_EQ(world.kinematicTargetPositions()[1].y, 3.0F);
  EXPECT_FLOAT_EQ(world.kinematicTargetPositions()[1].z, 4.0F);
}

}  // namespace
}  // namespace apx
