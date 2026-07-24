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

[[nodiscard]] std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

void addParticles(World& world, const std::vector<ParticleDesc>& particles) {
  ParticleId firstParticleId = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticleId),
            WorldResult::kSuccess);
  ASSERT_EQ(firstParticleId, 0U);
}

void addConstraints(World& world, const DistanceConstraintDesc* constraints, std::size_t count) {
  DistanceConstraintId firstConstraintId = std::numeric_limits<DistanceConstraintId>::max();
  ASSERT_EQ(world.addDistanceConstraints(constraints, count, &firstConstraintId),
            WorldResult::kSuccess);
}

[[nodiscard]] World makeChainWorld(std::uint32_t solverIterations, float fixedTimeStep = 1.0F) {
  WorldConfig config{};
  config.fixedTimeStep = fixedTimeStep;
  config.solverIterations = solverIterations;
  config.gravity = Vec3{};
  World world(config);

  const std::vector<ParticleDesc> particles{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{4.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  };
  addParticles(world, particles);
  const std::array<DistanceConstraintDesc, 2> constraints{{
      {0, 1, 1.0F, 0.0F},
      {1, 2, 1.0F, 0.0F},
  }};
  addConstraints(world, constraints.data(), constraints.size());
  return world;
}

[[nodiscard]] float chainError(const World& world) {
  const std::vector<Vec3>& positions = world.particles().positions();
  const float firstLength = std::abs(positions[1].x - positions[0].x);
  const float secondLength = std::abs(positions[2].x - positions[1].x);
  return std::abs(firstLength - 1.0F) + std::abs(secondLength - 1.0F);
}

void expectParticleStateBitsEqual(const World& actual, const World& expected) {
  const ParticleSoA& actualParticles = actual.particles();
  const ParticleSoA& expectedParticles = expected.particles();
  ASSERT_EQ(actualParticles.size(), expectedParticles.size());

  for (std::size_t index = 0; index < actualParticles.size(); ++index) {
    const std::array<Vec3, 3> actualVectors{{
        actualParticles.positions()[index],
        actualParticles.previousPositions()[index],
        actualParticles.velocities()[index],
    }};
    const std::array<Vec3, 3> expectedVectors{{
        expectedParticles.positions()[index],
        expectedParticles.previousPositions()[index],
        expectedParticles.velocities()[index],
    }};
    for (std::size_t vectorIndex = 0; vectorIndex < actualVectors.size(); ++vectorIndex) {
      EXPECT_EQ(floatBits(actualVectors[vectorIndex].x), floatBits(expectedVectors[vectorIndex].x));
      EXPECT_EQ(floatBits(actualVectors[vectorIndex].y), floatBits(expectedVectors[vectorIndex].y));
      EXPECT_EQ(floatBits(actualVectors[vectorIndex].z), floatBits(expectedVectors[vectorIndex].z));
    }
    EXPECT_EQ(floatBits(actualParticles.invMasses()[index]),
              floatBits(expectedParticles.invMasses()[index]));
  }

  ASSERT_EQ(actual.distanceConstraints().lambdas().size(),
            expected.distanceConstraints().lambdas().size());
  for (std::size_t index = 0; index < actual.distanceConstraints().lambdas().size(); ++index) {
    EXPECT_EQ(floatBits(actual.distanceConstraints().lambdas()[index]),
              floatBits(expected.distanceConstraints().lambdas()[index]));
  }
}

TEST(FixedStepAccumulator, RunsOnlyCompleteSubstepsAndKeepsRemainder) {
  WorldConfig config{};
  config.fixedTimeStep = 0.25F;
  config.solverIterations = 1;
  config.gravity = Vec3{0.0F, -10.0F, 0.0F};
  World world(config);
  addParticles(world, {{Vec3{}, Vec3{}, 1.0F}});

  std::uint32_t completedSubsteps = 99;
  ASSERT_EQ(world.step(0.125F, &completedSubsteps), WorldResult::kSuccess);
  EXPECT_EQ(completedSubsteps, 0U);
  EXPECT_FLOAT_EQ(world.accumulatedTime(), 0.125F);
  EXPECT_EQ(world.completedSubstepCount(), 0U);
  EXPECT_EQ(floatBits(world.particles().positions()[0].y), floatBits(0.0F));

  ASSERT_EQ(world.step(0.125F, &completedSubsteps), WorldResult::kSuccess);
  EXPECT_EQ(completedSubsteps, 1U);
  EXPECT_FLOAT_EQ(world.accumulatedTime(), 0.0F);
  EXPECT_EQ(world.completedSubstepCount(), 1U);
  EXPECT_FLOAT_EQ(world.particles().velocities()[0].y, -2.5F);
  EXPECT_FLOAT_EQ(world.particles().positions()[0].y, -0.625F);

  ASSERT_EQ(world.step(0.625F, &completedSubsteps), WorldResult::kSuccess);
  EXPECT_EQ(completedSubsteps, 2U);
  EXPECT_FLOAT_EQ(world.accumulatedTime(), 0.125F);
  EXPECT_EQ(world.completedSubstepCount(), 3U);

  ASSERT_EQ(world.step(0.0F, &completedSubsteps), WorldResult::kSuccess);
  EXPECT_EQ(completedSubsteps, 0U);
  EXPECT_FLOAT_EQ(world.accumulatedTime(), 0.125F);

  ASSERT_EQ(world.step(-0.0F, &completedSubsteps), WorldResult::kSuccess);
  EXPECT_EQ(completedSubsteps, 0U);
  EXPECT_EQ(floatBits(world.accumulatedTime()), floatBits(0.125F));
}

TEST(FixedStepAccumulator, RejectsInvalidFrameTimeWithoutConsumingInput) {
  WorldConfig config{};
  config.fixedTimeStep = 0.25F;
  World world(config);
  addParticles(world, {{Vec3{1.0F, 2.0F, 3.0F}, Vec3{}, 1.0F}});

  ASSERT_EQ(world.step(0.125F), WorldResult::kSuccess);
  const Vec3 positionBefore = world.particles().positions()[0];
  std::uint32_t completedSubsteps = 77;

  const std::array<float, 3> invalidFrameTimes{{
      -0.25F,
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  }};
  for (const float frameTime : invalidFrameTimes) {
    EXPECT_EQ(world.step(frameTime, &completedSubsteps), WorldResult::kInvalidArgument);
    EXPECT_EQ(completedSubsteps, 77U);
    EXPECT_FLOAT_EQ(world.accumulatedTime(), 0.125F);
    EXPECT_EQ(floatBits(world.particles().positions()[0].x), floatBits(positionBefore.x));
    EXPECT_EQ(floatBits(world.particles().positions()[0].y), floatBits(positionBefore.y));
    EXPECT_EQ(floatBits(world.particles().positions()[0].z), floatBits(positionBefore.z));
  }
}

TEST(FixedStepAccumulator, FramePartitionDoesNotChangeFixedSubstepState) {
  constexpr float kFixedTimeStep = 1.0F / 120.0F;
  World oneFrame = makeChainWorld(4, kFixedTimeStep);
  World splitFrames = makeChainWorld(4, kFixedTimeStep);

  std::uint32_t completedSubsteps = 0;
  ASSERT_EQ(oneFrame.step(kFixedTimeStep * 2.0F, &completedSubsteps), WorldResult::kSuccess);
  ASSERT_EQ(completedSubsteps, 2U);
  ASSERT_EQ(splitFrames.step(kFixedTimeStep, &completedSubsteps), WorldResult::kSuccess);
  ASSERT_EQ(completedSubsteps, 1U);
  ASSERT_EQ(splitFrames.step(kFixedTimeStep, &completedSubsteps), WorldResult::kSuccess);
  ASSERT_EQ(completedSubsteps, 1U);

  expectParticleStateBitsEqual(oneFrame, splitFrames);
  EXPECT_EQ(floatBits(oneFrame.accumulatedTime()), floatBits(splitFrames.accumulatedTime()));
  EXPECT_EQ(oneFrame.completedSubstepCount(), splitFrames.completedSubstepCount());
}

TEST(FixedStepSolver, UsesConfiguredFixedIterationCount) {
  World oneIteration = makeChainWorld(1);
  World fourIterations = makeChainWorld(4);

  ASSERT_EQ(oneIteration.step(1.0F), WorldResult::kSuccess);
  ASSERT_EQ(fourIterations.step(1.0F), WorldResult::kSuccess);

  EXPECT_GT(chainError(oneIteration), 0.0F);
  EXPECT_LT(chainError(fourIterations), chainError(oneIteration));
}

TEST(DistanceConstraintColoring, IsExactStableAndConflictFree) {
  World oneBatch;
  World splitBatches;
  const std::vector<ParticleDesc> particles(4);
  addParticles(oneBatch, particles);
  addParticles(splitBatches, particles);

  const std::array<DistanceConstraintDesc, 6> constraints{{
      {0, 1, 1.0F, 0.0F},
      {1, 2, 1.0F, 0.0F},
      {2, 3, 1.0F, 0.0F},
      {0, 3, 1.0F, 0.0F},
      {1, 3, 1.0F, 0.0F},
      {0, 2, 1.0F, 0.0F},
  }};
  addConstraints(oneBatch, constraints.data(), constraints.size());
  addConstraints(splitBatches, constraints.data(), 3);
  addConstraints(splitBatches, constraints.data() + 3, 3);

  const std::vector<DistanceConstraintColorGroup> expectedGroups{
      {0, 2},
      {1, 3},
      {4, 5},
  };
  EXPECT_EQ(oneBatch.distanceConstraintSchedule().colorGroups(), expectedGroups);
  EXPECT_EQ(splitBatches.distanceConstraintSchedule().colorGroups(), expectedGroups);

  const DistanceConstraintSet& stored = oneBatch.distanceConstraints();
  for (const DistanceConstraintColorGroup& group :
       oneBatch.distanceConstraintSchedule().colorGroups()) {
    std::vector<bool> particleUsed(particles.size(), false);
    DistanceConstraintId previousConstraintId = 0;
    bool firstConstraint = true;
    for (const DistanceConstraintId constraintId : group) {
      const std::size_t index = static_cast<std::size_t>(constraintId);
      const ParticleId particleA = stored.particleAIds()[index];
      const ParticleId particleB = stored.particleBIds()[index];
      EXPECT_FALSE(particleUsed[particleA]);
      EXPECT_FALSE(particleUsed[particleB]);
      particleUsed[particleA] = true;
      particleUsed[particleB] = true;
      if (!firstConstraint) {
        EXPECT_LT(previousConstraintId, constraintId);
      }
      previousConstraintId = constraintId;
      firstConstraint = false;
    }
  }
}

TEST(FixedStepSolver, PreservesEveryFixedParticleFieldBitExactly) {
  WorldConfig config{};
  config.fixedTimeStep = 0.125F;
  config.solverIterations = 5;
  config.gravity = Vec3{3.0F, -10.0F, 7.0F};
  World world(config);

  const ParticleDesc fixed{
      Vec3{-0.0F, 3.25F, -7.5F},
      Vec3{-0.0F, 12.0F, -4.0F},
      0.0F,
  };
  addParticles(world, {fixed, {Vec3{4.0F, 3.25F, -7.5F}, Vec3{1.0F, 0.0F, 0.0F}, 1.0F}});
  const DistanceConstraintDesc constraint{0, 1, 1.0F, 0.0F};
  addConstraints(world, &constraint, 1);

  const Vec3 fixedPositionBefore = world.particles().positions()[0];
  const Vec3 fixedPreviousBefore = world.particles().previousPositions()[0];
  const Vec3 fixedVelocityBefore = world.particles().velocities()[0];
  const float fixedInverseMassBefore = world.particles().invMasses()[0];

  ASSERT_EQ(world.step(0.5F), WorldResult::kSuccess);

  const std::array<Vec3, 3> before{fixedPositionBefore, fixedPreviousBefore, fixedVelocityBefore};
  const std::array<Vec3, 3> after{
      world.particles().positions()[0],
      world.particles().previousPositions()[0],
      world.particles().velocities()[0],
  };
  for (std::size_t index = 0; index < before.size(); ++index) {
    EXPECT_EQ(floatBits(after[index].x), floatBits(before[index].x));
    EXPECT_EQ(floatBits(after[index].y), floatBits(before[index].y));
    EXPECT_EQ(floatBits(after[index].z), floatBits(before[index].z));
  }
  EXPECT_EQ(floatBits(world.particles().invMasses()[0]), floatBits(fixedInverseMassBefore));
}

TEST(FixedStepSolver, ReportsNonFiniteIntegrationAsNumericalFailure) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F;
  config.solverIterations = 1;
  config.gravity = Vec3{};
  World world(config);
  addParticles(world, {{Vec3{std::numeric_limits<float>::max(), 0.0F, 0.0F},
                        Vec3{std::numeric_limits<float>::max(), 0.0F, 0.0F}, 1.0F}});

  std::uint32_t completedSubsteps = 43;
  EXPECT_EQ(world.step(1.0F, &completedSubsteps), WorldResult::kNumericalFailure);
  EXPECT_EQ(completedSubsteps, 43U);
  EXPECT_EQ(world.completedSubstepCount(), 0U);
}

}  // namespace
}  // namespace apx
