#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && defined(_DEBUG)
#include <crtdbg.h>
#endif

#include "core/world.h"

namespace apx {
namespace {

void expectVec3Eq(const Vec3& actual, const Vec3& expected) {
  EXPECT_FLOAT_EQ(actual.x, expected.x);
  EXPECT_FLOAT_EQ(actual.y, expected.y);
  EXPECT_FLOAT_EQ(actual.z, expected.z);
}

TEST(WorldLifecycle, DefaultAndRepeatedConstructionAreEmpty) {
  for (int iteration = 0; iteration < 256; ++iteration) {
    auto world = std::make_unique<World>();
    EXPECT_TRUE(world->particles().empty());
    EXPECT_EQ(world->particles().size(), 0U);
    EXPECT_FLOAT_EQ(world->config().fixedTimeStep, 1.0F / 120.0F);
    EXPECT_EQ(world->config().solverIterations, 8U);
  }
}

#if defined(_MSC_VER) && defined(_DEBUG)
TEST(WorldLifecycle, ReleasesPopulatedWorldAllocations) {
  std::vector<ParticleDesc> descriptors(4096);
  for (std::size_t index = 0; index < descriptors.size(); ++index) {
    descriptors[index].position = Vec3{static_cast<float>(index), 2.0F, -3.0F};
    descriptors[index].velocity = Vec3{1.0F, 0.0F, -1.0F};
    descriptors[index].invMass = index == 0 ? 0.0F : 1.0F;
  }

  _CrtMemState before{};
  _CrtMemState after{};
  _CrtMemState difference{};
  _CrtMemCheckpoint(&before);

  WorldResult result = WorldResult::kInvalidArgument;
  std::size_t populatedSize = 0;
  {
    WorldConfig config{};
    config.initialParticleCapacity = descriptors.size();
    auto world = std::make_unique<World>(config);
    ParticleId firstId = std::numeric_limits<ParticleId>::max();
    result = world->addParticles(descriptors.data(), descriptors.size(), &firstId);
    populatedSize = world->particles().size();
  }

  _CrtMemCheckpoint(&after);
  const int leaked = _CrtMemDifference(&difference, &before, &after);

  EXPECT_EQ(result, WorldResult::kSuccess);
  EXPECT_EQ(populatedSize, descriptors.size());
  EXPECT_EQ(leaked, 0);
}
#endif

TEST(WorldLifecycle, PreservesValidatedConfigurationAndSupportsMove) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 240.0F;
  config.solverIterations = 12;
  config.gravity = Vec3{1.0F, -2.0F, 3.0F};
  config.initialParticleCapacity = 4;

  World original(config);
  EXPECT_GE(original.particles().capacity(), 4U);

  World moved(std::move(original));
  EXPECT_FLOAT_EQ(moved.config().fixedTimeStep, config.fixedTimeStep);
  EXPECT_EQ(moved.config().solverIterations, config.solverIterations);
  expectVec3Eq(moved.config().gravity, config.gravity);
}

TEST(WorldLifecycle, RejectsInvalidConfiguration) {
  WorldConfig config{};
  config.fixedTimeStep = 0.0F;
  EXPECT_THROW(static_cast<void>(World(config)), std::invalid_argument);

  config = WorldConfig{};
  config.solverIterations = 0;
  EXPECT_THROW(static_cast<void>(World(config)), std::invalid_argument);

  config = WorldConfig{};
  config.fixedTimeStep = std::numeric_limits<float>::denorm_min();
  EXPECT_THROW(static_cast<void>(World(config)), std::invalid_argument);

  config = WorldConfig{};
  config.fixedTimeStep = std::numeric_limits<float>::infinity();
  EXPECT_THROW(static_cast<void>(World(config)), std::invalid_argument);

  config = WorldConfig{};
  config.gravity.x = std::numeric_limits<float>::infinity();
  EXPECT_THROW(static_cast<void>(World(config)), std::invalid_argument);
}

TEST(ParticleWorld, AppendsInStableOrderAcrossGrowth) {
  WorldConfig config{};
  config.initialParticleCapacity = 1;
  World world(config);

  const std::array<ParticleDesc, 2> firstBatch{{
      {Vec3{1.0F, 2.0F, 3.0F}, Vec3{4.0F, 5.0F, 6.0F}, 1.0F},
      {Vec3{7.0F, 8.0F, 9.0F}, Vec3{10.0F, 11.0F, 12.0F}, 0.5F},
  }};
  ParticleId firstId = 99;
  ASSERT_EQ(world.addParticles(firstBatch.data(), firstBatch.size(), &firstId),
            WorldResult::kSuccess);
  EXPECT_EQ(firstId, 0U);

  const ParticleDesc secondBatch{Vec3{13.0F, 14.0F, 15.0F}, Vec3{16.0F, 17.0F, 18.0F}, 2.0F};
  ASSERT_EQ(world.addParticles(&secondBatch, 1, &firstId), WorldResult::kSuccess);
  EXPECT_EQ(firstId, 2U);

  const ParticleSoA& particles = world.particles();
  ASSERT_EQ(particles.size(), 3U);
  expectVec3Eq(particles.positions()[0], firstBatch[0].position);
  expectVec3Eq(particles.positions()[1], firstBatch[1].position);
  expectVec3Eq(particles.positions()[2], secondBatch.position);
  expectVec3Eq(particles.velocities()[0], firstBatch[0].velocity);
  expectVec3Eq(particles.velocities()[1], firstBatch[1].velocity);
  expectVec3Eq(particles.velocities()[2], secondBatch.velocity);
  EXPECT_FLOAT_EQ(particles.invMasses()[0], firstBatch[0].invMass);
  EXPECT_FLOAT_EQ(particles.invMasses()[1], firstBatch[1].invMass);
  EXPECT_FLOAT_EQ(particles.invMasses()[2], secondBatch.invMass);
}

TEST(ParticleWorld, KeepsAllSoAArraysAlignedAndInitializesPreviousPosition) {
  World world;
  const std::array<ParticleDesc, 3> batch{{
      {Vec3{-1.0F, 0.0F, 1.0F}, Vec3{0.0F, 1.0F, 0.0F}, 1.0F},
      {Vec3{-2.0F, 0.0F, 2.0F}, Vec3{0.0F, 2.0F, 0.0F}, 0.25F},
      {Vec3{-3.0F, 0.0F, 3.0F}, Vec3{0.0F, 3.0F, 0.0F}, 0.0F},
  }};
  ParticleId firstId = 0;
  ASSERT_EQ(world.addParticles(batch.data(), batch.size(), &firstId), WorldResult::kSuccess);

  const ParticleSoA& particles = world.particles();
  EXPECT_EQ(particles.positions().size(), batch.size());
  EXPECT_EQ(particles.previousPositions().size(), batch.size());
  EXPECT_EQ(particles.velocities().size(), batch.size());
  EXPECT_EQ(particles.invMasses().size(), batch.size());
  for (std::size_t index = 0; index < batch.size(); ++index) {
    expectVec3Eq(particles.previousPositions()[index], batch[index].position);
  }
}

TEST(ParticleWorld, PreservesFixedParticleStateExactly) {
  World world;
  const ParticleDesc fixed{Vec3{3.0F, -2.0F, 7.0F}, Vec3{9.0F, 8.0F, 7.0F}, 0.0F};
  ParticleId firstId = 0;
  ASSERT_EQ(world.addParticles(&fixed, 1, &firstId), WorldResult::kSuccess);

  const ParticleSoA& particles = world.particles();
  ASSERT_EQ(particles.size(), 1U);
  EXPECT_FLOAT_EQ(particles.invMasses()[0], 0.0F);
  expectVec3Eq(particles.positions()[0], fixed.position);
  expectVec3Eq(particles.previousPositions()[0], fixed.position);
  expectVec3Eq(particles.velocities()[0], fixed.velocity);
}

TEST(ParticleWorld, InvalidBatchDoesNotPartiallyMutateStateOrOutput) {
  World world;
  const ParticleDesc seed{Vec3{1.0F, 2.0F, 3.0F}, Vec3{4.0F, 5.0F, 6.0F}, 1.0F};
  ParticleId firstId = 0;
  ASSERT_EQ(world.addParticles(&seed, 1, &firstId), WorldResult::kSuccess);

  std::array<ParticleDesc, 2> invalidBatch{{
      {Vec3{7.0F, 8.0F, 9.0F}, Vec3{1.0F, 2.0F, 3.0F}, 1.0F},
      {Vec3{10.0F, 11.0F, 12.0F}, Vec3{4.0F, 5.0F, 6.0F}, -0.5F},
  }};
  firstId = 77;
  EXPECT_EQ(world.addParticles(invalidBatch.data(), invalidBatch.size(), &firstId),
            WorldResult::kInvalidArgument);
  EXPECT_EQ(firstId, 77U);
  ASSERT_EQ(world.particles().size(), 1U);
  expectVec3Eq(world.particles().positions()[0], seed.position);
  expectVec3Eq(world.particles().previousPositions()[0], seed.position);
  expectVec3Eq(world.particles().velocities()[0], seed.velocity);
  EXPECT_FLOAT_EQ(world.particles().invMasses()[0], seed.invMass);

  invalidBatch[1].invMass = 1.0F;
  invalidBatch[1].position.y = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(world.addParticles(invalidBatch.data(), invalidBatch.size(), &firstId),
            WorldResult::kInvalidArgument);
  EXPECT_EQ(world.particles().size(), 1U);
  EXPECT_EQ(firstId, 77U);
}

TEST(ParticleWorld, ValidatesPointersAndAllowsEmptyNoOp) {
  World world;
  ParticleId firstId = 42;

  EXPECT_EQ(world.addParticles(nullptr, 1, &firstId), WorldResult::kInvalidArgument);
  EXPECT_EQ(firstId, 42U);
  EXPECT_EQ(world.particles().size(), 0U);

  const ParticleDesc particle{};
  EXPECT_EQ(world.addParticles(&particle, 1, nullptr), WorldResult::kInvalidArgument);
  EXPECT_EQ(world.particles().size(), 0U);

  EXPECT_EQ(world.addParticles(nullptr, 0, &firstId), WorldResult::kSuccess);
  EXPECT_EQ(firstId, 0U);
  EXPECT_EQ(world.particles().size(), 0U);
}

TEST(ParticleWorld, RejectsEveryNonFiniteOrNegativeParticleField) {
  World world;
  ParticleId firstId = 91;
  ParticleDesc particle{};

  particle.position.z = std::numeric_limits<float>::infinity();
  EXPECT_EQ(world.addParticles(&particle, 1, &firstId), WorldResult::kInvalidArgument);

  particle = ParticleDesc{};
  particle.velocity.x = -std::numeric_limits<float>::infinity();
  EXPECT_EQ(world.addParticles(&particle, 1, &firstId), WorldResult::kInvalidArgument);

  particle = ParticleDesc{};
  particle.invMass = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(world.addParticles(&particle, 1, &firstId), WorldResult::kInvalidArgument);

  particle = ParticleDesc{};
  particle.invMass = -std::numeric_limits<float>::denorm_min();
  EXPECT_EQ(world.addParticles(&particle, 1, &firstId), WorldResult::kInvalidArgument);

  EXPECT_EQ(world.particles().size(), 0U);
  EXPECT_EQ(firstId, 91U);
}

}  // namespace
}  // namespace apx
