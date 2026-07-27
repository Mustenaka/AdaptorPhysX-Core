#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>

#include "core/world.h"

namespace apx {
namespace {

std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = Vec3{0.0F, -9.81F, 0.0F};
  World world(config);
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{-1.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  ParticleId first = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  const std::array<DistanceConstraintDesc, 2> constraints{{
      {0U, 1U, 1.0F, 1.0e-5F},
      {1U, 2U, 1.0F, 1.0e-5F},
  }};
  DistanceConstraintId firstConstraint = UINT32_MAX;
  EXPECT_EQ(world.addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
            WorldResult::kSuccess);
  return world;
}

void expectStateBitsEqual(const World& first, const World& second) {
  ASSERT_EQ(first.particles().size(), second.particles().size());
  for (std::size_t index = 0; index < first.particles().size(); ++index) {
    const std::array<Vec3, 3> firstVectors{{
        first.particles().positions()[index],
        first.particles().previousPositions()[index],
        first.particles().velocities()[index],
    }};
    const std::array<Vec3, 3> secondVectors{{
        second.particles().positions()[index],
        second.particles().previousPositions()[index],
        second.particles().velocities()[index],
    }};
    for (std::size_t field = 0; field < firstVectors.size(); ++field) {
      EXPECT_EQ(floatBits(firstVectors[field].x), floatBits(secondVectors[field].x));
      EXPECT_EQ(floatBits(firstVectors[field].y), floatBits(secondVectors[field].y));
      EXPECT_EQ(floatBits(firstVectors[field].z), floatBits(secondVectors[field].z));
    }
  }
  EXPECT_EQ(first.kinematicTargetActiveFlags(), second.kinematicTargetActiveFlags());
}

TEST(KinematicTargetDeterminism, RecordedSixtyTickTargetSequenceIsBitReproducible) {
  World first = makeWorld();
  World second = makeWorld();
  for (std::uint32_t tick = 1; tick <= 60; ++tick) {
    const KinematicTarget command{
        1U,
        tick < 50U ? 1U : 0U,
        Vec3{0.01F * static_cast<float>(tick), 0.25F + 0.005F * static_cast<float>(tick), -0.125F},
    };
    ASSERT_EQ(first.setKinematicTargets(&command, 1), WorldResult::kSuccess);
    ASSERT_EQ(second.setKinematicTargets(&command, 1), WorldResult::kSuccess);
    ASSERT_EQ(first.step(1.0F / 60.0F), WorldResult::kSuccess);
    ASSERT_EQ(second.step(1.0F / 60.0F), WorldResult::kSuccess);
    expectStateBitsEqual(first, second);
  }
}

}  // namespace
}  // namespace apx
