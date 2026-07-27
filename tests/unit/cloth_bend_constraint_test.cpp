#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "core/constraints/bend_constraint.h"
#include "core/constraints/cloth_constraint.h"
#include "core/constraints/distance_constraint.h"
#include "core/world.h"

namespace {

using apx::BendConstraintDesc;
using apx::ClothDirection;
using apx::ClothDistanceConstraintDesc;
using apx::DistanceConstraintDesc;
using apx::ParticleDesc;
using apx::Vec3;
using apx::World;
using apx::WorldConfig;
using apx::WorldResult;

static_assert(apx::kMaxClothDistanceConstraintCount ==
              static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - 1U);

[[nodiscard]] std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

void addParticles(World* world, const std::vector<ParticleDesc>& particles) {
  apx::ParticleId first = UINT32_MAX;
  ASSERT_EQ(world->addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  ASSERT_EQ(first, 0U);
}

[[nodiscard]] WorldConfig noGravityConfig(float fixedTimeStep = 1.0F,
                                          std::uint32_t iterations = 1) {
  WorldConfig config{};
  config.fixedTimeStep = fixedTimeStep;
  config.solverIterations = iterations;
  config.gravity = {};
  return config;
}

TEST(ClothDistanceStorage, StoresDirectionsDerivedThresholdsAndRejectsInvalidBatches) {
  World world(noGravityConfig());
  addParticles(&world, {
                           {{0.0F, 0.0F, 0.0F}, {}, 1.0F},
                           {{1.0F, 0.0F, 0.0F}, {}, 1.0F},
                           {{2.0F, 0.0F, 0.0F}, {}, 1.0F},
                           {{3.0F, 0.0F, 0.0F}, {}, 1.0F},
                       });
  const std::array<ClothDistanceConstraintDesc, 3> constraints{{
      {0, 1, 2.0F, 0.0F, 1.25F, ClothDirection::kWarp},
      {1, 2, 1.0F, 1.0e-3F, 1.5F, ClothDirection::kWeft},
      {2, 3, 1.0F, 2.0e-3F, 2.0F, ClothDirection::kShear},
  }};
  apx::ClothDistanceConstraintId first = UINT32_MAX;
  ASSERT_EQ(world.addClothDistanceConstraints(constraints.data(), constraints.size(), &first),
            WorldResult::kSuccess);
  EXPECT_EQ(first, 0U);
  const auto& stored = world.clothDistanceConstraints();
  ASSERT_EQ(stored.size(), 3U);
  EXPECT_FLOAT_EQ(stored.restLengthSquared()[0], 4.0F);
  EXPECT_FLOAT_EQ(stored.breakThresholds()[0], 1.25F);
  EXPECT_FLOAT_EQ(stored.breakLengthSquared()[0], 6.25F);
  EXPECT_EQ(stored.directions(), (std::vector<std::uint32_t>{0U, 1U, 2U}));
  EXPECT_EQ(stored.activeFlags(), (std::vector<std::uint32_t>{1U, 1U, 1U}));

  const std::size_t oldSize = stored.size();
  std::array<ClothDistanceConstraintDesc, 2> invalid{{
      {0, 2, 2.0F, 0.0F, 1.1F, ClothDirection::kWarp},
      {0, 3, 0.0F, 0.0F, 1.1F, ClothDirection::kWarp},
  }};
  first = 77;
  EXPECT_EQ(world.addClothDistanceConstraints(invalid.data(), invalid.size(), &first),
            WorldResult::kInvalidArgument);
  EXPECT_EQ(first, 77U);
  EXPECT_EQ(world.clothDistanceConstraints().size(), oldSize);

  invalid[1] = {0, 3, 1.0F, 0.0F, 1.0F, ClothDirection::kWarp};
  EXPECT_EQ(world.addClothDistanceConstraints(invalid.data(), invalid.size(), &first),
            WorldResult::kInvalidArgument);
  invalid[1] = {0, 3, 1.0F, -1.0F, 1.1F, ClothDirection::kWarp};
  EXPECT_EQ(world.addClothDistanceConstraints(invalid.data(), invalid.size(), &first),
            WorldResult::kInvalidArgument);
  invalid[1] = {0, 3, 1.0F, 0.0F, 1.1F, static_cast<ClothDirection>(99)};
  EXPECT_EQ(world.addClothDistanceConstraints(invalid.data(), invalid.size(), &first),
            WorldResult::kInvalidArgument);
  invalid[1] = {0,
                3,
                std::numeric_limits<float>::max(),
                0.0F,
                std::numeric_limits<float>::max(),
                ClothDirection::kWarp};
  EXPECT_EQ(world.addClothDistanceConstraints(invalid.data(), invalid.size(), &first),
            WorldResult::kInvalidArgument);

  const DistanceConstraintDesc legacyZero{0, 1, 0.0F, 0.0F};
  apx::DistanceConstraintId legacyFirst = UINT32_MAX;
  EXPECT_EQ(world.addDistanceConstraints(&legacyZero, 1, &legacyFirst), WorldResult::kSuccess);
}

TEST(ClothBendColoring, UsesStableGreedyMinimumColorsAndAscendingIds) {
  World world(noGravityConfig());
  std::vector<ParticleDesc> particles(12);
  for (std::size_t index = 0; index < particles.size(); ++index) {
    particles[index].position = {static_cast<float>(index % 4), static_cast<float>(index / 4),
                                 0.1F * static_cast<float>(index % 3)};
  }
  addParticles(&world, particles);
  const std::array<ClothDistanceConstraintDesc, 4> cloth{{
      {0, 1, 1.0F, 0.0F, 2.0F, ClothDirection::kWarp},
      {1, 2, 1.0F, 0.0F, 2.0F, ClothDirection::kWarp},
      {2, 3, 1.0F, 0.0F, 2.0F, ClothDirection::kWarp},
      {0, 3, 1.0F, 0.0F, 2.0F, ClothDirection::kWarp},
  }};
  apx::ClothDistanceConstraintId clothFirst = UINT32_MAX;
  ASSERT_EQ(world.addClothDistanceConstraints(cloth.data(), cloth.size(), &clothFirst),
            WorldResult::kSuccess);
  EXPECT_EQ(world.clothDistanceConstraintSchedule().colorGroups(),
            (std::vector<apx::ConstraintColorGroup>{{0, 2}, {1, 3}}));

  const std::array<BendConstraintDesc, 3> bends{{
      {2, 3, 0, 1, apx::kNoSupportingClothConstraint, 0.0F},
      {6, 7, 4, 5, apx::kNoSupportingClothConstraint, 0.0F},
      {8, 9, 0, 10, apx::kNoSupportingClothConstraint, 0.0F},
  }};
  apx::BendConstraintId bendFirst = UINT32_MAX;
  ASSERT_EQ(world.addBendConstraints(bends.data(), bends.size(), &bendFirst),
            WorldResult::kSuccess);
  EXPECT_EQ(world.bendConstraintSchedule().colorGroups(),
            (std::vector<apx::ConstraintColorGroup>{{0, 1}, {2}}));
}

TEST(BendConstraintSolver, MatchesLiteralUnitStencilAfterOneSolve) {
  World world(noGravityConfig());
  addParticles(&world, {
                           {{0.0F, 0.0F, 0.0F}, {}, 1.0F},
                           {{1.0F, 0.0F, 0.0F}, {}, 1.0F},
                           {{0.0F, 1.0F, 0.0F}, {}, 1.0F},
                           {{1.0F, -1.0F, 0.0F}, {0.0F, 0.0F, 1.0F}, 1.0F},
                       });
  const BendConstraintDesc bend{2, 3, 0, 1, apx::kNoSupportingClothConstraint, 0.0F};
  apx::BendConstraintId first = UINT32_MAX;
  ASSERT_EQ(world.addBendConstraints(&bend, 1, &first), WorldResult::kSuccess);
  const auto& stored = world.bendConstraints();
  ASSERT_EQ(stored.size(), 1U);
  EXPECT_FLOAT_EQ(stored.k0()[0], 1.0F);
  EXPECT_FLOAT_EQ(stored.k1()[0], 1.0F);
  EXPECT_FLOAT_EQ(stored.k2()[0], -1.0F);
  EXPECT_FLOAT_EQ(stored.k3()[0], -1.0F);
  EXPECT_FLOAT_EQ(stored.qScales()[0], 3.0F);
  EXPECT_FLOAT_EQ(stored.restEnergies()[0], 0.0F);

  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  const auto& positions = world.particles().positions();
  EXPECT_FLOAT_EQ(positions[0].z, 0.125F);
  EXPECT_FLOAT_EQ(positions[1].z, 0.125F);
  EXPECT_FLOAT_EQ(positions[2].z, -0.125F);
  EXPECT_FLOAT_EQ(positions[3].z, 0.875F);
  EXPECT_FLOAT_EQ(world.bendConstraints().lambdas()[0], -1.0F / 24.0F);
}

TEST(BendConstraintSolver, CurrentDegenerateStencilReceivesFiniteLegalProjection) {
  World world(noGravityConfig());
  addParticles(&world, {
                           {{0.0F, 0.0F, 0.0F}, {}, 1.0F},
                           {{1.0F, 0.0F, 0.0F}, {}, 1.0F},
                           {{0.0F, 1.0F, 0.0F}, {0.5F, -1.0F, 0.0F}, 1.0F},
                           {{1.0F, -1.0F, 0.0F}, {0.0F, 0.0F, 1.0F}, 1.0F},
                       });
  const BendConstraintDesc bend{2, 3, 0, 1, apx::kNoSupportingClothConstraint, 0.0F};
  apx::BendConstraintId first = UINT32_MAX;
  ASSERT_EQ(world.addBendConstraints(&bend, 1, &first), WorldResult::kSuccess);
  ASSERT_EQ(world.bendConstraints().restGeometryValidFlags()[0], 1U);

  // The predicted edgeA/edgeB/oppositeA triangle is collinear before solve.
  // The polynomial bend energy remains defined and must apply a correction.
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  for (const Vec3 position : world.particles().positions()) {
    EXPECT_TRUE(std::isfinite(position.x));
    EXPECT_TRUE(std::isfinite(position.y));
    EXPECT_TRUE(std::isfinite(position.z));
  }
  const float lambda = world.bendConstraints().lambdas()[0];
  EXPECT_TRUE(std::isfinite(lambda));
  EXPECT_NE(lambda, 0.0F);
  EXPECT_NE(world.particles().positions()[2].y, 0.0F);
}

TEST(BendConstraintSolver, FlattenedCurvedRestIsFiniteStationaryPoint) {
  World world(noGravityConfig());
  addParticles(&world, {
                           {{0.0F, 0.0F, 0.0F}, {}, 1.0F},
                           {{1.0F, 0.0F, 0.0F}, {-1.0F, 0.0F, 0.0F}, 1.0F},
                           {{0.0F, 1.0F, 0.0F}, {0.0F, -1.0F, 0.0F}, 1.0F},
                           {{1.0F, -1.0F, 1.0F}, {-1.0F, 1.0F, -1.0F}, 1.0F},
                       });
  const BendConstraintDesc bend{2, 3, 0, 1, apx::kNoSupportingClothConstraint, 0.25F};
  apx::BendConstraintId first = UINT32_MAX;
  ASSERT_EQ(world.addBendConstraints(&bend, 1, &first), WorldResult::kSuccess);
  ASSERT_EQ(world.bendConstraints().restGeometryValidFlags()[0], 1U);
  ASSERT_GT(world.bendConstraints().restEnergies()[0], 0.0F);

  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  for (const Vec3 position : world.particles().positions()) {
    EXPECT_FLOAT_EQ(position.x, 0.0F);
    EXPECT_FLOAT_EQ(position.y, 0.0F);
    EXPECT_FLOAT_EQ(position.z, 0.0F);
  }
  const float lambda = world.bendConstraints().lambdas()[0];
  EXPECT_TRUE(std::isfinite(lambda));
  EXPECT_GT(lambda, 0.0F);
}

TEST(BendConstraintSolver, DegenerateRestIsPermanentNoOpAndFixedNegativeZeroIsBitExact) {
  World degenerate(noGravityConfig());
  addParticles(&degenerate, {
                                {{0.0F, 0.0F, 0.0F}, {}, 1.0F},
                                {{0.0F, 0.0F, 0.0F}, {}, 1.0F},
                                {{0.0F, 1.0F, 0.0F}, {}, 1.0F},
                                {{1.0F, -1.0F, 0.0F}, {}, 1.0F},
                            });
  const BendConstraintDesc bend{2, 3, 0, 1, apx::kNoSupportingClothConstraint, 0.0F};
  apx::BendConstraintId first = UINT32_MAX;
  ASSERT_EQ(degenerate.addBendConstraints(&bend, 1, &first), WorldResult::kSuccess);
  EXPECT_EQ(degenerate.bendConstraints().restGeometryValidFlags()[0], 0U);
  const auto before = degenerate.particles().positions();
  ASSERT_EQ(degenerate.step(1.0F), WorldResult::kSuccess);
  EXPECT_EQ(std::memcmp(before.data(), degenerate.particles().positions().data(),
                        before.size() * sizeof(Vec3)),
            0);
  EXPECT_EQ(floatBits(degenerate.bendConstraints().lambdas()[0]), floatBits(0.0F));

  World fixed(noGravityConfig());
  addParticles(&fixed, {
                           {{0.0F, 0.0F, 0.0F}, {}, -0.0F},
                           {{1.0F, 0.0F, 0.0F}, {}, 1.0F},
                           {{0.0F, 1.0F, 0.0F}, {}, 1.0F},
                           {{1.0F, -1.0F, 0.0F}, {0.0F, 0.0F, 1.0F}, 1.0F},
                       });
  ASSERT_EQ(fixed.addBendConstraints(&bend, 1, &first), WorldResult::kSuccess);
  const Vec3 fixedPosition = fixed.particles().positions()[0];
  const Vec3 fixedPrevious = fixed.particles().previousPositions()[0];
  const Vec3 fixedVelocity = fixed.particles().velocities()[0];
  const std::uint32_t invMassBits = floatBits(fixed.particles().invMasses()[0]);
  ASSERT_EQ(fixed.step(1.0F), WorldResult::kSuccess);
  EXPECT_EQ(std::memcmp(&fixedPosition, &fixed.particles().positions()[0], sizeof(Vec3)), 0);
  EXPECT_EQ(std::memcmp(&fixedPrevious, &fixed.particles().previousPositions()[0], sizeof(Vec3)),
            0);
  EXPECT_EQ(std::memcmp(&fixedVelocity, &fixed.particles().velocities()[0], sizeof(Vec3)), 0);
  EXPECT_EQ(floatBits(fixed.particles().invMasses()[0]), invMassBits);
}

TEST(ClothAnisotropy, WarpAndWeftComplianceProduceQuantifiablyDifferentStrain) {
  constexpr std::uint32_t kColumns = 3;
  constexpr std::uint32_t kRows = 3;
  World world(noGravityConfig(1.0F / 120.0F, 8));
  std::vector<ParticleDesc> particles;
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t column = 0; column < kColumns; ++column) {
      particles.push_back({
          {1.2F * static_cast<float>(column), 1.2F * static_cast<float>(row), 0.0F},
          {},
          row == 0 && column == 0 ? 0.0F : 1.0F,
      });
    }
  }
  addParticles(&world, particles);
  std::vector<ClothDistanceConstraintDesc> constraints;
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t column = 0; column + 1 < kColumns; ++column) {
      // Stay above the fixture's initial 1.2 stretch ratio so P1-2
      // classification does not invalidate this P1-1 anisotropy assertion.
      constraints.push_back({row * kColumns + column, row * kColumns + column + 1, 1.0F, 0.0F, 1.6F,
                             ClothDirection::kWarp});
    }
  }
  for (std::uint32_t row = 0; row + 1 < kRows; ++row) {
    for (std::uint32_t column = 0; column < kColumns; ++column) {
      constraints.push_back({row * kColumns + column, (row + 1) * kColumns + column, 1.0F, 1.0e-2F,
                             2.0F, ClothDirection::kWeft});
    }
  }
  apx::ClothDistanceConstraintId first = UINT32_MAX;
  ASSERT_EQ(world.addClothDistanceConstraints(constraints.data(), constraints.size(), &first),
            WorldResult::kSuccess);
  ASSERT_TRUE(world.brokenClothDistanceConstraintIds().empty());
  ASSERT_EQ(world.step(1.0F / 120.0F), WorldResult::kSuccess);

  double warpStrain = 0.0;
  double weftStrain = 0.0;
  std::size_t warpCount = 0;
  std::size_t weftCount = 0;
  const auto& stored = world.clothDistanceConstraints();
  const auto& positions = world.particles().positions();
  for (std::size_t index = 0; index < stored.size(); ++index) {
    const Vec3& left = positions[stored.particleAIds()[index]];
    const Vec3& right = positions[stored.particleBIds()[index]];
    const float dx = left.x - right.x;
    const float dy = left.y - right.y;
    const float dz = left.z - right.z;
    const double strain = std::abs(std::sqrt(dx * dx + dy * dy + dz * dz) - 1.0F);
    if (stored.directions()[index] == static_cast<std::uint32_t>(ClothDirection::kWarp)) {
      EXPECT_FLOAT_EQ(stored.breakThresholds()[index], 1.6F);
      warpStrain += strain;
      ++warpCount;
    } else {
      EXPECT_FLOAT_EQ(stored.breakThresholds()[index], 2.0F);
      weftStrain += strain;
      ++weftCount;
    }
  }
  const double warpMean = warpStrain / static_cast<double>(warpCount);
  const double weftMean = weftStrain / static_cast<double>(weftCount);
  EXPECT_LE(warpMean, 0.02);
  EXPECT_GE(weftMean, 0.10);
  EXPECT_LT(warpMean, 0.25 * weftMean);
  EXPECT_TRUE(world.brokenClothDistanceConstraintIds().empty());
}

}  // namespace
