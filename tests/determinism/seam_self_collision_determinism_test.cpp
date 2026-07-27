#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/collision/collision_diagnostics.h"
#include "core/world.h"

namespace apx {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void hashBytes(std::uint64_t* hash, const void* data, std::size_t byteCount) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < byteCount; ++index) {
    *hash ^= bytes[index];
    *hash *= kFnvPrime;
  }
}

template <typename Element>
void hashVector(std::uint64_t* hash, const std::vector<Element>& values) {
  const std::size_t count = values.size();
  hashBytes(hash, &count, sizeof(count));
  if (!values.empty()) {
    hashBytes(hash, values.data(), values.size() * sizeof(Element));
  }
}

[[nodiscard]] World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = Vec3{0.0F, -0.25F, 0.0F};
  config.particleRadius = 0.1F;
  config.maximumParticleCapacity = 4;
  World world(config);
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{0.0F, 0.0F, 0.125F}, 1.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{-1.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
  }};
  ParticleId first = std::numeric_limits<ParticleId>::max();
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  const std::array<ClothDistanceConstraintDesc, 2> constraints{{
      {0, 1, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
      {0, 2, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
  }};
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  EXPECT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  return world;
}

[[nodiscard]] CutQuery query() {
  return CutQuery{
      Vec3{0.0F, -0.5F, 0.0F},
      Vec3{0.0F, 0.5F, 0.0F},
      Vec3{1.0F, 0.0F, 0.0F},
      0.01F,
  };
}

[[nodiscard]] std::uint64_t hashWorld(const World& world, const CutResult& cut,
                                      const CollisionDiagnostics& contacts) {
  std::uint64_t hash = kFnvOffset;
  hashVector(&hash, world.particles().positions());
  hashVector(&hash, world.particles().previousPositions());
  hashVector(&hash, world.particles().velocities());
  hashVector(&hash, world.particles().invMasses());
  hashVector(&hash, world.clothDistanceConstraints().particleAIds());
  hashVector(&hash, world.clothDistanceConstraints().particleBIds());
  hashVector(&hash, world.clothDistanceConstraints().activeFlags());
  hashVector(&hash, contacts.particlePairIds);
  hashVector(&hash, contacts.particleProxyIds);
  hashBytes(&hash, &cut, sizeof(cut));
  return hash;
}

[[nodiscard]] std::vector<std::uint64_t> runScene() {
  World world = makeWorld();
  CutResult cut{};
  EXPECT_EQ(world.cut(query(), &cut), WorldResult::kSuccess);
  std::vector<std::uint64_t> hashes;
  hashes.reserve(60);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    EXPECT_EQ(world.step(1.0F / 60.0F), WorldResult::kSuccess);
    CollisionDiagnostics contacts;
    EXPECT_EQ(world.collectCollisionDiagnostics(&contacts), WorldResult::kSuccess);
    hashes.push_back(hashWorld(world, cut, contacts));
  }
  return hashes;
}

[[nodiscard]] std::vector<std::uint64_t> runBrokenNeighborScene() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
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
  const ClothDistanceConstraintDesc constraint{0, 1, 0.01F, 0.0F, 2.0F, ClothDirection::kWarp};
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  EXPECT_EQ(world.addClothDistanceConstraints(&constraint, 1, &firstConstraint),
            WorldResult::kSuccess);
  EXPECT_GT(0.05F, 0.01F * 2.0F);

  const CutResult noCut{};
  std::vector<std::uint64_t> hashes;
  hashes.reserve(60);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    EXPECT_EQ(world.step(1.0F / 60.0F), WorldResult::kSuccess);
    CollisionDiagnostics contacts;
    EXPECT_EQ(world.collectCollisionDiagnostics(&contacts), WorldResult::kSuccess);
    hashes.push_back(hashWorld(world, noCut, contacts));
  }
  EXPECT_EQ(world.clothDistanceConstraints().activeFlags(), (std::vector<std::uint32_t>{0U}));
  return hashes;
}

TEST(SeamSelfCollisionDeterminism, RepeatedCpuRunsMatchEveryFrameForSixtyFrames) {
  EXPECT_EQ(runScene(), runScene());
}

TEST(SelfCollisionNeighborFilterDeterminism, BrokenEdgeSceneMatchesEveryFrameForSixtyFrames) {
  EXPECT_EQ(runBrokenNeighborScene(), runBrokenNeighborScene());
}

}  // namespace
}  // namespace apx
