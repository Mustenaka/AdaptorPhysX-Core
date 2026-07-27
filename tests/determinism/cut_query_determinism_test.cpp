#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/world.h"

namespace apx {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void hashBytes(std::uint64_t& hash, const void* data, std::size_t size) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= kFnvPrime;
  }
}

template <typename Element>
void hashVector(std::uint64_t& hash, const std::vector<Element>& values) {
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
  config.gravity = {0.0F, -0.25F, 0.0F};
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
      {0, 1, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
      {0, 2, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWarp},
      {0, 3, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWeft},
      {0, 4, 1.0F, 1.0e-5F, 100.0F, ClothDirection::kWeft},
  }};
  ClothDistanceConstraintId firstConstraint = UINT32_MAX;
  EXPECT_EQ(
      world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
      WorldResult::kSuccess);
  return world;
}

[[nodiscard]] CutQuery cutQuery() {
  return CutQuery{
      {0.0F, -2.0F, 0.0F},
      {0.0F, 2.0F, 0.0F},
      {2.0F, 0.0F, 0.0F},
      0.1F,
  };
}

[[nodiscard]] std::uint64_t stateHash(const World& world, const CutResult& cut) {
  std::uint64_t hash = kFnvOffsetBasis;
  hashVector(hash, world.particles().positions());
  hashVector(hash, world.particles().previousPositions());
  hashVector(hash, world.particles().velocities());
  hashVector(hash, world.particles().invMasses());
  hashVector(hash, world.clothDistanceConstraints().particleAIds());
  hashVector(hash, world.clothDistanceConstraints().particleBIds());
  hashVector(hash, world.clothDistanceConstraints().activeFlags());
  hashVector(hash, world.clothDistanceConstraints().lambdas());
  for (const ConstraintColorGroup& group : world.clothDistanceConstraintSchedule().colorGroups()) {
    hashVector(hash, group);
  }
  hashBytes(hash, &cut.cutId, sizeof(cut.cutId));
  hashBytes(hash, &cut.cutConstraintCount, sizeof(cut.cutConstraintCount));
  hashBytes(hash, &cut.splitParticleCount, sizeof(cut.splitParticleCount));
  hashBytes(hash, &cut.firstSplitParticleId, sizeof(cut.firstSplitParticleId));
  return hash;
}

[[nodiscard]] std::vector<std::uint64_t> runTrace() {
  World world = makeWorld();
  CutResult cut{};
  EXPECT_EQ(world.cut(cutQuery(), &cut), WorldResult::kSuccess);
  std::vector<std::uint64_t> trace;
  trace.reserve(60);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    EXPECT_EQ(world.step(1.0F / 60.0F), WorldResult::kSuccess);
    trace.push_back(stateHash(world, cut));
  }
  return trace;
}

TEST(CutQueryDeterminism, RepeatedCpuRunsMatchCompleteTopologyAndStateForSixtyFrames) {
  EXPECT_EQ(runTrace(), runTrace());
}

}  // namespace
}  // namespace apx
