#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "core/world.h"

namespace apx {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void hashBytes(std::uint64_t& hash, const void* data, std::size_t size) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= kFnvPrime;
  }
}

void hashFloat(std::uint64_t& hash, float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  hashBytes(hash, &bits, sizeof(bits));
}

[[nodiscard]] std::uint64_t rawStateHash(const World& world) {
  std::uint64_t hash = kFnvOffsetBasis;
  const ParticleSoA& particles = world.particles();
  for (std::size_t index = 0; index < particles.size(); ++index) {
    const std::array<Vec3, 3> vectors{{
        particles.positions()[index],
        particles.previousPositions()[index],
        particles.velocities()[index],
    }};
    for (const Vec3& vector : vectors) {
      hashFloat(hash, vector.x);
      hashFloat(hash, vector.y);
      hashFloat(hash, vector.z);
    }
    hashFloat(hash, particles.invMasses()[index]);
  }
  for (const float lambda : world.distanceConstraints().lambdas()) {
    hashFloat(hash, lambda);
  }
  hashFloat(hash, world.accumulatedTime());
  const std::uint64_t completedSubsteps = world.completedSubstepCount();
  hashBytes(hash, &completedSubsteps, sizeof(completedSubsteps));
  return hash;
}

[[nodiscard]] std::vector<std::uint64_t> runDeterministicTrace() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = Vec3{0.25F, -9.81F, -0.125F};
  World world(config);

  std::vector<ParticleDesc> particles(16);
  for (std::size_t index = 0; index < particles.size(); ++index) {
    particles[index].position =
        Vec3{static_cast<float>(index) * 0.2F, 2.0F + static_cast<float>(index % 3) * 0.01F,
             static_cast<float>(index % 2) * 0.03F};
    particles[index].velocity =
        Vec3{static_cast<float>(index % 4) * 0.01F, 0.0F, -static_cast<float>(index % 5) * 0.005F};
    particles[index].invMass = index == 0 ? 0.0F : 1.0F;
  }
  ParticleId firstParticleId = std::numeric_limits<ParticleId>::max();
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticleId),
            WorldResult::kSuccess);
  EXPECT_EQ(firstParticleId, 0U);

  std::vector<DistanceConstraintDesc> constraints;
  constraints.reserve(particles.size() - 1);
  for (std::size_t index = 1; index < particles.size(); ++index) {
    constraints.push_back(DistanceConstraintDesc{
        static_cast<ParticleId>(index - 1),
        static_cast<ParticleId>(index),
        0.2F,
        1.0e-6F,
    });
  }
  DistanceConstraintId firstConstraintId = std::numeric_limits<DistanceConstraintId>::max();
  EXPECT_EQ(
      world.addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraintId),
      WorldResult::kSuccess);
  EXPECT_EQ(firstConstraintId, 0U);

  std::vector<std::uint64_t> frameHashes;
  frameHashes.reserve(60);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    std::uint32_t completedSubsteps = 0;
    EXPECT_EQ(world.step(config.fixedTimeStep * 2.0F, &completedSubsteps), WorldResult::kSuccess);
    EXPECT_EQ(completedSubsteps, 2U);
    frameHashes.push_back(rawStateHash(world));
  }
  return frameHashes;
}

TEST(FixedStepDeterminism, IdenticalInputProducesIdenticalRawStateHashForSixtyFrames) {
  const std::vector<std::uint64_t> firstRun = runDeterministicTrace();
  const std::vector<std::uint64_t> secondRun = runDeterministicTrace();

  ASSERT_EQ(firstRun.size(), 60U);
  EXPECT_EQ(firstRun, secondRun);
}

}  // namespace
}  // namespace apx
