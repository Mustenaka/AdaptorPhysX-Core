#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void hashBytes(std::uint64_t* hash, const void* data, std::size_t size) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    *hash ^= bytes[index];
    *hash *= kFnvPrime;
  }
}

void hashFloat(std::uint64_t* hash, float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  hashBytes(hash, &bits, sizeof(bits));
}

[[nodiscard]] std::uint64_t rawSnapshotHash(const DistancePipelineSnapshot& snapshot,
                                            const CudaDistancePipeline& pipeline) {
  std::uint64_t hash = kFnvOffsetBasis;
  for (std::size_t index = 0; index < snapshot.positions.size(); ++index) {
    const std::array<Vec3, 3> vectors{{
        snapshot.positions[index],
        snapshot.previousPositions[index],
        snapshot.velocities[index],
    }};
    for (const Vec3& value : vectors) {
      hashFloat(&hash, value.x);
      hashFloat(&hash, value.y);
      hashFloat(&hash, value.z);
    }
    hashFloat(&hash, snapshot.inverseMasses[index]);
  }
  for (const float lambda : snapshot.lambdas) {
    hashFloat(&hash, lambda);
  }
  hashBytes(&hash, snapshot.particleAIds.data(),
            snapshot.particleAIds.size() * sizeof(std::uint32_t));
  hashBytes(&hash, snapshot.particleBIds.data(),
            snapshot.particleBIds.size() * sizeof(std::uint32_t));
  hashBytes(&hash, snapshot.constraintOrder.data(),
            snapshot.constraintOrder.size() * sizeof(std::uint32_t));
  hashFloat(&hash, pipeline.accumulatedTime());
  const std::uint64_t completedSubsteps = pipeline.completedSubstepCount();
  hashBytes(&hash, &completedSubsteps, sizeof(completedSubsteps));
  return hash;
}

void populateScene(World* world) {
  std::vector<ParticleDesc> particles(16);
  for (std::size_t index = 0; index < particles.size(); ++index) {
    particles[index].position =
        Vec3{static_cast<float>(index) * 0.2F, 2.0F + static_cast<float>(index % 3) * 0.01F,
             static_cast<float>(index % 2) * 0.03F};
    particles[index].velocity =
        Vec3{static_cast<float>(index % 4) * 0.01F, 0.0F, -static_cast<float>(index % 5) * 0.005F};
    particles[index].invMass = index == 0 ? -0.0F : 1.0F;
  }
  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world->addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);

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
  DistanceConstraintId firstConstraint = std::numeric_limits<DistanceConstraintId>::max();
  ASSERT_EQ(world->addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
            WorldResult::kSuccess);
}

TEST(DistanceCudaDeterminism, IdenticalInputProducesIdenticalRawHashForSixtyFrames) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = Vec3{0.25F, -9.81F, -0.125F};
  World source(config);
  populateScene(&source);

  std::unique_ptr<CudaDistancePipeline> first;
  std::unique_ptr<CudaDistancePipeline> second;
  ASSERT_EQ(CudaDistancePipeline::create(source, &first), Result::kSuccess);
  ASSERT_EQ(CudaDistancePipeline::create(source, &second), Result::kSuccess);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    ASSERT_EQ(first->step(config.fixedTimeStep), Result::kSuccess);
    ASSERT_EQ(second->step(config.fixedTimeStep), Result::kSuccess);
  }

  DistancePipelineSnapshot firstSnapshot;
  DistancePipelineSnapshot secondSnapshot;
  ASSERT_EQ(first->download(&firstSnapshot), Result::kSuccess);
  ASSERT_EQ(second->download(&secondSnapshot), Result::kSuccess);
  EXPECT_EQ(rawSnapshotHash(firstSnapshot, *first), rawSnapshotHash(secondSnapshot, *second));
}

}  // namespace
}  // namespace apx::compute
