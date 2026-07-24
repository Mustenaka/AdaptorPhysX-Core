#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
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

constexpr float kStepOneAbsoluteTolerance = 1.0e-5F;
constexpr float kStepOneRelativeTolerance = 1.0e-5F;
constexpr float kSixtyFrameAbsoluteTolerance = 1.0e-4F;
constexpr float kSixtyFrameRelativeTolerance = 1.0e-4F;

[[nodiscard]] std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

void populateMildScene(World* world) {
  constexpr std::size_t kWidth = 4;
  constexpr std::size_t kHeight = 3;
  std::vector<ParticleDesc> particles;
  particles.reserve(kWidth * kHeight);
  for (std::size_t row = 0; row < kHeight; ++row) {
    for (std::size_t column = 0; column < kWidth; ++column) {
      const std::size_t index = row * kWidth + column;
      ParticleDesc particle;
      particle.position = Vec3{
          static_cast<float>(column) * 0.4F,
          1.2F - static_cast<float>(row) * 0.35F + static_cast<float>((index * 7) % 5) * 0.002F,
          static_cast<float>((index * 3) % 4) * 0.015F};
      particle.velocity =
          Vec3{static_cast<float>(index % 3) * 0.01F, -static_cast<float>(index % 4) * 0.005F,
               static_cast<float>(index % 5) * -0.003F};
      particle.invMass = 1.0F;
      particles.push_back(particle);
    }
  }
  particles[0] = ParticleDesc{Vec3{-0.0F, 1.2F, -0.0F}, Vec3{-0.0F, 3.0F, -0.0F}, -0.0F};
  particles[kWidth - 1].invMass = 0.0F;

  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world->addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  ASSERT_EQ(firstParticle, 0U);

  std::vector<DistanceConstraintDesc> constraints;
  for (std::size_t row = 0; row < kHeight; ++row) {
    for (std::size_t column = 0; column + 1 < kWidth; ++column) {
      const auto particleA = static_cast<ParticleId>(row * kWidth + column);
      constraints.push_back(
          DistanceConstraintDesc{particleA, static_cast<ParticleId>(particleA + 1), 0.4F,
                                 (constraints.size() % 2 == 0) ? 1.0e-6F : 2.0e-6F});
    }
  }
  for (std::size_t row = 0; row + 1 < kHeight; ++row) {
    for (std::size_t column = 0; column < kWidth; ++column) {
      const auto particleA = static_cast<ParticleId>(row * kWidth + column);
      constraints.push_back(
          DistanceConstraintDesc{particleA, static_cast<ParticleId>(particleA + kWidth), 0.35F,
                                 (constraints.size() % 2 == 0) ? 1.0e-6F : 2.0e-6F});
    }
  }
  constraints.push_back(DistanceConstraintDesc{0, 5, 0.5315F, 3.0e-6F});
  constraints.push_back(DistanceConstraintDesc{6, 11, 0.5315F, 3.0e-6F});

  DistanceConstraintId firstConstraint = std::numeric_limits<DistanceConstraintId>::max();
  ASSERT_EQ(world->addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
            WorldResult::kSuccess);
  ASSERT_EQ(firstConstraint, 0U);
}

[[nodiscard]] std::vector<std::uint32_t> flattenSchedule(const World& world) {
  std::vector<std::uint32_t> order;
  for (const DistanceConstraintColorGroup& group :
       world.distanceConstraintSchedule().colorGroups()) {
    order.insert(order.end(), group.begin(), group.end());
  }
  return order;
}

[[nodiscard]] std::vector<std::uint32_t> scheduleOffsets(const World& world) {
  std::vector<std::uint32_t> offsets{0};
  for (const DistanceConstraintColorGroup& group :
       world.distanceConstraintSchedule().colorGroups()) {
    offsets.push_back(offsets.back() + static_cast<std::uint32_t>(group.size()));
  }
  return offsets;
}

void expectScalarWithin(float actual, float expected, float absoluteTolerance,
                        float relativeTolerance, float* maximumAbsoluteError) {
  const float absoluteError = std::fabs(actual - expected);
  *maximumAbsoluteError = std::max(*maximumAbsoluteError, absoluteError);
  const float allowed =
      absoluteTolerance + relativeTolerance * std::max(std::fabs(actual), std::fabs(expected));
  EXPECT_LE(absoluteError, allowed);
}

void expectSnapshotWithin(const DistancePipelineSnapshot& actual, const World& expected,
                          float absoluteTolerance, float relativeTolerance,
                          float* maximumAbsoluteError) {
  const ParticleSoA& particles = expected.particles();
  ASSERT_EQ(actual.positions.size(), particles.size());
  ASSERT_EQ(actual.previousPositions.size(), particles.size());
  ASSERT_EQ(actual.velocities.size(), particles.size());
  ASSERT_EQ(actual.inverseMasses.size(), particles.size());
  ASSERT_EQ(actual.lambdas.size(), expected.distanceConstraints().size());

  for (std::size_t index = 0; index < particles.size(); ++index) {
    const std::array<Vec3, 3> actualVectors{{
        actual.positions[index],
        actual.previousPositions[index],
        actual.velocities[index],
    }};
    const std::array<Vec3, 3> expectedVectors{{
        particles.positions()[index],
        particles.previousPositions()[index],
        particles.velocities()[index],
    }};
    for (std::size_t vectorIndex = 0; vectorIndex < actualVectors.size(); ++vectorIndex) {
      expectScalarWithin(actualVectors[vectorIndex].x, expectedVectors[vectorIndex].x,
                         absoluteTolerance, relativeTolerance, maximumAbsoluteError);
      expectScalarWithin(actualVectors[vectorIndex].y, expectedVectors[vectorIndex].y,
                         absoluteTolerance, relativeTolerance, maximumAbsoluteError);
      expectScalarWithin(actualVectors[vectorIndex].z, expectedVectors[vectorIndex].z,
                         absoluteTolerance, relativeTolerance, maximumAbsoluteError);
    }
    expectScalarWithin(actual.inverseMasses[index], particles.invMasses()[index], absoluteTolerance,
                       relativeTolerance, maximumAbsoluteError);
  }
  for (std::size_t index = 0; index < actual.lambdas.size(); ++index) {
    expectScalarWithin(actual.lambdas[index], expected.distanceConstraints().lambdas()[index],
                       absoluteTolerance, relativeTolerance, maximumAbsoluteError);
  }
}

void expectFixedParticleBitsExact(const DistancePipelineSnapshot& actual, const World& expected,
                                  std::size_t index) {
  const std::array<Vec3, 3> actualVectors{{
      actual.positions[index],
      actual.previousPositions[index],
      actual.velocities[index],
  }};
  const std::array<Vec3, 3> expectedVectors{{
      expected.particles().positions()[index],
      expected.particles().previousPositions()[index],
      expected.particles().velocities()[index],
  }};
  for (std::size_t vectorIndex = 0; vectorIndex < actualVectors.size(); ++vectorIndex) {
    EXPECT_EQ(floatBits(actualVectors[vectorIndex].x), floatBits(expectedVectors[vectorIndex].x));
    EXPECT_EQ(floatBits(actualVectors[vectorIndex].y), floatBits(expectedVectors[vectorIndex].y));
    EXPECT_EQ(floatBits(actualVectors[vectorIndex].z), floatBits(expectedVectors[vectorIndex].z));
  }
  EXPECT_EQ(floatBits(actual.inverseMasses[index]),
            floatBits(expected.particles().invMasses()[index]));
}

TEST(DistanceCpuCudaCrosscheck, MatchesStepOneAndSixtyFramesWithExactFixedAndDiscreteState) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = Vec3{0.15F, -9.81F, -0.05F};
  World cpuWorld(config);
  World cudaSource(config);
  populateMildScene(&cpuWorld);
  populateMildScene(&cudaSource);

  std::unique_ptr<CudaDistancePipeline> cudaPipeline;
  ASSERT_EQ(CudaDistancePipeline::create(cudaSource, &cudaPipeline), Result::kSuccess);
  ASSERT_NE(cudaPipeline, nullptr);
  EXPECT_EQ(cudaPipeline->particleCount(), cpuWorld.particles().size());
  EXPECT_EQ(cudaPipeline->constraintCount(), cpuWorld.distanceConstraints().size());
  EXPECT_EQ(cudaPipeline->constraintOrder(), flattenSchedule(cpuWorld));
  EXPECT_EQ(cudaPipeline->colorOffsets(), scheduleOffsets(cpuWorld));

  ASSERT_EQ(cpuWorld.step(config.fixedTimeStep), WorldResult::kSuccess);
  ASSERT_EQ(cudaPipeline->step(config.fixedTimeStep), Result::kSuccess);
  DistancePipelineSnapshot stepOneSnapshot;
  ASSERT_EQ(cudaPipeline->download(&stepOneSnapshot), Result::kSuccess);
  EXPECT_EQ(stepOneSnapshot.particleAIds, cpuWorld.distanceConstraints().particleAIds());
  EXPECT_EQ(stepOneSnapshot.particleBIds, cpuWorld.distanceConstraints().particleBIds());
  EXPECT_EQ(stepOneSnapshot.constraintOrder, flattenSchedule(cpuWorld));
  float stepOneMaximumAbsoluteError = 0.0F;
  expectSnapshotWithin(stepOneSnapshot, cpuWorld, kStepOneAbsoluteTolerance,
                       kStepOneRelativeTolerance, &stepOneMaximumAbsoluteError);
  expectFixedParticleBitsExact(stepOneSnapshot, cpuWorld, 0);
  expectFixedParticleBitsExact(stepOneSnapshot, cpuWorld, 3);
  RecordProperty("step_one_max_abs_error", stepOneMaximumAbsoluteError);

  for (std::uint32_t frame = 1; frame < 60; ++frame) {
    ASSERT_EQ(cpuWorld.step(config.fixedTimeStep), WorldResult::kSuccess);
    ASSERT_EQ(cudaPipeline->step(config.fixedTimeStep), Result::kSuccess);
  }
  DistancePipelineSnapshot finalSnapshot;
  ASSERT_EQ(cudaPipeline->download(&finalSnapshot), Result::kSuccess);
  float finalMaximumAbsoluteError = 0.0F;
  expectSnapshotWithin(finalSnapshot, cpuWorld, kSixtyFrameAbsoluteTolerance,
                       kSixtyFrameRelativeTolerance, &finalMaximumAbsoluteError);
  expectFixedParticleBitsExact(finalSnapshot, cpuWorld, 0);
  expectFixedParticleBitsExact(finalSnapshot, cpuWorld, 3);
  EXPECT_EQ(cudaPipeline->enqueuedLambdaClearCount(), 60U);
  RecordProperty("sixty_frame_max_abs_error", finalMaximumAbsoluteError);
}

}  // namespace
}  // namespace apx::compute
