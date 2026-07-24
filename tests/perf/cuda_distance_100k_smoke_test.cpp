#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

TEST(CudaDistanceHundredThousandSmoke,
     RunsResidentTwoSubstepEightIterationGridAndReadsBackOnlyAfterHotLoop) {
  constexpr std::uint32_t kWidth = 400;
  constexpr std::uint32_t kHeight = 250;
  constexpr std::size_t kParticleCount =
      static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight);
  constexpr std::size_t kConstraintCount = static_cast<std::size_t>(kHeight) * (kWidth - 1) +
                                           static_cast<std::size_t>(kHeight - 1) * kWidth;
  static_assert(kParticleCount == 100000);
  static_assert(kConstraintCount == 199350);

  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = Vec3{0.0F, -9.81F, 0.0F};
  config.initialParticleCapacity = kParticleCount;
  World source(config);

  std::vector<ParticleDesc> particles;
  particles.reserve(kParticleCount);
  constexpr float kSpacing = 0.02F;
  for (std::uint32_t row = 0; row < kHeight; ++row) {
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      particles.push_back(ParticleDesc{
          Vec3{static_cast<float>(column) * kSpacing, 5.0F - static_cast<float>(row) * kSpacing,
               0.0F},
          Vec3{},
          row == 0 ? 0.0F : 1.0F,
      });
    }
  }
  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(source.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  ASSERT_EQ(firstParticle, 0U);

  std::vector<DistanceConstraintDesc> constraints;
  constraints.reserve(kConstraintCount);
  for (std::uint32_t row = 0; row < kHeight; ++row) {
    for (std::uint32_t column = 0; column + 1 < kWidth; ++column) {
      const ParticleId particle = row * kWidth + column;
      constraints.push_back(DistanceConstraintDesc{particle, particle + 1, kSpacing, 0.0F});
    }
  }
  for (std::uint32_t row = 0; row + 1 < kHeight; ++row) {
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      const ParticleId particle = row * kWidth + column;
      constraints.push_back(DistanceConstraintDesc{particle, particle + kWidth, kSpacing, 0.0F});
    }
  }
  ASSERT_EQ(constraints.size(), kConstraintCount);
  DistanceConstraintId firstConstraint = std::numeric_limits<DistanceConstraintId>::max();
  ASSERT_EQ(source.addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
            WorldResult::kSuccess);
  ASSERT_EQ(firstConstraint, 0U);

  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(source, &pipeline), Result::kSuccess);
  ASSERT_NE(pipeline, nullptr);
  EXPECT_EQ(pipeline->particleCount(), kParticleCount);
  EXPECT_EQ(pipeline->constraintCount(), kConstraintCount);

  // No download occurs in this hot loop. The one readback below is validation
  // and is outside the resident stepping interval.
  constexpr std::uint32_t kSmokeFrames = 3;
  for (std::uint32_t frame = 0; frame < kSmokeFrames; ++frame) {
    std::uint32_t completedSubsteps = 0;
    ASSERT_EQ(pipeline->step(config.fixedTimeStep * 2.0F, &completedSubsteps), Result::kSuccess);
    ASSERT_EQ(completedSubsteps, 2U);
  }
  ASSERT_EQ(pipeline->sync(), Result::kSuccess);
  EXPECT_EQ(pipeline->completedSubstepCount(), kSmokeFrames * 2U);
  EXPECT_EQ(pipeline->enqueuedLambdaClearCount(), kSmokeFrames * 2U);

  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(pipeline->download(&snapshot), Result::kSuccess);
  ASSERT_EQ(snapshot.positions.size(), kParticleCount);
  ASSERT_EQ(snapshot.lambdas.size(), kConstraintCount);
  for (const Vec3& position : snapshot.positions) {
    ASSERT_TRUE(isFinite(position));
  }
  for (const Vec3& velocity : snapshot.velocities) {
    ASSERT_TRUE(isFinite(velocity));
  }
  for (const float lambda : snapshot.lambdas) {
    ASSERT_TRUE(std::isfinite(lambda));
  }
}

}  // namespace
}  // namespace apx::compute
