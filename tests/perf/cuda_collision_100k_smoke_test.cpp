#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

TEST(CudaCollisionHundredThousandSmoke, BuildsHashAndRunsJacobiWithoutHostReadbackInHotLoop) {
  constexpr std::uint32_t kColumns = 400;
  constexpr std::uint32_t kRows = 250;
  constexpr std::uint32_t kParticleCount = kColumns * kRows;
  constexpr std::uint32_t kWarmupFrames = 3;
  constexpr std::uint32_t kSampleFrames = 12;

  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 1;
  config.gravity = Vec3{};
  config.initialParticleCapacity = kParticleCount;
  config.particleRadius = 0.01F;
  World world(config);

  std::vector<ParticleDesc> particles(kParticleCount);
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t column = 0; column < kColumns; ++column) {
      const std::size_t index = static_cast<std::size_t>(row) * kColumns + column;
      particles[index].position =
          Vec3{0.03F * static_cast<float>(column), 0.03F * static_cast<float>(row), 0.0F};
      particles[index].velocity = Vec3{};
      particles[index].invMass = 1.0F;
    }
  }
  ParticleId first = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);

  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(world, &pipeline), Result::kSuccess);
  for (std::uint32_t frame = 0; frame < kWarmupFrames; ++frame) {
    ASSERT_EQ(pipeline->step(config.fixedTimeStep), Result::kSuccess);
    ASSERT_EQ(pipeline->sync(), Result::kSuccess);
  }

  std::vector<double> samples;
  samples.reserve(kSampleFrames);
  for (std::uint32_t frame = 0; frame < kSampleFrames; ++frame) {
    const auto begin = std::chrono::steady_clock::now();
    ASSERT_EQ(pipeline->step(config.fixedTimeStep), Result::kSuccess);
    ASSERT_EQ(pipeline->sync(), Result::kSuccess);
    const auto end = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
  }
  std::sort(samples.begin(), samples.end());
  const double medianMilliseconds = samples[samples.size() / 2];
  const std::size_t p95Index =
      std::min(samples.size() - 1, (samples.size() * 95U + 99U) / 100U - 1U);
  const double p95Milliseconds = samples[p95Index];
  std::cout << "APX_COLLISION_PERF particles=" << kParticleCount
            << " substeps_per_frame=1 iterations=1 median_ms=" << medianMilliseconds
            << " p95_ms=" << p95Milliseconds << '\n';
  EXPECT_LT(p95Milliseconds, 1000.0);

  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(pipeline->download(&snapshot), Result::kSuccess);
  ASSERT_EQ(snapshot.positions.size(), kParticleCount);
  for (const Vec3& position : snapshot.positions) {
    ASSERT_TRUE(std::isfinite(position.x));
    ASSERT_TRUE(std::isfinite(position.y));
    ASSERT_TRUE(std::isfinite(position.z));
  }
}

}  // namespace
}  // namespace apx::compute
