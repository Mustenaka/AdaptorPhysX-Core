#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

#if defined(NDEBUG)
constexpr std::uint32_t kParticleCount = 100000;
constexpr std::uint32_t kWarmupFrames = 120;
constexpr std::uint32_t kSampleFrames = 600;
constexpr float kFixedTimeStep = 1.0F / 120.0F;
constexpr double kMedianGateMilliseconds = 16.667;
constexpr double kP95GateMilliseconds = 33.334;

World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = kFixedTimeStep;
  config.solverIterations = 1;
  config.gravity = Vec3{0.0F, -9.81F, 0.0F};
  config.initialParticleCapacity = kParticleCount;
  World world(config);
  std::vector<ParticleDesc> particles(kParticleCount);
  for (std::uint32_t id = 0; id < kParticleCount; ++id) {
    particles[id] = ParticleDesc{
        Vec3{static_cast<float>(id % 400U) * 0.01F, static_cast<float>(id / 400U) * 0.01F, 0.0F},
        Vec3{},
        1.0F,
    };
  }
  ParticleId first = UINT32_MAX;
  if (world.addParticles(particles.data(), particles.size(), &first) != WorldResult::kSuccess ||
      first != 0U) {
    return World{};
  }
  return world;
}

double percentile95(const std::vector<double>& sortedSamples) {
  const std::size_t rank = (sortedSamples.size() * 95U + 99U) / 100U;
  return sortedSamples[rank - 1U];
}
#endif

TEST(CudaKinematicTargetHundredThousandBenchmark, TargetUpdateAndTwoSubstepsMeetRealtimeGate) {
#if !defined(NDEBUG)
  GTEST_SKIP() << "Phase 1 performance thresholds are enforced by Release builds only";
#else
  World source = makeWorld();
  ASSERT_EQ(source.particles().size(), kParticleCount);
  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(source, &pipeline), Result::kSuccess);

  const auto runFrame = [&](std::uint32_t frame) {
    const KinematicTarget target{
        kParticleCount / 2U,
        1U,
        Vec3{2.0F + static_cast<float>(frame) * 0.0001F, 1.0F, -0.5F},
    };
    EXPECT_EQ(pipeline->setKinematicTargets(&target, 1), Result::kSuccess);
    EXPECT_EQ(pipeline->step(1.0F / 60.0F), Result::kSuccess);
    EXPECT_EQ(pipeline->sync(), Result::kSuccess);
  };
  for (std::uint32_t frame = 0; frame < kWarmupFrames; ++frame) {
    runFrame(frame);
  }

  std::vector<double> samples;
  samples.reserve(kSampleFrames);
  for (std::uint32_t frame = 0; frame < kSampleFrames; ++frame) {
    const auto begin = std::chrono::steady_clock::now();
    runFrame(kWarmupFrames + frame);
    const auto end = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
  }
  std::sort(samples.begin(), samples.end());
  const double median = samples[samples.size() / 2U];
  const double p95 = percentile95(samples);
  std::cout << std::fixed << std::setprecision(4)
            << "P1-6 100k target+2substeps median_ms=" << median << " p95_ms=" << p95 << '\n';
  EXPECT_LE(median, kMedianGateMilliseconds);
  EXPECT_LE(p95, kP95GateMilliseconds);
#endif
}

}  // namespace
}  // namespace apx::compute
