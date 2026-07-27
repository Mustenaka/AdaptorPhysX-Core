#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

#if defined(NDEBUG)
constexpr std::uint32_t kWidth = 400;
constexpr std::uint32_t kHeight = 250;
constexpr std::uint32_t kWarmupFrameCount = 120;
constexpr std::uint32_t kSampleFrameCount = 600;
constexpr std::uint32_t kSubstepsPerFrame = 2;
constexpr std::uint32_t kSolverIterationCount = 8;
constexpr float kFixedTimeStep = 1.0F / 120.0F;
constexpr float kSpacing = 0.02F;
constexpr double kMedianGateMilliseconds = 8.0;
constexpr double kP95GateMilliseconds = 16.667;
constexpr std::size_t kParticleCount =
    static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight);
constexpr std::size_t kConstraintCount = static_cast<std::size_t>(kHeight) * (kWidth - 1) +
                                         static_cast<std::size_t>(kHeight - 1) * kWidth;

static_assert(kParticleCount == 100000);
static_assert(kConstraintCount == 199350);

[[nodiscard]] World makeBenchmarkWorld() {
  WorldConfig config{};
  config.fixedTimeStep = kFixedTimeStep;
  config.solverIterations = kSolverIterationCount;
  config.gravity = Vec3{0.0F, -9.81F, 0.0F};
  config.initialParticleCapacity = kParticleCount;
  config.particleRadius = 0.0F;
  World world(config);

  std::vector<ParticleDesc> particles;
  particles.reserve(kParticleCount);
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
  if (world.addParticles(particles.data(), particles.size(), &firstParticle) !=
          WorldResult::kSuccess ||
      firstParticle != 0U) {
    return World{};
  }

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
  DistanceConstraintId firstConstraint = std::numeric_limits<DistanceConstraintId>::max();
  if (constraints.size() != kConstraintCount ||
      world.addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint) !=
          WorldResult::kSuccess ||
      firstConstraint != 0U) {
    return World{};
  }
  return world;
}

[[nodiscard]] double percentile95(const std::vector<double>& sortedSamples) {
  const std::size_t nearestRank = (sortedSamples.size() * 95U + 99U) / 100U;
  return sortedSamples[nearestRank - 1U];
}
#endif

TEST(CudaDistanceHundredThousandBenchmark, MeetsPhaseZeroDl5ResidentPerformanceGate) {
#if !defined(NDEBUG)
  GTEST_SKIP() << "DL-5 performance thresholds are enforced by Release builds only";
#else
  World source = makeBenchmarkWorld();
  ASSERT_EQ(source.particles().size(), kParticleCount);
  ASSERT_EQ(source.distanceConstraints().size(), kConstraintCount);
  ASSERT_FLOAT_EQ(source.config().particleRadius, 0.0F);

  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(source, &pipeline), Result::kSuccess);
  ASSERT_NE(pipeline, nullptr);

  const float frameDeltaTime = kFixedTimeStep * static_cast<float>(kSubstepsPerFrame);
  for (std::uint32_t frame = 0; frame < kWarmupFrameCount; ++frame) {
    std::uint32_t completedSubsteps = 0;
    ASSERT_EQ(pipeline->step(frameDeltaTime, &completedSubsteps), Result::kSuccess);
    ASSERT_EQ(completedSubsteps, kSubstepsPerFrame);
    ASSERT_EQ(pipeline->sync(), Result::kSuccess);
  }

  std::vector<double> samples;
  samples.reserve(kSampleFrameCount);
  for (std::uint32_t frame = 0; frame < kSampleFrameCount; ++frame) {
    std::uint32_t completedSubsteps = 0;
    const auto begin = std::chrono::steady_clock::now();
    const Result stepResult = pipeline->step(frameDeltaTime, &completedSubsteps);
    const Result syncResult = pipeline->sync();
    const auto end = std::chrono::steady_clock::now();

    ASSERT_EQ(stepResult, Result::kSuccess);
    ASSERT_EQ(completedSubsteps, kSubstepsPerFrame);
    ASSERT_EQ(syncResult, Result::kSuccess);
    samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
  }

  std::sort(samples.begin(), samples.end());
  const double medianMilliseconds =
      (samples[kSampleFrameCount / 2U - 1U] + samples[kSampleFrameCount / 2U]) * 0.5;
  const double p95Milliseconds = percentile95(samples);
  const double medianFramesPerSecond = 1000.0 / medianMilliseconds;
  // The hardware baseline is informational; only ROADMAP DL-5's absolute budget is authoritative.
  const bool gatePassed =
      medianMilliseconds <= kMedianGateMilliseconds && p95Milliseconds < kP95GateMilliseconds;

  std::cout << std::fixed << std::setprecision(4)
            << "APX_PERF_JSON {\"schema_version\":1,"
               "\"benchmark\":\"phase0_dl5_pure_distance_100k\","
               "\"configuration\":\"Release\","
               "\"particles\":"
            << kParticleCount << ",\"constraints\":" << kConstraintCount
            << ",\"fixed_dt_numerator\":1,\"fixed_dt_denominator\":120"
            << ",\"substeps_per_frame\":" << kSubstepsPerFrame
            << ",\"solver_iterations\":" << kSolverIterationCount
            << ",\"collision\":false,\"warmup_frames\":" << kWarmupFrameCount
            << ",\"sample_frames\":" << kSampleFrameCount
            << ",\"timing_scope\":\"step+sync\",\"median_ms\":" << medianMilliseconds
            << ",\"p95_ms\":" << p95Milliseconds << ",\"median_fps\":" << medianFramesPerSecond
            << ",\"median_gate_ms\":" << kMedianGateMilliseconds
            << ",\"p95_exclusive_gate_ms\":" << kP95GateMilliseconds
            << ",\"gate_pass\":" << (gatePassed ? "true" : "false") << "}\n";

  EXPECT_LE(medianMilliseconds, kMedianGateMilliseconds);
  EXPECT_LT(p95Milliseconds, kP95GateMilliseconds);

  // The only readback is deliberately after the measured resident interval.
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
  for (float lambda : snapshot.lambdas) {
    ASSERT_TRUE(std::isfinite(lambda));
  }
#endif
}

}  // namespace
}  // namespace apx::compute
