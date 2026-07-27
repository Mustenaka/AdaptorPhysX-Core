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
#include "core/collision/collision_diagnostics.h"
#include "core/world.h"

namespace apx::compute {
namespace {

#if defined(NDEBUG)
constexpr std::uint32_t kWidth = 400;
constexpr std::uint32_t kHeight = 250;
constexpr std::uint32_t kSeamColumn = 200;
constexpr std::size_t kInitialParticleCount = static_cast<std::size_t>(kWidth) * kHeight;
constexpr std::size_t kSplitParticleCount = kHeight;
constexpr std::size_t kActiveParticleCount = kInitialParticleCount + kSplitParticleCount;
constexpr std::size_t kClothConstraintCount = static_cast<std::size_t>(kHeight) * 2U;
constexpr std::uint32_t kWarmupFrameCount = 120;
constexpr std::uint32_t kSampleFrameCount = 600;
constexpr std::uint32_t kSubstepsPerFrame = 2;
constexpr std::uint32_t kSolverIterationCount = 1;
constexpr float kFixedTimeStep = 1.0F / 120.0F;
constexpr float kSpacing = 0.03F;
constexpr float kParticleRadius = 0.01F;
constexpr float kCutRadius = 0.001F;
constexpr double kMedianGateMilliseconds = 16.667;
constexpr double kP95GateMilliseconds = 33.334;

static_assert(kInitialParticleCount == 100000);
static_assert(kSplitParticleCount == 250);
static_assert(kActiveParticleCount == 100250);

[[nodiscard]] World makeBenchmarkWorld() {
  WorldConfig config{};
  config.fixedTimeStep = kFixedTimeStep;
  config.solverIterations = kSolverIterationCount;
  config.gravity = Vec3{};
  config.initialParticleCapacity = kInitialParticleCount;
  config.particleRadius = kParticleRadius;
  config.maximumParticleCapacity = kActiveParticleCount;
  World world(config);

  std::vector<ParticleDesc> particles(kInitialParticleCount);
  for (std::uint32_t row = 0; row < kHeight; ++row) {
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      const std::size_t id = static_cast<std::size_t>(row) * kWidth + column;
      particles[id].position = Vec3{
          (static_cast<float>(column) - static_cast<float>(kSeamColumn)) * kSpacing,
          static_cast<float>(row) * kSpacing,
          0.0F,
      };
      particles[id].velocity = Vec3{};
      particles[id].invMass = 1.0F;
    }
  }
  ParticleId firstParticle = std::numeric_limits<ParticleId>::max();
  if (world.addParticles(particles.data(), particles.size(), &firstParticle) !=
          WorldResult::kSuccess ||
      firstParticle != 0U) {
    return World{};
  }

  std::vector<ClothDistanceConstraintDesc> constraints;
  constraints.reserve(kClothConstraintCount);
  for (std::uint32_t row = 0; row < kHeight; ++row) {
    const ParticleId seam = row * kWidth + kSeamColumn;
    constraints.push_back({seam, seam - 1U, kSpacing, 1.0e-5F, 100.0F, ClothDirection::kWarp});
    constraints.push_back({seam, seam + 1U, kSpacing, 1.0e-5F, 100.0F, ClothDirection::kWarp});
  }
  ClothDistanceConstraintId firstConstraint = std::numeric_limits<ClothDistanceConstraintId>::max();
  if (world.addClothDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint) !=
          WorldResult::kSuccess ||
      firstConstraint != 0U) {
    return World{};
  }
  return world;
}

[[nodiscard]] CutQuery seamQuery() {
  return CutQuery{
      Vec3{0.0F, -kSpacing, 0.0F},
      Vec3{0.0F, static_cast<float>(kHeight) * kSpacing, 0.0F},
      Vec3{1.0F, 0.0F, 0.0F},
      kCutRadius,
  };
}

[[nodiscard]] double percentile95(const std::vector<double>& sortedSamples) {
  const std::size_t nearestRank = (sortedSamples.size() * 95U + 99U) / 100U;
  return sortedSamples[nearestRank - 1U];
}
#endif

TEST(CudaSeamSelfCollisionHundredThousandBenchmark, MeetsPhaseOneStableRealtimeGate) {
#if !defined(NDEBUG)
  GTEST_SKIP() << "Phase 1 performance thresholds are enforced by Release builds only";
#else
  ASSERT_GT(kSpacing - 2.0F * kParticleRadius, kCutRadius);
  World source = makeBenchmarkWorld();
  ASSERT_EQ(source.particles().size(), kInitialParticleCount);
  ASSERT_EQ(source.clothDistanceConstraints().size(), kClothConstraintCount);
  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(source, &pipeline), Result::kSuccess);

  const BackendStats statsBeforeCut = pipeline->backendStats();
  CutResult cut{};
  const auto cutBegin = std::chrono::steady_clock::now();
  ASSERT_EQ(pipeline->cut(seamQuery(), &cut), Result::kSuccess);
  const auto cutEnd = std::chrono::steady_clock::now();
  const BackendStats statsAfterCut = pipeline->backendStats();
  const double cutMilliseconds =
      std::chrono::duration<double, std::milli>(cutEnd - cutBegin).count();
  ASSERT_EQ(cut.cutId, 0U);
  ASSERT_EQ(cut.cutConstraintCount, 0U);
  ASSERT_EQ(cut.splitParticleCount, kSplitParticleCount);
  ASSERT_EQ(cut.firstSplitParticleId, kInitialParticleCount);
  ASSERT_EQ(pipeline->particleCount(), kActiveParticleCount);
  ASSERT_EQ(statsAfterCut.liveBuffers, statsBeforeCut.liveBuffers);
  ASSERT_EQ(statsAfterCut.allocatedBytes, statsBeforeCut.allocatedBytes);

  CollisionDiagnostics contacts;
  ASSERT_EQ(pipeline->collectCollisionDiagnostics(&contacts), Result::kSuccess);
  ASSERT_EQ(contacts.particlePairIds.size(), kSplitParticleCount);
  ASSERT_TRUE(contacts.particleProxyIds.empty());
  for (std::uint32_t row = 0; row < kHeight; ++row) {
    const ParticleId sourceId = row * kWidth + kSeamColumn;
    const ParticleId splitId = static_cast<ParticleId>(kInitialParticleCount + row);
    EXPECT_EQ(contacts.particlePairIds[row], makeParticlePairContactId(sourceId, splitId));
  }

  const float frameDeltaTime = kFixedTimeStep * static_cast<float>(kSubstepsPerFrame);
  for (std::uint32_t frame = 0; frame < kWarmupFrameCount; ++frame) {
    ASSERT_EQ(pipeline->step(frameDeltaTime), Result::kSuccess);
    ASSERT_EQ(pipeline->sync(), Result::kSuccess);
  }

  std::vector<double> samples;
  samples.reserve(kSampleFrameCount);
  for (std::uint32_t frame = 0; frame < kSampleFrameCount; ++frame) {
    const auto begin = std::chrono::steady_clock::now();
    const Result stepResult = pipeline->step(frameDeltaTime);
    const Result syncResult = pipeline->sync();
    const auto end = std::chrono::steady_clock::now();
    ASSERT_EQ(stepResult, Result::kSuccess);
    ASSERT_EQ(syncResult, Result::kSuccess);
    samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
  }
  std::sort(samples.begin(), samples.end());
  const double medianMilliseconds =
      (samples[kSampleFrameCount / 2U - 1U] + samples[kSampleFrameCount / 2U]) * 0.5;
  const double p95Milliseconds = percentile95(samples);
  const bool gatePassed =
      medianMilliseconds <= kMedianGateMilliseconds && p95Milliseconds <= kP95GateMilliseconds;
  std::cout << std::fixed << std::setprecision(4)
            << "APX_PERF_JSON {\"schema_version\":1,"
               "\"benchmark\":\"phase1_seam_self_collision_100k\","
               "\"configuration\":\"Release\",\"initial_particles\":"
            << kInitialParticleCount << ",\"split_particles\":" << kSplitParticleCount
            << ",\"active_particles\":" << kActiveParticleCount
            << ",\"cloth_constraints\":" << kClothConstraintCount
            << ",\"cut_event_ms\":" << cutMilliseconds << ",\"cut_device_reallocation\":false"
            << ",\"fixed_dt_numerator\":1,\"fixed_dt_denominator\":120"
            << ",\"substeps_per_frame\":" << kSubstepsPerFrame
            << ",\"solver_iterations\":" << kSolverIterationCount
            << ",\"collision\":true,\"warmup_frames\":" << kWarmupFrameCount
            << ",\"sample_frames\":" << kSampleFrameCount
            << ",\"timing_scope\":\"step+sync\",\"median_ms\":" << medianMilliseconds
            << ",\"p95_ms\":" << p95Milliseconds
            << ",\"median_fps\":" << 1000.0 / medianMilliseconds
            << ",\"median_gate_ms\":" << kMedianGateMilliseconds
            << ",\"p95_gate_ms\":" << kP95GateMilliseconds
            << ",\"gate_pass\":" << (gatePassed ? "true" : "false") << "}\n";
  EXPECT_LE(medianMilliseconds, kMedianGateMilliseconds);
  EXPECT_LE(p95Milliseconds, kP95GateMilliseconds);

  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(pipeline->download(&snapshot), Result::kSuccess);
  ASSERT_EQ(snapshot.positions.size(), kActiveParticleCount);
  for (const Vec3& position : snapshot.positions) {
    ASSERT_TRUE(isFinite(position));
  }
#endif
}

}  // namespace
}  // namespace apx::compute
