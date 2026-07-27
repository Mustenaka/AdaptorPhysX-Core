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
constexpr std::uint32_t kBrokenIdQuerySampleCount = 21;
constexpr std::uint32_t kRenderReadbackSampleCount = 21;
constexpr std::uint32_t kSubstepsPerFrame = 2;
constexpr std::uint32_t kSolverIterationCount = 8;
constexpr float kFixedTimeStep = 1.0F / 120.0F;
constexpr float kSpacing = 0.02F;
constexpr double kMedianGateMilliseconds = 8.0;
constexpr double kP95GateMilliseconds = 16.667;
constexpr std::size_t kParticleCount = static_cast<std::size_t>(kWidth) * kHeight;
constexpr std::size_t kRenderBindingCount = kParticleCount;
constexpr std::size_t kRenderTriangleCount =
    static_cast<std::size_t>(kHeight - 1) * (kWidth - 1) * 2U;
constexpr std::size_t kWarpCount = static_cast<std::size_t>(kHeight) * (kWidth - 1);
constexpr std::size_t kWeftCount = static_cast<std::size_t>(kHeight - 1) * kWidth;
constexpr std::size_t kShearCount = static_cast<std::size_t>(kHeight - 1) * (kWidth - 1);
constexpr std::size_t kClothConstraintCount = kWarpCount + kWeftCount + kShearCount;
constexpr std::size_t kBendConstraintCount = static_cast<std::size_t>(kHeight - 2) * (kWidth - 1) +
                                             static_cast<std::size_t>(kHeight - 1) * (kWidth - 2) +
                                             kShearCount;

static_assert(kParticleCount == 100000);
static_assert(kWarpCount == 99750);
static_assert(kWeftCount == 99600);
static_assert(kShearCount == 99351);
static_assert(kClothConstraintCount == 298701);
static_assert(kBendConstraintCount == 297405);
static_assert(kRenderTriangleCount == 198702);

[[nodiscard]] float distance(const std::vector<ParticleDesc>& particles, ParticleId left,
                             ParticleId right) {
  const Vec3 delta{
      particles[left].position.x - particles[right].position.x,
      particles[left].position.y - particles[right].position.y,
      particles[left].position.z - particles[right].position.z,
  };
  return std::sqrt(delta.x * delta.x + delta.y * delta.y + delta.z * delta.z);
}

[[nodiscard]] World makeBenchmarkWorld() {
  WorldConfig config{};
  config.fixedTimeStep = kFixedTimeStep;
  config.solverIterations = kSolverIterationCount;
  config.gravity = {0.0F, -9.81F, 0.0F};
  config.initialParticleCapacity = kParticleCount;
  config.maximumParticleCapacity = kParticleCount;
  World world(config);
  std::vector<ParticleDesc> particles;
  particles.reserve(kParticleCount);
  for (std::uint32_t row = 0; row < kHeight; ++row) {
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      const std::uint32_t stableId = row * kWidth + column;
      particles.push_back({
          {static_cast<float>(column) * kSpacing, 5.0F - static_cast<float>(row) * kSpacing,
           0.0001F * static_cast<float>((stableId * 17U) % 13U)},
          {},
          row == 0 ? 0.0F : 1.0F,
      });
    }
  }
  ParticleId firstParticle = UINT32_MAX;
  if (world.addParticles(particles.data(), particles.size(), &firstParticle) !=
          WorldResult::kSuccess ||
      firstParticle != 0) {
    return World{};
  }

  std::vector<ClothDistanceConstraintDesc> cloth;
  cloth.reserve(kClothConstraintCount);
  for (std::uint32_t row = 0; row < kHeight; ++row) {
    for (std::uint32_t column = 0; column + 1 < kWidth; ++column) {
      const ParticleId left = row * kWidth + column;
      const ParticleId right = left + 1;
      cloth.push_back(
          {left, right, distance(particles, left, right), 1.0e-7F, 100.0F, ClothDirection::kWarp});
    }
  }
  for (std::uint32_t row = 0; row + 1 < kHeight; ++row) {
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      const ParticleId top = row * kWidth + column;
      const ParticleId bottom = top + kWidth;
      cloth.push_back(
          {top, bottom, distance(particles, top, bottom), 2.0e-6F, 100.0F, ClothDirection::kWeft});
    }
  }
  const std::uint32_t shearFirst = static_cast<std::uint32_t>(cloth.size());
  for (std::uint32_t row = 0; row + 1 < kHeight; ++row) {
    for (std::uint32_t column = 0; column + 1 < kWidth; ++column) {
      const ParticleId topLeft = row * kWidth + column;
      const ParticleId bottomRight = topLeft + kWidth + 1;
      cloth.push_back({topLeft, bottomRight, distance(particles, topLeft, bottomRight), 5.0e-6F,
                       100.0F, ClothDirection::kShear});
    }
  }
  ClothDistanceConstraintId firstCloth = UINT32_MAX;
  if (cloth.size() != kClothConstraintCount ||
      world.addClothDistanceConstraints(cloth.data(), cloth.size(), &firstCloth) !=
          WorldResult::kSuccess ||
      firstCloth != 0) {
    return World{};
  }

  std::vector<BendConstraintDesc> bends;
  bends.reserve(kBendConstraintCount);
  for (std::uint32_t row = 0; row + 1 < kHeight; ++row) {
    for (std::uint32_t column = 0; column + 1 < kWidth; ++column) {
      const ParticleId topLeft = row * kWidth + column;
      bends.push_back({
          topLeft + 1,
          topLeft + kWidth,
          topLeft,
          topLeft + kWidth + 1,
          shearFirst + row * (kWidth - 1) + column,
          1.0e-4F,
      });
    }
  }
  for (std::uint32_t row = 1; row + 1 < kHeight; ++row) {
    for (std::uint32_t column = 0; column + 1 < kWidth; ++column) {
      const ParticleId edgeLeft = row * kWidth + column;
      bends.push_back({
          (row - 1) * kWidth + column,
          (row + 1) * kWidth + column + 1,
          edgeLeft,
          edgeLeft + 1,
          row * (kWidth - 1) + column,
          1.0e-4F,
      });
    }
  }
  for (std::uint32_t row = 0; row + 1 < kHeight; ++row) {
    for (std::uint32_t column = 1; column + 1 < kWidth; ++column) {
      const ParticleId edgeTop = row * kWidth + column;
      bends.push_back({
          row * kWidth + column - 1,
          (row + 1) * kWidth + column + 1,
          edgeTop,
          edgeTop + kWidth,
          static_cast<std::uint32_t>(kWarpCount) + row * kWidth + column,
          1.0e-4F,
      });
    }
  }
  BendConstraintId firstBend = UINT32_MAX;
  if (bends.size() != kBendConstraintCount ||
      world.addBendConstraints(bends.data(), bends.size(), &firstBend) != WorldResult::kSuccess ||
      firstBend != 0) {
    return World{};
  }

  std::vector<RenderVertexBindingDesc> renderBindings;
  renderBindings.reserve(kRenderBindingCount);
  for (std::uint32_t stableId = 0; stableId < static_cast<std::uint32_t>(kParticleCount);
       ++stableId) {
    const std::uint32_t sourceRow = stableId / kWidth;
    const std::uint32_t sourceColumn = stableId % kWidth;
    const ParticleId horizontalNeighbor =
        sourceColumn + 1U < kWidth ? stableId + 1U : stableId - 1U;
    const ParticleId verticalNeighbor =
        sourceRow + 1U < kHeight ? stableId + kWidth : stableId - kWidth;
    renderBindings.push_back({stableId, horizontalNeighbor, verticalNeighbor, 1.0F, 0.0F, 0.0F});
  }
  if (renderBindings.size() != kRenderBindingCount ||
      world.setRenderVertexBindings(renderBindings.data(), renderBindings.size()) !=
          WorldResult::kSuccess) {
    return World{};
  }
  std::vector<RenderVertexId> renderTriangles;
  renderTriangles.reserve(kRenderTriangleCount * 3U);
  for (std::uint32_t row = 0; row + 1U < kHeight; ++row) {
    for (std::uint32_t column = 0; column + 1U < kWidth; ++column) {
      const RenderVertexId topLeft = row * kWidth + column;
      renderTriangles.insert(renderTriangles.end(),
                             {topLeft, topLeft + kWidth + 1U, topLeft + 1U, topLeft,
                              topLeft + kWidth, topLeft + kWidth + 1U});
    }
  }
  if (renderTriangles.size() != kRenderTriangleCount * 3U ||
      world.setRenderTriangles(renderTriangles.data(), kRenderTriangleCount) !=
          WorldResult::kSuccess) {
    return World{};
  }
  return world;
}

[[nodiscard]] double percentile95(const std::vector<double>& sortedSamples) {
  const std::size_t nearestRank = (sortedSamples.size() * 95U + 99U) / 100U;
  return sortedSamples[nearestRank - 1U];
}
#endif

TEST(CudaClothBendHundredThousandBenchmark, MeetsPhaseOneResidentPerformanceGate) {
#if !defined(NDEBUG)
  GTEST_SKIP() << "Phase 1 performance thresholds are enforced by Release builds only";
#else
  World source = makeBenchmarkWorld();
  ASSERT_EQ(source.particles().size(), kParticleCount);
  ASSERT_EQ(source.clothDistanceConstraints().size(), kClothConstraintCount);
  ASSERT_EQ(source.bendConstraints().size(), kBendConstraintCount);
  ASSERT_EQ(source.renderVertexBindings().size(), kRenderBindingCount);
  ASSERT_EQ(source.renderTriangles().triangleCount(), kRenderTriangleCount);
  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(source, &pipeline), Result::kSuccess);
  const CutQuery cutQuery{
      {-1.0F, 0.0F, 0.0F},
      {-1.0F, 5.01F, 0.0F},
      {1.0F, 0.0F, 0.0F},
      0.005F,
  };
  CutResult cutResult{};
  const auto cutBegin = std::chrono::steady_clock::now();
  ASSERT_EQ(pipeline->cut(cutQuery, &cutResult), Result::kSuccess);
  const auto cutEnd = std::chrono::steady_clock::now();
  const double cutMilliseconds =
      std::chrono::duration<double, std::milli>(cutEnd - cutBegin).count();
  ASSERT_EQ(cutResult.cutId, 0U);
  ASSERT_EQ(cutResult.cutConstraintCount, 0U);
  ASSERT_EQ(cutResult.splitParticleCount, 0U);
  ASSERT_EQ(pipeline->particleCount(), kParticleCount);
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
      (samples[kSampleFrameCount / 2 - 1] + samples[kSampleFrameCount / 2]) * 0.5;
  const double p95Milliseconds = percentile95(samples);
  const bool gatePassed =
      medianMilliseconds <= kMedianGateMilliseconds && p95Milliseconds < kP95GateMilliseconds;
  std::cout << std::fixed << std::setprecision(4)
            << "APX_PERF_JSON {\"schema_version\":1,"
               "\"benchmark\":\"phase1_cut_dual_grid_cloth_bend_100k\","
               "\"configuration\":\"Release\",\"particles\":"
            << kParticleCount << ",\"cloth_constraints\":" << kClothConstraintCount
            << ",\"bend_constraints\":" << kBendConstraintCount
            << ",\"render_bindings\":" << kRenderBindingCount
            << ",\"render_triangles\":" << kRenderTriangleCount
            << ",\"cut_event_ms\":" << cutMilliseconds
            << ",\"cut_constraints\":" << cutResult.cutConstraintCount
            << ",\"split_particles\":" << cutResult.splitParticleCount
            << ",\"fixed_dt_numerator\":1,\"fixed_dt_denominator\":120"
            << ",\"substeps_per_frame\":" << kSubstepsPerFrame
            << ",\"solver_iterations\":" << kSolverIterationCount
            << ",\"collision\":false,\"warmup_frames\":" << kWarmupFrameCount
            << ",\"sample_frames\":" << kSampleFrameCount
            << ",\"timing_scope\":\"step+sync\",\"median_ms\":" << medianMilliseconds
            << ",\"p95_ms\":" << p95Milliseconds
            << ",\"median_fps\":" << 1000.0 / medianMilliseconds
            << ",\"median_gate_ms\":" << kMedianGateMilliseconds
            << ",\"p95_exclusive_gate_ms\":" << kP95GateMilliseconds
            << ",\"gate_pass\":" << (gatePassed ? "true" : "false") << "}\n";
  EXPECT_LE(medianMilliseconds, kMedianGateMilliseconds);
  EXPECT_LT(p95Milliseconds, kP95GateMilliseconds);

  // This is intentionally outside the resident step gate. It quantifies the
  // Phase 1 explicit broken-ID query fallback: synchronize, transfer only the
  // active-flag SoA, then scan it on the host in stable ID order.
  std::vector<double> brokenIdQuerySamples;
  brokenIdQuerySamples.reserve(kBrokenIdQuerySampleCount);
  for (std::uint32_t sample = 0; sample < kBrokenIdQuerySampleCount; ++sample) {
    std::vector<std::uint32_t> activeFlags;
    const auto begin = std::chrono::steady_clock::now();
    const Result queryResult = pipeline->downloadClothActiveFlags(&activeFlags);
    const std::size_t brokenCount = std::count(activeFlags.begin(), activeFlags.end(), 0U);
    const auto end = std::chrono::steady_clock::now();
    ASSERT_EQ(queryResult, Result::kSuccess);
    ASSERT_EQ(activeFlags.size(), kClothConstraintCount);
    EXPECT_EQ(brokenCount, 0U);
    brokenIdQuerySamples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
  }
  std::sort(brokenIdQuerySamples.begin(), brokenIdQuerySamples.end());
  const double brokenIdQueryMedianMilliseconds =
      brokenIdQuerySamples[kBrokenIdQuerySampleCount / 2U];
  std::cout << std::fixed << std::setprecision(4)
            << "APX_QUERY_PERF_JSON {\"schema_version\":1,"
               "\"query\":\"broken_cloth_constraint_ids\","
               "\"cloth_constraints\":"
            << kClothConstraintCount
            << ",\"active_flag_bytes\":" << kClothConstraintCount * sizeof(std::uint32_t)
            << ",\"samples\":" << kBrokenIdQuerySampleCount
            << ",\"timing_scope\":\"sync+active_flags_download+host_scan\","
               "\"median_ms\":"
            << brokenIdQueryMedianMilliseconds << "}\n";

  std::vector<double> renderReadbackSamples;
  renderReadbackSamples.reserve(kRenderReadbackSampleCount);
  for (std::uint32_t sample = 0; sample < kRenderReadbackSampleCount; ++sample) {
    std::vector<Vec3> renderPositions;
    std::vector<Vec3> renderNormals;
    const auto begin = std::chrono::steady_clock::now();
    const Result positionResult = pipeline->downloadRenderPositions(&renderPositions);
    const Result normalResult = pipeline->downloadRenderNormals(&renderNormals);
    const auto end = std::chrono::steady_clock::now();
    ASSERT_EQ(positionResult, Result::kSuccess);
    ASSERT_EQ(normalResult, Result::kSuccess);
    ASSERT_EQ(renderPositions.size(), kRenderBindingCount);
    ASSERT_EQ(renderNormals.size(), kRenderBindingCount);
    renderReadbackSamples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
  }
  std::sort(renderReadbackSamples.begin(), renderReadbackSamples.end());
  const double renderReadbackMedianMilliseconds =
      renderReadbackSamples[kRenderReadbackSampleCount / 2U];
  std::cout << std::fixed << std::setprecision(4)
            << "APX_QUERY_PERF_JSON {\"schema_version\":1,"
               "\"query\":\"render_positions_and_normals\","
               "\"render_vertices\":"
            << kRenderBindingCount << ",\"bytes\":" << kRenderBindingCount * sizeof(Vec3) * 2U
            << ",\"samples\":" << kRenderReadbackSampleCount
            << ",\"timing_scope\":\"two_sync+two_downloads\",\"median_ms\":"
            << renderReadbackMedianMilliseconds << "}\n";

  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(pipeline->download(&snapshot), Result::kSuccess);
  ASSERT_EQ(snapshot.positions.size(), kParticleCount);
  ASSERT_EQ(snapshot.clothLambdas.size(), kClothConstraintCount);
  EXPECT_EQ(std::count(snapshot.clothActiveFlags.begin(), snapshot.clothActiveFlags.end(), 0U), 0);
  ASSERT_EQ(snapshot.bendLambdas.size(), kBendConstraintCount);
  ASSERT_EQ(snapshot.renderPositions.size(), kRenderBindingCount);
  ASSERT_EQ(snapshot.renderNormals.size(), kRenderBindingCount);
  ASSERT_EQ(snapshot.renderTriangleVertexIds.size(), kRenderTriangleCount * 3U);
#endif
}

}  // namespace
}  // namespace apx::compute
