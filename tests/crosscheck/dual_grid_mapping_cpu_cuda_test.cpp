#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

[[nodiscard]] World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 4;
  config.gravity = {0.125F, -1.0F, 0.0625F};
  World world(config);
  const std::array<ParticleDesc, 4> particles{{
      {{0.0F, 1.0F, 0.0F}, {}, 0.0F},
      {{1.0F, 1.0F, 0.0F}, {}, 0.0F},
      {{0.0F, 0.0F, 0.0F}, {0.01F, 0.0F, 0.0F}, 1.0F},
      {{1.0F, 0.0F, 0.0F}, {-0.01F, 0.0F, 0.0F}, 1.0F},
  }};
  ParticleId first = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  const std::array<DistanceConstraintDesc, 4> constraints{{
      {0, 1, 1.0F, 0.0F},
      {0, 2, 1.0F, 1.0e-5F},
      {1, 3, 1.0F, 1.0e-5F},
      {2, 3, 1.0F, 0.0F},
  }};
  DistanceConstraintId firstConstraint = UINT32_MAX;
  EXPECT_EQ(world.addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
            WorldResult::kSuccess);
  const std::array<RenderVertexBindingDesc, 4> bindings{{
      {0, 1, 2, 2.0F, 1.0F, 1.0F},
      {0, 1, 2, 1.0F, 2.0F, 1.0F},
      {1, 2, 3, 1.0F, 1.0F, 2.0F},
      {1, 2, 3, 2.0F, 1.0F, 1.0F},
  }};
  for (const RenderVertexBindingDesc& binding : bindings) {
    EXPECT_GE(std::min({binding.weightA, binding.weightB, binding.weightC}), 1.0F);
    EXPECT_GE((binding.weightA + binding.weightB) + binding.weightC, 4.0F);
  }
  EXPECT_EQ(world.setRenderVertexBindings(bindings.data(), bindings.size()), WorldResult::kSuccess);
  const std::array<RenderVertexId, 6> triangles{{0, 1, 2, 0, 2, 3}};
  EXPECT_EQ(world.setRenderTriangles(triangles.data(), 2), WorldResult::kSuccess);
  return world;
}

void expectScalarWithin(float actual, float expected, float tolerance) {
  const float scale = std::max(std::abs(actual), std::abs(expected));
  EXPECT_LE(std::abs(actual - expected), tolerance + tolerance * scale);
}

void expectMappingMatches(const DistancePipelineSnapshot& gpu, const World& cpu, float tolerance) {
  EXPECT_EQ(gpu.renderParticleAIds, cpu.renderVertexBindings().particleAIds());
  EXPECT_EQ(gpu.renderParticleBIds, cpu.renderVertexBindings().particleBIds());
  EXPECT_EQ(gpu.renderParticleCIds, cpu.renderVertexBindings().particleCIds());
  EXPECT_EQ(gpu.renderWeightsA, cpu.renderVertexBindings().weightsA());
  EXPECT_EQ(gpu.renderWeightsB, cpu.renderVertexBindings().weightsB());
  EXPECT_EQ(gpu.renderWeightsC, cpu.renderVertexBindings().weightsC());
  EXPECT_EQ(gpu.renderTriangleVertexIds, cpu.renderTriangles().triangleVertexIds());
  EXPECT_EQ(gpu.renderVertexTriangleOffsets, cpu.renderTriangles().vertexTriangleOffsets());
  EXPECT_EQ(gpu.renderVertexTriangleIds, cpu.renderTriangles().vertexTriangleIds());
  ASSERT_EQ(gpu.renderPositions.size(), cpu.renderVertexPositions().size());
  ASSERT_EQ(gpu.renderNormals.size(), cpu.renderVertexNormals().size());
  for (std::size_t index = 0; index < gpu.renderPositions.size(); ++index) {
    expectScalarWithin(gpu.renderPositions[index].x, cpu.renderVertexPositions()[index].x,
                       tolerance);
    expectScalarWithin(gpu.renderPositions[index].y, cpu.renderVertexPositions()[index].y,
                       tolerance);
    expectScalarWithin(gpu.renderPositions[index].z, cpu.renderVertexPositions()[index].z,
                       tolerance);
    expectScalarWithin(gpu.renderNormals[index].x, cpu.renderVertexNormals()[index].x, tolerance);
    expectScalarWithin(gpu.renderNormals[index].y, cpu.renderVertexNormals()[index].y, tolerance);
    expectScalarWithin(gpu.renderNormals[index].z, cpu.renderVertexNormals()[index].z, tolerance);
  }
}

TEST(DualGridMappingCpuCudaCrosscheck, MatchesStepOneAndSixtyFramesWithExactBindings) {
  World cpu = makeWorld();
  World cudaSource = makeWorld();
  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cudaSource, &gpu), Result::kSuccess);
  const RenderOutputBuffers outputBuffers = gpu->renderOutputBuffers();
  EXPECT_TRUE(static_cast<bool>(outputBuffers.positions));
  EXPECT_TRUE(static_cast<bool>(outputBuffers.normals));
  EXPECT_EQ(outputBuffers.vertexCount, 4U);

  ASSERT_EQ(cpu.step(1.0F / 120.0F), WorldResult::kSuccess);
  ASSERT_EQ(gpu->step(1.0F / 120.0F), Result::kSuccess);
  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectMappingMatches(snapshot, cpu, 1.0e-5F);

  for (std::uint32_t frame = 1; frame < 60; ++frame) {
    ASSERT_EQ(cpu.step(1.0F / 120.0F), WorldResult::kSuccess);
    ASSERT_EQ(gpu->step(1.0F / 120.0F), Result::kSuccess);
  }
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectMappingMatches(snapshot, cpu, 1.0e-4F);
}

}  // namespace
}  // namespace apx::compute
