#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "core/world.h"

namespace apx {
namespace {

[[nodiscard]] World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F;
  config.solverIterations = 1;
  config.gravity = {};
  World world(config);
  const std::array<ParticleDesc, 3> particles{{
      {{0.0F, 0.0F, 0.0F}, {}, 0.0F},
      {{2.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, 1.0F},
      {{0.0F, 2.0F, 0.0F}, {}, 0.0F},
  }};
  ParticleId first = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  return world;
}

TEST(DualGridMapping, NormalizesCallerWeightsAndUpdatesAtSubstepBoundary) {
  World world = makeWorld();
  const std::array<RenderVertexBindingDesc, 3> bindings{{
      {0, 1, 2, 1.0F, 0.0F, 0.0F},
      {0, 1, 2, 1.0F, 1.0F, 0.0F},
      {0, 1, 2, 2.0F, 3.0F, 5.0F},
  }};
  ASSERT_EQ(world.setRenderVertexBindings(bindings.data(), bindings.size()), WorldResult::kSuccess);
  EXPECT_EQ(world.renderVertexBindings().particleAIds(), std::vector<ParticleId>({0, 0, 0}));
  EXPECT_FLOAT_EQ(world.renderVertexBindings().weightsA()[2], 0.2F);
  EXPECT_FLOAT_EQ(world.renderVertexBindings().weightsB()[2], 0.3F);
  EXPECT_FLOAT_EQ(world.renderVertexBindings().weightsC()[2], 0.5F);
  ASSERT_EQ(world.renderVertexPositions().size(), 3U);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[0].x, 0.0F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[0].y, 0.0F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[1].x, 1.0F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[1].y, 0.0F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[2].x, 0.6F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[2].y, 1.0F);

  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[0].x, 0.0F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[0].y, 0.0F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[1].x, 1.5F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[1].y, 0.0F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[2].x, 0.9F);
  EXPECT_FLOAT_EQ(world.renderVertexPositions()[2].y, 1.0F);
}

TEST(DualGridMapping, InvalidReplacementPreservesEveryExistingBindingAndPosition) {
  World world = makeWorld();
  const RenderVertexBindingDesc valid{0, 1, 2, 0.25F, 0.25F, 0.5F};
  ASSERT_EQ(world.setRenderVertexBindings(&valid, 1), WorldResult::kSuccess);
  const RenderVertexBindingSet before = world.renderVertexBindings();
  const std::vector<Vec3> positionsBefore = world.renderVertexPositions();

  const std::array<RenderVertexBindingDesc, 7> invalid{{
      {0, 0, 2, 1.0F, 1.0F, 1.0F},
      {0, 1, 3, 1.0F, 1.0F, 1.0F},
      {0, 1, 2, -1.0F, 1.0F, 1.0F},
      {0, 1, 2, 0.0F, 0.0F, 0.0F},
      {0, 1, 2, std::numeric_limits<float>::quiet_NaN(), 1.0F, 1.0F},
      {0, 1, 2, 1.0F, std::numeric_limits<float>::infinity(), 1.0F},
      {0, 1, 2, std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), 1.0F},
  }};
  for (const RenderVertexBindingDesc& candidate : invalid) {
    EXPECT_EQ(world.setRenderVertexBindings(&candidate, 1), WorldResult::kInvalidArgument);
    EXPECT_EQ(world.renderVertexBindings().particleAIds(), before.particleAIds());
    EXPECT_EQ(world.renderVertexBindings().particleBIds(), before.particleBIds());
    EXPECT_EQ(world.renderVertexBindings().particleCIds(), before.particleCIds());
    EXPECT_EQ(world.renderVertexBindings().weightsA(), before.weightsA());
    EXPECT_EQ(world.renderVertexBindings().weightsB(), before.weightsB());
    EXPECT_EQ(world.renderVertexBindings().weightsC(), before.weightsC());
    ASSERT_EQ(world.renderVertexPositions().size(), positionsBefore.size());
    EXPECT_EQ(std::memcmp(world.renderVertexPositions().data(), positionsBefore.data(),
                          positionsBefore.size() * sizeof(Vec3)),
              0);
  }
  EXPECT_EQ(world.setRenderVertexBindings(nullptr, 1), WorldResult::kInvalidArgument);
}

TEST(DualGridMapping, EmptyReplacementClearsMappingAndIsAStableNoOp) {
  World world = makeWorld();
  const RenderVertexBindingDesc binding{0, 1, 2, 1.0F, 1.0F, 1.0F};
  ASSERT_EQ(world.setRenderVertexBindings(&binding, 1), WorldResult::kSuccess);
  ASSERT_EQ(world.setRenderVertexBindings(nullptr, 0), WorldResult::kSuccess);
  EXPECT_TRUE(world.renderVertexBindings().empty());
  EXPECT_TRUE(world.renderVertexPositions().empty());
  EXPECT_EQ(world.evaluateRenderVertexBindingsCpu(), WorldResult::kSuccess);
}

TEST(DualGridMapping, DeterministicallyBindsInteriorEdgeCornerAndOutsideVertices) {
  World world = makeWorld();
  const std::array<Vec3, 4> renderRestPositions{{
      {0.5F, 0.5F, 0.0F},
      {1.0F, 0.0F, 0.0F},
      {0.0F, 0.0F, 0.0F},
      {3.0F, 0.0F, 0.0F},
  }};
  const std::array<ParticleId, 3> simulationTriangles{{0, 1, 2}};
  ASSERT_EQ(world.bindRenderVertices(renderRestPositions.data(), renderRestPositions.size(),
                                     simulationTriangles.data(), 1),
            WorldResult::kSuccess);
  const RenderVertexBindingSet first = world.renderVertexBindings();
  ASSERT_EQ(first.size(), renderRestPositions.size());
  EXPECT_FLOAT_EQ(first.weightsA()[0], 0.5F);
  EXPECT_FLOAT_EQ(first.weightsB()[0], 0.25F);
  EXPECT_FLOAT_EQ(first.weightsC()[0], 0.25F);
  EXPECT_FLOAT_EQ(first.weightsA()[1], 0.5F);
  EXPECT_FLOAT_EQ(first.weightsB()[1], 0.5F);
  EXPECT_FLOAT_EQ(first.weightsC()[1], 0.0F);
  EXPECT_FLOAT_EQ(first.weightsA()[2], 1.0F);
  EXPECT_FLOAT_EQ(first.weightsB()[3], 1.0F);

  ASSERT_EQ(world.bindRenderVertices(renderRestPositions.data(), renderRestPositions.size(),
                                     simulationTriangles.data(), 1),
            WorldResult::kSuccess);
  EXPECT_EQ(world.renderVertexBindings().particleAIds(), first.particleAIds());
  EXPECT_EQ(world.renderVertexBindings().particleBIds(), first.particleBIds());
  EXPECT_EQ(world.renderVertexBindings().particleCIds(), first.particleCIds());
  EXPECT_EQ(world.renderVertexBindings().weightsA(), first.weightsA());
  EXPECT_EQ(world.renderVertexBindings().weightsB(), first.weightsB());
  EXPECT_EQ(world.renderVertexBindings().weightsC(), first.weightsC());
}

TEST(DualGridMapping, RejectsInvalidBinderInputWithoutReplacingExistingMapping) {
  World world = makeWorld();
  const RenderVertexBindingDesc initial{0, 1, 2, 1.0F, 0.0F, 0.0F};
  ASSERT_EQ(world.setRenderVertexBindings(&initial, 1), WorldResult::kSuccess);
  const RenderVertexBindingSet before = world.renderVertexBindings();
  const std::array<ParticleId, 3> validTriangle{{0, 1, 2}};
  const Vec3 nanVertex{std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F};
  EXPECT_EQ(world.bindRenderVertices(&nanVertex, 1, validTriangle.data(), 1),
            WorldResult::kInvalidArgument);
  const std::array<ParticleId, 3> repeatedTriangle{{0, 0, 2}};
  const Vec3 finiteVertex{};
  EXPECT_EQ(world.bindRenderVertices(&finiteVertex, 1, repeatedTriangle.data(), 1),
            WorldResult::kInvalidArgument);
  const std::array<ParticleId, 3> outOfRangeTriangle{{0, 1, 3}};
  EXPECT_EQ(world.bindRenderVertices(&finiteVertex, 1, outOfRangeTriangle.data(), 1),
            WorldResult::kInvalidArgument);
  EXPECT_EQ(world.bindRenderVertices(&finiteVertex, 1, nullptr, 0), WorldResult::kInvalidArgument);
  EXPECT_EQ(world.renderVertexBindings().particleAIds(), before.particleAIds());
  EXPECT_EQ(world.renderVertexBindings().weightsA(), before.weightsA());

  World degenerateWorld;
  const std::array<ParticleDesc, 3> collinear{{
      {{0.0F, 0.0F, 0.0F}, {}, 0.0F},
      {{1.0F, 0.0F, 0.0F}, {}, 0.0F},
      {{2.0F, 0.0F, 0.0F}, {}, 0.0F},
  }};
  ParticleId first = UINT32_MAX;
  ASSERT_EQ(degenerateWorld.addParticles(collinear.data(), collinear.size(), &first),
            WorldResult::kSuccess);
  EXPECT_EQ(degenerateWorld.bindRenderVertices(&finiteVertex, 1, validTriangle.data(), 1),
            WorldResult::kInvalidArgument);
}

TEST(DualGridMapping, RebuildsAreaWeightedNormalsAndUsesFiniteZeroForCollapsedSurface) {
  World world = makeWorld();
  const std::array<RenderVertexBindingDesc, 3> bindings{{
      {0, 1, 2, 1.0F, 0.0F, 0.0F},
      {0, 1, 2, 0.0F, 1.0F, 0.0F},
      {0, 1, 2, 0.0F, 0.0F, 1.0F},
  }};
  ASSERT_EQ(world.setRenderVertexBindings(bindings.data(), bindings.size()), WorldResult::kSuccess);
  const std::array<RenderVertexId, 3> triangle{{0, 1, 2}};
  ASSERT_EQ(world.setRenderTriangles(triangle.data(), 1), WorldResult::kSuccess);
  ASSERT_EQ(world.renderVertexNormals().size(), 3U);
  for (const Vec3& normal : world.renderVertexNormals()) {
    EXPECT_FLOAT_EQ(normal.x, 0.0F);
    EXPECT_FLOAT_EQ(normal.y, 0.0F);
    EXPECT_FLOAT_EQ(normal.z, 1.0F);
  }
  EXPECT_EQ(world.renderTriangles().vertexTriangleOffsets(),
            std::vector<std::uint32_t>({0, 1, 2, 3}));
  EXPECT_EQ(world.renderTriangles().vertexTriangleIds(), std::vector<std::uint32_t>({0, 0, 0}));

  WorldConfig config{};
  config.fixedTimeStep = 1.0F;
  config.solverIterations = 1;
  config.gravity = {};
  World collapsingWorld(config);
  const std::array<ParticleDesc, 3> collapsingParticles{{
      {{0.0F, 0.0F, 0.0F}, {}, 0.0F},
      {{2.0F, 0.0F, 0.0F}, {-2.0F, 0.0F, 0.0F}, 1.0F},
      {{0.0F, 2.0F, 0.0F}, {0.0F, -2.0F, 0.0F}, 1.0F},
  }};
  ParticleId first = UINT32_MAX;
  ASSERT_EQ(
      collapsingWorld.addParticles(collapsingParticles.data(), collapsingParticles.size(), &first),
      WorldResult::kSuccess);
  ASSERT_EQ(collapsingWorld.setRenderVertexBindings(bindings.data(), bindings.size()),
            WorldResult::kSuccess);
  ASSERT_EQ(collapsingWorld.setRenderTriangles(triangle.data(), 1), WorldResult::kSuccess);
  ASSERT_EQ(collapsingWorld.step(1.0F), WorldResult::kSuccess);
  for (const Vec3& normal : collapsingWorld.renderVertexNormals()) {
    EXPECT_TRUE(isFinite(normal));
    EXPECT_FLOAT_EQ(normal.x, 0.0F);
    EXPECT_FLOAT_EQ(normal.y, 0.0F);
    EXPECT_FLOAT_EQ(normal.z, 0.0F);
  }
}

}  // namespace
}  // namespace apx
