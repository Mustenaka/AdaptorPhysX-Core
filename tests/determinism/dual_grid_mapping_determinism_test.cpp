#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/world.h"

namespace apx {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void hashBytes(std::uint64_t& hash, const void* data, std::size_t size) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= kFnvPrime;
  }
}

template <typename Element>
void hashVector(std::uint64_t& hash, const std::vector<Element>& values) {
  const std::size_t count = values.size();
  hashBytes(hash, &count, sizeof(count));
  if (!values.empty()) {
    hashBytes(hash, values.data(), values.size() * sizeof(Element));
  }
}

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
  const std::array<RenderVertexBindingDesc, 5> bindings{{
      {0, 1, 2, 1.0F, 0.0F, 0.0F},
      {0, 1, 2, 1.0F, 1.0F, 0.0F},
      {0, 1, 2, 1.0F, 1.0F, 2.0F},
      {1, 2, 3, 1.0F, 2.0F, 1.0F},
      {1, 2, 3, 0.0F, 0.0F, 1.0F},
  }};
  EXPECT_EQ(world.setRenderVertexBindings(bindings.data(), bindings.size()), WorldResult::kSuccess);
  const std::array<RenderVertexId, 9> triangles{{0, 1, 2, 2, 1, 3, 2, 3, 4}};
  EXPECT_EQ(world.setRenderTriangles(triangles.data(), 3), WorldResult::kSuccess);
  return world;
}

[[nodiscard]] std::uint64_t stateHash(const World& world) {
  std::uint64_t hash = kFnvOffsetBasis;
  hashVector(hash, world.particles().positions());
  hashVector(hash, world.particles().previousPositions());
  hashVector(hash, world.particles().velocities());
  hashVector(hash, world.distanceConstraints().lambdas());
  hashVector(hash, world.renderVertexBindings().particleAIds());
  hashVector(hash, world.renderVertexBindings().particleBIds());
  hashVector(hash, world.renderVertexBindings().particleCIds());
  hashVector(hash, world.renderVertexBindings().weightsA());
  hashVector(hash, world.renderVertexBindings().weightsB());
  hashVector(hash, world.renderVertexBindings().weightsC());
  hashVector(hash, world.renderVertexPositions());
  hashVector(hash, world.renderTriangles().triangleVertexIds());
  hashVector(hash, world.renderTriangles().vertexTriangleOffsets());
  hashVector(hash, world.renderTriangles().vertexTriangleIds());
  hashVector(hash, world.renderVertexNormals());
  return hash;
}

[[nodiscard]] std::vector<std::uint64_t> runTrace() {
  World world = makeWorld();
  std::vector<std::uint64_t> trace;
  trace.reserve(60);
  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    EXPECT_EQ(world.step(1.0F / 60.0F), WorldResult::kSuccess);
    trace.push_back(stateHash(world));
  }
  return trace;
}

TEST(DualGridMappingDeterminism, RepeatedCpuRunsMatchEveryFrameForSixtyFrames) {
  EXPECT_EQ(runTrace(), runTrace());
}

}  // namespace
}  // namespace apx
