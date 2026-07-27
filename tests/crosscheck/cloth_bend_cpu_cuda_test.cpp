#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

[[nodiscard]] World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = {0.05F, -0.5F, -0.025F};
  World world(config);
  constexpr std::uint32_t kColumns = 4;
  constexpr std::uint32_t kRows = 4;
  std::vector<ParticleDesc> particles;
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t column = 0; column < kColumns; ++column) {
      particles.push_back({
          {0.5F * static_cast<float>(column), 2.0F - 0.5F * static_cast<float>(row),
           0.01F * static_cast<float>((row * 5 + column * 3) % 7)},
          {0.001F * static_cast<float>(column), 0.0F, -0.001F * static_cast<float>(row)},
          row == 0 ? -0.0F : 1.0F,
      });
    }
  }
  ParticleId firstParticle = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);

  std::vector<ClothDistanceConstraintDesc> cloth;
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t column = 0; column + 1 < kColumns; ++column) {
      cloth.push_back({row * kColumns + column, row * kColumns + column + 1, 0.5F, 1.0e-5F, 20.0F,
                       ClothDirection::kWarp});
    }
  }
  for (std::uint32_t row = 0; row + 1 < kRows; ++row) {
    for (std::uint32_t column = 0; column < kColumns; ++column) {
      cloth.push_back({row * kColumns + column, (row + 1) * kColumns + column, 0.5F, 2.0e-5F, 20.0F,
                       ClothDirection::kWeft});
    }
  }
  const std::uint32_t shearFirst = static_cast<std::uint32_t>(cloth.size());
  for (std::uint32_t row = 0; row + 1 < kRows; ++row) {
    for (std::uint32_t column = 0; column + 1 < kColumns; ++column) {
      cloth.push_back({row * kColumns + column, (row + 1) * kColumns + column + 1, std::sqrt(0.5F),
                       3.0e-5F, 20.0F, ClothDirection::kShear});
    }
  }
  ClothDistanceConstraintId firstCloth = UINT32_MAX;
  EXPECT_EQ(world.addClothDistanceConstraints(cloth.data(), cloth.size(), &firstCloth),
            WorldResult::kSuccess);

  std::vector<BendConstraintDesc> bends;
  for (std::uint32_t row = 0; row + 1 < kRows; ++row) {
    for (std::uint32_t column = 0; column + 1 < kColumns; ++column) {
      bends.push_back({
          row * kColumns + column + 1,
          (row + 1) * kColumns + column,
          row * kColumns + column,
          (row + 1) * kColumns + column + 1,
          shearFirst + row * (kColumns - 1) + column,
          5.0e-4F,
      });
    }
  }
  BendConstraintId firstBend = UINT32_MAX;
  EXPECT_EQ(world.addBendConstraints(bends.data(), bends.size(), &firstBend),
            WorldResult::kSuccess);
  return world;
}

[[nodiscard]] World makeCurrentDegenerateWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F;
  config.solverIterations = 1;
  config.gravity = {};
  World world(config);
  const std::array<ParticleDesc, 4> particles{{
      {{0.0F, 0.0F, 0.0F}, {}, 1.0F},
      {{1.0F, 0.0F, 0.0F}, {}, 1.0F},
      {{0.0F, 1.0F, 0.0F}, {0.5F, -1.0F, 0.0F}, 1.0F},
      {{1.0F, -1.0F, 0.0F}, {0.0F, 0.0F, 1.0F}, 1.0F},
  }};
  ParticleId firstParticle = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &firstParticle),
            WorldResult::kSuccess);
  const BendConstraintDesc bend{2, 3, 0, 1, kNoSupportingClothConstraint, 0.0F};
  BendConstraintId firstBend = UINT32_MAX;
  EXPECT_EQ(world.addBendConstraints(&bend, 1, &firstBend), WorldResult::kSuccess);
  return world;
}

void expectScalarWithin(float actual, float expected, float tolerance) {
  const float scale = std::max(std::abs(actual), std::abs(expected));
  EXPECT_LE(std::abs(actual - expected), tolerance + tolerance * scale);
}

void expectMatches(const DistancePipelineSnapshot& gpu, const World& cpu, float tolerance) {
  ASSERT_EQ(gpu.positions.size(), cpu.particles().size());
  for (std::size_t index = 0; index < gpu.positions.size(); ++index) {
    if (cpu.particles().invMasses()[index] == 0.0F) {
      EXPECT_EQ(
          std::memcmp(&gpu.positions[index], &cpu.particles().positions()[index], sizeof(Vec3)), 0);
      EXPECT_EQ(std::memcmp(&gpu.previousPositions[index],
                            &cpu.particles().previousPositions()[index], sizeof(Vec3)),
                0);
      EXPECT_EQ(
          std::memcmp(&gpu.velocities[index], &cpu.particles().velocities()[index], sizeof(Vec3)),
          0);
      EXPECT_EQ(std::memcmp(&gpu.inverseMasses[index], &cpu.particles().invMasses()[index],
                            sizeof(float)),
                0);
    } else {
      expectScalarWithin(gpu.positions[index].x, cpu.particles().positions()[index].x, tolerance);
      expectScalarWithin(gpu.positions[index].y, cpu.particles().positions()[index].y, tolerance);
      expectScalarWithin(gpu.positions[index].z, cpu.particles().positions()[index].z, tolerance);
    }
  }
  EXPECT_EQ(gpu.clothParticleAIds, cpu.clothDistanceConstraints().particleAIds());
  EXPECT_EQ(gpu.clothParticleBIds, cpu.clothDistanceConstraints().particleBIds());
  EXPECT_EQ(gpu.clothDirections, cpu.clothDistanceConstraints().directions());
  EXPECT_EQ(gpu.clothActiveFlags, cpu.clothDistanceConstraints().activeFlags());
  EXPECT_EQ(gpu.bendOppositeAIds, cpu.bendConstraints().oppositeAIds());
  EXPECT_EQ(gpu.bendOppositeBIds, cpu.bendConstraints().oppositeBIds());
  EXPECT_EQ(gpu.bendEdgeAIds, cpu.bendConstraints().edgeAIds());
  EXPECT_EQ(gpu.bendEdgeBIds, cpu.bendConstraints().edgeBIds());
  EXPECT_EQ(gpu.bendSupportingClothConstraintIds,
            cpu.bendConstraints().supportingClothConstraintIds());
  EXPECT_EQ(gpu.bendRestGeometryValidFlags, cpu.bendConstraints().restGeometryValidFlags());
  ASSERT_EQ(gpu.clothLambdas.size(), cpu.clothDistanceConstraints().lambdas().size());
  for (std::size_t index = 0; index < gpu.clothLambdas.size(); ++index) {
    expectScalarWithin(gpu.clothLambdas[index], cpu.clothDistanceConstraints().lambdas()[index],
                       tolerance);
  }
  ASSERT_EQ(gpu.bendLambdas.size(), cpu.bendConstraints().lambdas().size());
  for (std::size_t index = 0; index < gpu.bendLambdas.size(); ++index) {
    expectScalarWithin(gpu.bendLambdas[index], cpu.bendConstraints().lambdas()[index], tolerance);
  }
}

TEST(ClothBendCpuCudaCrosscheck, MatchesStepOneAndSixtyFramesWithExactDiscreteState) {
  World cpu = makeWorld();
  World cudaSource = makeWorld();
  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cudaSource, &gpu), Result::kSuccess);
  EXPECT_EQ(gpu->clothConstraintCount(), cpu.clothDistanceConstraints().size());
  EXPECT_EQ(gpu->bendConstraintCount(), cpu.bendConstraints().size());

  ASSERT_EQ(cpu.step(cpu.config().fixedTimeStep), WorldResult::kSuccess);
  ASSERT_EQ(gpu->step(cpu.config().fixedTimeStep), Result::kSuccess);
  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectMatches(snapshot, cpu, 1.0e-5F);

  for (std::uint32_t frame = 1; frame < 60; ++frame) {
    ASSERT_EQ(cpu.step(cpu.config().fixedTimeStep), WorldResult::kSuccess);
    ASSERT_EQ(gpu->step(cpu.config().fixedTimeStep), Result::kSuccess);
  }
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectMatches(snapshot, cpu, 1.0e-4F);

  std::vector<std::uint32_t> activeFlags;
  ASSERT_EQ(gpu->downloadClothActiveFlags(&activeFlags), Result::kSuccess);
  EXPECT_EQ(activeFlags, cpu.clothDistanceConstraints().activeFlags());
}

TEST(ClothBendCpuCudaCrosscheck, CurrentDegenerateStencilIsFiniteAndStillProjects) {
  World cpu = makeCurrentDegenerateWorld();
  World cudaSource = makeCurrentDegenerateWorld();
  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(cudaSource, &gpu), Result::kSuccess);

  ASSERT_EQ(cpu.step(1.0F), WorldResult::kSuccess);
  ASSERT_EQ(gpu->step(1.0F), Result::kSuccess);
  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
  expectMatches(snapshot, cpu, 1.0e-5F);
  ASSERT_EQ(cpu.bendConstraints().lambdas().size(), 1U);
  EXPECT_TRUE(std::isfinite(cpu.bendConstraints().lambdas()[0]));
  EXPECT_NE(cpu.bendConstraints().lambdas()[0], 0.0F);
}

}  // namespace
}  // namespace apx::compute
