#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>

#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/world.h"

namespace apx::compute {
namespace {

World makeWorld() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F / 120.0F;
  config.solverIterations = 8;
  config.gravity = Vec3{0.0F, -9.81F, 0.0F};
  World world(config);
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{-1.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  ParticleId first = UINT32_MAX;
  EXPECT_EQ(world.addParticles(particles.data(), particles.size(), &first), WorldResult::kSuccess);
  const std::array<DistanceConstraintDesc, 2> constraints{{
      {0U, 1U, 1.0F, 1.0e-5F},
      {1U, 2U, 1.0F, 1.0e-5F},
  }};
  DistanceConstraintId firstConstraint = UINT32_MAX;
  EXPECT_EQ(world.addDistanceConstraints(constraints.data(), constraints.size(), &firstConstraint),
            WorldResult::kSuccess);
  return world;
}

void expectNear(Vec3 actual, Vec3 expected, float tolerance) {
  const auto near = [tolerance](float first, float second) {
    return std::abs(first - second) <=
           tolerance + tolerance * std::max(std::abs(first), std::abs(second));
  };
  EXPECT_TRUE(near(actual.x, expected.x));
  EXPECT_TRUE(near(actual.y, expected.y));
  EXPECT_TRUE(near(actual.z, expected.z));
}

TEST(KinematicTargetCpuCuda, MatchesActiveMoveAndReleaseForSixtyFrames) {
  World cpu = makeWorld();
  World source = makeWorld();
  std::unique_ptr<CudaDistancePipeline> gpu;
  ASSERT_EQ(CudaDistancePipeline::create(source, &gpu), Result::kSuccess);

  for (std::uint32_t frame = 1; frame <= 60; ++frame) {
    const KinematicTarget command{
        1U,
        frame <= 48U ? 1U : 0U,
        Vec3{0.005F * static_cast<float>(frame), 0.5F + 0.0025F * static_cast<float>(frame),
             -0.25F},
    };
    ASSERT_EQ(cpu.setKinematicTargets(&command, 1), WorldResult::kSuccess);
    ASSERT_EQ(gpu->setKinematicTargets(&command, 1), Result::kSuccess);
    ASSERT_EQ(cpu.step(1.0F / 60.0F), WorldResult::kSuccess);
    ASSERT_EQ(gpu->step(1.0F / 60.0F), Result::kSuccess);

    DistancePipelineSnapshot snapshot;
    ASSERT_EQ(gpu->download(&snapshot), Result::kSuccess);
    ASSERT_EQ(snapshot.positions.size(), cpu.particles().size());
    const float tolerance = frame == 1U ? 1.0e-5F : 1.0e-4F;
    for (std::size_t particle = 0; particle < snapshot.positions.size(); ++particle) {
      expectNear(snapshot.positions[particle], cpu.particles().positions()[particle], tolerance);
    }
    if (command.active != 0U) {
      EXPECT_FLOAT_EQ(snapshot.positions[1].x, command.position.x);
      EXPECT_FLOAT_EQ(snapshot.positions[1].y, command.position.y);
      EXPECT_FLOAT_EQ(snapshot.positions[1].z, command.position.z);
    }
  }
}

}  // namespace
}  // namespace apx::compute
