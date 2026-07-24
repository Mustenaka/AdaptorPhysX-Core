#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "compute/cuda/cuda_backend.h"
#include "compute/cuda/cuda_distance_pipeline.h"
#include "compute/distance_kernel_args.h"
#include "core/world.h"

namespace apx::compute {
namespace {

[[nodiscard]] std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

void expectVec3BitsEqual(const Vec3& actual, const Vec3& expected) {
  EXPECT_EQ(floatBits(actual.x), floatBits(expected.x));
  EXPECT_EQ(floatBits(actual.y), floatBits(expected.y));
  EXPECT_EQ(floatBits(actual.z), floatBits(expected.z));
}

void addParticles(World* world, const ParticleDesc* particles, std::size_t count) {
  ParticleId first = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world->addParticles(particles, count, &first), WorldResult::kSuccess);
  ASSERT_EQ(first, 0U);
}

void addConstraint(World* world, const DistanceConstraintDesc& constraint) {
  DistanceConstraintId first = std::numeric_limits<DistanceConstraintId>::max();
  ASSERT_EQ(world->addDistanceConstraints(&constraint, 1, &first), WorldResult::kSuccess);
  ASSERT_EQ(first, 0U);
}

TEST(CudaDistanceDispatch, CopiesArgumentsAndRejectsInvalidShapeOwnerBoundsAndStream) {
  auto backend = createCudaBackend();
  auto foreignBackend = createCudaBackend();
  ASSERT_NE(backend, nullptr);
  ASSERT_NE(foreignBackend, nullptr);

  std::array<Buffer, 4> buffers{};
  for (std::size_t index = 0; index < 3; ++index) {
    ASSERT_EQ(backend->allocate(sizeof(Vec3), BufferUsage::kStorage, &buffers[index]),
              Result::kSuccess);
  }
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kStorage, &buffers[3]), Result::kSuccess);
  Buffer foreignPositions;
  Buffer smallPositions;
  ASSERT_EQ(foreignBackend->allocate(sizeof(Vec3), BufferUsage::kStorage, &foreignPositions),
            Result::kSuccess);
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kStorage, &smallPositions),
            Result::kSuccess);

  const Vec3 initialPosition{1.0F, 2.0F, 3.0F};
  const Vec3 initialVelocity{4.0F, 5.0F, 6.0F};
  const float inverseMass = 1.0F;
  ASSERT_EQ(backend->upload(buffers[0], 0, &initialPosition, sizeof(initialPosition)),
            Result::kSuccess);
  ASSERT_EQ(backend->upload(buffers[1], 0, &initialPosition, sizeof(initialPosition)),
            Result::kSuccess);
  ASSERT_EQ(backend->upload(buffers[2], 0, &initialVelocity, sizeof(initialVelocity)),
            Result::kSuccess);
  ASSERT_EQ(backend->upload(buffers[3], 0, &inverseMass, sizeof(inverseMass)), Result::kSuccess);

  IntegrateKernelArgs arguments{
      buffers[0], buffers[1], buffers[2], buffers[3], 1, 0.25F, Vec3{0.0F, -8.0F, 0.0F}};
  KernelArg kernelArgument{&arguments, sizeof(arguments)};
  DispatchDesc dispatch{KernelId::kIntegrate, Dim3{1, 1, 1}, Dim3{1, 1, 1}, &kernelArgument, 1, {}};
  ASSERT_EQ(backend->dispatch(dispatch), Result::kSuccess);

  // The backend must not retain this caller-owned argument block.
  arguments.deltaTime = 1000.0F;
  arguments.gravity = Vec3{1000.0F, 1000.0F, 1000.0F};
  ASSERT_EQ(backend->sync(), Result::kSuccess);
  Vec3 actualPosition{};
  ASSERT_EQ(backend->download(buffers[0], 0, &actualPosition, sizeof(actualPosition)),
            Result::kSuccess);
  EXPECT_FLOAT_EQ(actualPosition.x, 2.0F);
  EXPECT_FLOAT_EQ(actualPosition.y, 2.75F);
  EXPECT_FLOAT_EQ(actualPosition.z, 4.5F);

  arguments = IntegrateKernelArgs{buffers[0], buffers[1], buffers[2], buffers[3], 1, 0.25F, Vec3{}};
  kernelArgument = KernelArg{&arguments, sizeof(arguments)};
  dispatch =
      DispatchDesc{KernelId::kIntegrate, Dim3{1, 1, 1}, Dim3{1, 1, 1}, &kernelArgument, 1, {}};

  DispatchDesc invalid = dispatch;
  invalid.arguments = nullptr;
  EXPECT_EQ(backend->dispatch(invalid), Result::kInvalidArgument);
  invalid = dispatch;
  invalid.argumentCount = 0;
  EXPECT_EQ(backend->dispatch(invalid), Result::kInvalidArgument);
  invalid = dispatch;
  KernelArg undersized{&arguments, sizeof(arguments) - 1};
  invalid.arguments = &undersized;
  EXPECT_EQ(backend->dispatch(invalid), Result::kInvalidArgument);
  invalid = dispatch;
  invalid.stream = Stream{1};
  EXPECT_EQ(backend->dispatch(invalid), Result::kInvalidArgument);
  invalid = dispatch;
  invalid.grid = Dim3{0, 1, 1};
  EXPECT_EQ(backend->dispatch(invalid), Result::kInvalidArgument);
  invalid = dispatch;
  invalid.grid = Dim3{1, 2, 1};
  EXPECT_EQ(backend->dispatch(invalid), Result::kInvalidArgument);
  invalid = dispatch;
  invalid.block = Dim3{1025, 1, 1};
  EXPECT_EQ(backend->dispatch(invalid), Result::kInvalidArgument);
  arguments.particleCount = 2;
  EXPECT_EQ(backend->dispatch(dispatch), Result::kInvalidArgument);

  arguments.particleCount = 1;
  arguments.positions = foreignPositions;
  EXPECT_EQ(backend->dispatch(dispatch), Result::kInvalidHandle);
  arguments.positions = smallPositions;
  EXPECT_EQ(backend->dispatch(dispatch), Result::kOutOfBounds);
  arguments.positions = buffers[1];
  EXPECT_EQ(backend->dispatch(dispatch), Result::kInvalidArgument);
  arguments.positions = buffers[0];
  arguments.deltaTime = 0.0F;
  EXPECT_EQ(backend->dispatch(dispatch), Result::kInvalidArgument);

  dispatch.kernel = KernelId::kBuildSpatialHash;
  EXPECT_EQ(backend->dispatch(dispatch), Result::kUnsupported);
  dispatch.kernel = static_cast<KernelId>(65535);
  EXPECT_EQ(backend->dispatch(dispatch), Result::kUnsupported);

  for (Buffer& buffer : buffers) {
    EXPECT_EQ(backend->free(&buffer), Result::kSuccess);
  }
  EXPECT_EQ(backend->free(&smallPositions), Result::kSuccess);
  EXPECT_EQ(foreignBackend->free(&foreignPositions), Result::kSuccess);
}

TEST(CudaDistancePipeline, HandlesNoConstraintsAndPreservesNegativeZeroFixedState) {
  WorldConfig config{};
  config.fixedTimeStep = 0.25F;
  config.solverIterations = 3;
  config.gravity = Vec3{0.0F, -8.0F, 0.0F};
  World world(config);
  const ParticleDesc fixed{
      Vec3{-0.0F, 2.0F, -3.0F},
      Vec3{-0.0F, 7.0F, -9.0F},
      -0.0F,
  };
  const std::array<ParticleDesc, 2> particles{{
      fixed,
      {Vec3{1.0F, 2.0F, 3.0F}, Vec3{4.0F, 5.0F, 6.0F}, 1.0F},
  }};
  addParticles(&world, particles.data(), particles.size());

  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(world, &pipeline), Result::kSuccess);
  ASSERT_NE(pipeline, nullptr);
  EXPECT_EQ(pipeline->constraintCount(), 0U);
  EXPECT_EQ(pipeline->colorOffsets(), (std::vector<std::uint32_t>{0}));

  std::uint32_t completed = 99;
  ASSERT_EQ(pipeline->step(config.fixedTimeStep, &completed), Result::kSuccess);
  EXPECT_EQ(completed, 1U);
  EXPECT_EQ(pipeline->enqueuedLambdaClearCount(), 0U);

  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(pipeline->download(&snapshot), Result::kSuccess);
  ASSERT_EQ(snapshot.positions.size(), 2U);
  expectVec3BitsEqual(snapshot.positions[0], fixed.position);
  expectVec3BitsEqual(snapshot.previousPositions[0], fixed.position);
  expectVec3BitsEqual(snapshot.velocities[0], fixed.velocity);
  EXPECT_EQ(floatBits(snapshot.inverseMasses[0]), floatBits(fixed.invMass));

  EXPECT_FLOAT_EQ(snapshot.previousPositions[1].x, 1.0F);
  EXPECT_FLOAT_EQ(snapshot.previousPositions[1].y, 2.0F);
  EXPECT_FLOAT_EQ(snapshot.velocities[1].y, 3.0F);
  EXPECT_FLOAT_EQ(snapshot.positions[1].x, 2.0F);
  EXPECT_FLOAT_EQ(snapshot.positions[1].y, 2.75F);
  EXPECT_FLOAT_EQ(snapshot.positions[1].z, 4.5F);
}

TEST(CudaDistancePipeline, SolvesOneCompliantConstraintAndClearsLambdaPerSubstep) {
  WorldConfig config{};
  config.fixedTimeStep = 0.5F;
  config.solverIterations = 2;
  config.gravity = Vec3{};
  World world(config);
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{2.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticles(&world, particles.data(), particles.size());
  addConstraint(&world, DistanceConstraintDesc{0, 1, 1.0F, 0.25F});

  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(world, &pipeline), Result::kSuccess);
  ASSERT_EQ(pipeline->step(config.fixedTimeStep, nullptr), Result::kSuccess);
  EXPECT_EQ(pipeline->enqueuedLambdaClearCount(), 1U);

  DistancePipelineSnapshot firstSnapshot;
  ASSERT_EQ(pipeline->download(&firstSnapshot), Result::kSuccess);
  EXPECT_NEAR(firstSnapshot.positions[0].x, 1.0F / 3.0F, 1.0e-6F);
  EXPECT_NEAR(firstSnapshot.positions[1].x, 5.0F / 3.0F, 1.0e-6F);
  EXPECT_NEAR(firstSnapshot.lambdas[0], -1.0F / 3.0F, 1.0e-6F);

  ASSERT_EQ(pipeline->step(config.fixedTimeStep * 2.0F, nullptr), Result::kSuccess);
  EXPECT_EQ(pipeline->enqueuedLambdaClearCount(), 3U);
  EXPECT_EQ(pipeline->completedSubstepCount(), 3U);
}

TEST(CudaDistancePipeline, SkipsZeroDistanceConstraintWithoutNonFiniteState) {
  WorldConfig config{};
  config.gravity = Vec3{};
  World world(config);
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{3.0F, -4.0F, 5.0F}, Vec3{}, 1.0F},
      {Vec3{3.0F, -4.0F, 5.0F}, Vec3{}, 1.0F},
  }};
  addParticles(&world, particles.data(), particles.size());
  addConstraint(&world, DistanceConstraintDesc{0, 1, 1.0F, 0.0F});

  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(world, &pipeline), Result::kSuccess);
  ASSERT_EQ(pipeline->step(config.fixedTimeStep, nullptr), Result::kSuccess);

  DistancePipelineSnapshot snapshot;
  ASSERT_EQ(pipeline->download(&snapshot), Result::kSuccess);
  for (const Vec3& position : snapshot.positions) {
    EXPECT_TRUE(isFinite(position));
    EXPECT_FLOAT_EQ(position.x, 3.0F);
    EXPECT_FLOAT_EQ(position.y, -4.0F);
    EXPECT_FLOAT_EQ(position.z, 5.0F);
  }
  ASSERT_EQ(snapshot.lambdas.size(), 1U);
  EXPECT_FLOAT_EQ(snapshot.lambdas[0], 0.0F);
}

}  // namespace
}  // namespace apx::compute
