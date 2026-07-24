#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "compute/collision_kernel_args.h"
#include "compute/cuda/cuda_backend.h"
#include "compute/cuda/cuda_distance_pipeline.h"
#include "core/collision/collider_proxy.h"
#include "core/collision/spatial_hash.h"
#include "core/world.h"

namespace apx::compute {
namespace {

template <typename Element>
Buffer allocateAndUpload(Backend* backend, const Element* data, std::size_t count) {
  Buffer buffer{};
  EXPECT_EQ(backend->allocate(count * sizeof(Element), BufferUsage::kStorage, &buffer),
            Result::kSuccess);
  if (static_cast<bool>(buffer)) {
    EXPECT_EQ(backend->upload(buffer, 0, data, count * sizeof(Element)), Result::kSuccess);
  }
  return buffer;
}

template <typename Element>
Buffer allocateElements(Backend* backend, std::size_t count) {
  Buffer buffer{};
  EXPECT_EQ(backend->allocate(count * sizeof(Element), BufferUsage::kStorage, &buffer),
            Result::kSuccess);
  return buffer;
}

[[nodiscard]] DispatchDesc makeDispatch(KernelId kernel, const KernelArg* argument,
                                        std::uint32_t count) {
  const std::uint32_t grid = count / 256U + (count % 256U != 0 ? 1U : 0U);
  return DispatchDesc{kernel, Dim3{grid, 1, 1}, Dim3{256, 1, 1}, argument, 1, {}};
}

void addParticles(World* world, const ParticleDesc* particles, std::size_t count) {
  ParticleId first = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world->addParticles(particles, count, &first), WorldResult::kSuccess);
}

[[nodiscard]] WorldConfig collisionConfig() {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F;
  config.solverIterations = 1;
  config.gravity = Vec3{};
  config.particleRadius = 0.5F;
  return config;
}

[[nodiscard]] ColliderProxy sphere(Vec3 center, float radius) {
  ColliderProxy proxy{};
  proxy.type = ColliderProxyType::kSphere;
  proxy.data0 = Vec4{center.x, center.y, center.z, radius};
  return proxy;
}

[[nodiscard]] ColliderProxy capsule(Vec3 pointA, Vec3 pointB, float radius) {
  ColliderProxy proxy{};
  proxy.type = ColliderProxyType::kCapsule;
  proxy.data0 = Vec4{pointA.x, pointA.y, pointA.z, radius};
  proxy.data1 = Vec4{pointB.x, pointB.y, pointB.z, 0.0F};
  return proxy;
}

TEST(CudaSpatialHashDispatch, StableSortMatchesCpuKeyCoordinateAndIdContract) {
  auto backend = createCudaBackend();
  ASSERT_NE(backend, nullptr);
  const std::array<Vec3, 5> positions{{
      {0.1F, 0.0F, 0.0F},
      {0.2F, 0.0F, 0.0F},
      {-0.1F, 0.0F, 0.0F},
      {1.1F, 0.0F, 0.0F},
      {0.3F, 0.0F, 0.0F},
  }};
  const std::uint32_t clearStatus = 0;
  const Buffer positionBuffer =
      allocateAndUpload(backend.get(), positions.data(), positions.size());
  const Buffer unsortedKeys = allocateElements<std::uint64_t>(backend.get(), positions.size());
  const Buffer unsortedValues = allocateElements<SpatialHashValue>(backend.get(), positions.size());
  const Buffer sortedKeys = allocateElements<std::uint64_t>(backend.get(), positions.size());
  const Buffer sortedValues = allocateElements<SpatialHashValue>(backend.get(), positions.size());
  const Buffer status = allocateAndUpload(backend.get(), &clearStatus, 1);

  const BuildSpatialHashKernelArgs arguments{
      positionBuffer,
      unsortedKeys,
      unsortedValues,
      sortedKeys,
      sortedValues,
      status,
      static_cast<std::uint32_t>(positions.size()),
      1.0F,
  };
  const KernelArg kernelArgument{&arguments, sizeof(arguments)};
  const DispatchDesc dispatch =
      makeDispatch(KernelId::kBuildSpatialHash, &kernelArgument, arguments.particleCount);
  ASSERT_EQ(backend->dispatch(dispatch), Result::kSuccess);
  ASSERT_EQ(backend->sync(), Result::kSuccess);

  std::array<std::uint64_t, 5> actualKeys{};
  std::array<SpatialHashValue, 5> actualValues{};
  ASSERT_EQ(backend->download(sortedKeys, 0, actualKeys.data(), sizeof(actualKeys)),
            Result::kSuccess);
  ASSERT_EQ(backend->download(sortedValues, 0, actualValues.data(), sizeof(actualValues)),
            Result::kSuccess);

  std::array<SpatialHashEntry, 5> expected{};
  for (std::size_t index = 0; index < positions.size(); ++index) {
    SpatialHashValue cell{};
    ASSERT_TRUE(positionToSpatialCell(positions[index], 1.0F, &cell));
    cell.objectId = static_cast<std::uint32_t>(index);
    expected[index] = SpatialHashEntry{spatialCellHash(cell.x, cell.y, cell.z), cell};
  }
  sortSpatialHashEntries(expected.data(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_EQ(actualKeys[index], expected[index].key);
    EXPECT_EQ(actualValues[index].x, expected[index].value.x);
    EXPECT_EQ(actualValues[index].y, expected[index].value.y);
    EXPECT_EQ(actualValues[index].z, expected[index].value.z);
    EXPECT_EQ(actualValues[index].objectId, expected[index].value.objectId);
  }
}

TEST(CudaSpatialHashDispatch, FailureSeedsDeterministicRecordsBeforeCubSort) {
  auto backend = createCudaBackend();
  ASSERT_NE(backend, nullptr);
  const Vec3 position{3.0e9F, 0.0F, 0.0F};
  const std::uint32_t clearStatus = 0;
  const Buffer positionBuffer = allocateAndUpload(backend.get(), &position, 1);
  const Buffer unsortedKeys = allocateElements<std::uint64_t>(backend.get(), 1);
  const Buffer unsortedValues = allocateElements<SpatialHashValue>(backend.get(), 1);
  const Buffer sortedKeys = allocateElements<std::uint64_t>(backend.get(), 1);
  const Buffer sortedValues = allocateElements<SpatialHashValue>(backend.get(), 1);
  const Buffer status = allocateAndUpload(backend.get(), &clearStatus, 1);
  const BuildSpatialHashKernelArgs arguments{
      positionBuffer, unsortedKeys, unsortedValues, sortedKeys, sortedValues, status, 1, 1.0F,
  };
  const KernelArg kernelArgument{&arguments, sizeof(arguments)};
  const DispatchDesc dispatch = makeDispatch(KernelId::kBuildSpatialHash, &kernelArgument, 1);
  ASSERT_EQ(backend->dispatch(dispatch), Result::kSuccess);
  ASSERT_EQ(backend->sync(), Result::kSuccess);

  std::uint32_t actualStatus = 0;
  std::uint64_t actualKey = 1;
  SpatialHashValue actualValue{1, 1, 1, 99};
  ASSERT_EQ(backend->download(status, 0, &actualStatus, sizeof(actualStatus)), Result::kSuccess);
  ASSERT_EQ(backend->download(sortedKeys, 0, &actualKey, sizeof(actualKey)), Result::kSuccess);
  ASSERT_EQ(backend->download(sortedValues, 0, &actualValue, sizeof(actualValue)),
            Result::kSuccess);
  EXPECT_EQ(actualStatus, 1U);
  EXPECT_EQ(actualKey, 0U);
  EXPECT_EQ(actualValue.x, 0);
  EXPECT_EQ(actualValue.y, 0);
  EXPECT_EQ(actualValue.z, 0);
  EXPECT_EQ(actualValue.objectId, 0U);
}

TEST(CudaCollisionDispatch, FiltersEqualHashRecordsWhoseFullCoordinatesDiffer) {
  auto backend = createCudaBackend();
  ASSERT_NE(backend, nullptr);
  const std::array<Vec3, 2> positions{{Vec3{}, Vec3{}}};
  const std::array<float, 2> inverseMasses{{1.0F, 1.0F}};
  const std::uint64_t key = spatialCellHash(0, 0, 0);
  const std::array<std::uint64_t, 2> keys{{key, key}};
  const std::array<SpatialHashValue, 2> values{{
      {100, 100, 100, 0},
      {101, 101, 101, 1},
  }};
  const std::uint32_t clearStatus = 0;
  const Buffer positionsIn = allocateAndUpload(backend.get(), positions.data(), positions.size());
  const Buffer positionsOut = allocateElements<Vec3>(backend.get(), positions.size());
  const Buffer masses =
      allocateAndUpload(backend.get(), inverseMasses.data(), inverseMasses.size());
  const Buffer sortedKeys = allocateAndUpload(backend.get(), keys.data(), keys.size());
  const Buffer sortedValues = allocateAndUpload(backend.get(), values.data(), values.size());
  const Buffer status = allocateAndUpload(backend.get(), &clearStatus, 1);
  const SolveCollisionsKernelArgs arguments{
      positionsIn, positionsOut, masses, sortedKeys, sortedValues, {}, status, 2, 0, 0.5F, 1.0F,
  };
  const KernelArg kernelArgument{&arguments, sizeof(arguments)};
  const DispatchDesc dispatch = makeDispatch(KernelId::kSolveCollisions, &kernelArgument, 2);
  ASSERT_EQ(backend->dispatch(dispatch), Result::kSuccess);
  ASSERT_EQ(backend->sync(), Result::kSuccess);
  std::array<Vec3, 2> actual{};
  ASSERT_EQ(backend->download(positionsOut, 0, actual.data(), sizeof(actual)), Result::kSuccess);
  for (const Vec3& value : actual) {
    EXPECT_FLOAT_EQ(value.x, 0.0F);
    EXPECT_FLOAT_EQ(value.y, 0.0F);
    EXPECT_FLOAT_EQ(value.z, 0.0F);
  }
}

TEST(CudaCollisionDispatch, WriteDiagnosticsRejectsOutOfRangeSortedObjectIdBeforeRead) {
  auto backend = createCudaBackend();
  ASSERT_NE(backend, nullptr);
  const std::array<Vec3, 2> positions{{Vec3{}, Vec3{}}};
  const std::uint64_t key = spatialCellHash(0, 0, 0);
  const std::array<std::uint64_t, 2> keys{{key, key}};
  const std::array<SpatialHashValue, 2> values{{
      {0, 0, 0, 0},
      {0, 0, 0, 2},
  }};
  const std::array<std::uint32_t, 2> pairCounts{{1, 0}};
  const std::array<std::uint32_t, 2> proxyCounts{{0, 0}};
  const std::array<std::uint32_t, 2> pairOffsets{{0, 1}};
  const std::array<std::uint32_t, 2> proxyOffsets{{0, 0}};
  const std::uint32_t clearStatus = 0;

  const Buffer positionBuffer =
      allocateAndUpload(backend.get(), positions.data(), positions.size());
  const Buffer sortedKeys = allocateAndUpload(backend.get(), keys.data(), keys.size());
  const Buffer sortedValues = allocateAndUpload(backend.get(), values.data(), values.size());
  const Buffer pairCountBuffer =
      allocateAndUpload(backend.get(), pairCounts.data(), pairCounts.size());
  const Buffer proxyCountBuffer =
      allocateAndUpload(backend.get(), proxyCounts.data(), proxyCounts.size());
  const Buffer pairOffsetBuffer =
      allocateAndUpload(backend.get(), pairOffsets.data(), pairOffsets.size());
  const Buffer proxyOffsetBuffer =
      allocateAndUpload(backend.get(), proxyOffsets.data(), proxyOffsets.size());
  const Buffer pairIds = allocateElements<std::uint64_t>(backend.get(), 1);
  const Buffer proxyIds = allocateElements<std::uint64_t>(backend.get(), 1);
  const Buffer status = allocateAndUpload(backend.get(), &clearStatus, 1);

  const WriteCollisionContactsKernelArgs arguments{
      positionBuffer,
      sortedKeys,
      sortedValues,
      {},
      pairCountBuffer,
      proxyCountBuffer,
      pairOffsetBuffer,
      proxyOffsetBuffer,
      pairIds,
      proxyIds,
      status,
      2,
      0,
      1,
      0,
      0.5F,
      1.0F,
  };
  const KernelArg kernelArgument{&arguments, sizeof(arguments)};
  const DispatchDesc dispatch = makeDispatch(KernelId::kWriteCollisionContacts, &kernelArgument, 2);
  ASSERT_EQ(backend->dispatch(dispatch), Result::kSuccess);
  ASSERT_EQ(backend->sync(), Result::kSuccess);

  std::uint32_t actualStatus = 0;
  ASSERT_EQ(backend->download(status, 0, &actualStatus, sizeof(actualStatus)), Result::kSuccess);
  EXPECT_EQ(actualStatus, 1U);
}

TEST(CudaCollisionPipeline, ReplacesClearsAndStronglyValidatesProxyTable) {
  World world(collisionConfig());
  const ParticleDesc particle{Vec3{}, Vec3{}, 1.0F};
  addParticles(&world, &particle, 1);
  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(world, &pipeline), Result::kSuccess);

  CollisionDiagnostics diagnostics;
  ASSERT_EQ(pipeline->collectCollisionDiagnostics(&diagnostics), Result::kSuccess);
  EXPECT_TRUE(diagnostics.particleProxyIds.empty());

  const ColliderProxy valid = sphere(Vec3{}, 0.25F);
  ASSERT_EQ(pipeline->setColliderProxies(&valid, 1), Result::kSuccess);
  ASSERT_EQ(pipeline->collectCollisionDiagnostics(&diagnostics), Result::kSuccess);
  ASSERT_EQ(diagnostics.particleProxyIds.size(), 1U);
  EXPECT_EQ(diagnostics.particleProxyIds[0], makeParticleProxyContactId(0, 0));

  ColliderProxy invalid = valid;
  invalid.data0.w = -1.0F;
  EXPECT_EQ(pipeline->setColliderProxies(&invalid, 1), Result::kInvalidArgument);
  ASSERT_EQ(pipeline->collectCollisionDiagnostics(&diagnostics), Result::kSuccess);
  EXPECT_EQ(diagnostics.particleProxyIds.size(), 1U);
  EXPECT_EQ(pipeline->setColliderProxies(
                &valid, static_cast<std::size_t>(std::numeric_limits<ColliderProxyId>::max()) + 1U),
            Result::kOutOfBounds);

  ASSERT_EQ(pipeline->setColliderProxies(nullptr, 0), Result::kSuccess);
  ASSERT_EQ(pipeline->collectCollisionDiagnostics(&diagnostics), Result::kSuccess);
  EXPECT_TRUE(diagnostics.particleProxyIds.empty());
}

TEST(CudaCollisionPipeline, CollisionFailuresAreStickyAcrossQueuedSubsteps) {
  World world(collisionConfig());
  const ParticleDesc particle{Vec3{3.0e9F, 0.0F, 0.0F}, Vec3{}, 1.0F};
  addParticles(&world, &particle, 1);
  std::unique_ptr<CudaDistancePipeline> pipeline;
  ASSERT_EQ(CudaDistancePipeline::create(world, &pipeline), Result::kSuccess);
  EXPECT_EQ(world.step(2.0F), WorldResult::kNumericalFailure);
  ASSERT_EQ(pipeline->step(2.0F), Result::kSuccess);
  EXPECT_EQ(pipeline->sync(), Result::kNumericalFailure);

  DistancePipelineSnapshot snapshot;
  EXPECT_EQ(pipeline->download(&snapshot), Result::kNumericalFailure);
  EXPECT_EQ(pipeline->step(1.0F), Result::kNumericalFailure);
  CollisionDiagnostics diagnostics;
  EXPECT_EQ(pipeline->collectCollisionDiagnostics(&diagnostics), Result::kNumericalFailure);
}

TEST(CudaCollisionPipeline, FarFiniteSphereAndCapsuleSquaredDistanceInfinityDoNotPoison) {
  const std::array<ColliderProxy, 2> proxies{{
      sphere(Vec3{std::numeric_limits<float>::max(), 0.0F, 0.0F}, 0.25F),
      capsule(Vec3{1.0e25F, 0.0F, 0.0F}, Vec3{1.0e25F + 1.0e18F, 0.0F, 0.0F}, 0.25F),
  }};
  for (const ColliderProxy& proxy : proxies) {
    World world(collisionConfig());
    const ParticleDesc particle{Vec3{}, Vec3{}, 1.0F};
    addParticles(&world, &particle, 1);
    ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);

    std::unique_ptr<CudaDistancePipeline> pipeline;
    ASSERT_EQ(CudaDistancePipeline::create(world, &pipeline), Result::kSuccess);
    ASSERT_EQ(pipeline->step(1.0F), Result::kSuccess);
    ASSERT_EQ(pipeline->sync(), Result::kSuccess);

    DistancePipelineSnapshot snapshot;
    ASSERT_EQ(pipeline->download(&snapshot), Result::kSuccess);
    ASSERT_EQ(snapshot.positions.size(), 1U);
    EXPECT_FLOAT_EQ(snapshot.positions[0].x, 0.0F);
    EXPECT_FLOAT_EQ(snapshot.positions[0].y, 0.0F);
    EXPECT_FLOAT_EQ(snapshot.positions[0].z, 0.0F);

    CollisionDiagnostics diagnostics;
    ASSERT_EQ(pipeline->collectCollisionDiagnostics(&diagnostics), Result::kSuccess);
    EXPECT_TRUE(diagnostics.particleProxyIds.empty());
  }
}

}  // namespace
}  // namespace apx::compute
