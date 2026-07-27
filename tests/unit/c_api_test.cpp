#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "adaptorphysx/apx_c_api.h"

namespace {

struct WorldOwner final {
  WorldOwner() = default;
  ~WorldOwner() {
    if (handle != nullptr) {
      (void)apxDestroyWorld(handle);
    }
  }

  WorldOwner(const WorldOwner&) = delete;
  WorldOwner& operator=(const WorldOwner&) = delete;
  WorldOwner(WorldOwner&& other) noexcept : handle(other.handle) { other.handle = nullptr; }
  WorldOwner& operator=(WorldOwner&&) = delete;

  ApxWorldHandle handle = nullptr;
};

[[nodiscard]] ApxWorldDesc makeWorldDesc(float particleRadius = 0.0F) {
  ApxWorldDesc desc{};
  desc.structSize = sizeof(desc);
  desc.backend = APX_BACKEND_CPU;
  desc.fixedTimeStep = 1.0F / 120.0F;
  desc.solverIterations = 8;
  desc.gravity = ApxVec3{0.0F, -9.81F, 0.0F};
  desc.particleRadius = particleRadius;
  desc.initialParticleCapacity = 4;
  return desc;
}

[[nodiscard]] WorldOwner createCpuWorld(float particleRadius = 0.0F) {
  WorldOwner owner;
  ApxWorldDesc desc = makeWorldDesc(particleRadius);
  EXPECT_EQ(apxCreateWorld(&desc, &owner.handle), APX_RESULT_SUCCESS);
  EXPECT_NE(owner.handle, nullptr);
  return owner;
}

void expectTerminalNumericalFailure(ApxBackendKind backend) {
  ApxWorldDesc desc = makeWorldDesc();
  desc.backend = backend;
  desc.fixedTimeStep = 1.0F;
  desc.solverIterations = 1;

  WorldOwner world;
  ASSERT_EQ(apxCreateWorld(&desc, &world.handle), APX_RESULT_SUCCESS);
  const ApxParticleDesc overflowParticle{
      ApxVec3{std::numeric_limits<float>::max(), 0.0F, 0.0F},
      ApxVec3{std::numeric_limits<float>::max(), 0.0F, 0.0F},
      1.0F,
  };
  std::uint32_t firstId = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, &overflowParticle, 1, &firstId), APX_RESULT_SUCCESS);

  ASSERT_EQ(apxStep(world.handle, 1.0F), APX_RESULT_NUMERICAL_FAILURE);
  EXPECT_EQ(apxStep(world.handle, 0.0F), APX_RESULT_NUMERICAL_FAILURE);

  ApxBufferView view{
      reinterpret_cast<const void*>(static_cast<std::uintptr_t>(1)),
      17,
      18,
      19,
  };
  EXPECT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_NUMERICAL_FAILURE);
  EXPECT_EQ(view.data, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(1)));
  EXPECT_EQ(view.sizeBytes, 17U);
  EXPECT_EQ(view.elementCount, 18U);
  EXPECT_EQ(view.elementStrideBytes, 19U);

  firstId = 23;
  EXPECT_EQ(apxAddParticles(world.handle, &overflowParticle, 1, &firstId),
            APX_RESULT_NUMERICAL_FAILURE);
  EXPECT_EQ(firstId, 23U);

  const ApxDistanceConstraintDesc constraint{0, 1, 1.0F, 0.0F};
  std::uint32_t firstConstraintId = 29;
  EXPECT_EQ(apxAddDistanceConstraints(world.handle, &constraint, 1, &firstConstraintId),
            APX_RESULT_NUMERICAL_FAILURE);
  EXPECT_EQ(firstConstraintId, 29U);

  const ApxClothDistanceConstraintDesc clothConstraint{0,    1,    1.0F,
                                                       0.0F, 2.0F, APX_CLOTH_DIRECTION_WARP};
  firstConstraintId = 31;
  EXPECT_EQ(apxAddClothDistanceConstraints(world.handle, &clothConstraint, 1, &firstConstraintId),
            APX_RESULT_NUMERICAL_FAILURE);
  EXPECT_EQ(firstConstraintId, 31U);
  std::uint32_t brokenCount = 37;
  EXPECT_EQ(apxGetBrokenClothDistanceConstraintIds(world.handle, nullptr, 0, &brokenCount),
            APX_RESULT_NUMERICAL_FAILURE);
  EXPECT_EQ(brokenCount, 37U);

  ApxColliderProxy plane{};
  plane.type = APX_COLLIDER_PLANE;
  plane.data0.y = 1.0F;
  EXPECT_EQ(apxSetColliderProxies(world.handle, &plane, 1), APX_RESULT_NUMERICAL_FAILURE);
  EXPECT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_NUMERICAL_FAILURE);

  ASSERT_EQ(apxDestroyWorld(world.handle), APX_RESULT_SUCCESS);
  world.handle = nullptr;
}

void expectTearQueryCapacityContract(ApxBackendKind backend) {
  ApxWorldDesc desc = makeWorldDesc();
  desc.backend = backend;
  desc.fixedTimeStep = 1.0F;
  desc.solverIterations = 1;
  desc.gravity = {};

  WorldOwner world;
  ASSERT_EQ(apxCreateWorld(&desc, &world.handle), APX_RESULT_SUCCESS);
  const std::array<ApxParticleDesc, 3> particles{{
      {ApxVec3{0.0F, 0.0F, 0.0F}, ApxVec3{}, 0.0F},
      {ApxVec3{1.0F, 0.0F, 0.0F}, ApxVec3{0.5F, 0.0F, 0.0F}, 1.0F},
      {ApxVec3{1.0F, 1.0F, 0.0F}, ApxVec3{}, 0.0F},
  }};
  std::uint32_t firstId = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, particles.data(),
                            static_cast<std::uint32_t>(particles.size()), &firstId),
            APX_RESULT_SUCCESS);
  const std::array<ApxClothDistanceConstraintDesc, 2> constraints{{
      {0, 1, 1.0F, 1.0e6F, 1.05F, APX_CLOTH_DIRECTION_WARP},
      {1, 2, 1.0F, 1.0e6F, 1.28F, APX_CLOTH_DIRECTION_WEFT},
  }};
  ASSERT_EQ(
      apxAddClothDistanceConstraints(world.handle, constraints.data(),
                                     static_cast<std::uint32_t>(constraints.size()), &firstId),
      APX_RESULT_SUCCESS);

  ASSERT_EQ(apxStep(world.handle, 1.0F), APX_RESULT_SUCCESS);
  std::uint32_t brokenCount = UINT32_MAX;
  ASSERT_EQ(apxGetBrokenClothDistanceConstraintIds(world.handle, nullptr, 0, &brokenCount),
            APX_RESULT_SUCCESS);
  ASSERT_EQ(brokenCount, 1U);
  std::array<std::uint32_t, 2> brokenIds{{77U, 88U}};
  ASSERT_EQ(apxGetBrokenClothDistanceConstraintIds(world.handle, brokenIds.data(), 2, &brokenCount),
            APX_RESULT_SUCCESS);
  EXPECT_EQ(brokenCount, 1U);
  EXPECT_EQ(brokenIds, (std::array<std::uint32_t, 2>{0U, 88U}));

  ASSERT_EQ(apxStep(world.handle, 1.0F), APX_RESULT_SUCCESS);
  brokenIds = {77U, 88U};
  ASSERT_EQ(apxGetBrokenClothDistanceConstraintIds(world.handle, brokenIds.data(), 1, &brokenCount),
            APX_RESULT_CAPACITY_EXCEEDED);
  EXPECT_EQ(brokenCount, 2U);
  EXPECT_EQ(brokenIds, (std::array<std::uint32_t, 2>{77U, 88U}));

  ASSERT_EQ(apxGetBrokenClothDistanceConstraintIds(world.handle, nullptr, 0, &brokenCount),
            APX_RESULT_SUCCESS);
  EXPECT_EQ(brokenCount, 2U);
  ASSERT_EQ(apxGetBrokenClothDistanceConstraintIds(world.handle, brokenIds.data(), 2, &brokenCount),
            APX_RESULT_SUCCESS);
  EXPECT_EQ(brokenCount, 2U);
  EXPECT_EQ(brokenIds, (std::array<std::uint32_t, 2>{0U, 1U}));
}

void expectRenderMappingQueryContract(ApxBackendKind backend) {
  ApxWorldDesc desc = makeWorldDesc();
  desc.backend = backend;
  desc.fixedTimeStep = 1.0F;
  desc.solverIterations = 1;
  desc.gravity = {};

  WorldOwner world;
  ASSERT_EQ(apxCreateWorld(&desc, &world.handle), APX_RESULT_SUCCESS);
  const std::array<ApxParticleDesc, 3> particles{{
      {ApxVec3{0.0F, 0.0F, 0.0F}, ApxVec3{}, 0.0F},
      {ApxVec3{2.0F, 0.0F, 0.0F}, ApxVec3{1.0F, 0.0F, 0.0F}, 1.0F},
      {ApxVec3{0.0F, 2.0F, 0.0F}, ApxVec3{}, 0.0F},
  }};
  std::uint32_t firstId = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, particles.data(),
                            static_cast<std::uint32_t>(particles.size()), &firstId),
            APX_RESULT_SUCCESS);
  const std::array<ApxRenderVertexBindingDesc, 2> bindings{{
      {0, 1, 2, 2.0F, 3.0F, 5.0F},
      {0, 1, 2, 1.0F, 1.0F, 0.0F},
  }};
  ASSERT_EQ(apxSetRenderVertexBindings(world.handle, bindings.data(),
                                       static_cast<std::uint32_t>(bindings.size())),
            APX_RESULT_SUCCESS);

  std::uint32_t count = UINT32_MAX;
  ASSERT_EQ(apxGetRenderVertexPositions(world.handle, nullptr, 0, &count), APX_RESULT_SUCCESS);
  ASSERT_EQ(count, 2U);
  std::array<ApxVec3, 2> positions{{
      {77.0F, 77.0F, 77.0F},
      {88.0F, 88.0F, 88.0F},
  }};
  ASSERT_EQ(apxGetRenderVertexPositions(world.handle, positions.data(), 1, &count),
            APX_RESULT_CAPACITY_EXCEEDED);
  EXPECT_EQ(count, 2U);
  EXPECT_FLOAT_EQ(positions[0].x, 77.0F);
  EXPECT_FLOAT_EQ(positions[1].x, 88.0F);
  ASSERT_EQ(apxGetRenderVertexPositions(world.handle, positions.data(), 2, &count),
            APX_RESULT_SUCCESS);
  EXPECT_FLOAT_EQ(positions[0].x, 0.6F);
  EXPECT_FLOAT_EQ(positions[0].y, 1.0F);
  EXPECT_FLOAT_EQ(positions[1].x, 1.0F);

  ASSERT_EQ(apxStep(world.handle, 1.0F), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxGetRenderVertexPositions(world.handle, positions.data(), 2, &count),
            APX_RESULT_SUCCESS);
  EXPECT_NEAR(positions[0].x, 0.9F, 1.0e-6F);
  EXPECT_FLOAT_EQ(positions[0].y, 1.0F);
  EXPECT_FLOAT_EQ(positions[1].x, 1.5F);
  EXPECT_EQ(apxSetRenderVertexBindings(world.handle, bindings.data(), 2), APX_RESULT_INVALID_STATE);
}

void expectCutQueryContract(ApxBackendKind backend) {
  ApxWorldDesc desc = makeWorldDesc();
  desc.backend = backend;
  desc.fixedTimeStep = 1.0F / 120.0F;
  desc.solverIterations = 4;
  desc.gravity = {};

  WorldOwner world;
  ASSERT_EQ(apxCreateWorldWithParticleCapacity(&desc, 6U, &world.handle), APX_RESULT_SUCCESS);
  const std::array<ApxParticleDesc, 5> particles{{
      {ApxVec3{0.0F, 0.0F, 0.0F}, ApxVec3{0.125F, 0.0F, 0.0F}, 1.0F},
      {ApxVec3{1.0F, 0.0F, 0.0F}, ApxVec3{0.25F, 0.0F, 0.0F}, 1.0F},
      {ApxVec3{-1.0F, 0.0F, 0.0F}, ApxVec3{}, 0.0F},
      {ApxVec3{0.0F, 1.0F, 0.0F}, ApxVec3{}, 0.0F},
      {ApxVec3{0.0F, -1.0F, 0.0F}, ApxVec3{}, 0.0F},
  }};
  std::uint32_t firstParticle = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, particles.data(),
                            static_cast<std::uint32_t>(particles.size()), &firstParticle),
            APX_RESULT_SUCCESS);
  const std::array<ApxClothDistanceConstraintDesc, 4> constraints{{
      {0, 1, 1.0F, 0.0F, 100.0F, APX_CLOTH_DIRECTION_WARP},
      {0, 2, 1.0F, 0.0F, 100.0F, APX_CLOTH_DIRECTION_WARP},
      {0, 3, 1.0F, 0.0F, 100.0F, APX_CLOTH_DIRECTION_WEFT},
      {0, 4, 1.0F, 0.0F, 100.0F, APX_CLOTH_DIRECTION_WEFT},
  }};
  std::uint32_t firstConstraint = UINT32_MAX;
  ASSERT_EQ(apxAddClothDistanceConstraints(world.handle, constraints.data(),
                                           static_cast<std::uint32_t>(constraints.size()),
                                           &firstConstraint),
            APX_RESULT_SUCCESS);

  const ApxCutQuery query{
      ApxVec3{0.0F, -2.0F, 0.0F},
      ApxVec3{0.0F, 2.0F, 0.0F},
      ApxVec3{2.0F, 0.0F, 0.0F},
      0.1F,
  };
  ApxCutResult result{77, 88, 99, 111};
  std::uint32_t cutConstraintCount = UINT32_MAX;
  std::uint32_t affectedParticleCount = UINT32_MAX;
  std::uint32_t activatedParticleCount = UINT32_MAX;
  EXPECT_EQ(apxGetLastCutDetails(world.handle, nullptr, 0, &cutConstraintCount, nullptr, 0,
                                 &affectedParticleCount, nullptr, 0, &activatedParticleCount),
            APX_RESULT_INVALID_STATE);
  EXPECT_EQ(apxCut(world.handle, &query, &result), APX_RESULT_INVALID_STATE);
  EXPECT_EQ(result.cutId, 77U);
  ASSERT_EQ(apxStep(world.handle, desc.fixedTimeStep * 0.5F), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxCut(world.handle, &query, &result), APX_RESULT_SUCCESS);
  EXPECT_EQ(result.cutId, 0U);
  EXPECT_EQ(result.cutConstraintCount, 2U);
  EXPECT_EQ(result.splitParticleCount, 1U);
  EXPECT_EQ(result.firstSplitParticleId, 5U);

  ASSERT_EQ(apxGetLastCutDetails(world.handle, nullptr, 0, &cutConstraintCount, nullptr, 0,
                                 &affectedParticleCount, nullptr, 0, &activatedParticleCount),
            APX_RESULT_SUCCESS);
  EXPECT_EQ(cutConstraintCount, 2U);
  EXPECT_EQ(affectedParticleCount, 3U);
  EXPECT_EQ(activatedParticleCount, 1U);

  std::array<std::uint32_t, 2> cutConstraintIds{{77U, 88U}};
  std::array<std::uint32_t, 3> affectedParticleIds{{77U, 88U, 99U}};
  std::array<std::uint32_t, 1> activatedParticleIds{{77U}};
  EXPECT_EQ(apxGetLastCutDetails(world.handle, cutConstraintIds.data(), 1, &cutConstraintCount,
                                 affectedParticleIds.data(), 3, &affectedParticleCount,
                                 activatedParticleIds.data(), 1, &activatedParticleCount),
            APX_RESULT_CAPACITY_EXCEEDED);
  EXPECT_EQ(cutConstraintIds, (std::array<std::uint32_t, 2>{77U, 88U}));
  EXPECT_EQ(affectedParticleIds, (std::array<std::uint32_t, 3>{77U, 88U, 99U}));
  EXPECT_EQ(activatedParticleIds, (std::array<std::uint32_t, 1>{77U}));

  ASSERT_EQ(apxGetLastCutDetails(world.handle, cutConstraintIds.data(), 2, &cutConstraintCount,
                                 affectedParticleIds.data(), 3, &affectedParticleCount,
                                 activatedParticleIds.data(), 1, &activatedParticleCount),
            APX_RESULT_SUCCESS);
  EXPECT_EQ(cutConstraintIds, (std::array<std::uint32_t, 2>{2U, 3U}));
  EXPECT_EQ(affectedParticleIds, (std::array<std::uint32_t, 3>{0U, 3U, 4U}));
  EXPECT_EQ(activatedParticleIds, (std::array<std::uint32_t, 1>{5U}));

  ApxBufferView view{};
  ASSERT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_SUCCESS);
  EXPECT_EQ(view.elementCount, 6U);
  ASSERT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_SUCCESS);
  std::array<std::uint32_t, 4> broken{99, 99, 99, 99};
  std::uint32_t brokenCount = UINT32_MAX;
  ASSERT_EQ(
      apxGetBrokenClothDistanceConstraintIds(
          world.handle, broken.data(), static_cast<std::uint32_t>(broken.size()), &brokenCount),
      APX_RESULT_SUCCESS);
  EXPECT_EQ(brokenCount, 2U);
  EXPECT_EQ(broken[0], 2U);
  EXPECT_EQ(broken[1], 3U);

  const ApxCutQuery invalid{
      ApxVec3{},
      ApxVec3{},
      ApxVec3{1.0F, 0.0F, 0.0F},
      0.0F,
  };
  result = ApxCutResult{77, 88, 99, 111};
  EXPECT_EQ(apxCut(world.handle, &invalid, &result), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(result.cutId, 77U);
  EXPECT_EQ(apxCut(world.handle, nullptr, &result), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(apxCut(world.handle, &query, nullptr), APX_RESULT_INVALID_ARGUMENT);

  WorldOwner exhausted;
  ASSERT_EQ(apxCreateWorldWithParticleCapacity(&desc, 5U, &exhausted.handle), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxAddParticles(exhausted.handle, particles.data(),
                            static_cast<std::uint32_t>(particles.size()), &firstParticle),
            APX_RESULT_SUCCESS);
  ASSERT_EQ(apxAddClothDistanceConstraints(exhausted.handle, constraints.data(),
                                           static_cast<std::uint32_t>(constraints.size()),
                                           &firstConstraint),
            APX_RESULT_SUCCESS);
  ASSERT_EQ(apxStep(exhausted.handle, desc.fixedTimeStep * 0.5F), APX_RESULT_SUCCESS);
  ApxCutResult capacityOutput{77U, 88U, 99U, 111U};
  EXPECT_EQ(apxCut(exhausted.handle, &query, &capacityOutput), APX_RESULT_CAPACITY_EXCEEDED);
  EXPECT_EQ(capacityOutput.cutId, 77U);
  EXPECT_EQ(apxGetLastCutDetails(exhausted.handle, nullptr, 0, &cutConstraintCount, nullptr, 0,
                                 &affectedParticleCount, nullptr, 0, &activatedParticleCount),
            APX_RESULT_INVALID_STATE);
  ApxBufferView exhaustedView{};
  ASSERT_EQ(apxMapParticleBuffer(exhausted.handle, &exhaustedView), APX_RESULT_SUCCESS);
  EXPECT_EQ(exhaustedView.elementCount, 5U);
  ASSERT_EQ(apxUnmapParticleBuffer(exhausted.handle), APX_RESULT_SUCCESS);
  brokenCount = UINT32_MAX;
  ASSERT_EQ(apxGetBrokenClothDistanceConstraintIds(exhausted.handle, nullptr, 0, &brokenCount),
            APX_RESULT_SUCCESS);
  EXPECT_EQ(brokenCount, 0U);
}

void expectKinematicTargetContract(ApxBackendKind backend) {
  ApxWorldDesc desc = makeWorldDesc();
  desc.backend = backend;
  desc.fixedTimeStep = 1.0F;
  desc.solverIterations = 2;
  desc.gravity = ApxVec3{0.0F, -1.0F, 0.0F};
  WorldOwner world;
  ASSERT_EQ(apxCreateWorld(&desc, &world.handle), APX_RESULT_SUCCESS);
  const std::array<ApxParticleDesc, 2> particles{{
      {ApxVec3{}, ApxVec3{}, 1.0F},
      {ApxVec3{1.0F, 0.0F, 0.0F}, ApxVec3{}, 1.0F},
  }};
  std::uint32_t first = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, particles.data(), 2, &first), APX_RESULT_SUCCESS);

  ApxKinematicTarget target{1U, 1U, ApxVec3{2.0F, 3.0F, 4.0F}};
  ASSERT_EQ(apxSetKinematicTargets(world.handle, &target, 1), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxStep(world.handle, 1.0F), APX_RESULT_SUCCESS);
  ApxBufferView view{};
  ASSERT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_SUCCESS);
  const auto* positions = static_cast<const ApxVec3*>(view.data);
  ASSERT_NE(positions, nullptr);
  EXPECT_FLOAT_EQ(positions[1].x, 2.0F);
  EXPECT_FLOAT_EQ(positions[1].y, 3.0F);
  EXPECT_FLOAT_EQ(positions[1].z, 4.0F);
  EXPECT_EQ(apxSetKinematicTargets(world.handle, &target, 1), APX_RESULT_ALREADY_MAPPED);
  ASSERT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_SUCCESS);

  target.position = ApxVec3{5.0F, 6.0F, 7.0F};
  ASSERT_EQ(apxSetKinematicTargets(world.handle, &target, 1), APX_RESULT_SUCCESS);
  const ApxKinematicTarget invalidActive{0U, 2U, ApxVec3{}};
  EXPECT_EQ(apxSetKinematicTargets(world.handle, &invalidActive, 1), APX_RESULT_INVALID_ARGUMENT);
  const std::array<ApxKinematicTarget, 2> duplicate{{
      {0U, 1U, ApxVec3{}},
      {0U, 0U, ApxVec3{}},
  }};
  EXPECT_EQ(apxSetKinematicTargets(world.handle, duplicate.data(), 2), APX_RESULT_INVALID_ARGUMENT);
  ASSERT_EQ(apxStep(world.handle, 1.0F), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_SUCCESS);
  positions = static_cast<const ApxVec3*>(view.data);
  EXPECT_FLOAT_EQ(positions[1].x, 5.0F);
  EXPECT_FLOAT_EQ(positions[1].y, 6.0F);
  EXPECT_FLOAT_EQ(positions[1].z, 7.0F);
  ASSERT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_SUCCESS);

  target.active = 0U;
  ASSERT_EQ(apxSetKinematicTargets(world.handle, &target, 1), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxSetKinematicTargets(world.handle, nullptr, 0), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxStep(world.handle, 1.0F), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_SUCCESS);
  positions = static_cast<const ApxVec3*>(view.data);
  EXPECT_FLOAT_EQ(positions[1].x, 5.0F);
  EXPECT_FLOAT_EQ(positions[1].y, 5.0F);
  EXPECT_FLOAT_EQ(positions[1].z, 7.0F);
  ASSERT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_SUCCESS);

  const ApxKinematicTarget outOfBounds{2U, 1U, ApxVec3{}};
  EXPECT_EQ(apxSetKinematicTargets(world.handle, &outOfBounds, 1), APX_RESULT_INVALID_ARGUMENT);
  target.position.x = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(apxSetKinematicTargets(world.handle, &target, 1), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(apxSetKinematicTargets(world.handle, nullptr, 1), APX_RESULT_INVALID_ARGUMENT);
}

TEST(CApiVersion, MatchesHeaderAndKeepsOutputsOnFailure) {
  std::uint32_t major = UINT32_MAX;
  std::uint32_t minor = UINT32_MAX;
  EXPECT_EQ(apxGetAbiVersion(&major, &minor), APX_RESULT_SUCCESS);
  EXPECT_EQ(major, APX_ABI_VERSION_MAJOR);
  EXPECT_EQ(minor, APX_ABI_VERSION_MINOR);
  EXPECT_EQ(APX_ABI_VERSION_MAJOR, 0U);
  EXPECT_EQ(APX_ABI_VERSION_MINOR, 6U);
  EXPECT_EQ(APX_ABI_VERSION, (APX_ABI_VERSION_MAJOR << UINT32_C(16)) | APX_ABI_VERSION_MINOR);

  major = 17;
  EXPECT_EQ(apxGetAbiVersion(&major, nullptr), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(major, 17U);
  EXPECT_EQ(apxGetAbiVersion(nullptr, &minor), APX_RESULT_INVALID_ARGUMENT);
}

TEST(CApiWorld, ValidatesDescriptorWithoutOverwritingOutput) {
  ApxWorldDesc desc = makeWorldDesc();
  auto sentinel = reinterpret_cast<ApxWorldHandle>(static_cast<std::uintptr_t>(1));
  ApxWorldHandle output = sentinel;

  desc.structSize = 0;
  EXPECT_EQ(apxCreateWorld(&desc, &output), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);

  desc = makeWorldDesc();
  desc.reserved[2] = 1;
  EXPECT_EQ(apxCreateWorld(&desc, &output), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);

  desc = makeWorldDesc();
  desc.backend = UINT32_C(99);
  EXPECT_EQ(apxCreateWorld(&desc, &output), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);

  desc = makeWorldDesc();
  desc.fixedTimeStep = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(apxCreateWorld(&desc, &output), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);

  desc = makeWorldDesc();
  EXPECT_EQ(apxCreateWorldWithParticleCapacity(&desc, 0U, &output), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);
  EXPECT_EQ(apxCreateWorldWithParticleCapacity(&desc, desc.initialParticleCapacity - 1U, &output),
            APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);

  EXPECT_EQ(apxCreateWorld(nullptr, &output), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(apxCreateWorld(&desc, nullptr), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(apxDestroyWorld(nullptr), APX_RESULT_INVALID_HANDLE);
}

TEST(CApiWorld, LegacyCreateKeepsInitialCapacityAsReserveOnly) {
  ApxWorldDesc desc = makeWorldDesc();
  desc.initialParticleCapacity = 1;
  WorldOwner world;
  ASSERT_EQ(apxCreateWorld(&desc, &world.handle), APX_RESULT_SUCCESS);
  const std::array<ApxParticleDesc, 2> particles{{
      {ApxVec3{0.0F, 0.0F, 0.0F}, ApxVec3{}, 1.0F},
      {ApxVec3{1.0F, 0.0F, 0.0F}, ApxVec3{}, 1.0F},
  }};
  std::uint32_t firstParticle = UINT32_MAX;
  EXPECT_EQ(apxAddParticles(world.handle, particles.data(),
                            static_cast<std::uint32_t>(particles.size()), &firstParticle),
            APX_RESULT_SUCCESS);
  EXPECT_EQ(firstParticle, 0U);
}

#if !APX_TEST_HAS_CUDA
TEST(CApiWorld, CpuOnlyLibraryReportsCudaBackendUnsupported) {
  ApxWorldDesc desc = makeWorldDesc();
  desc.backend = APX_BACKEND_CUDA;
  auto sentinel = reinterpret_cast<ApxWorldHandle>(static_cast<std::uintptr_t>(1));
  ApxWorldHandle output = sentinel;

  EXPECT_EQ(apxCreateWorld(&desc, &output), APX_RESULT_UNSUPPORTED);
  EXPECT_EQ(output, sentinel);
}
#endif

#if APX_TEST_HAS_CUDA
TEST(CApiCudaLifecycle, StepZeroAndPreMaterializeMapKeepTopologyBuilding) {
  ApxWorldDesc desc = makeWorldDesc();
  desc.backend = APX_BACKEND_CUDA;
  WorldOwner world;
  ASSERT_EQ(apxCreateWorld(&desc, &world.handle), APX_RESULT_SUCCESS);

  const ApxParticleDesc particle{ApxVec3{0.0F, 1.0F, 0.0F}, ApxVec3{}, 1.0F};
  std::uint32_t firstId = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, &particle, 1, &firstId), APX_RESULT_SUCCESS);

  ApxBufferView view{};
  ASSERT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_SUCCESS);
  ASSERT_EQ(view.elementCount, 1U);
  const auto* positions = static_cast<const ApxVec3*>(view.data);
  ASSERT_NE(positions, nullptr);
  EXPECT_FLOAT_EQ(positions[0].y, 1.0F);
  ASSERT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_SUCCESS);

  ASSERT_EQ(apxStep(world.handle, 0.0F), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxAddParticles(world.handle, &particle, 1, &firstId), APX_RESULT_SUCCESS);
  EXPECT_EQ(firstId, 1U);

  ASSERT_EQ(apxStep(world.handle, 1.0F / 120.0F), APX_RESULT_SUCCESS);
  view = {};
  ASSERT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_SUCCESS);
  EXPECT_EQ(view.elementCount, 2U);
  ASSERT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_SUCCESS);

  firstId = 41;
  EXPECT_EQ(apxAddParticles(world.handle, &particle, 1, &firstId), APX_RESULT_INVALID_STATE);
  EXPECT_EQ(firstId, 41U);
}
#endif

TEST(CApiTopology, StepZeroDoesNotSealAndPositiveStepDoes) {
  WorldOwner world = createCpuWorld();
  const ApxParticleDesc particle{ApxVec3{0.0F, 1.0F, 0.0F}, ApxVec3{}, 1.0F};
  std::uint32_t firstId = UINT32_MAX;

  ASSERT_EQ(apxAddParticles(world.handle, &particle, 1, &firstId), APX_RESULT_SUCCESS);
  EXPECT_EQ(firstId, 0U);
  ASSERT_EQ(apxStep(world.handle, 0.0F), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxAddParticles(world.handle, &particle, 1, &firstId), APX_RESULT_SUCCESS);
  EXPECT_EQ(firstId, 1U);

  ASSERT_EQ(apxStep(world.handle, 1.0F / 120.0F), APX_RESULT_SUCCESS);
  firstId = 91;
  EXPECT_EQ(apxAddParticles(world.handle, &particle, 1, &firstId), APX_RESULT_INVALID_STATE);
  EXPECT_EQ(firstId, 91U);

  ApxDistanceConstraintDesc constraint{0, 1, 1.0F, 0.0F};
  std::uint32_t firstConstraintId = 73;
  EXPECT_EQ(apxAddDistanceConstraints(world.handle, &constraint, 1, &firstConstraintId),
            APX_RESULT_INVALID_STATE);
  EXPECT_EQ(firstConstraintId, 73U);
}

TEST(CApiBatches, RejectsInvalidInputAtomicallyAndKeepsOutputs) {
  WorldOwner world = createCpuWorld();
  ApxParticleDesc particles[2]{};
  particles[0].inverseMass = 1.0F;
  particles[1].inverseMass = 1.0F;
  particles[1].position.x = std::numeric_limits<float>::infinity();
  std::uint32_t firstId = 55;

  EXPECT_EQ(apxAddParticles(world.handle, particles, 2, &firstId), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(firstId, 55U);

  ApxBufferView view{};
  ASSERT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_SUCCESS);
  EXPECT_EQ(view.data, nullptr);
  EXPECT_EQ(view.sizeBytes, 0U);
  EXPECT_EQ(view.elementCount, 0U);
  EXPECT_EQ(view.elementStrideBytes, sizeof(ApxVec3));
  EXPECT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_SUCCESS);

  firstId = 12;
  EXPECT_EQ(apxAddParticles(world.handle, nullptr, 0, &firstId), APX_RESULT_SUCCESS);
  EXPECT_EQ(firstId, 0U);
}

TEST(CApiClothBend, AddsStrictlyAdditiveDescriptorsAndReturnsStableEmptyBrokenSet) {
  WorldOwner world = createCpuWorld();
  const ApxParticleDesc particles[]{
      {ApxVec3{0.0F, 0.0F, 0.0F}, ApxVec3{}, 1.0F},
      {ApxVec3{1.0F, 0.0F, 0.0F}, ApxVec3{}, 1.0F},
      {ApxVec3{0.0F, 1.0F, 0.0F}, ApxVec3{}, 1.0F},
      {ApxVec3{1.0F, -1.0F, 0.0F}, ApxVec3{}, 1.0F},
  };
  std::uint32_t firstId = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, particles, 4, &firstId), APX_RESULT_SUCCESS);
  ASSERT_EQ(firstId, 0U);

  const ApxClothDistanceConstraintDesc cloth{0, 1, 1.0F, 1.0e-4F, 1.5F, APX_CLOTH_DIRECTION_WARP};
  firstId = UINT32_MAX;
  ASSERT_EQ(apxAddClothDistanceConstraints(world.handle, &cloth, 1, &firstId), APX_RESULT_SUCCESS);
  EXPECT_EQ(firstId, 0U);

  const ApxBendConstraintDesc bend{
      2, 3, 0, 1, 0, 1.0e-3F,
  };
  firstId = UINT32_MAX;
  ASSERT_EQ(apxAddBendConstraints(world.handle, &bend, 1, &firstId), APX_RESULT_SUCCESS);
  EXPECT_EQ(firstId, 0U);

  std::uint32_t brokenCount = UINT32_MAX;
  EXPECT_EQ(apxGetBrokenClothDistanceConstraintIds(world.handle, nullptr, 0, &brokenCount),
            APX_RESULT_SUCCESS);
  EXPECT_EQ(brokenCount, 0U);
  std::uint32_t sentinel = 77;
  brokenCount = UINT32_MAX;
  EXPECT_EQ(apxGetBrokenClothDistanceConstraintIds(world.handle, &sentinel, 1, &brokenCount),
            APX_RESULT_SUCCESS);
  EXPECT_EQ(brokenCount, 0U);
  EXPECT_EQ(sentinel, 77U);

  const ApxClothDistanceConstraintDesc invalid{0, 1, 0.0F, 0.0F, 1.5F, APX_CLOTH_DIRECTION_WARP};
  firstId = 91;
  EXPECT_EQ(apxAddClothDistanceConstraints(world.handle, &invalid, 1, &firstId),
            APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(firstId, 91U);
  brokenCount = 83;
  EXPECT_EQ(apxGetBrokenClothDistanceConstraintIds(world.handle, nullptr, 1, &brokenCount),
            APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(brokenCount, 83U);
}

TEST(CApiTearing, CpuQueryIsCumulativeStableAndCapacityChecked) {
  expectTearQueryCapacityContract(APX_BACKEND_CPU);
}

#if APX_TEST_HAS_CUDA
TEST(CApiTearing, CudaQueryIsCumulativeStableAndCapacityChecked) {
  expectTearQueryCapacityContract(APX_BACKEND_CUDA);
}
#endif

TEST(CApiDualGridMapping, CpuQueryIsStableAndCapacityChecked) {
  expectRenderMappingQueryContract(APX_BACKEND_CPU);
}

TEST(CApiDualGridMapping, AutoBindingIsSerializableAndNormalsUseCallerOwnedBuffers) {
  ApxWorldDesc desc = makeWorldDesc();
  desc.gravity = {};
  WorldOwner world;
  ASSERT_EQ(apxCreateWorld(&desc, &world.handle), APX_RESULT_SUCCESS);
  const std::array<ApxParticleDesc, 3> particles{{
      {ApxVec3{0.0F, 0.0F, 0.0F}, ApxVec3{}, 0.0F},
      {ApxVec3{2.0F, 0.0F, 0.0F}, ApxVec3{}, 0.0F},
      {ApxVec3{0.0F, 2.0F, 0.0F}, ApxVec3{}, 0.0F},
  }};
  std::uint32_t firstId = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, particles.data(), 3, &firstId), APX_RESULT_SUCCESS);
  const std::array<ApxVec3, 3> renderRest{{
      {0.0F, 0.0F, 0.0F},
      {2.0F, 0.0F, 0.0F},
      {0.0F, 2.0F, 0.0F},
  }};
  const std::array<std::uint32_t, 3> simulationTriangle{{0, 1, 2}};
  ASSERT_EQ(apxBindRenderVertices(world.handle, renderRest.data(), 3, simulationTriangle.data(), 1),
            APX_RESULT_SUCCESS);

  std::uint32_t count = UINT32_MAX;
  ASSERT_EQ(apxGetRenderVertexBindings(world.handle, nullptr, 0, &count), APX_RESULT_SUCCESS);
  ASSERT_EQ(count, 3U);
  std::array<ApxRenderVertexBindingDesc, 3> serialized{};
  ASSERT_EQ(apxGetRenderVertexBindings(world.handle, serialized.data(), 2, &count),
            APX_RESULT_CAPACITY_EXCEEDED);
  ASSERT_EQ(count, 3U);
  ASSERT_EQ(apxGetRenderVertexBindings(world.handle, serialized.data(), 3, &count),
            APX_RESULT_SUCCESS);
  EXPECT_FLOAT_EQ(serialized[0].weightA, 1.0F);
  EXPECT_FLOAT_EQ(serialized[1].weightB, 1.0F);
  EXPECT_FLOAT_EQ(serialized[2].weightC, 1.0F);

  const std::array<std::uint32_t, 3> renderTriangle{{0, 1, 2}};
  ASSERT_EQ(apxSetRenderTriangles(world.handle, renderTriangle.data(), 1), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxStep(world.handle, 1.0F / 120.0F), APX_RESULT_SUCCESS);
  std::array<ApxVec3, 3> normals{};
  ASSERT_EQ(apxGetRenderVertexNormals(world.handle, normals.data(), 3, &count), APX_RESULT_SUCCESS);
  ASSERT_EQ(count, 3U);
  for (const ApxVec3& normal : normals) {
    EXPECT_FLOAT_EQ(normal.x, 0.0F);
    EXPECT_FLOAT_EQ(normal.y, 0.0F);
    EXPECT_FLOAT_EQ(normal.z, 1.0F);
  }
}

#if APX_TEST_HAS_CUDA
TEST(CApiDualGridMapping, CudaQueryIsStableAndCapacityChecked) {
  expectRenderMappingQueryContract(APX_BACKEND_CUDA);
}
#endif

TEST(CApiCut, CpuAppliesAtBoundaryAndReportsStableTopologyResult) {
  expectCutQueryContract(APX_BACKEND_CPU);
}

TEST(CApiKinematicTarget, CpuAppliesMoveAndReleaseAtFixedSubstepBoundary) {
  expectKinematicTargetContract(APX_BACKEND_CPU);
}

#if APX_TEST_HAS_CUDA
TEST(CApiKinematicTarget, CudaAppliesMoveAndReleaseAtFixedSubstepBoundary) {
  expectKinematicTargetContract(APX_BACKEND_CUDA);
}
#endif

#if APX_TEST_HAS_CUDA
TEST(CApiCut, CudaAppliesAtBoundaryAndReportsStableTopologyResult) {
  expectCutQueryContract(APX_BACKEND_CUDA);
}
#endif

TEST(CApiMap, EnforcesSingleReadOnlySnapshotAndBlocksMutation) {
  WorldOwner world = createCpuWorld();
  const ApxParticleDesc particle{
      ApxVec3{1.0F, 2.0F, 3.0F},
      ApxVec3{4.0F, 5.0F, 6.0F},
      1.0F,
  };
  std::uint32_t firstId = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, &particle, 1, &firstId), APX_RESULT_SUCCESS);

  ApxBufferView view{};
  ASSERT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_SUCCESS);
  ASSERT_NE(view.data, nullptr);
  EXPECT_EQ(view.sizeBytes, sizeof(ApxVec3));
  EXPECT_EQ(view.elementCount, 1U);
  EXPECT_EQ(view.elementStrideBytes, sizeof(ApxVec3));
  const auto* positions = static_cast<const ApxVec3*>(view.data);
  EXPECT_FLOAT_EQ(positions[0].x, 1.0F);
  EXPECT_FLOAT_EQ(positions[0].y, 2.0F);
  EXPECT_FLOAT_EQ(positions[0].z, 3.0F);

  ApxBufferView untouched{
      reinterpret_cast<const void*>(static_cast<std::uintptr_t>(1)),
      17,
      18,
      19,
  };
  EXPECT_EQ(apxMapParticleBuffer(world.handle, &untouched), APX_RESULT_ALREADY_MAPPED);
  EXPECT_EQ(untouched.sizeBytes, 17U);
  EXPECT_EQ(apxStep(world.handle, 0.0F), APX_RESULT_ALREADY_MAPPED);
  EXPECT_EQ(apxAddParticles(world.handle, &particle, 1, &firstId), APX_RESULT_ALREADY_MAPPED);
  EXPECT_EQ(apxSetColliderProxies(world.handle, nullptr, 0), APX_RESULT_ALREADY_MAPPED);

  EXPECT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_SUCCESS);
  EXPECT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_NOT_MAPPED);
}

TEST(CApiCollision, AllowsProxyReplacementAfterTopologySeal) {
  WorldOwner world = createCpuWorld(0.1F);
  const ApxParticleDesc particle{
      ApxVec3{0.0F, -1.0F, 0.0F},
      ApxVec3{},
      1.0F,
  };
  std::uint32_t firstId = UINT32_MAX;
  ASSERT_EQ(apxAddParticles(world.handle, &particle, 1, &firstId), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxStep(world.handle, 1.0F / 120.0F), APX_RESULT_SUCCESS);

  ApxColliderProxy plane{};
  plane.type = APX_COLLIDER_PLANE;
  plane.data0.y = 2.0F;
  ASSERT_EQ(apxSetColliderProxies(world.handle, &plane, 1), APX_RESULT_SUCCESS);
  ASSERT_EQ(apxStep(world.handle, 1.0F / 120.0F), APX_RESULT_SUCCESS);

  ApxBufferView view{};
  ASSERT_EQ(apxMapParticleBuffer(world.handle, &view), APX_RESULT_SUCCESS);
  const auto* positions = static_cast<const ApxVec3*>(view.data);
  ASSERT_NE(positions, nullptr);
  EXPECT_GE(positions[0].y, 0.099F);
  EXPECT_EQ(apxUnmapParticleBuffer(world.handle), APX_RESULT_SUCCESS);
  EXPECT_EQ(apxSetColliderProxies(world.handle, nullptr, 0), APX_RESULT_SUCCESS);
}

TEST(CApiTerminalState, CpuNumericalFailureIsStickyUntilDestroy) {
  expectTerminalNumericalFailure(APX_BACKEND_CPU);
}

#if APX_TEST_HAS_CUDA
TEST(CApiTerminalState, CudaNumericalFailureIsStickyUntilDestroy) {
  expectTerminalNumericalFailure(APX_BACKEND_CUDA);
}
#endif

}  // namespace
