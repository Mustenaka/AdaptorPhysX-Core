#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "adaptorphysx/apx_c_api.h"

namespace {

struct WorldOwner final {
  ~WorldOwner() {
    if (handle != nullptr) {
      (void)apxDestroyWorld(handle);
    }
  }
  WorldOwner(const WorldOwner&) = delete;
  WorldOwner& operator=(const WorldOwner&) = delete;
  WorldOwner() = default;

  ApxWorldHandle handle = nullptr;
};

[[nodiscard]] std::vector<ApxVec3> runScene(ApxBackendKind backend, std::uint32_t frameCount) {
  ApxWorldDesc desc{};
  desc.structSize = sizeof(desc);
  desc.backend = backend;
  desc.fixedTimeStep = 1.0F / 120.0F;
  desc.solverIterations = 4;
  desc.gravity = ApxVec3{0.0F, -1.0F, 0.0F};
  desc.particleRadius = 0.05F;
  desc.initialParticleCapacity = 5;

  WorldOwner world;
  if (apxCreateWorld(&desc, &world.handle) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxCreateWorld failed";
    return {};
  }

  const float negativeZero = -0.0F;
  const std::array<ApxParticleDesc, 5> particles{{
      {ApxVec3{negativeZero, 2.0F, negativeZero}, ApxVec3{negativeZero, 0.0F, 0.0F}, 0.0F},
      {ApxVec3{0.25F, 2.0F, 0.0F}, ApxVec3{0.0F, -0.05F, 0.0F}, 1.0F},
      {ApxVec3{0.50F, 2.0F, 0.0F}, ApxVec3{0.0F, -0.05F, 0.0F}, 1.0F},
      {ApxVec3{0.75F, 2.0F, 0.0F}, ApxVec3{0.0F, -0.05F, 0.0F}, 1.0F},
      {ApxVec3{1.00F, 2.0F, 0.0F}, ApxVec3{0.0F, -0.05F, 0.0F}, 1.0F},
  }};
  std::uint32_t firstId = UINT32_MAX;
  if (apxAddParticles(world.handle, particles.data(), static_cast<std::uint32_t>(particles.size()),
                      &firstId) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxAddParticles failed";
    return {};
  }

  const std::array<ApxDistanceConstraintDesc, 4> constraints{{
      {0, 1, 0.25F, 1.0e-4F},
      {1, 2, 0.25F, 1.0e-4F},
      {2, 3, 0.25F, 1.0e-4F},
      {3, 4, 0.25F, 1.0e-4F},
  }};
  std::uint32_t firstConstraintId = UINT32_MAX;
  if (apxAddDistanceConstraints(world.handle, constraints.data(),
                                static_cast<std::uint32_t>(constraints.size()),
                                &firstConstraintId) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxAddDistanceConstraints failed";
    return {};
  }

  ApxColliderProxy plane{};
  plane.type = APX_COLLIDER_PLANE;
  plane.data0.y = 2.0F;
  plane.data0.w = -20.0F;
  if (apxSetColliderProxies(world.handle, &plane, 1) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "initial proxy upload failed";
    return {};
  }

  for (std::uint32_t frame = 0; frame < frameCount; ++frame) {
    if (apxStep(world.handle, 1.0F / 120.0F) != APX_RESULT_SUCCESS) {
      ADD_FAILURE() << "apxStep failed at frame " << frame;
      return {};
    }
    if (frame == 0) {
      // Move the canonical plane from y=-10 to y=2 after topology sealing.
      // Every dynamic particle is then penetrating its radius boundary.
      plane.data0.w = 4.0F;
      if (apxSetColliderProxies(world.handle, &plane, 1) != APX_RESULT_SUCCESS) {
        ADD_FAILURE() << "post-seal proxy replacement failed";
        return {};
      }
    }
  }

  ApxBufferView view{};
  if (apxMapParticleBuffer(world.handle, &view) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxMapParticleBuffer failed";
    return {};
  }
  const auto* positions = static_cast<const ApxVec3*>(view.data);
  std::vector<ApxVec3> result(positions, positions + view.elementCount);
  if (apxUnmapParticleBuffer(world.handle) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxUnmapParticleBuffer failed";
  }
  return result;
}

[[nodiscard]] std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

void expectNear(const ApxVec3& cpu, const ApxVec3& cuda, float tolerance) {
  const auto componentNear = [tolerance](float left, float right) {
    return std::abs(left - right) <=
           tolerance + tolerance * std::max(std::abs(left), std::abs(right));
  };
  EXPECT_TRUE(componentNear(cpu.x, cuda.x));
  EXPECT_TRUE(componentNear(cpu.y, cuda.y));
  EXPECT_TRUE(componentNear(cpu.z, cuda.z));
}

void runCrosscheck(std::uint32_t frameCount, float tolerance) {
  const std::vector<ApxVec3> cpu = runScene(APX_BACKEND_CPU, frameCount);
  const std::vector<ApxVec3> cuda = runScene(APX_BACKEND_CUDA, frameCount);
  ASSERT_EQ(cpu.size(), cuda.size());
  ASSERT_EQ(cpu.size(), 5U);

  EXPECT_EQ(floatBits(cpu[0].x), floatBits(-0.0F));
  EXPECT_EQ(floatBits(cpu[0].y), floatBits(2.0F));
  EXPECT_EQ(floatBits(cpu[0].z), floatBits(-0.0F));
  EXPECT_EQ(floatBits(cpu[0].x), floatBits(cuda[0].x));
  EXPECT_EQ(floatBits(cpu[0].y), floatBits(cuda[0].y));
  EXPECT_EQ(floatBits(cpu[0].z), floatBits(cuda[0].z));
  for (std::size_t index = 1; index < cpu.size(); ++index) {
    expectNear(cpu[index], cuda[index], tolerance);
    if (frameCount > 1) {
      EXPECT_GE(cpu[index].y, 2.049F);
      EXPECT_GE(cuda[index].y, 2.049F);
    }
  }
}

TEST(CApiCrosscheck, CpuCudaAgreeAfterOneStep) { runCrosscheck(1, 1.0e-5F); }

TEST(CApiCrosscheck, CpuCudaAgreeThroughSixtyFrames) { runCrosscheck(60, 1.0e-4F); }

}  // namespace
