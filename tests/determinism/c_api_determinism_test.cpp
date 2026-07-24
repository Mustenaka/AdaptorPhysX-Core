#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "adaptorphysx/apx_c_api.h"

#ifndef APX_TEST_HAS_CUDA
#define APX_TEST_HAS_CUDA 0
#endif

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

[[nodiscard]] std::uint64_t appendHash(std::uint64_t hash, const void* data,
                                       std::size_t sizeBytes) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < sizeBytes; ++index) {
    hash ^= bytes[index];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

[[nodiscard]] std::uint64_t runScene(ApxBackendKind backend) {
  ApxWorldDesc desc{};
  desc.structSize = sizeof(desc);
  desc.backend = backend;
  desc.fixedTimeStep = 1.0F / 120.0F;
  desc.solverIterations = 4;
  desc.gravity = ApxVec3{0.0F, -2.0F, 0.0F};
  desc.particleRadius = 0.1F;
  desc.initialParticleCapacity = 8;

  WorldOwner world;
  if (apxCreateWorld(&desc, &world.handle) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxCreateWorld failed";
    return 0;
  }

  std::array<ApxParticleDesc, 8> particles{};
  for (std::size_t index = 0; index < particles.size(); ++index) {
    particles[index].position = ApxVec3{-0.7F + 0.2F * static_cast<float>(index), 2.0F, 0.0F};
    particles[index].velocity = ApxVec3{0.0F, -0.1F, 0.0F};
    particles[index].inverseMass = 1.0F;
  }
  particles[0].inverseMass = 0.0F;
  std::uint32_t firstId = UINT32_MAX;
  if (apxAddParticles(world.handle, particles.data(), static_cast<std::uint32_t>(particles.size()),
                      &firstId) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxAddParticles failed";
    return 0;
  }

  std::array<ApxDistanceConstraintDesc, 7> constraints{};
  for (std::size_t index = 0; index < constraints.size(); ++index) {
    constraints[index] = ApxDistanceConstraintDesc{
        static_cast<std::uint32_t>(index),
        static_cast<std::uint32_t>(index + 1),
        0.2F,
        1.0e-5F,
    };
  }
  std::uint32_t firstConstraintId = UINT32_MAX;
  if (apxAddDistanceConstraints(world.handle, constraints.data(),
                                static_cast<std::uint32_t>(constraints.size()),
                                &firstConstraintId) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxAddDistanceConstraints failed";
    return 0;
  }

  ApxColliderProxy plane{};
  plane.type = APX_COLLIDER_PLANE;
  plane.data0.y = 1.0F;
  plane.data0.w = -2.0F;
  if (apxSetColliderProxies(world.handle, &plane, 1) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxSetColliderProxies failed";
    return 0;
  }

  for (std::uint32_t frame = 0; frame < 60; ++frame) {
    if (apxStep(world.handle, 1.0F / 60.0F) != APX_RESULT_SUCCESS) {
      ADD_FAILURE() << "apxStep failed at frame " << frame;
      return 0;
    }
  }

  ApxBufferView view{};
  if (apxMapParticleBuffer(world.handle, &view) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxMapParticleBuffer failed";
    return 0;
  }
  std::uint64_t hash = UINT64_C(14695981039346656037);
  hash = appendHash(hash, view.data, static_cast<std::size_t>(view.sizeBytes));
  if (apxUnmapParticleBuffer(world.handle) != APX_RESULT_SUCCESS) {
    ADD_FAILURE() << "apxUnmapParticleBuffer failed";
  }
  return hash;
}

TEST(CApiDeterminism, CpuRepeatedRunsProduceBitExactPositionHash) {
  EXPECT_EQ(runScene(APX_BACKEND_CPU), runScene(APX_BACKEND_CPU));
}

#if APX_TEST_HAS_CUDA
TEST(CApiDeterminism, CudaRepeatedRunsProduceBitExactPositionHash) {
  EXPECT_EQ(runScene(APX_BACKEND_CUDA), runScene(APX_BACKEND_CUDA));
}
#endif

}  // namespace
