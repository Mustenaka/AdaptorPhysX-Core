#include <gtest/gtest.h>

#include <limits>

#include "adaptorphysx/apx_c_api.h"

namespace {

static_assert(noexcept(apxGetAbiVersion(nullptr, nullptr)));
static_assert(noexcept(apxCreateWorld(nullptr, nullptr)));
static_assert(noexcept(apxCreateWorldWithParticleCapacity(nullptr, 0, nullptr)));
static_assert(noexcept(apxDestroyWorld(nullptr)));
static_assert(noexcept(apxAddParticles(nullptr, nullptr, 0, nullptr)));
static_assert(noexcept(apxAddDistanceConstraints(nullptr, nullptr, 0, nullptr)));
static_assert(noexcept(apxAddClothDistanceConstraints(nullptr, nullptr, 0, nullptr)));
static_assert(noexcept(apxAddBendConstraints(nullptr, nullptr, 0, nullptr)));
static_assert(noexcept(apxGetBrokenClothDistanceConstraintIds(nullptr, nullptr, 0, nullptr)));
static_assert(noexcept(apxSetRenderVertexBindings(nullptr, nullptr, 0)));
static_assert(noexcept(apxBindRenderVertices(nullptr, nullptr, 0, nullptr, 0)));
static_assert(noexcept(apxGetRenderVertexBindings(nullptr, nullptr, 0, nullptr)));
static_assert(noexcept(apxSetRenderTriangles(nullptr, nullptr, 0)));
static_assert(noexcept(apxGetRenderVertexPositions(nullptr, nullptr, 0, nullptr)));
static_assert(noexcept(apxGetRenderVertexNormals(nullptr, nullptr, 0, nullptr)));
static_assert(noexcept(apxCut(nullptr, nullptr, nullptr)));
static_assert(noexcept(apxGetLastCutDetails(nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr,
                                            nullptr, 0, nullptr)));
static_assert(noexcept(apxSetKinematicTargets(nullptr, nullptr, 0)));
static_assert(noexcept(apxSetColliderProxies(nullptr, nullptr, 0)));
static_assert(noexcept(apxStep(nullptr, 0.0F)));
static_assert(noexcept(apxMapParticleBuffer(nullptr, nullptr)));
static_assert(noexcept(apxUnmapParticleBuffer(nullptr)));

TEST(CApiExceptionBarrier, EveryEntryRejectsMalformedInputWithoutThrowing) {
  EXPECT_EQ(apxGetAbiVersion(nullptr, nullptr), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(apxCreateWorld(nullptr, nullptr), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(apxCreateWorldWithParticleCapacity(nullptr, 0, nullptr), APX_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(apxDestroyWorld(nullptr), APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxAddParticles(nullptr, nullptr, std::numeric_limits<std::uint32_t>::max(), nullptr),
            APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxAddDistanceConstraints(nullptr, nullptr, std::numeric_limits<std::uint32_t>::max(),
                                      nullptr),
            APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxAddClothDistanceConstraints(nullptr, nullptr,
                                           std::numeric_limits<std::uint32_t>::max(), nullptr),
            APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(
      apxAddBendConstraints(nullptr, nullptr, std::numeric_limits<std::uint32_t>::max(), nullptr),
      APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxGetBrokenClothDistanceConstraintIds(
                nullptr, nullptr, std::numeric_limits<std::uint32_t>::max(), nullptr),
            APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxSetRenderVertexBindings(nullptr, nullptr, std::numeric_limits<std::uint32_t>::max()),
            APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxGetRenderVertexPositions(nullptr, nullptr, std::numeric_limits<std::uint32_t>::max(),
                                        nullptr),
            APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxCut(nullptr, nullptr, nullptr), APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(
      apxGetLastCutDetails(nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr),
      APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxSetKinematicTargets(nullptr, nullptr, std::numeric_limits<std::uint32_t>::max()),
            APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxSetColliderProxies(nullptr, nullptr, std::numeric_limits<std::uint32_t>::max()),
            APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxStep(nullptr, std::numeric_limits<float>::quiet_NaN()), APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxMapParticleBuffer(nullptr, nullptr), APX_RESULT_INVALID_HANDLE);
  EXPECT_EQ(apxUnmapParticleBuffer(nullptr), APX_RESULT_INVALID_HANDLE);
}

}  // namespace
