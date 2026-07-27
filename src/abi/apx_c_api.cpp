#include "adaptorphysx/apx_c_api.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "compute/backend.h"
#include "core/collision/collider_proxy.h"
#include "core/constraints/bend_constraint.h"
#include "core/constraints/cloth_constraint.h"
#include "core/constraints/distance_constraint.h"
#include "core/cutting/cut_query.h"
#include "core/cutting/dual_grid_mapping.h"
#include "core/interaction/kinematic_target.h"
#include "core/math_types.h"
#include "core/particles.h"
#include "core/world.h"

#ifndef APX_HAS_CUDA
#define APX_HAS_CUDA 0
#endif

#if APX_HAS_CUDA
#include "compute/cuda/cuda_backend.h"
#include "compute/cuda/cuda_distance_pipeline.h"
#endif

namespace {

enum class ApxWorldPhase : std::uint8_t {
  kBuilding = 0,
  kRunning,
  kTerminal,
};

}  // namespace

struct ApxWorld final {
  explicit ApxWorld(ApxBackendKind selectedBackend, std::unique_ptr<apx::World> initialWorld)
      : backend(selectedBackend), stagingOrCpuWorld(std::move(initialWorld)) {}

  ApxBackendKind backend = APX_BACKEND_CPU;
  std::unique_ptr<apx::World> stagingOrCpuWorld;
#if APX_HAS_CUDA
  std::unique_ptr<apx::compute::CudaDistancePipeline> cudaPipeline;
#endif
  std::vector<ApxVec3> mappedPositions;
  ApxWorldPhase phase = ApxWorldPhase::kBuilding;
  ApxResult terminalResult = APX_RESULT_INVALID_STATE;
  bool mapped = false;
  bool hasLastCutDetails = false;
};

namespace {

static_assert(sizeof(float) == 4);
static_assert(std::numeric_limits<float>::is_iec559);
static_assert(sizeof(ApxResult) == 4);
static_assert(sizeof(ApxVec3) == 12);
static_assert(sizeof(ApxVec4) == 16);
static_assert(sizeof(ApxWorldDesc) == 48);
static_assert(sizeof(ApxParticleDesc) == 28);
static_assert(sizeof(ApxKinematicTarget) == 20);
static_assert(sizeof(ApxDistanceConstraintDesc) == 16);
static_assert(sizeof(ApxClothDistanceConstraintDesc) == 24);
static_assert(sizeof(ApxBendConstraintDesc) == 24);
static_assert(sizeof(ApxRenderVertexBindingDesc) == 24);
static_assert(sizeof(ApxCutQuery) == 40);
static_assert(sizeof(ApxCutResult) == 16);
static_assert(sizeof(ApxColliderProxy) == 48);
static_assert(sizeof(void*) != 8 || sizeof(ApxBufferView) == 24);
static_assert(std::is_standard_layout_v<ApxWorldDesc>);
static_assert(std::is_standard_layout_v<ApxParticleDesc>);
static_assert(std::is_standard_layout_v<ApxKinematicTarget>);
static_assert(std::is_standard_layout_v<ApxDistanceConstraintDesc>);
static_assert(std::is_standard_layout_v<ApxClothDistanceConstraintDesc>);
static_assert(std::is_standard_layout_v<ApxBendConstraintDesc>);
static_assert(std::is_standard_layout_v<ApxRenderVertexBindingDesc>);
static_assert(std::is_standard_layout_v<ApxCutQuery>);
static_assert(std::is_standard_layout_v<ApxCutResult>);
static_assert(std::is_standard_layout_v<ApxColliderProxy>);
static_assert(std::is_standard_layout_v<ApxBufferView>);

[[nodiscard]] bool hasZeroReservedFields(const ApxWorldDesc& desc) noexcept {
  return desc.reserved[0] == 0 && desc.reserved[1] == 0 && desc.reserved[2] == 0;
}

[[nodiscard]] apx::Vec3 toCore(ApxVec3 value) noexcept {
  return apx::Vec3{value.x, value.y, value.z};
}

[[nodiscard]] apx::Vec4 toCore(ApxVec4 value) noexcept {
  return apx::Vec4{value.x, value.y, value.z, value.w};
}

[[nodiscard]] ApxResult mapWorldResult(apx::WorldResult result) noexcept {
  switch (result) {
    case apx::WorldResult::kSuccess:
      return APX_RESULT_SUCCESS;
    case apx::WorldResult::kInvalidArgument:
      return APX_RESULT_INVALID_ARGUMENT;
    case apx::WorldResult::kCapacityExceeded:
      return APX_RESULT_CAPACITY_EXCEEDED;
    case apx::WorldResult::kNumericalFailure:
      return APX_RESULT_NUMERICAL_FAILURE;
  }
  return APX_RESULT_INTERNAL_ERROR;
}

[[nodiscard]] ApxResult mapComputeResult(apx::compute::Result result) noexcept {
  switch (result) {
    case apx::compute::Result::kSuccess:
      return APX_RESULT_SUCCESS;
    case apx::compute::Result::kInvalidArgument:
      return APX_RESULT_INVALID_ARGUMENT;
    case apx::compute::Result::kOutOfBounds:
      return APX_RESULT_CAPACITY_EXCEEDED;
    case apx::compute::Result::kAlreadyMapped:
      return APX_RESULT_ALREADY_MAPPED;
    case apx::compute::Result::kNotMapped:
      return APX_RESULT_NOT_MAPPED;
    case apx::compute::Result::kUnsupported:
      return APX_RESULT_UNSUPPORTED;
    case apx::compute::Result::kOutOfMemory:
      return APX_RESULT_OUT_OF_MEMORY;
    case apx::compute::Result::kBackendError:
      return APX_RESULT_BACKEND_ERROR;
    case apx::compute::Result::kNumericalFailure:
      return APX_RESULT_NUMERICAL_FAILURE;
    case apx::compute::Result::kInvalidHandle:
      // ABI callers cannot supply internal compute buffers. Reaching this case
      // therefore denotes an implementation invariant failure.
      return APX_RESULT_INTERNAL_ERROR;
  }
  return APX_RESULT_INTERNAL_ERROR;
}

[[nodiscard]] bool isTerminalResult(ApxResult result) noexcept {
  return result == APX_RESULT_NUMERICAL_FAILURE || result == APX_RESULT_BACKEND_ERROR ||
         result == APX_RESULT_INTERNAL_ERROR;
}

[[nodiscard]] ApxResult commitResult(ApxWorld* world, ApxResult result) noexcept {
  if (world != nullptr && isTerminalResult(result)) {
    world->phase = ApxWorldPhase::kTerminal;
    world->terminalResult = result;
  }
  return result;
}

[[nodiscard]] ApxResult validateUsableWorld(ApxWorldHandle world) noexcept {
  if (world == nullptr) {
    return APX_RESULT_INVALID_HANDLE;
  }
  if (world->phase == ApxWorldPhase::kTerminal) {
    return world->terminalResult;
  }
  return APX_RESULT_SUCCESS;
}

[[nodiscard]] ApxResult validateMutableWorld(ApxWorldHandle world) noexcept {
  const ApxResult result = validateUsableWorld(world);
  if (result != APX_RESULT_SUCCESS) {
    return result;
  }
  if (world->mapped) {
    return APX_RESULT_ALREADY_MAPPED;
  }
  return APX_RESULT_SUCCESS;
}

template <typename Function>
[[nodiscard]] ApxResult guardExceptions(ApxWorld* world, Function&& function) noexcept {
  try {
    return function();
  } catch (const std::bad_alloc&) {
    return APX_RESULT_OUT_OF_MEMORY;
  } catch (const std::length_error&) {
    return APX_RESULT_CAPACITY_EXCEEDED;
  } catch (const std::invalid_argument&) {
    return APX_RESULT_INVALID_ARGUMENT;
  } catch (...) {
    return commitResult(world, APX_RESULT_INTERNAL_ERROR);
  }
}

[[nodiscard]] std::vector<apx::ParticleDesc> convertParticles(const ApxParticleDesc* particles,
                                                              std::uint32_t count) {
  std::vector<apx::ParticleDesc> converted;
  converted.reserve(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    converted.push_back(apx::ParticleDesc{
        toCore(particles[index].position),
        toCore(particles[index].velocity),
        particles[index].inverseMass,
    });
  }
  return converted;
}

[[nodiscard]] std::vector<apx::KinematicTarget> convertKinematicTargets(
    const ApxKinematicTarget* targets, std::uint32_t count) {
  std::vector<apx::KinematicTarget> converted;
  converted.reserve(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    converted.push_back(apx::KinematicTarget{
        targets[index].particleId,
        targets[index].active,
        toCore(targets[index].position),
    });
  }
  return converted;
}

[[nodiscard]] std::vector<apx::DistanceConstraintDesc> convertDistanceConstraints(
    const ApxDistanceConstraintDesc* constraints, std::uint32_t count) {
  std::vector<apx::DistanceConstraintDesc> converted;
  converted.reserve(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    converted.push_back(apx::DistanceConstraintDesc{
        constraints[index].particleA,
        constraints[index].particleB,
        constraints[index].restLength,
        constraints[index].compliance,
    });
  }
  return converted;
}

[[nodiscard]] std::vector<apx::ClothDistanceConstraintDesc> convertClothDistanceConstraints(
    const ApxClothDistanceConstraintDesc* constraints, std::uint32_t count) {
  std::vector<apx::ClothDistanceConstraintDesc> converted;
  converted.reserve(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    converted.push_back(apx::ClothDistanceConstraintDesc{
        constraints[index].particleA,
        constraints[index].particleB,
        constraints[index].restLength,
        constraints[index].compliance,
        constraints[index].breakThreshold,
        static_cast<apx::ClothDirection>(constraints[index].direction),
    });
  }
  return converted;
}

[[nodiscard]] std::vector<apx::BendConstraintDesc> convertBendConstraints(
    const ApxBendConstraintDesc* constraints, std::uint32_t count) {
  std::vector<apx::BendConstraintDesc> converted;
  converted.reserve(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    converted.push_back(apx::BendConstraintDesc{
        constraints[index].oppositeA,
        constraints[index].oppositeB,
        constraints[index].edgeA,
        constraints[index].edgeB,
        constraints[index].supportingClothConstraint,
        constraints[index].compliance,
    });
  }
  return converted;
}

[[nodiscard]] std::vector<apx::RenderVertexBindingDesc> convertRenderVertexBindings(
    const ApxRenderVertexBindingDesc* bindings, std::uint32_t count) {
  std::vector<apx::RenderVertexBindingDesc> converted;
  converted.reserve(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    converted.push_back(apx::RenderVertexBindingDesc{
        bindings[index].particleA,
        bindings[index].particleB,
        bindings[index].particleC,
        bindings[index].weightA,
        bindings[index].weightB,
        bindings[index].weightC,
    });
  }
  return converted;
}

[[nodiscard]] apx::CutQuery convertCutQuery(const ApxCutQuery& query) noexcept {
  return apx::CutQuery{
      toCore(query.start),
      toCore(query.end),
      toCore(query.sideNormal),
      query.radius,
  };
}

[[nodiscard]] std::vector<apx::ColliderProxy> convertColliderProxies(
    const ApxColliderProxy* proxies, std::uint32_t count) {
  std::vector<apx::ColliderProxy> converted;
  converted.reserve(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    apx::ColliderProxy proxy{};
    proxy.type = static_cast<apx::ColliderProxyType>(proxies[index].type);
    proxy.reserved[0] = proxies[index].reserved[0];
    proxy.reserved[1] = proxies[index].reserved[1];
    proxy.reserved[2] = proxies[index].reserved[2];
    proxy.data0 = toCore(proxies[index].data0);
    proxy.data1 = toCore(proxies[index].data1);
    converted.push_back(proxy);
  }
  return converted;
}

[[nodiscard]] std::vector<ApxVec3> convertMappedPositions(const std::vector<apx::Vec3>& positions) {
  std::vector<ApxVec3> converted;
  converted.reserve(positions.size());
  for (const apx::Vec3& position : positions) {
    converted.push_back(ApxVec3{position.x, position.y, position.z});
  }
  return converted;
}

[[nodiscard]] ApxResult createWorldWithMaximum(const ApxWorldDesc* desc,
                                               std::uint32_t maximumParticleCapacity,
                                               ApxWorldHandle* outWorld) {
  if (desc == nullptr || outWorld == nullptr || desc->structSize != sizeof(ApxWorldDesc) ||
      !hasZeroReservedFields(*desc)) {
    return APX_RESULT_INVALID_ARGUMENT;
  }
  if (desc->backend != APX_BACKEND_CPU && desc->backend != APX_BACKEND_CUDA) {
    return APX_RESULT_INVALID_ARGUMENT;
  }
  if (maximumParticleCapacity != 0 && maximumParticleCapacity < desc->initialParticleCapacity) {
    return APX_RESULT_INVALID_ARGUMENT;
  }

  const apx::WorldConfig config{
      desc->fixedTimeStep,           desc->solverIterations, toCore(desc->gravity),
      desc->initialParticleCapacity, desc->particleRadius,   maximumParticleCapacity,
  };
  if (!apx::isValidWorldConfig(config)) {
    return APX_RESULT_INVALID_ARGUMENT;
  }

  if (desc->backend == APX_BACKEND_CUDA) {
#if APX_HAS_CUDA
    if (apx::compute::cuda::backendProbe() != 0) {
      return APX_RESULT_BACKEND_ERROR;
    }
#else
    return APX_RESULT_UNSUPPORTED;
#endif
  }

  auto coreWorld = std::make_unique<apx::World>(config);
  auto handle = std::make_unique<ApxWorld>(desc->backend, std::move(coreWorld));
  *outWorld = handle.release();
  return APX_RESULT_SUCCESS;
}

}  // namespace

extern "C" APX_API ApxResult APX_CALL apxGetAbiVersion(std::uint32_t* outMajor,
                                                       std::uint32_t* outMinor) APX_NOEXCEPT {
  return guardExceptions(nullptr, [&]() -> ApxResult {
    if (outMajor == nullptr || outMinor == nullptr) {
      return APX_RESULT_INVALID_ARGUMENT;
    }
    *outMajor = APX_ABI_VERSION_MAJOR;
    *outMinor = APX_ABI_VERSION_MINOR;
    return APX_RESULT_SUCCESS;
  });
}

extern "C" APX_API ApxResult APX_CALL apxCreateWorld(const ApxWorldDesc* desc,
                                                     ApxWorldHandle* outWorld) APX_NOEXCEPT {
  // Preserve the published entry point's reserve-only initial capacity
  // semantics. Runtime activation is opt-in through the additive fixed-capacity
  // creation entry point below.
  return guardExceptions(nullptr,
                         [&]() -> ApxResult { return createWorldWithMaximum(desc, 0, outWorld); });
}

extern "C" APX_API ApxResult APX_CALL
apxCreateWorldWithParticleCapacity(const ApxWorldDesc* desc, std::uint32_t maximumParticleCapacity,
                                   ApxWorldHandle* outWorld) APX_NOEXCEPT {
  return guardExceptions(nullptr, [&]() -> ApxResult {
    if (maximumParticleCapacity == 0) {
      return APX_RESULT_INVALID_ARGUMENT;
    }
    return createWorldWithMaximum(desc, maximumParticleCapacity, outWorld);
  });
}

extern "C" APX_API ApxResult APX_CALL apxDestroyWorld(ApxWorldHandle world) APX_NOEXCEPT {
  return guardExceptions(nullptr, [&]() -> ApxResult {
    if (world == nullptr) {
      return APX_RESULT_INVALID_HANDLE;
    }
    delete world;
    return APX_RESULT_SUCCESS;
  });
}

extern "C" APX_API ApxResult APX_CALL
apxAddParticles(ApxWorldHandle world, const ApxParticleDesc* particles, std::uint32_t count,
                std::uint32_t* outFirstParticleId) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (world->phase != ApxWorldPhase::kBuilding) {
      return APX_RESULT_INVALID_STATE;
    }
    if (outFirstParticleId == nullptr || (particles == nullptr && count != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    const std::vector<apx::ParticleDesc> converted = convertParticles(particles, count);
    apx::ParticleId firstParticleId = 0;
    result = mapWorldResult(world->stagingOrCpuWorld->addParticles(
        converted.empty() ? nullptr : converted.data(), converted.size(), &firstParticleId));
    if (result == APX_RESULT_SUCCESS) {
      *outFirstParticleId = firstParticleId;
    }
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL
apxAddDistanceConstraints(ApxWorldHandle world, const ApxDistanceConstraintDesc* constraints,
                          std::uint32_t count, std::uint32_t* outFirstConstraintId) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (world->phase != ApxWorldPhase::kBuilding) {
      return APX_RESULT_INVALID_STATE;
    }
    if (outFirstConstraintId == nullptr || (constraints == nullptr && count != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    const std::vector<apx::DistanceConstraintDesc> converted =
        convertDistanceConstraints(constraints, count);
    apx::DistanceConstraintId firstConstraintId = 0;
    result = mapWorldResult(world->stagingOrCpuWorld->addDistanceConstraints(
        converted.empty() ? nullptr : converted.data(), converted.size(), &firstConstraintId));
    if (result == APX_RESULT_SUCCESS) {
      *outFirstConstraintId = firstConstraintId;
    }
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL apxAddClothDistanceConstraints(
    ApxWorldHandle world, const ApxClothDistanceConstraintDesc* constraints, std::uint32_t count,
    std::uint32_t* outFirstConstraintId) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (world->phase != ApxWorldPhase::kBuilding) {
      return APX_RESULT_INVALID_STATE;
    }
    if (outFirstConstraintId == nullptr || (constraints == nullptr && count != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    const std::vector<apx::ClothDistanceConstraintDesc> converted =
        convertClothDistanceConstraints(constraints, count);
    apx::ClothDistanceConstraintId firstConstraintId = 0;
    result = mapWorldResult(world->stagingOrCpuWorld->addClothDistanceConstraints(
        converted.empty() ? nullptr : converted.data(), converted.size(), &firstConstraintId));
    if (result == APX_RESULT_SUCCESS) {
      *outFirstConstraintId = firstConstraintId;
    }
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL
apxAddBendConstraints(ApxWorldHandle world, const ApxBendConstraintDesc* constraints,
                      std::uint32_t count, std::uint32_t* outFirstConstraintId) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (world->phase != ApxWorldPhase::kBuilding) {
      return APX_RESULT_INVALID_STATE;
    }
    if (outFirstConstraintId == nullptr || (constraints == nullptr && count != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    const std::vector<apx::BendConstraintDesc> converted =
        convertBendConstraints(constraints, count);
    apx::BendConstraintId firstConstraintId = 0;
    result = mapWorldResult(world->stagingOrCpuWorld->addBendConstraints(
        converted.empty() ? nullptr : converted.data(), converted.size(), &firstConstraintId));
    if (result == APX_RESULT_SUCCESS) {
      *outFirstConstraintId = firstConstraintId;
    }
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL apxGetBrokenClothDistanceConstraintIds(
    ApxWorldHandle world, std::uint32_t* outConstraintIds, std::uint32_t capacity,
    std::uint32_t* outCount) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateUsableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (outCount == nullptr || (outConstraintIds == nullptr && capacity != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    std::vector<apx::ClothDistanceConstraintId> brokenIds;
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      // TODO(Phase 4 zero-copy/event interop): this explicit query is the
      // Phase 1 host-readback boundary. Only the active-flag SoA crosses it;
      // the P1-1 298,701-constraint workload transfers 1,194,804 bytes.
      // RTX 4070 Laptop, 2026-07-27: K5 process medians for sync + download
      // + stable host scan were 0.5202/0.5160/0.5469/0.7602/0.5387 ms;
      // conservative median 0.7602 ms.
      std::vector<std::uint32_t> activeFlags;
      result = mapComputeResult(world->cudaPipeline->downloadClothActiveFlags(&activeFlags));
      if (result != APX_RESULT_SUCCESS) {
        return commitResult(world, result);
      }
      brokenIds.reserve(activeFlags.size());
      for (std::size_t index = 0; index < activeFlags.size(); ++index) {
        if (activeFlags[index] == 0) {
          brokenIds.push_back(static_cast<apx::ClothDistanceConstraintId>(index));
        }
      }
    } else
#endif
    {
      brokenIds = world->stagingOrCpuWorld->brokenClothDistanceConstraintIds();
    }

    const auto requiredCount = static_cast<std::uint32_t>(brokenIds.size());
    if (outConstraintIds == nullptr && capacity == 0) {
      *outCount = requiredCount;
      return APX_RESULT_SUCCESS;
    }
    if (capacity < requiredCount) {
      *outCount = requiredCount;
      return APX_RESULT_CAPACITY_EXCEEDED;
    }
    for (std::size_t index = 0; index < brokenIds.size(); ++index) {
      outConstraintIds[index] = brokenIds[index];
    }
    *outCount = requiredCount;
    return APX_RESULT_SUCCESS;
  });
}

extern "C" APX_API ApxResult APX_CALL
apxSetRenderVertexBindings(ApxWorldHandle world, const ApxRenderVertexBindingDesc* bindings,
                           std::uint32_t count) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (world->phase != ApxWorldPhase::kBuilding) {
      return APX_RESULT_INVALID_STATE;
    }
    if (bindings == nullptr && count != 0) {
      return APX_RESULT_INVALID_ARGUMENT;
    }
    const std::vector<apx::RenderVertexBindingDesc> converted =
        convertRenderVertexBindings(bindings, count);
    result = mapWorldResult(world->stagingOrCpuWorld->setRenderVertexBindings(
        converted.empty() ? nullptr : converted.data(), converted.size()));
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL apxBindRenderVertices(
    ApxWorldHandle world, const ApxVec3* renderRestPositions, std::uint32_t renderVertexCount,
    const std::uint32_t* simulationTriangleParticleIds,
    std::uint32_t simulationTriangleCount) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (world->phase != ApxWorldPhase::kBuilding) {
      return APX_RESULT_INVALID_STATE;
    }
    if ((renderRestPositions == nullptr && renderVertexCount != 0) ||
        (simulationTriangleParticleIds == nullptr && simulationTriangleCount != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }
    std::vector<apx::Vec3> positions;
    positions.reserve(renderVertexCount);
    for (std::uint32_t index = 0; index < renderVertexCount; ++index) {
      positions.push_back(toCore(renderRestPositions[index]));
    }
    result = mapWorldResult(world->stagingOrCpuWorld->bindRenderVertices(
        positions.empty() ? nullptr : positions.data(), positions.size(),
        simulationTriangleParticleIds, simulationTriangleCount));
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL
apxGetRenderVertexBindings(ApxWorldHandle world, ApxRenderVertexBindingDesc* outBindings,
                           std::uint32_t capacity, std::uint32_t* outCount) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    const ApxResult result = validateUsableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (outCount == nullptr || (outBindings == nullptr && capacity != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }
    const apx::RenderVertexBindingSet& bindings = world->stagingOrCpuWorld->renderVertexBindings();
    const auto requiredCount = static_cast<std::uint32_t>(bindings.size());
    if (outBindings == nullptr && capacity == 0) {
      *outCount = requiredCount;
      return APX_RESULT_SUCCESS;
    }
    if (capacity < requiredCount) {
      *outCount = requiredCount;
      return APX_RESULT_CAPACITY_EXCEEDED;
    }
    for (std::uint32_t index = 0; index < requiredCount; ++index) {
      outBindings[index] =
          ApxRenderVertexBindingDesc{bindings.particleAIds()[index], bindings.particleBIds()[index],
                                     bindings.particleCIds()[index], bindings.weightsA()[index],
                                     bindings.weightsB()[index],     bindings.weightsC()[index]};
    }
    *outCount = requiredCount;
    return APX_RESULT_SUCCESS;
  });
}

extern "C" APX_API ApxResult APX_CALL
apxSetRenderTriangles(ApxWorldHandle world, const std::uint32_t* triangleVertexIds,
                      std::uint32_t triangleCount) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (world->phase != ApxWorldPhase::kBuilding) {
      return APX_RESULT_INVALID_STATE;
    }
    if (triangleVertexIds == nullptr && triangleCount != 0) {
      return APX_RESULT_INVALID_ARGUMENT;
    }
    result = mapWorldResult(
        world->stagingOrCpuWorld->setRenderTriangles(triangleVertexIds, triangleCount));
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL
apxGetRenderVertexPositions(ApxWorldHandle world, ApxVec3* outPositions, std::uint32_t capacity,
                            std::uint32_t* outCount) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateUsableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (outCount == nullptr || (outPositions == nullptr && capacity != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    std::size_t requiredSize = world->stagingOrCpuWorld->renderVertexPositions().size();
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      requiredSize = world->cudaPipeline->renderVertexCount();
    }
#endif
    const auto requiredCount = static_cast<std::uint32_t>(requiredSize);
    if (outPositions == nullptr && capacity == 0) {
      *outCount = requiredCount;
      return APX_RESULT_SUCCESS;
    }
    if (capacity < requiredCount) {
      *outCount = requiredCount;
      return APX_RESULT_CAPACITY_EXCEEDED;
    }

    std::vector<apx::Vec3> positions;
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      // TODO(phase4-zerocopy): expose backend buffers to Unity GraphicsBuffer interop.
      result = mapComputeResult(world->cudaPipeline->downloadRenderPositions(&positions));
      if (result != APX_RESULT_SUCCESS) {
        return commitResult(world, result);
      }
    } else
#endif
    {
      positions = world->stagingOrCpuWorld->renderVertexPositions();
    }
    for (std::size_t index = 0; index < positions.size(); ++index) {
      outPositions[index] = ApxVec3{positions[index].x, positions[index].y, positions[index].z};
    }
    *outCount = requiredCount;
    return APX_RESULT_SUCCESS;
  });
}

extern "C" APX_API ApxResult APX_CALL
apxGetRenderVertexNormals(ApxWorldHandle world, ApxVec3* outNormals, std::uint32_t capacity,
                          std::uint32_t* outCount) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateUsableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (outCount == nullptr || (outNormals == nullptr && capacity != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }
    std::size_t requiredSize = world->stagingOrCpuWorld->renderVertexNormals().size();
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      requiredSize = world->cudaPipeline->renderVertexCount();
    }
#endif
    const auto requiredCount = static_cast<std::uint32_t>(requiredSize);
    if (outNormals == nullptr && capacity == 0) {
      *outCount = requiredCount;
      return APX_RESULT_SUCCESS;
    }
    if (capacity < requiredCount) {
      *outCount = requiredCount;
      return APX_RESULT_CAPACITY_EXCEEDED;
    }
    std::vector<apx::Vec3> normals;
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      // TODO(phase4-zerocopy): one blocking GPU readback remains in the Phase 1 fallback.
      result = mapComputeResult(world->cudaPipeline->downloadRenderNormals(&normals));
      if (result != APX_RESULT_SUCCESS) {
        return commitResult(world, result);
      }
    } else
#endif
    {
      normals = world->stagingOrCpuWorld->renderVertexNormals();
    }
    for (std::size_t index = 0; index < normals.size(); ++index) {
      outNormals[index] = ApxVec3{normals[index].x, normals[index].y, normals[index].z};
    }
    *outCount = requiredCount;
    return APX_RESULT_SUCCESS;
  });
}

extern "C" APX_API ApxResult APX_CALL apxCut(ApxWorldHandle world, const ApxCutQuery* query,
                                             ApxCutResult* outResult) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (world->phase != ApxWorldPhase::kRunning) {
      return APX_RESULT_INVALID_STATE;
    }
    if (query == nullptr || outResult == nullptr) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    const apx::CutQuery converted = convertCutQuery(*query);
    apx::CutResult cutResult;
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      result = mapComputeResult(world->cudaPipeline->cut(converted, &cutResult));
    } else
#endif
    {
      result = mapWorldResult(world->stagingOrCpuWorld->cut(converted, &cutResult));
    }
    if (result == APX_RESULT_SUCCESS) {
      *outResult = ApxCutResult{
          cutResult.cutId,
          cutResult.cutConstraintCount,
          cutResult.splitParticleCount,
          cutResult.firstSplitParticleId,
      };
      world->hasLastCutDetails = true;
    }
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL apxGetLastCutDetails(
    ApxWorldHandle world, std::uint32_t* outConstraintIds, std::uint32_t constraintCapacity,
    std::uint32_t* outConstraintCount, std::uint32_t* outAffectedParticleIds,
    std::uint32_t affectedParticleCapacity, std::uint32_t* outAffectedParticleCount,
    std::uint32_t* outActivatedParticleIds, std::uint32_t activatedParticleCapacity,
    std::uint32_t* outActivatedParticleCount) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateUsableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (!world->hasLastCutDetails) {
      return APX_RESULT_INVALID_STATE;
    }
    if (outConstraintCount == nullptr || outAffectedParticleCount == nullptr ||
        outActivatedParticleCount == nullptr ||
        (outConstraintIds == nullptr && constraintCapacity != 0) ||
        (outAffectedParticleIds == nullptr && affectedParticleCapacity != 0) ||
        (outActivatedParticleIds == nullptr && activatedParticleCapacity != 0)) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    const apx::CutDetails* details = nullptr;
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      details = &world->cudaPipeline->lastCutDetails();
    } else
#endif
    {
      details = &world->stagingOrCpuWorld->lastCutDetails();
    }
    const auto constraintCount =
        static_cast<std::uint32_t>(details->deactivatedConstraintIds.size());
    const auto affectedCount = static_cast<std::uint32_t>(details->affectedParticleIds.size());
    const auto activatedCount = static_cast<std::uint32_t>(details->activatedParticleIds.size());
    *outConstraintCount = constraintCount;
    *outAffectedParticleCount = affectedCount;
    *outActivatedParticleCount = activatedCount;
    if (outConstraintIds == nullptr && outAffectedParticleIds == nullptr &&
        outActivatedParticleIds == nullptr) {
      return APX_RESULT_SUCCESS;
    }
    if (constraintCapacity < constraintCount || affectedParticleCapacity < affectedCount ||
        activatedParticleCapacity < activatedCount) {
      return APX_RESULT_CAPACITY_EXCEEDED;
    }
    if (!details->deactivatedConstraintIds.empty()) {
      std::copy(details->deactivatedConstraintIds.begin(), details->deactivatedConstraintIds.end(),
                outConstraintIds);
    }
    if (!details->affectedParticleIds.empty()) {
      std::copy(details->affectedParticleIds.begin(), details->affectedParticleIds.end(),
                outAffectedParticleIds);
    }
    if (!details->activatedParticleIds.empty()) {
      std::copy(details->activatedParticleIds.begin(), details->activatedParticleIds.end(),
                outActivatedParticleIds);
    }
    return APX_RESULT_SUCCESS;
  });
}

extern "C" APX_API ApxResult APX_CALL apxSetKinematicTargets(ApxWorldHandle world,
                                                             const ApxKinematicTarget* targets,
                                                             std::uint32_t count) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (targets == nullptr && count != 0) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    const std::vector<apx::KinematicTarget> converted = convertKinematicTargets(targets, count);
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      result = mapComputeResult(world->cudaPipeline->setKinematicTargets(
          converted.empty() ? nullptr : converted.data(), converted.size()));
    } else
#endif
    {
      result = mapWorldResult(world->stagingOrCpuWorld->setKinematicTargets(
          converted.empty() ? nullptr : converted.data(), converted.size()));
    }
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL apxSetColliderProxies(ApxWorldHandle world,
                                                            const ApxColliderProxy* proxies,
                                                            std::uint32_t count) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (proxies == nullptr && count != 0) {
      return APX_RESULT_INVALID_ARGUMENT;
    }

    const std::vector<apx::ColliderProxy> converted = convertColliderProxies(proxies, count);
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      result = mapComputeResult(world->cudaPipeline->setColliderProxies(
          converted.empty() ? nullptr : converted.data(), converted.size()));
    } else
#endif
    {
      result = mapWorldResult(world->stagingOrCpuWorld->setColliderProxies(
          converted.empty() ? nullptr : converted.data(), converted.size()));
    }
    return commitResult(world, result);
  });
}

extern "C" APX_API ApxResult APX_CALL apxStep(ApxWorldHandle world,
                                              float frameDeltaTime) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateMutableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (!std::isfinite(frameDeltaTime) || frameDeltaTime < 0.0F) {
      return APX_RESULT_INVALID_ARGUMENT;
    }
    if (frameDeltaTime == 0.0F) {
      return APX_RESULT_SUCCESS;
    }

    if (world->backend == APX_BACKEND_CPU) {
      result = mapWorldResult(world->stagingOrCpuWorld->step(frameDeltaTime));
      if (result == APX_RESULT_SUCCESS) {
        world->phase = ApxWorldPhase::kRunning;
      }
      return commitResult(world, result);
    }

#if APX_HAS_CUDA
    if (world->cudaPipeline == nullptr) {
      std::unique_ptr<apx::compute::CudaDistancePipeline> pipeline;
      apx::compute::Result computeResult =
          apx::compute::CudaDistancePipeline::create(*world->stagingOrCpuWorld, &pipeline);
      if (computeResult == apx::compute::Result::kSuccess) {
        computeResult = pipeline->step(frameDeltaTime);
      }
      if (computeResult == apx::compute::Result::kSuccess) {
        computeResult = pipeline->sync();
      }
      result = mapComputeResult(computeResult);
      if (result == APX_RESULT_SUCCESS) {
        world->cudaPipeline = std::move(pipeline);
        world->phase = ApxWorldPhase::kRunning;
      }
      return commitResult(world, result);
    }

    apx::compute::Result computeResult = world->cudaPipeline->step(frameDeltaTime);
    if (computeResult == apx::compute::Result::kSuccess) {
      computeResult = world->cudaPipeline->sync();
    }
    return commitResult(world, mapComputeResult(computeResult));
#else
    return APX_RESULT_UNSUPPORTED;
#endif
  });
}

extern "C" APX_API ApxResult APX_CALL apxMapParticleBuffer(ApxWorldHandle world,
                                                           ApxBufferView* outView) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    ApxResult result = validateUsableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (outView == nullptr) {
      return APX_RESULT_INVALID_ARGUMENT;
    }
    if (world->mapped) {
      return APX_RESULT_ALREADY_MAPPED;
    }

    std::vector<ApxVec3> mappedPositions;
#if APX_HAS_CUDA
    if (world->backend == APX_BACKEND_CUDA && world->cudaPipeline != nullptr) {
      apx::compute::DistancePipelineSnapshot snapshot;
      result = mapComputeResult(world->cudaPipeline->download(&snapshot));
      if (result != APX_RESULT_SUCCESS) {
        return commitResult(world, result);
      }
      mappedPositions = convertMappedPositions(snapshot.positions);
    } else
#endif
    {
      mappedPositions = convertMappedPositions(world->stagingOrCpuWorld->particles().positions());
    }

    world->mappedPositions = std::move(mappedPositions);
    ApxBufferView view{};
    view.data = world->mappedPositions.empty() ? nullptr : world->mappedPositions.data();
    view.sizeBytes = static_cast<std::uint64_t>(world->mappedPositions.size()) * sizeof(ApxVec3);
    view.elementCount = static_cast<std::uint32_t>(world->mappedPositions.size());
    view.elementStrideBytes = sizeof(ApxVec3);
    world->mapped = true;
    *outView = view;
    return APX_RESULT_SUCCESS;
  });
}

extern "C" APX_API ApxResult APX_CALL apxUnmapParticleBuffer(ApxWorldHandle world) APX_NOEXCEPT {
  return guardExceptions(world, [&]() -> ApxResult {
    const ApxResult result = validateUsableWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      return result;
    }
    if (!world->mapped) {
      return APX_RESULT_NOT_MAPPED;
    }
    world->mapped = false;
    world->mappedPositions.clear();
    return APX_RESULT_SUCCESS;
  });
}
