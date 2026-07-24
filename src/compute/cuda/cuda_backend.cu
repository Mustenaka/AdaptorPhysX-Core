#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <utility>

#include "compute/cuda/cuda_backend.h"
#include "compute/distance_kernel_args.h"

namespace apx::compute {
namespace {

constexpr std::uint32_t kReductionBlockSize = 256;
constexpr std::uint32_t kMaximumReductionBlocks = 65535;
constexpr std::uint32_t kMaximumThreadsPerBlock = 1024;

__global__ void probeKernel() {}

__device__ void reportNumericalFailure(std::uint32_t* numericalStatus) {
  atomicExch(numericalStatus, 1U);
}

__device__ bool isFiniteVec3(Vec3 value) {
  return isfinite(value.x) && isfinite(value.y) && isfinite(value.z);
}

__global__ void integrateKernel(Vec3* positions, Vec3* previousPositions, Vec3* velocities,
                                const float* inverseMasses, std::uint32_t particleCount,
                                float deltaTime, Vec3 gravity, std::uint32_t* numericalStatus) {
  const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (particleIndex >= particleCount || *numericalStatus != 0 ||
      inverseMasses[particleIndex] == 0.0F) {
    return;
  }

  const Vec3 previousPosition = positions[particleIndex];
  const Vec3 previousVelocity = velocities[particleIndex];
  const Vec3 nextVelocity{
      previousVelocity.x + gravity.x * deltaTime,
      previousVelocity.y + gravity.y * deltaTime,
      previousVelocity.z + gravity.z * deltaTime,
  };
  const Vec3 nextPosition{
      previousPosition.x + nextVelocity.x * deltaTime,
      previousPosition.y + nextVelocity.y * deltaTime,
      previousPosition.z + nextVelocity.z * deltaTime,
  };
  if (!isFiniteVec3(nextVelocity) || !isFiniteVec3(nextPosition)) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  previousPositions[particleIndex] = previousPosition;
  velocities[particleIndex] = nextVelocity;
  positions[particleIndex] = nextPosition;
}

__global__ void clearLambdasKernel(float* lambdas, std::uint32_t constraintCount,
                                   const std::uint32_t* numericalStatus) {
  const std::size_t constraintIndex =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (constraintIndex < constraintCount && *numericalStatus == 0) {
    lambdas[constraintIndex] = 0.0F;
  }
}

__global__ void solveDistanceKernel(Vec3* positions, const float* inverseMasses,
                                    const std::uint32_t* particleAIds,
                                    const std::uint32_t* particleBIds, const float* restLengths,
                                    const float* compliances, float* lambdas,
                                    const std::uint32_t* constraintOrder,
                                    std::uint32_t particleCount, std::uint32_t constraintCount,
                                    std::uint32_t orderOffset, std::uint32_t colorConstraintCount,
                                    float deltaTime, std::uint32_t* numericalStatus) {
  const std::size_t colorIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (colorIndex >= colorConstraintCount || *numericalStatus != 0) {
    return;
  }

  const std::uint32_t constraintIndex = constraintOrder[orderOffset + colorIndex];
  if (constraintIndex >= constraintCount) {
    return;
  }
  const std::uint32_t particleA = particleAIds[constraintIndex];
  const std::uint32_t particleB = particleBIds[constraintIndex];
  if (particleA >= particleCount || particleB >= particleCount) {
    return;
  }

  const Vec3 positionA = positions[particleA];
  const Vec3 positionB = positions[particleB];
  const Vec3 delta{
      positionA.x - positionB.x,
      positionA.y - positionB.y,
      positionA.z - positionB.z,
  };
  const float distanceSquared = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
  if (!isfinite(distanceSquared)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  if (distanceSquared == 0.0F) {
    return;
  }

  const float distance = sqrtf(distanceSquared);
  const Vec3 normal{
      delta.x / distance,
      delta.y / distance,
      delta.z / distance,
  };
  const float inverseMassA = inverseMasses[particleA];
  const float inverseMassB = inverseMasses[particleB];
  const float deltaTimeSquared = deltaTime * deltaTime;
  const float alphaTilde = compliances[constraintIndex] / deltaTimeSquared;
  const float denominator = inverseMassA + inverseMassB + alphaTilde;
  if (!isfinite(alphaTilde) || !isfinite(denominator)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  if (denominator == 0.0F) {
    return;
  }

  const float constraintValue = distance - restLengths[constraintIndex];
  const float previousLambda = lambdas[constraintIndex];
  const float deltaLambda = (-constraintValue - alphaTilde * previousLambda) / denominator;
  const float nextLambda = previousLambda + deltaLambda;
  const Vec3 nextPositionA{
      positionA.x + inverseMassA * deltaLambda * normal.x,
      positionA.y + inverseMassA * deltaLambda * normal.y,
      positionA.z + inverseMassA * deltaLambda * normal.z,
  };
  const Vec3 nextPositionB{
      positionB.x - inverseMassB * deltaLambda * normal.x,
      positionB.y - inverseMassB * deltaLambda * normal.y,
      positionB.z - inverseMassB * deltaLambda * normal.z,
  };
  if (!isfinite(nextLambda) || !isFiniteVec3(nextPositionA) || !isFiniteVec3(nextPositionB)) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  // Graph coloring gives every particle at most one writer in this launch.
  // Fixed particles, including inverse-mass negative zero, remain bit-exact.
  lambdas[constraintIndex] = nextLambda;
  if (inverseMassA > 0.0F) {
    positions[particleA] = nextPositionA;
  }
  if (inverseMassB > 0.0F) {
    positions[particleB] = nextPositionB;
  }
}

__global__ void updateVelocityKernel(const Vec3* positions, const Vec3* previousPositions,
                                     Vec3* velocities, const float* inverseMasses,
                                     std::uint32_t particleCount, float inverseDeltaTime,
                                     std::uint32_t* numericalStatus) {
  const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (particleIndex >= particleCount || *numericalStatus != 0 ||
      inverseMasses[particleIndex] == 0.0F) {
    return;
  }

  const Vec3 position = positions[particleIndex];
  const Vec3 previousPosition = previousPositions[particleIndex];
  const Vec3 nextVelocity{
      (position.x - previousPosition.x) * inverseDeltaTime,
      (position.y - previousPosition.y) * inverseDeltaTime,
      (position.z - previousPosition.z) * inverseDeltaTime,
  };
  if (!isFiniteVec3(nextVelocity)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  velocities[particleIndex] = nextVelocity;
}

__global__ void reducePairLayerKernel(const float* input, float* output, std::size_t inputCount) {
  const std::size_t outputCount = inputCount / 2 + inputCount % 2;
  const std::size_t firstOutput = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t outputStride =
      static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);

  for (std::size_t outputIndex = firstOutput; outputIndex < outputCount;
       outputIndex += outputStride) {
    const std::size_t inputIndex = outputIndex * 2;
    const float left = input[inputIndex];
    const float right = inputIndex + 1 < inputCount ? input[inputIndex + 1] : 0.0F;
    output[outputIndex] = left + right;
  }
}

std::atomic<std::uint64_t> gNextCudaOwnerId{1};

[[nodiscard]] Result cudaResult(cudaError_t result) noexcept {
  if (result == cudaSuccess) {
    return Result::kSuccess;
  }
  if (result == cudaErrorMemoryAllocation) {
    return Result::kOutOfMemory;
  }
  return Result::kBackendError;
}

class CudaBackend final : public Backend {
 public:
  CudaBackend() noexcept : ownerId_(gNextCudaOwnerId.fetch_add(1, std::memory_order_relaxed)) {}

  ~CudaBackend() override {
    (void)cudaDeviceSynchronize();
    for (const auto& [id, allocation] : allocations_) {
      (void)id;
      (void)cudaFree(allocation.deviceData);
    }
    (void)cudaFree(reductionScratchA_);
    (void)cudaFree(reductionScratchB_);
  }

  [[nodiscard]] BackendKind kind() const noexcept override { return BackendKind::kCuda; }
  [[nodiscard]] Stream defaultStream() const noexcept override { return {}; }
  [[nodiscard]] BackendStats stats() const noexcept override {
    return BackendStats{allocations_.size(), allocatedBytes_};
  }

  [[nodiscard]] Result allocate(std::size_t sizeBytes, BufferUsage usage,
                                Buffer* outBuffer) noexcept override {
    if (outBuffer == nullptr || static_cast<bool>(*outBuffer) || sizeBytes == 0 || nextId_ == 0 ||
        sizeBytes > std::numeric_limits<std::size_t>::max() - allocatedBytes_) {
      return Result::kInvalidArgument;
    }

    void* deviceData = nullptr;
    Result result = cudaResult(cudaMalloc(&deviceData, sizeBytes));
    if (result != Result::kSuccess) {
      return result;
    }
    result = cudaResult(cudaMemset(deviceData, 0, sizeBytes));
    if (result != Result::kSuccess) {
      (void)cudaFree(deviceData);
      return result;
    }

    try {
      const std::uint64_t id = nextId_++;
      allocations_.emplace(id, Allocation{deviceData, sizeBytes, usage});
      allocatedBytes_ += sizeBytes;
      *outBuffer = Buffer{id, sizeBytes, BackendKind::kCuda, usage, ownerId_};
      return Result::kSuccess;
    } catch (const std::bad_alloc&) {
      (void)cudaFree(deviceData);
      return Result::kOutOfMemory;
    } catch (...) {
      (void)cudaFree(deviceData);
      return Result::kBackendError;
    }
  }

  [[nodiscard]] Result free(Buffer* buffer) noexcept override {
    if (buffer == nullptr || !static_cast<bool>(*buffer)) {
      return Result::kInvalidArgument;
    }

    Allocation* allocation = find(*buffer);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }

    Result result = sync();
    if (result != Result::kSuccess) {
      return result;
    }
    result = cudaResult(cudaFree(allocation->deviceData));
    if (result != Result::kSuccess) {
      return result;
    }

    allocatedBytes_ -= allocation->sizeBytes;
    allocations_.erase(buffer->id);
    *buffer = {};
    return Result::kSuccess;
  }

  [[nodiscard]] Result upload(const Buffer& destination, std::size_t destinationOffset,
                              const void* source, std::size_t sizeBytes,
                              Stream stream) noexcept override {
    if (!isDefaultStream(stream) || (source == nullptr && sizeBytes != 0)) {
      return Result::kInvalidArgument;
    }

    Allocation* allocation = find(destination);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }
    if (!isRangeValid(allocation->sizeBytes, destinationOffset, sizeBytes)) {
      return Result::kOutOfBounds;
    }
    if (sizeBytes == 0) {
      return Result::kSuccess;
    }

    auto* destinationBytes = static_cast<std::byte*>(allocation->deviceData);
    return cudaResult(cudaMemcpy(destinationBytes + destinationOffset, source, sizeBytes,
                                 cudaMemcpyHostToDevice));
  }

  [[nodiscard]] Result download(const Buffer& source, std::size_t sourceOffset, void* destination,
                                std::size_t sizeBytes, Stream stream) noexcept override {
    if (!isDefaultStream(stream) || (destination == nullptr && sizeBytes != 0)) {
      return Result::kInvalidArgument;
    }

    const Allocation* allocation = find(source);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }
    if (!isRangeValid(allocation->sizeBytes, sourceOffset, sizeBytes)) {
      return Result::kOutOfBounds;
    }
    if (sizeBytes == 0) {
      return sync();
    }

    const auto* sourceBytes = static_cast<const std::byte*>(allocation->deviceData);
    return cudaResult(
        cudaMemcpy(destination, sourceBytes + sourceOffset, sizeBytes, cudaMemcpyDeviceToHost));
  }

  [[nodiscard]] Result mapForInterop(const Buffer& buffer, MappedBuffer* outMapped,
                                     Stream stream) noexcept override {
    if (!isDefaultStream(stream) || outMapped == nullptr) {
      return Result::kInvalidArgument;
    }
    if (find(buffer) == nullptr) {
      return Result::kInvalidHandle;
    }
    // Phase 0 owns ordinary cudaMalloc allocations; no graphics resource is
    // registered yet, so exposing a host pointer would violate the API.
    return Result::kUnsupported;
  }

  [[nodiscard]] Result unmap(const Buffer& buffer, Stream stream) noexcept override {
    if (!isDefaultStream(stream)) {
      return Result::kInvalidArgument;
    }
    if (find(buffer) == nullptr) {
      return Result::kInvalidHandle;
    }
    return Result::kUnsupported;
  }

  [[nodiscard]] Result dispatch(const DispatchDesc& dispatch) noexcept override {
    if (!isDefaultStream(dispatch.stream) ||
        (dispatch.arguments == nullptr && dispatch.argumentCount != 0) || dispatch.grid.x == 0 ||
        dispatch.grid.y == 0 || dispatch.grid.z == 0 || dispatch.block.x == 0 ||
        dispatch.block.y == 0 || dispatch.block.z == 0 || dispatch.grid.y != 1 ||
        dispatch.grid.z != 1 || dispatch.block.y != 1 || dispatch.block.z != 1 ||
        dispatch.block.x > kMaximumThreadsPerBlock) {
      return Result::kInvalidArgument;
    }

    switch (dispatch.kernel) {
      case KernelId::kIntegrate:
        return dispatchIntegrate(dispatch);
      case KernelId::kClearLambdas:
        return dispatchClearLambdas(dispatch);
      case KernelId::kSolveDistance:
        return dispatchSolveDistance(dispatch);
      case KernelId::kUpdateVelocity:
        return dispatchUpdateVelocity(dispatch);
      case KernelId::kBuildSpatialHash:
      case KernelId::kSolveCollisions:
        return Result::kUnsupported;
    }
    return Result::kUnsupported;
  }

  [[nodiscard]] Result reduce(const ReduceDesc& reduce) noexcept override {
    if (!isDefaultStream(reduce.stream)) {
      return Result::kInvalidArgument;
    }
    if (reduce.operation != ReduceOperation::kSumFloat32) {
      return Result::kUnsupported;
    }

    const Allocation* input = find(reduce.input);
    Allocation* output = find(reduce.output);
    if (input == nullptr || output == nullptr) {
      return Result::kInvalidHandle;
    }
    if (reduce.input.id == reduce.output.id) {
      return Result::kInvalidArgument;
    }
    if (reduce.elementCount > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      return Result::kOutOfBounds;
    }

    const std::size_t inputBytes = reduce.elementCount * sizeof(float);
    if (inputBytes > input->sizeBytes || output->sizeBytes < sizeof(float)) {
      return Result::kOutOfBounds;
    }

    if (reduce.elementCount == 0) {
      return cudaResult(cudaMemsetAsync(output->deviceData, 0, sizeof(float)));
    }
    if (reduce.elementCount == 1) {
      return cudaResult(cudaMemcpyAsync(output->deviceData, input->deviceData, sizeof(float),
                                        cudaMemcpyDeviceToDevice));
    }

    const std::size_t scratchCount = reduce.elementCount / 2 + reduce.elementCount % 2;
    Result result = ensureReductionScratch(scratchCount);
    if (result != Result::kSuccess) {
      return result;
    }

    const float* layerInput = static_cast<const float*>(input->deviceData);
    float* layerOutput = reductionScratchA_;
    std::size_t layerCount = reduce.elementCount;
    bool outputIsA = true;

    while (layerCount > 1) {
      const std::size_t nextCount = layerCount / 2 + layerCount % 2;
      const std::size_t requiredBlocks =
          nextCount / kReductionBlockSize + (nextCount % kReductionBlockSize != 0 ? 1 : 0);
      const auto blockCount = static_cast<std::uint32_t>(
          std::min<std::size_t>(requiredBlocks, kMaximumReductionBlocks));

      reducePairLayerKernel<<<blockCount, kReductionBlockSize>>>(layerInput, layerOutput,
                                                                 layerCount);
      result = cudaResult(cudaGetLastError());
      if (result != Result::kSuccess) {
        return result;
      }

      layerCount = nextCount;
      layerInput = layerOutput;
      outputIsA = !outputIsA;
      layerOutput = outputIsA ? reductionScratchA_ : reductionScratchB_;
    }

    return cudaResult(
        cudaMemcpyAsync(output->deviceData, layerInput, sizeof(float), cudaMemcpyDeviceToDevice));
  }

  [[nodiscard]] Result sync(Stream stream = {}) noexcept override {
    if (!isDefaultStream(stream)) {
      return Result::kInvalidArgument;
    }
    return cudaResult(cudaDeviceSynchronize());
  }

 private:
  struct Allocation final {
    void* deviceData = nullptr;
    std::size_t sizeBytes = 0;
    BufferUsage usage = BufferUsage::kStorage;
  };

  [[nodiscard]] Allocation* find(const Buffer& buffer) noexcept {
    if (!static_cast<bool>(buffer) || buffer.backend != BackendKind::kCuda ||
        buffer.ownerId != ownerId_) {
      return nullptr;
    }
    auto allocation = allocations_.find(buffer.id);
    if (allocation == allocations_.end() || allocation->second.sizeBytes != buffer.sizeBytes ||
        allocation->second.usage != buffer.usage) {
      return nullptr;
    }
    return &allocation->second;
  }

  [[nodiscard]] const Allocation* find(const Buffer& buffer) const noexcept {
    if (!static_cast<bool>(buffer) || buffer.backend != BackendKind::kCuda ||
        buffer.ownerId != ownerId_) {
      return nullptr;
    }
    const auto allocation = allocations_.find(buffer.id);
    if (allocation == allocations_.end() || allocation->second.sizeBytes != buffer.sizeBytes ||
        allocation->second.usage != buffer.usage) {
      return nullptr;
    }
    return &allocation->second;
  }

  template <typename Args>
  [[nodiscard]] static bool copySingleArgument(const DispatchDesc& dispatch,
                                               Args* outArguments) noexcept {
    if (dispatch.argumentCount != 1 || dispatch.arguments == nullptr ||
        dispatch.arguments[0].data == nullptr || dispatch.arguments[0].sizeBytes != sizeof(Args)) {
      return false;
    }
    std::memcpy(outArguments, dispatch.arguments[0].data, sizeof(Args));
    return true;
  }

  [[nodiscard]] static bool hasLaunchCoverage(const DispatchDesc& dispatch,
                                              std::uint32_t elementCount) noexcept {
    const std::uint64_t threadCount =
        static_cast<std::uint64_t>(dispatch.grid.x) * dispatch.block.x;
    return threadCount >= elementCount;
  }

  template <typename Element>
  [[nodiscard]] Result resolveMutable(const Buffer& buffer, std::uint32_t elementCount,
                                      Element** outPointer) noexcept {
    Allocation* allocation = find(buffer);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }
    const std::size_t requiredBytes = static_cast<std::size_t>(elementCount) * sizeof(Element);
    if (requiredBytes > allocation->sizeBytes) {
      return Result::kOutOfBounds;
    }
    *outPointer = static_cast<Element*>(allocation->deviceData);
    return Result::kSuccess;
  }

  template <typename Element>
  [[nodiscard]] Result resolveConst(const Buffer& buffer, std::uint32_t elementCount,
                                    const Element** outPointer) const noexcept {
    const Allocation* allocation = find(buffer);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }
    const std::size_t requiredBytes = static_cast<std::size_t>(elementCount) * sizeof(Element);
    if (requiredBytes > allocation->sizeBytes) {
      return Result::kOutOfBounds;
    }
    *outPointer = static_cast<const Element*>(allocation->deviceData);
    return Result::kSuccess;
  }

  template <typename... Buffers>
  [[nodiscard]] static bool areDistinct(const Buffer& first, const Buffers&... remaining) noexcept {
    if constexpr (sizeof...(remaining) == 0) {
      return true;
    } else {
      const bool differsFromAll =
          (((first.ownerId != remaining.ownerId) || (first.id != remaining.id)) && ...);
      return differsFromAll && areDistinct(remaining...);
    }
  }

  [[nodiscard]] Result dispatchIntegrate(const DispatchDesc& dispatch) noexcept {
    IntegrateKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments)) {
      return Result::kInvalidArgument;
    }
    const float deltaTimeSquared = arguments.deltaTime * arguments.deltaTime;
    if (!hasLaunchCoverage(dispatch, arguments.particleCount) ||
        !std::isfinite(arguments.deltaTime) || arguments.deltaTime <= 0.0F ||
        !std::isfinite(deltaTimeSquared) || deltaTimeSquared <= 0.0F ||
        !isFinite(arguments.gravity) ||
        !areDistinct(arguments.positions, arguments.previousPositions, arguments.velocities,
                     arguments.inverseMasses, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    Vec3* positions = nullptr;
    Vec3* previousPositions = nullptr;
    Vec3* velocities = nullptr;
    const float* inverseMasses = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveMutable(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result =
          resolveMutable(arguments.previousPositions, arguments.particleCount, &previousPositions);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.velocities, arguments.particleCount, &velocities);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.inverseMasses, arguments.particleCount, &inverseMasses);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    integrateKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, previousPositions, velocities, inverseMasses, arguments.particleCount,
        arguments.deltaTime, arguments.gravity, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchClearLambdas(const DispatchDesc& dispatch) noexcept {
    ClearLambdasKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments) ||
        !hasLaunchCoverage(dispatch, arguments.constraintCount) ||
        !areDistinct(arguments.lambdas, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    float* lambdas = nullptr;
    const std::uint32_t* numericalStatus = nullptr;
    Result result = resolveMutable(arguments.lambdas, arguments.constraintCount, &lambdas);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    clearLambdasKernel<<<dispatch.grid.x, dispatch.block.x>>>(lambdas, arguments.constraintCount,
                                                              numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchSolveDistance(const DispatchDesc& dispatch) noexcept {
    SolveDistanceKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments)) {
      return Result::kInvalidArgument;
    }
    const float deltaTimeSquared = arguments.deltaTime * arguments.deltaTime;
    if (!hasLaunchCoverage(dispatch, arguments.colorConstraintCount) ||
        !std::isfinite(arguments.deltaTime) || arguments.deltaTime <= 0.0F ||
        !std::isfinite(deltaTimeSquared) || deltaTimeSquared <= 0.0F ||
        arguments.orderOffset > arguments.constraintCount ||
        arguments.colorConstraintCount > arguments.constraintCount - arguments.orderOffset ||
        !areDistinct(arguments.positions, arguments.inverseMasses, arguments.particleAIds,
                     arguments.particleBIds, arguments.restLengths, arguments.compliances,
                     arguments.lambdas, arguments.constraintOrder, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    Vec3* positions = nullptr;
    const float* inverseMasses = nullptr;
    const std::uint32_t* particleAIds = nullptr;
    const std::uint32_t* particleBIds = nullptr;
    const float* restLengths = nullptr;
    const float* compliances = nullptr;
    float* lambdas = nullptr;
    const std::uint32_t* constraintOrder = nullptr;
    std::uint32_t* numericalStatus = nullptr;

    Result result = resolveMutable(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.inverseMasses, arguments.particleCount, &inverseMasses);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.particleAIds, arguments.constraintCount, &particleAIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.particleBIds, arguments.constraintCount, &particleBIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.restLengths, arguments.constraintCount, &restLengths);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.compliances, arguments.constraintCount, &compliances);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.lambdas, arguments.constraintCount, &lambdas);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.constraintOrder, arguments.constraintCount, &constraintOrder);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    solveDistanceKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, inverseMasses, particleAIds, particleBIds, restLengths, compliances, lambdas,
        constraintOrder, arguments.particleCount, arguments.constraintCount, arguments.orderOffset,
        arguments.colorConstraintCount, arguments.deltaTime, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchUpdateVelocity(const DispatchDesc& dispatch) noexcept {
    UpdateVelocityKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments) ||
        !hasLaunchCoverage(dispatch, arguments.particleCount) ||
        !std::isfinite(arguments.inverseDeltaTime) || arguments.inverseDeltaTime <= 0.0F ||
        !areDistinct(arguments.positions, arguments.previousPositions, arguments.velocities,
                     arguments.inverseMasses, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    const Vec3* positions = nullptr;
    const Vec3* previousPositions = nullptr;
    Vec3* velocities = nullptr;
    const float* inverseMasses = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveConst(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result =
          resolveConst(arguments.previousPositions, arguments.particleCount, &previousPositions);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.velocities, arguments.particleCount, &velocities);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.inverseMasses, arguments.particleCount, &inverseMasses);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    updateVelocityKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, previousPositions, velocities, inverseMasses, arguments.particleCount,
        arguments.inverseDeltaTime, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result ensureReductionScratch(std::size_t elementCount) noexcept {
    if (elementCount <= reductionScratchCapacity_) {
      return Result::kSuccess;
    }
    if (elementCount > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      return Result::kOutOfBounds;
    }

    Result result = sync();
    if (result != Result::kSuccess) {
      return result;
    }

    float* newScratchA = nullptr;
    float* newScratchB = nullptr;
    const std::size_t sizeBytes = elementCount * sizeof(float);
    result = cudaResult(cudaMalloc(&newScratchA, sizeBytes));
    if (result != Result::kSuccess) {
      return result;
    }
    result = cudaResult(cudaMalloc(&newScratchB, sizeBytes));
    if (result != Result::kSuccess) {
      (void)cudaFree(newScratchA);
      return result;
    }

    (void)cudaFree(reductionScratchA_);
    (void)cudaFree(reductionScratchB_);
    reductionScratchA_ = newScratchA;
    reductionScratchB_ = newScratchB;
    reductionScratchCapacity_ = elementCount;
    return Result::kSuccess;
  }

  [[nodiscard]] static bool isDefaultStream(Stream stream) noexcept { return stream.id == 0; }
  [[nodiscard]] static bool isRangeValid(std::size_t capacity, std::size_t offset,
                                         std::size_t sizeBytes) noexcept {
    return offset <= capacity && sizeBytes <= capacity - offset;
  }

  std::map<std::uint64_t, Allocation> allocations_;
  std::uint64_t ownerId_ = 0;
  std::uint64_t nextId_ = 1;
  std::size_t allocatedBytes_ = 0;
  float* reductionScratchA_ = nullptr;
  float* reductionScratchB_ = nullptr;
  std::size_t reductionScratchCapacity_ = 0;
};

}  // namespace

std::unique_ptr<Backend> createCudaBackend() { return std::make_unique<CudaBackend>(); }

namespace cuda {

int backendProbe() noexcept {
  probeKernel<<<1, 1>>>();
  const cudaError_t launchResult = cudaGetLastError();
  if (launchResult != cudaSuccess) {
    return static_cast<int>(launchResult);
  }
  return static_cast<int>(cudaDeviceSynchronize());
}

}  // namespace cuda
}  // namespace apx::compute
