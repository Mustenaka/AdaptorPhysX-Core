#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <utility>

#include "compute/cuda/cuda_backend.h"

namespace apx::compute {
namespace {

constexpr std::uint32_t kReductionBlockSize = 256;
constexpr std::uint32_t kMaximumReductionBlocks = 65535;

__global__ void probeKernel() {}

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
        dispatch.block.y == 0 || dispatch.block.z == 0) {
      return Result::kInvalidArgument;
    }
    // No dispatch command is accepted in P0-5, so caller-owned KernelArg data
    // is neither retained nor accessed after this call.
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
