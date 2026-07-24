#include "compute/cpu/cpu_backend.h"

#include <atomic>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace apx::compute {

std::unique_ptr<Backend> createCpuBackend() { return std::make_unique<cpu::CpuBackend>(); }

}  // namespace apx::compute

namespace apx::compute::cpu {
namespace {

std::atomic<std::uint64_t> gNextOwnerId{1};

}  // namespace

CpuBackend::CpuBackend() noexcept
    : ownerId_(gNextOwnerId.fetch_add(1, std::memory_order_relaxed)) {}

BackendStats CpuBackend::stats() const noexcept {
  return BackendStats{allocations_.size(), allocatedBytes_};
}

Result CpuBackend::allocate(std::size_t sizeBytes, BufferUsage usage, Buffer* outBuffer) noexcept {
  if (outBuffer == nullptr || static_cast<bool>(*outBuffer) || sizeBytes == 0 || nextId_ == 0 ||
      sizeBytes > std::numeric_limits<std::size_t>::max() - allocatedBytes_) {
    return Result::kInvalidArgument;
  }

  try {
    Allocation allocation;
    allocation.bytes.resize(sizeBytes);
    allocation.usage = usage;

    const std::uint64_t id = nextId_++;
    allocations_.emplace(id, std::move(allocation));
    allocatedBytes_ += sizeBytes;
    *outBuffer = Buffer{id, sizeBytes, BackendKind::kCpu, usage, ownerId_};
    return Result::kSuccess;
  } catch (const std::bad_alloc&) {
    return Result::kOutOfMemory;
  } catch (...) {
    return Result::kBackendError;
  }
}

Result CpuBackend::free(Buffer* buffer) noexcept {
  if (buffer == nullptr || !static_cast<bool>(*buffer)) {
    return Result::kInvalidArgument;
  }

  Allocation* allocation = find(*buffer);
  if (allocation == nullptr) {
    return Result::kInvalidHandle;
  }
  if (allocation->mapped) {
    return Result::kAlreadyMapped;
  }

  allocatedBytes_ -= allocation->bytes.size();
  allocations_.erase(buffer->id);
  *buffer = {};
  return Result::kSuccess;
}

Result CpuBackend::upload(const Buffer& destination, std::size_t destinationOffset,
                          const void* source, std::size_t sizeBytes, Stream stream) noexcept {
  if (!isDefaultStream(stream) || (source == nullptr && sizeBytes != 0)) {
    return Result::kInvalidArgument;
  }

  Allocation* allocation = find(destination);
  if (allocation == nullptr) {
    return Result::kInvalidHandle;
  }
  if (allocation->mapped) {
    return Result::kAlreadyMapped;
  }
  if (!isRangeValid(allocation->bytes.size(), destinationOffset, sizeBytes)) {
    return Result::kOutOfBounds;
  }
  if (sizeBytes != 0) {
    std::memcpy(allocation->bytes.data() + destinationOffset, source, sizeBytes);
  }
  return Result::kSuccess;
}

Result CpuBackend::download(const Buffer& source, std::size_t sourceOffset, void* destination,
                            std::size_t sizeBytes, Stream stream) noexcept {
  if (!isDefaultStream(stream) || (destination == nullptr && sizeBytes != 0)) {
    return Result::kInvalidArgument;
  }

  const Allocation* allocation = find(source);
  if (allocation == nullptr) {
    return Result::kInvalidHandle;
  }
  if (allocation->mapped) {
    return Result::kAlreadyMapped;
  }
  if (!isRangeValid(allocation->bytes.size(), sourceOffset, sizeBytes)) {
    return Result::kOutOfBounds;
  }
  if (sizeBytes != 0) {
    std::memcpy(destination, allocation->bytes.data() + sourceOffset, sizeBytes);
  }
  return Result::kSuccess;
}

Result CpuBackend::mapForInterop(const Buffer& buffer, MappedBuffer* outMapped,
                                 Stream stream) noexcept {
  if (!isDefaultStream(stream) || outMapped == nullptr) {
    return Result::kInvalidArgument;
  }

  Allocation* allocation = find(buffer);
  if (allocation == nullptr) {
    return Result::kInvalidHandle;
  }
  if (allocation->usage != BufferUsage::kInterop) {
    return Result::kUnsupported;
  }
  if (allocation->mapped) {
    return Result::kAlreadyMapped;
  }

  allocation->mapped = true;
  *outMapped = MappedBuffer{allocation->bytes.data(), allocation->bytes.size()};
  return Result::kSuccess;
}

Result CpuBackend::unmap(const Buffer& buffer, Stream stream) noexcept {
  if (!isDefaultStream(stream)) {
    return Result::kInvalidArgument;
  }

  Allocation* allocation = find(buffer);
  if (allocation == nullptr) {
    return Result::kInvalidHandle;
  }
  if (!allocation->mapped) {
    return Result::kNotMapped;
  }

  allocation->mapped = false;
  return Result::kSuccess;
}

Result CpuBackend::dispatch(const DispatchDesc& dispatch) noexcept {
  if (!isDefaultStream(dispatch.stream) ||
      (dispatch.arguments == nullptr && dispatch.argumentCount != 0) || dispatch.grid.x == 0 ||
      dispatch.grid.y == 0 || dispatch.grid.z == 0 || dispatch.block.x == 0 ||
      dispatch.block.y == 0 || dispatch.block.z == 0) {
    return Result::kInvalidArgument;
  }
  return Result::kUnsupported;
}

Result CpuBackend::reduce(const ReduceDesc& reduce) noexcept {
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
  if (input->mapped || output->mapped) {
    return Result::kAlreadyMapped;
  }
  if (reduce.elementCount > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    return Result::kOutOfBounds;
  }

  const std::size_t inputBytes = reduce.elementCount * sizeof(float);
  if (inputBytes > input->bytes.size() || output->bytes.size() < sizeof(float)) {
    return Result::kOutOfBounds;
  }

  if (reduce.elementCount == 0) {
    const float zero = 0.0F;
    std::memcpy(output->bytes.data(), &zero, sizeof(zero));
    return Result::kSuccess;
  }
  if (reduce.elementCount == 1) {
    std::memcpy(output->bytes.data(), input->bytes.data(), sizeof(float));
    return Result::kSuccess;
  }

  try {
    std::vector<float> current(reduce.elementCount);
    std::memcpy(current.data(), input->bytes.data(), inputBytes);
    std::vector<float> next(reduce.elementCount / 2 + reduce.elementCount % 2);

    while (current.size() > 1) {
      const std::size_t nextCount = current.size() / 2 + current.size() % 2;
      for (std::size_t outputIndex = 0; outputIndex < nextCount; ++outputIndex) {
        const std::size_t inputIndex = outputIndex * 2;
        const float left = current[inputIndex];
        const float right = inputIndex + 1 < current.size() ? current[inputIndex + 1] : 0.0F;
        next[outputIndex] = left + right;
      }
      current.swap(next);
      current.resize(nextCount);
      next.resize(current.size() / 2 + current.size() % 2);
    }

    std::memcpy(output->bytes.data(), current.data(), sizeof(float));
    return Result::kSuccess;
  } catch (const std::bad_alloc&) {
    return Result::kOutOfMemory;
  } catch (...) {
    return Result::kBackendError;
  }
}

Result CpuBackend::sync(Stream stream) noexcept {
  return isDefaultStream(stream) ? Result::kSuccess : Result::kInvalidArgument;
}

CpuBackend::Allocation* CpuBackend::find(const Buffer& buffer) noexcept {
  if (!static_cast<bool>(buffer) || buffer.backend != BackendKind::kCpu ||
      buffer.ownerId != ownerId_) {
    return nullptr;
  }
  auto allocation = allocations_.find(buffer.id);
  if (allocation == allocations_.end() || allocation->second.bytes.size() != buffer.sizeBytes ||
      allocation->second.usage != buffer.usage) {
    return nullptr;
  }
  return &allocation->second;
}

const CpuBackend::Allocation* CpuBackend::find(const Buffer& buffer) const noexcept {
  if (!static_cast<bool>(buffer) || buffer.backend != BackendKind::kCpu ||
      buffer.ownerId != ownerId_) {
    return nullptr;
  }
  const auto allocation = allocations_.find(buffer.id);
  if (allocation == allocations_.end() || allocation->second.bytes.size() != buffer.sizeBytes ||
      allocation->second.usage != buffer.usage) {
    return nullptr;
  }
  return &allocation->second;
}

bool CpuBackend::isRangeValid(std::size_t capacity, std::size_t offset,
                              std::size_t sizeBytes) noexcept {
  return offset <= capacity && sizeBytes <= capacity - offset;
}

}  // namespace apx::compute::cpu
