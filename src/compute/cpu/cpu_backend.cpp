#include "compute/cpu/cpu_backend.h"

#include <cstring>
#include <limits>
#include <new>
#include <utility>

namespace apx::compute {

std::unique_ptr<Backend> createCpuBackend() { return std::make_unique<cpu::CpuBackend>(); }

}  // namespace apx::compute

namespace apx::compute::cpu {

BackendStats CpuBackend::stats() const noexcept {
  return BackendStats{allocations_.size(), allocatedBytes_};
}

Result CpuBackend::allocate(std::size_t sizeBytes,
                            BufferUsage usage,
                            Buffer* outBuffer) noexcept {
  if (outBuffer == nullptr || static_cast<bool>(*outBuffer) || sizeBytes == 0 ||
      nextId_ == 0) {
    return Result::kInvalidArgument;
  }

  try {
    Allocation allocation;
    allocation.bytes.resize(sizeBytes);
    allocation.usage = usage;

    const std::uint64_t id = nextId_++;
    allocations_.emplace(id, std::move(allocation));
    allocatedBytes_ += sizeBytes;
    *outBuffer = Buffer{id, sizeBytes, BackendKind::kCpu, usage};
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

  auto allocation = allocations_.find(buffer->id);
  if (buffer->backend != BackendKind::kCpu || allocation == allocations_.end()) {
    return Result::kInvalidHandle;
  }

  allocatedBytes_ -= allocation->second.bytes.size();
  allocations_.erase(allocation);
  *buffer = {};
  return Result::kSuccess;
}

Result CpuBackend::upload(const Buffer& destination,
                          std::size_t destinationOffset,
                          const void* source,
                          std::size_t sizeBytes,
                          Stream stream) noexcept {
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

Result CpuBackend::download(const Buffer& source,
                            std::size_t sourceOffset,
                            void* destination,
                            std::size_t sizeBytes,
                            Stream stream) noexcept {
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

Result CpuBackend::mapForInterop(const Buffer& buffer,
                                 MappedBuffer* outMapped,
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
  if (find(reduce.input) == nullptr || find(reduce.output) == nullptr) {
    return Result::kInvalidHandle;
  }
  return Result::kUnsupported;
}

Result CpuBackend::sync(Stream stream) noexcept {
  return isDefaultStream(stream) ? Result::kSuccess : Result::kInvalidArgument;
}

CpuBackend::Allocation* CpuBackend::find(const Buffer& buffer) noexcept {
  if (!static_cast<bool>(buffer) || buffer.backend != BackendKind::kCpu) {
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
  if (!static_cast<bool>(buffer) || buffer.backend != BackendKind::kCpu) {
    return nullptr;
  }
  const auto allocation = allocations_.find(buffer.id);
  if (allocation == allocations_.end() || allocation->second.bytes.size() != buffer.sizeBytes ||
      allocation->second.usage != buffer.usage) {
    return nullptr;
  }
  return &allocation->second;
}

bool CpuBackend::isRangeValid(std::size_t capacity,
                              std::size_t offset,
                              std::size_t sizeBytes) noexcept {
  return offset <= capacity && sizeBytes <= capacity - offset;
}

}  // namespace apx::compute::cpu
