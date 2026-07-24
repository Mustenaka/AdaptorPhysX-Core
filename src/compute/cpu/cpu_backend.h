#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "compute/backend.h"

namespace apx::compute::cpu {

class CpuBackend final : public Backend {
 public:
  CpuBackend() = default;
  ~CpuBackend() override = default;

  [[nodiscard]] BackendKind kind() const noexcept override { return BackendKind::kCpu; }
  [[nodiscard]] Stream defaultStream() const noexcept override { return {}; }
  [[nodiscard]] BackendStats stats() const noexcept override;

  [[nodiscard]] Result allocate(std::size_t sizeBytes,
                                BufferUsage usage,
                                Buffer* outBuffer) noexcept override;
  [[nodiscard]] Result free(Buffer* buffer) noexcept override;
  [[nodiscard]] Result upload(const Buffer& destination,
                              std::size_t destinationOffset,
                              const void* source,
                              std::size_t sizeBytes,
                              Stream stream) noexcept override;
  [[nodiscard]] Result download(const Buffer& source,
                                std::size_t sourceOffset,
                                void* destination,
                                std::size_t sizeBytes,
                                Stream stream) noexcept override;
  [[nodiscard]] Result mapForInterop(const Buffer& buffer,
                                     MappedBuffer* outMapped,
                                     Stream stream) noexcept override;
  [[nodiscard]] Result unmap(const Buffer& buffer, Stream stream) noexcept override;
  [[nodiscard]] Result dispatch(const DispatchDesc& dispatch) noexcept override;
  [[nodiscard]] Result reduce(const ReduceDesc& reduce) noexcept override;
  [[nodiscard]] Result sync(Stream stream) noexcept override;

 private:
  struct Allocation final {
    std::vector<std::byte> bytes;
    BufferUsage usage = BufferUsage::kStorage;
    bool mapped = false;
  };

  [[nodiscard]] Allocation* find(const Buffer& buffer) noexcept;
  [[nodiscard]] const Allocation* find(const Buffer& buffer) const noexcept;
  [[nodiscard]] static bool isDefaultStream(Stream stream) noexcept { return stream.id == 0; }
  [[nodiscard]] static bool isRangeValid(std::size_t capacity,
                                         std::size_t offset,
                                         std::size_t sizeBytes) noexcept;

  std::map<std::uint64_t, Allocation> allocations_;
  std::uint64_t nextId_ = 1;
  std::size_t allocatedBytes_ = 0;
};

}  // namespace apx::compute::cpu
