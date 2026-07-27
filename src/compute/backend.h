#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace apx::compute {

enum class BackendKind : std::uint8_t {
  kCpu = 0,
  kCuda = 1,
};

enum class Result : std::uint8_t {
  kSuccess = 0,
  kInvalidArgument,
  kInvalidHandle,
  kOutOfBounds,
  kAlreadyMapped,
  kNotMapped,
  kUnsupported,
  kOutOfMemory,
  kBackendError,
  kNumericalFailure,
};

enum class BufferUsage : std::uint8_t {
  kStorage = 0,
  kInterop = 1,
};

struct Buffer final {
  std::uint64_t id = 0;
  std::size_t sizeBytes = 0;
  BackendKind backend = BackendKind::kCpu;
  BufferUsage usage = BufferUsage::kStorage;
  std::uint64_t ownerId = 0;

  [[nodiscard]] explicit operator bool() const noexcept { return id != 0; }
};

struct RenderOutputBuffers final {
  Buffer positions{};
  Buffer normals{};
  std::size_t vertexCount = 0;
};

struct MappedBuffer final {
  void* data = nullptr;
  std::size_t sizeBytes = 0;
};

struct Stream final {
  std::uint32_t id = 0;

  friend bool operator==(Stream left, Stream right) noexcept { return left.id == right.id; }
  friend bool operator!=(Stream left, Stream right) noexcept { return !(left == right); }
};

struct Dim3 final {
  std::uint32_t x = 1;
  std::uint32_t y = 1;
  std::uint32_t z = 1;
};

enum class KernelId : std::uint16_t {
  kIntegrate = 0,
  kClearLambdas,
  kSolveDistance,
  kSolveBend,
  kUpdateVelocity,
  kBuildSpatialHash,
  kSolveCollisions,
  kCountCollisionContacts,
  kWriteCollisionContacts,
  kClassifyClothTears,
  kEvaluateRenderBindings,
  kRebuildRenderNormals,
  kApplyKinematicTargets,
};

struct KernelArg final {
  const void* data = nullptr;
  std::size_t sizeBytes = 0;
};

struct DispatchDesc final {
  KernelId kernel = KernelId::kIntegrate;
  Dim3 grid{};
  Dim3 block{};
  const KernelArg* arguments = nullptr;
  std::size_t argumentCount = 0;
  Stream stream{};
};

enum class ReduceOperation : std::uint8_t {
  kSumFloat32 = 0,
};

struct ReduceDesc final {
  // Reduction reads elementCount contiguous float values starting at byte zero
  // and writes one float at byte zero of output. The deterministic sum uses
  // adjacent pairs at every tree level. A missing right value is +0.0F.
  // elementCount == 0 writes +0.0F; elementCount == 1 is an exact bit copy.
  // Input and output buffers must not alias.
  ReduceOperation operation = ReduceOperation::kSumFloat32;
  Buffer input{};
  std::size_t elementCount = 0;
  Buffer output{};
  Stream stream{};
};

struct BackendStats final {
  std::size_t liveBuffers = 0;
  std::size_t allocatedBytes = 0;
};

// Phase 0 uses one FIFO stream per backend. Commands submitted to the default
// stream execute in submission order. upload() copies its host source and
// dispatch() copies KernelArg descriptors and pointed-to argument bytes before
// returning, so callers may release those host objects immediately.
//
// dispatch() and reduce() may remain asynchronous. Buffers referenced by
// submitted work remain valid until completion; free() and unmap() perform any
// synchronization required before releasing that resource. download(),
// mapForInterop(), and sync() are host-visible synchronization points, and a
// backend destructor safely completes outstanding work before releasing its
// resources. Future backends may expose more streams without changing these
// default-stream ordering and lifetime guarantees.
class Backend {
 public:
  virtual ~Backend() = default;

  Backend(const Backend&) = delete;
  Backend& operator=(const Backend&) = delete;
  Backend(Backend&&) = delete;
  Backend& operator=(Backend&&) = delete;

  [[nodiscard]] virtual BackendKind kind() const noexcept = 0;
  [[nodiscard]] virtual Stream defaultStream() const noexcept = 0;
  [[nodiscard]] virtual BackendStats stats() const noexcept = 0;

  [[nodiscard]] virtual Result allocate(std::size_t sizeBytes, BufferUsage usage,
                                        Buffer* outBuffer) noexcept = 0;
  [[nodiscard]] virtual Result free(Buffer* buffer) noexcept = 0;
  [[nodiscard]] virtual Result upload(const Buffer& destination, std::size_t destinationOffset,
                                      const void* source, std::size_t sizeBytes,
                                      Stream stream = {}) noexcept = 0;
  [[nodiscard]] virtual Result download(const Buffer& source, std::size_t sourceOffset,
                                        void* destination, std::size_t sizeBytes,
                                        Stream stream = {}) noexcept = 0;
  [[nodiscard]] virtual Result mapForInterop(const Buffer& buffer, MappedBuffer* outMapped,
                                             Stream stream = {}) noexcept = 0;
  [[nodiscard]] virtual Result unmap(const Buffer& buffer, Stream stream = {}) noexcept = 0;
  [[nodiscard]] virtual Result dispatch(const DispatchDesc& dispatch) noexcept = 0;
  [[nodiscard]] virtual Result reduce(const ReduceDesc& reduce) noexcept = 0;
  [[nodiscard]] virtual Result sync(Stream stream = {}) noexcept = 0;

 protected:
  Backend() = default;
};

[[nodiscard]] std::unique_ptr<Backend> createCpuBackend();

}  // namespace apx::compute
