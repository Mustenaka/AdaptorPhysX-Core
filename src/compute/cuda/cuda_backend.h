#pragma once

#include "compute/backend.h"

namespace apx::compute {

// Available to clients that link the optional apx_backend_cuda target.
[[nodiscard]] std::unique_ptr<Backend> createCudaBackend();

namespace cuda {

// Launches and synchronizes a minimal device kernel. A zero return value means
// both launch and runtime execution succeeded.
[[nodiscard]] int backendProbe() noexcept;

}  // namespace cuda
}  // namespace apx::compute
