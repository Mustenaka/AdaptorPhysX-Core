#pragma once

namespace apx::compute::cuda {

// Launches and synchronizes a minimal device kernel. A zero return value means
// both launch and runtime execution succeeded.
[[nodiscard]] int backendProbe() noexcept;

}  // namespace apx::compute::cuda
