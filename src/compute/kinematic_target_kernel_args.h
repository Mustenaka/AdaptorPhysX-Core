#pragma once

#include <cstdint>

#include "compute/backend.h"

namespace apx::compute {

struct ApplyKinematicTargetsKernelArgs final {
  Buffer positions{};
  Buffer targetPositions{};
  Buffer targetActiveFlags{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
};

}  // namespace apx::compute
