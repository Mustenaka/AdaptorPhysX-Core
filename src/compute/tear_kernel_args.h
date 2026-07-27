#pragma once

#include <cstdint>

#include "compute/backend.h"

namespace apx::compute {

struct ClassifyClothTearsKernelArgs final {
  Buffer positions{};
  Buffer particleAIds{};
  Buffer particleBIds{};
  Buffer restLengthSquared{};
  Buffer breakLengthSquared{};
  Buffer activeFlags{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  std::uint32_t constraintCount = 0;
};

}  // namespace apx::compute
