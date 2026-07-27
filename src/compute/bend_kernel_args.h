#pragma once

#include <cstdint>
#include <type_traits>

#include "compute/backend.h"

namespace apx::compute {

struct SolveBendKernelArgs final {
  Buffer positions{};
  Buffer inverseMasses{};
  Buffer oppositeAIds{};
  Buffer oppositeBIds{};
  Buffer edgeAIds{};
  Buffer edgeBIds{};
  Buffer supportingClothConstraintIds{};
  Buffer clothActiveFlags{};
  Buffer k0{};
  Buffer k1{};
  Buffer k2{};
  Buffer k3{};
  Buffer qScales{};
  Buffer restEnergies{};
  Buffer restGeometryValidFlags{};
  Buffer compliances{};
  Buffer lambdas{};
  Buffer constraintOrder{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  std::uint32_t constraintCount = 0;
  std::uint32_t clothConstraintCount = 0;
  std::uint32_t orderOffset = 0;
  std::uint32_t colorConstraintCount = 0;
  float deltaTime = 0.0F;
};

static_assert(std::is_trivially_copyable_v<SolveBendKernelArgs>);

}  // namespace apx::compute
