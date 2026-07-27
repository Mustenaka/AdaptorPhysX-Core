#pragma once

#include <cstdint>
#include <type_traits>

#include "compute/backend.h"
#include "core/math_types.h"

namespace apx::compute {

// Engine-neutral POD argument blocks for the Phase 0 distance pipeline.
// Backend::dispatch copies and validates the complete block before returning.
struct IntegrateKernelArgs final {
  Buffer positions{};
  Buffer previousPositions{};
  Buffer velocities{};
  Buffer inverseMasses{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  float deltaTime = 0.0F;
  Vec3 gravity{};
};

struct ClearLambdasKernelArgs final {
  Buffer lambdas{};
  Buffer numericalStatus{};
  std::uint32_t constraintCount = 0;
};

struct SolveDistanceKernelArgs final {
  Buffer positions{};
  Buffer inverseMasses{};
  Buffer particleAIds{};
  Buffer particleBIds{};
  Buffer restLengths{};
  Buffer compliances{};
  Buffer lambdas{};
  Buffer activeFlags{};
  Buffer constraintOrder{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  std::uint32_t constraintCount = 0;
  std::uint32_t orderOffset = 0;
  std::uint32_t colorConstraintCount = 0;
  std::uint32_t useActiveFlags = 0;
  float deltaTime = 0.0F;
};

struct UpdateVelocityKernelArgs final {
  Buffer positions{};
  Buffer previousPositions{};
  Buffer velocities{};
  Buffer inverseMasses{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  float inverseDeltaTime = 0.0F;
};

static_assert(std::is_trivially_copyable_v<IntegrateKernelArgs>);
static_assert(std::is_trivially_copyable_v<ClearLambdasKernelArgs>);
static_assert(std::is_trivially_copyable_v<SolveDistanceKernelArgs>);
static_assert(std::is_trivially_copyable_v<UpdateVelocityKernelArgs>);

}  // namespace apx::compute
