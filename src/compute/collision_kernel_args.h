#pragma once

#include <cstdint>
#include <type_traits>

#include "compute/backend.h"

namespace apx::compute {

// BuildSpatialHash writes one ascending-particle-ID input record, then the CUDA
// backend performs a stable 64-bit key sort into the output buffers.
struct BuildSpatialHashKernelArgs final {
  Buffer positions{};
  Buffer unsortedKeys{};
  Buffer unsortedValues{};
  Buffer sortedKeys{};
  Buffer sortedValues{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  float inverseCellWidth = 0.0F;
};

// One thread owns one output particle. positionsIn is immutable for the whole
// Jacobi pass; fixed particles are copied bit-exactly to positionsOut.
struct SolveCollisionsKernelArgs final {
  Buffer positionsIn{};
  Buffer positionsOut{};
  Buffer inverseMasses{};
  Buffer sortedKeys{};
  Buffer sortedValues{};
  Buffer colliderProxies{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  std::uint32_t proxyCount = 0;
  float particleRadius = 0.0F;
  float inverseCellWidth = 0.0F;
  Buffer excludedClothPairKeys{};
  Buffer excludedClothConstraintIds{};
  Buffer clothActiveFlags{};
  std::uint32_t excludedClothPairCount = 0;
};

struct CountCollisionContactsKernelArgs final {
  Buffer positions{};
  Buffer sortedKeys{};
  Buffer sortedValues{};
  Buffer colliderProxies{};
  Buffer pairCounts{};
  Buffer proxyCounts{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  std::uint32_t proxyCount = 0;
  float particleRadius = 0.0F;
  float inverseCellWidth = 0.0F;
  Buffer excludedClothPairKeys{};
  Buffer excludedClothConstraintIds{};
  Buffer clothActiveFlags{};
  std::uint32_t excludedClothPairCount = 0;
};

struct WriteCollisionContactsKernelArgs final {
  Buffer positions{};
  Buffer sortedKeys{};
  Buffer sortedValues{};
  Buffer colliderProxies{};
  Buffer pairCounts{};
  Buffer proxyCounts{};
  Buffer pairOffsets{};
  Buffer proxyOffsets{};
  Buffer pairIds{};
  Buffer proxyIds{};
  Buffer numericalStatus{};
  std::uint32_t particleCount = 0;
  std::uint32_t proxyCount = 0;
  std::uint32_t totalPairCount = 0;
  std::uint32_t totalProxyCount = 0;
  float particleRadius = 0.0F;
  float inverseCellWidth = 0.0F;
  Buffer excludedClothPairKeys{};
  Buffer excludedClothConstraintIds{};
  Buffer clothActiveFlags{};
  std::uint32_t excludedClothPairCount = 0;
};

static_assert(std::is_trivially_copyable_v<BuildSpatialHashKernelArgs>);
static_assert(std::is_trivially_copyable_v<SolveCollisionsKernelArgs>);
static_assert(std::is_trivially_copyable_v<CountCollisionContactsKernelArgs>);
static_assert(std::is_trivially_copyable_v<WriteCollisionContactsKernelArgs>);

}  // namespace apx::compute
