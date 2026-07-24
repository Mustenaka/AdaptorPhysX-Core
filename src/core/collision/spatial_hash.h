#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/math_types.h"

namespace apx {

// Coordinates are retained beside the hash so FNV collisions are always
// rejected by exact cell comparison. objectId is the stable particle ID.
struct SpatialHashValue final {
  std::int32_t x = 0;
  std::int32_t y = 0;
  std::int32_t z = 0;
  std::uint32_t objectId = 0;
};

struct SpatialHashEntry final {
  std::uint64_t key = 0;
  SpatialHashValue value{};
};

[[nodiscard]] std::uint64_t spatialCellHash(std::int32_t x, std::int32_t y,
                                            std::int32_t z) noexcept;

// Uses floor rather than truncation so negative coordinates map symmetrically.
// False reports a non-finite product or a coordinate outside int32 range.
[[nodiscard]] bool positionToSpatialCell(Vec3 position, float inverseCellWidth,
                                         SpatialHashValue* outCell) noexcept;

[[nodiscard]] bool offsetSpatialCell(const SpatialHashValue& source, std::int32_t deltaX,
                                     std::int32_t deltaY, std::int32_t deltaZ,
                                     SpatialHashValue* outCell) noexcept;

// Matches stable key sorting of ascending, unique object IDs while using a
// total order that does not allocate in the CPU collision hot path.
void sortSpatialHashEntries(SpatialHashEntry* entries, std::size_t count) noexcept;

static_assert(sizeof(SpatialHashValue) == 16);
static_assert(sizeof(SpatialHashEntry) == 24);
static_assert(std::is_trivially_copyable_v<SpatialHashValue>);
static_assert(std::is_trivially_copyable_v<SpatialHashEntry>);

}  // namespace apx
