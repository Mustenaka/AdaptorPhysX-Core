#include "core/collision/spatial_hash.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace apx {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

[[nodiscard]] std::uint64_t appendHashWord(std::uint64_t hash, std::int32_t value) noexcept {
  hash ^= static_cast<std::uint32_t>(value);
  return hash * kFnvPrime;
}

[[nodiscard]] bool convertCoordinate(float scaled, std::int32_t* outCoordinate) noexcept {
  if (!std::isfinite(scaled) || outCoordinate == nullptr) {
    return false;
  }
  const float floored = std::floor(scaled);
  constexpr double kMinimum = static_cast<double>(std::numeric_limits<std::int32_t>::min());
  constexpr double kMaximum = static_cast<double>(std::numeric_limits<std::int32_t>::max());
  const double widened = static_cast<double>(floored);
  if (widened < kMinimum || widened > kMaximum) {
    return false;
  }
  *outCoordinate = static_cast<std::int32_t>(floored);
  return true;
}

[[nodiscard]] bool addOffset(std::int32_t value, std::int32_t offset,
                             std::int32_t* outValue) noexcept {
  const std::int64_t widened = static_cast<std::int64_t>(value) + offset;
  if (widened < std::numeric_limits<std::int32_t>::min() ||
      widened > std::numeric_limits<std::int32_t>::max()) {
    return false;
  }
  *outValue = static_cast<std::int32_t>(widened);
  return true;
}

}  // namespace

std::uint64_t spatialCellHash(std::int32_t x, std::int32_t y, std::int32_t z) noexcept {
  std::uint64_t hash = kFnvOffsetBasis;
  hash = appendHashWord(hash, x);
  hash = appendHashWord(hash, y);
  return appendHashWord(hash, z);
}

bool positionToSpatialCell(Vec3 position, float inverseCellWidth,
                           SpatialHashValue* outCell) noexcept {
  if (outCell == nullptr || !isFinite(position) || !std::isfinite(inverseCellWidth) ||
      inverseCellWidth <= 0.0F) {
    return false;
  }

  SpatialHashValue cell{};
  if (!convertCoordinate(position.x * inverseCellWidth, &cell.x) ||
      !convertCoordinate(position.y * inverseCellWidth, &cell.y) ||
      !convertCoordinate(position.z * inverseCellWidth, &cell.z)) {
    return false;
  }
  *outCell = cell;
  return true;
}

bool offsetSpatialCell(const SpatialHashValue& source, std::int32_t deltaX, std::int32_t deltaY,
                       std::int32_t deltaZ, SpatialHashValue* outCell) noexcept {
  if (outCell == nullptr) {
    return false;
  }
  SpatialHashValue cell{};
  if (!addOffset(source.x, deltaX, &cell.x) || !addOffset(source.y, deltaY, &cell.y) ||
      !addOffset(source.z, deltaZ, &cell.z)) {
    return false;
  }
  cell.objectId = source.objectId;
  *outCell = cell;
  return true;
}

void sortSpatialHashEntries(SpatialHashEntry* entries, std::size_t count) noexcept {
  if (entries == nullptr || count == 0) {
    return;
  }
  std::sort(entries, entries + count,
            [](const SpatialHashEntry& left, const SpatialHashEntry& right) {
              if (left.key != right.key) {
                return left.key < right.key;
              }
              return left.value.objectId < right.value.objectId;
            });
}

}  // namespace apx
