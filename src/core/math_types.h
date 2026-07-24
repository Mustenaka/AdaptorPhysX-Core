#pragma once

#include <cmath>

namespace apx {

struct Vec3 final {
  float x = 0.0F;
  float y = 0.0F;
  float z = 0.0F;
};

struct Vec4 final {
  float x = 0.0F;
  float y = 0.0F;
  float z = 0.0F;
  float w = 0.0F;
};

[[nodiscard]] inline bool isFinite(const Vec3& value) noexcept {
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

[[nodiscard]] inline bool isFinite(const Vec4& value) noexcept {
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
         std::isfinite(value.w);
}

}  // namespace apx
