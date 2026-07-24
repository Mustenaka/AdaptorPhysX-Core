#pragma once

#include <cstdint>
#include <type_traits>

#include "core/math_types.h"

namespace apx {

using ColliderProxyId = std::uint32_t;

enum class ColliderProxyType : std::uint32_t {
  kSphere = 0,
  kCapsule = 1,
  kPlane = 2,
};

// Canonical engine-neutral proxy layout. Proxy IDs are stable input-array
// indices. Sphere uses data0=(center.xyz, radius), capsule uses
// data0=(pointA.xyz, radius) and data1=(pointB.xyz, 0), and plane uses
// data0=(unitNormal.xyz, offset). A plane keeps particle centers on
// dot(normal, position)-offset >= particleRadius: the normal points toward the
// free half-space and the solid occupies the opposite half-space.
struct ColliderProxy final {
  ColliderProxyType type = ColliderProxyType::kSphere;
  std::uint32_t reserved[3]{};
  Vec4 data0{};
  Vec4 data1{};
};

// Validates every finite input field and produces the canonical representation.
// Plane normalization also divides offset so the represented plane is unchanged.
[[nodiscard]] bool canonicalizeColliderProxy(const ColliderProxy& source,
                                             ColliderProxy* outCanonical) noexcept;

static_assert(sizeof(ColliderProxyType) == sizeof(std::uint32_t));
static_assert(sizeof(ColliderProxy) == 48);
static_assert(std::is_trivially_copyable_v<ColliderProxy>);

}  // namespace apx
