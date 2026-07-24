#include "core/collision/collider_proxy.h"

#include <cmath>

namespace apx {
namespace {

[[nodiscard]] bool hasZeroReservedFields(const ColliderProxy& proxy) noexcept {
  return proxy.reserved[0] == 0 && proxy.reserved[1] == 0 && proxy.reserved[2] == 0;
}

}  // namespace

bool canonicalizeColliderProxy(const ColliderProxy& source, ColliderProxy* outCanonical) noexcept {
  if (outCanonical == nullptr || !hasZeroReservedFields(source) || !isFinite(source.data0) ||
      !isFinite(source.data1)) {
    return false;
  }

  ColliderProxy canonical{};
  canonical.type = source.type;
  switch (source.type) {
    case ColliderProxyType::kSphere:
      if (source.data0.w < 0.0F) {
        return false;
      }
      canonical.data0 = source.data0;
      break;

    case ColliderProxyType::kCapsule:
      if (source.data0.w < 0.0F) {
        return false;
      }
      canonical.data0 = source.data0;
      canonical.data1 = Vec4{source.data1.x, source.data1.y, source.data1.z, 0.0F};
      break;

    case ColliderProxyType::kPlane: {
      const float lengthSquared = source.data0.x * source.data0.x +
                                  source.data0.y * source.data0.y + source.data0.z * source.data0.z;
      if (!std::isfinite(lengthSquared) || lengthSquared <= 0.0F) {
        return false;
      }
      const float length = std::sqrt(lengthSquared);
      const Vec4 normalized{
          source.data0.x / length,
          source.data0.y / length,
          source.data0.z / length,
          source.data0.w / length,
      };
      if (!isFinite(normalized)) {
        return false;
      }
      canonical.data0 = normalized;
      break;
    }

    default:
      return false;
  }

  *outCanonical = canonical;
  return true;
}

}  // namespace apx
