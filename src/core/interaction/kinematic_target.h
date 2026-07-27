#pragma once

#include <cstdint>

#include "core/math_types.h"
#include "core/particles.h"

namespace apx {

// Runtime interaction state. This is not topology: callers may update or
// release an existing active particle after the world is sealed.
struct KinematicTarget final {
  ParticleId particleId = 0;
  std::uint32_t active = 0;
  Vec3 position{};
};

}  // namespace apx
