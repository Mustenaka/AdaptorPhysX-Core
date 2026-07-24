#pragma once

#include <cstddef>
#include <cstdint>

#include "core/math_types.h"
#include "core/particles.h"

namespace apx {

struct WorldConfig final {
  float fixedTimeStep = 1.0F / 120.0F;
  std::uint32_t solverIterations = 8;
  Vec3 gravity{0.0F, -9.81F, 0.0F};
  std::size_t initialParticleCapacity = 0;
};

enum class WorldResult : std::uint8_t {
  kSuccess = 0,
  kInvalidArgument,
  kCapacityExceeded,
};

[[nodiscard]] bool isValidWorldConfig(const WorldConfig& config) noexcept;

class World final {
 public:
  explicit World(WorldConfig config = {});
  ~World() = default;

  World(const World&) = delete;
  World& operator=(const World&) = delete;
  World(World&&) noexcept = default;
  World& operator=(World&&) noexcept = default;

  [[nodiscard]] const WorldConfig& config() const noexcept { return config_; }
  [[nodiscard]] const ParticleSoA& particles() const noexcept { return particles_; }

  // Appends a validated batch in caller order and returns its first stable ID.
  // A zero-length batch is a valid no-op and may use a null particles pointer.
  [[nodiscard]] WorldResult addParticles(const ParticleDesc* particles, std::size_t count,
                                         ParticleId* outFirstParticleId);

 private:
  WorldConfig config_;
  ParticleSoA particles_;
};

}  // namespace apx
