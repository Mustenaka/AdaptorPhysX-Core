#pragma once

#include <cstddef>
#include <cstdint>

#include "core/constraints/distance_constraint.h"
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
  kNumericalFailure,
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
  [[nodiscard]] const DistanceConstraintSet& distanceConstraints() const noexcept {
    return distanceConstraints_;
  }
  [[nodiscard]] bool isNumericallyValid() const noexcept { return isNumericallyValid_; }

  // Appends a validated batch in caller order and returns its first stable ID.
  // A zero-length batch is a valid no-op and may use a null particles pointer.
  [[nodiscard]] WorldResult addParticles(const ParticleDesc* particles, std::size_t count,
                                         ParticleId* outFirstParticleId);

  // Appends a validated batch in caller order and returns its first stable ID.
  // Both particle IDs must already exist and refer to different particles.
  [[nodiscard]] WorldResult addDistanceConstraints(const DistanceConstraintDesc* constraints,
                                                   std::size_t count,
                                                   DistanceConstraintId* outFirstConstraintId);

  // Starts a substep. XPBD lambda remains persistent across calls to the
  // iteration method below, but must be reset once before the first iteration.
  void beginDistanceConstraintSubstep() noexcept;

  // Runs exactly one stable insertion-order CPU reference solver iteration.
  // A numerical failure poisons the World: earlier constraints in that
  // iteration may already have been applied, every later solve returns
  // kNumericalFailure, and recovery requires destroying and recreating it.
  [[nodiscard]] WorldResult solveDistanceConstraintsCpu(float deltaTime) noexcept;

 private:
  WorldConfig config_;
  ParticleSoA particles_;
  DistanceConstraintSet distanceConstraints_;
  bool isNumericallyValid_ = true;
};

}  // namespace apx
