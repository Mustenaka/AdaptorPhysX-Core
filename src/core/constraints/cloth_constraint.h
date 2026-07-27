#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/particles.h"

namespace apx {

using ClothDistanceConstraintId = std::uint32_t;

// Keep UINT32_MAX reserved for APX_NO_SUPPORTING_CLOTH_CONSTRAINT. With at
// most UINT32_MAX-1 entries every materialized cloth constraint ID is smaller
// than the sentinel.
inline constexpr std::size_t kMaxClothDistanceConstraintCount =
    static_cast<std::size_t>(std::numeric_limits<ClothDistanceConstraintId>::max()) - 1U;

enum class ClothDirection : std::uint32_t {
  kWarp = 0,
  kWeft = 1,
  kShear = 2,
};

struct ClothDistanceConstraintDesc final {
  ParticleId particleA = 0;
  ParticleId particleB = 0;
  float restLength = 0.0F;
  float compliance = 0.0F;
  float breakThreshold = 0.0F;
  ClothDirection direction = ClothDirection::kWarp;
};

class World;

class ClothDistanceConstraintSet final {
 public:
  [[nodiscard]] std::size_t size() const noexcept { return particleAIds_.size(); }
  [[nodiscard]] bool empty() const noexcept { return particleAIds_.empty(); }
  [[nodiscard]] const std::vector<ParticleId>& particleAIds() const noexcept {
    return particleAIds_;
  }
  [[nodiscard]] const std::vector<ParticleId>& particleBIds() const noexcept {
    return particleBIds_;
  }
  [[nodiscard]] const std::vector<float>& restLengths() const noexcept { return restLengths_; }
  [[nodiscard]] const std::vector<float>& restLengthSquared() const noexcept {
    return restLengthSquared_;
  }
  [[nodiscard]] const std::vector<float>& compliances() const noexcept { return compliances_; }
  [[nodiscard]] const std::vector<float>& breakThresholds() const noexcept {
    return breakThresholds_;
  }
  [[nodiscard]] const std::vector<float>& breakLengthSquared() const noexcept {
    return breakLengthSquared_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& directions() const noexcept {
    return directions_;
  }
  [[nodiscard]] const std::vector<float>& lambdas() const noexcept { return lambdas_; }
  [[nodiscard]] const std::vector<std::uint32_t>& activeFlags() const noexcept {
    return activeFlags_;
  }

 private:
  friend class World;

  [[nodiscard]] bool canAppend(std::size_t count) const noexcept;
  void appendValidated(const ClothDistanceConstraintDesc* constraints, std::size_t count);
  void resetLambdas() noexcept;

  std::vector<ParticleId> particleAIds_;
  std::vector<ParticleId> particleBIds_;
  std::vector<float> restLengths_;
  std::vector<float> restLengthSquared_;
  std::vector<float> compliances_;
  std::vector<float> breakThresholds_;
  std::vector<float> breakLengthSquared_;
  std::vector<std::uint32_t> directions_;
  std::vector<float> lambdas_;
  std::vector<std::uint32_t> activeFlags_;
};

}  // namespace apx
