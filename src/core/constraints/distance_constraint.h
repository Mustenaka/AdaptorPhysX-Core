#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/particles.h"

namespace apx {

using DistanceConstraintId = std::uint32_t;

struct DistanceConstraintDesc final {
  ParticleId particleA = 0;
  ParticleId particleB = 0;
  float restLength = 0.0F;
  float compliance = 0.0F;
};

class World;

// Distance constraints use stable insertion-order SoA storage. Lambda is
// persistent across solver iterations and reset explicitly at each substep.
class DistanceConstraintSet final {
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
  [[nodiscard]] const std::vector<float>& compliances() const noexcept { return compliances_; }
  [[nodiscard]] const std::vector<float>& lambdas() const noexcept { return lambdas_; }

 private:
  friend class World;

  [[nodiscard]] bool canAppend(std::size_t count) const noexcept {
    if (count >
        static_cast<std::size_t>(std::numeric_limits<DistanceConstraintId>::max()) - size()) {
      return false;
    }

    return count <= particleAIds_.max_size() - size() &&
           count <= particleBIds_.max_size() - size() &&
           count <= restLengths_.max_size() - size() && count <= compliances_.max_size() - size() &&
           count <= lambdas_.max_size() - size();
  }

  void appendValidated(const DistanceConstraintDesc* constraints, std::size_t count);
  void resetLambdas() noexcept;

  std::vector<ParticleId> particleAIds_;
  std::vector<ParticleId> particleBIds_;
  std::vector<float> restLengths_;
  std::vector<float> compliances_;
  std::vector<float> lambdas_;
};

}  // namespace apx
