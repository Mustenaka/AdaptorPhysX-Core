#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/particles.h"

namespace apx {

using BendConstraintId = std::uint32_t;
constexpr std::uint32_t kNoSupportingClothConstraint = std::numeric_limits<std::uint32_t>::max();

struct BendConstraintDesc final {
  ParticleId oppositeA = 0;
  ParticleId oppositeB = 0;
  ParticleId edgeA = 0;
  ParticleId edgeB = 0;
  std::uint32_t supportingClothConstraint = kNoSupportingClothConstraint;
  float compliance = 0.0F;
};

class World;

class BendConstraintSet final {
 public:
  [[nodiscard]] std::size_t size() const noexcept { return oppositeAIds_.size(); }
  [[nodiscard]] bool empty() const noexcept { return oppositeAIds_.empty(); }
  [[nodiscard]] const std::vector<ParticleId>& oppositeAIds() const noexcept {
    return oppositeAIds_;
  }
  [[nodiscard]] const std::vector<ParticleId>& oppositeBIds() const noexcept {
    return oppositeBIds_;
  }
  [[nodiscard]] const std::vector<ParticleId>& edgeAIds() const noexcept { return edgeAIds_; }
  [[nodiscard]] const std::vector<ParticleId>& edgeBIds() const noexcept { return edgeBIds_; }
  [[nodiscard]] const std::vector<std::uint32_t>& supportingClothConstraintIds() const noexcept {
    return supportingClothConstraintIds_;
  }
  [[nodiscard]] const std::vector<float>& k0() const noexcept { return k0_; }
  [[nodiscard]] const std::vector<float>& k1() const noexcept { return k1_; }
  [[nodiscard]] const std::vector<float>& k2() const noexcept { return k2_; }
  [[nodiscard]] const std::vector<float>& k3() const noexcept { return k3_; }
  [[nodiscard]] const std::vector<float>& qScales() const noexcept { return qScales_; }
  [[nodiscard]] const std::vector<float>& restEnergies() const noexcept { return restEnergies_; }
  [[nodiscard]] const std::vector<std::uint32_t>& restGeometryValidFlags() const noexcept {
    return restGeometryValidFlags_;
  }
  [[nodiscard]] const std::vector<float>& compliances() const noexcept { return compliances_; }
  [[nodiscard]] const std::vector<float>& lambdas() const noexcept { return lambdas_; }

 private:
  friend class World;

  [[nodiscard]] bool canAppend(std::size_t count) const noexcept;
  void resetLambdas() noexcept;

  std::vector<ParticleId> oppositeAIds_;
  std::vector<ParticleId> oppositeBIds_;
  std::vector<ParticleId> edgeAIds_;
  std::vector<ParticleId> edgeBIds_;
  std::vector<std::uint32_t> supportingClothConstraintIds_;
  std::vector<float> k0_;
  std::vector<float> k1_;
  std::vector<float> k2_;
  std::vector<float> k3_;
  std::vector<float> qScales_;
  std::vector<float> restEnergies_;
  std::vector<std::uint32_t> restGeometryValidFlags_;
  std::vector<float> compliances_;
  std::vector<float> lambdas_;
};

}  // namespace apx
