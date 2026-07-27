#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/particles.h"

namespace apx {

using ConstraintId = std::uint32_t;
using ConstraintColorGroup = std::vector<ConstraintId>;

// Engine-neutral stable-greedy coloring. Callers provide each constraint's
// participants in stable ID order. The builder never consults active state, so
// topology state changes cannot reorder an existing schedule.
class ConstraintSchedule final {
 public:
  [[nodiscard]] std::size_t colorCount() const noexcept { return colorGroups_.size(); }
  [[nodiscard]] const std::vector<ConstraintColorGroup>& colorGroups() const noexcept {
    return colorGroups_;
  }

  // Deterministic stable-greedy rebuild used by World construction and the
  // synchronized runtime-cut topology boundary.
  void rebuild(const std::vector<std::vector<ParticleId>>& participants, std::size_t particleCount);

 private:
  std::vector<ConstraintColorGroup> colorGroups_;
};

using DistanceConstraintColorGroup = ConstraintColorGroup;
using DistanceConstraintSchedule = ConstraintSchedule;
using ClothDistanceConstraintSchedule = ConstraintSchedule;
using BendConstraintSchedule = ConstraintSchedule;

}  // namespace apx
