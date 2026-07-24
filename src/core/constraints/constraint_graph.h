#pragma once

#include <cstddef>
#include <vector>

#include "core/constraints/distance_constraint.h"

namespace apx {

using DistanceConstraintColorGroup = std::vector<DistanceConstraintId>;

// Stable greedy coloring of the distance-constraint graph. Constraints are
// visited by insertion ID, assigned the smallest available color, and kept in
// ascending ID order inside each color group.
class DistanceConstraintSchedule final {
 public:
  [[nodiscard]] std::size_t colorCount() const noexcept { return colorGroups_.size(); }
  [[nodiscard]] const std::vector<DistanceConstraintColorGroup>& colorGroups() const noexcept {
    return colorGroups_;
  }

 private:
  friend class World;

  void rebuild(const DistanceConstraintSet& constraints, std::size_t particleCount);

  std::vector<DistanceConstraintColorGroup> colorGroups_;
};

}  // namespace apx
