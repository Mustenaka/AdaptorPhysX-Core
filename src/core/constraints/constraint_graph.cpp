#include "core/constraints/constraint_graph.h"

#include <utility>
#include <vector>

namespace apx {

void DistanceConstraintSchedule::rebuild(const DistanceConstraintSet& constraints,
                                         std::size_t particleCount) {
  std::vector<DistanceConstraintColorGroup> nextColorGroups;
  std::vector<std::vector<std::size_t>> colorsUsedByParticle(particleCount);
  std::vector<std::size_t> blockedColorGeneration;

  for (std::size_t constraintIndex = 0; constraintIndex < constraints.size(); ++constraintIndex) {
    const std::size_t particleA =
        static_cast<std::size_t>(constraints.particleAIds()[constraintIndex]);
    const std::size_t particleB =
        static_cast<std::size_t>(constraints.particleBIds()[constraintIndex]);
    const std::size_t generation = constraintIndex + 1;

    for (const std::size_t color : colorsUsedByParticle[particleA]) {
      blockedColorGeneration[color] = generation;
    }
    for (const std::size_t color : colorsUsedByParticle[particleB]) {
      blockedColorGeneration[color] = generation;
    }

    std::size_t color = 0;
    while (color < blockedColorGeneration.size() && blockedColorGeneration[color] == generation) {
      ++color;
    }

    if (color == blockedColorGeneration.size()) {
      blockedColorGeneration.push_back(0);
      nextColorGroups.emplace_back();
    }

    colorsUsedByParticle[particleA].push_back(color);
    colorsUsedByParticle[particleB].push_back(color);
    nextColorGroups[color].push_back(static_cast<DistanceConstraintId>(constraintIndex));
  }

  colorGroups_ = std::move(nextColorGroups);
}

}  // namespace apx
