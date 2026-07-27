#include "core/constraints/constraint_graph.h"

#include <stdexcept>
#include <utility>
#include <vector>

namespace apx {

void ConstraintSchedule::rebuild(const std::vector<std::vector<ParticleId>>& participants,
                                 std::size_t particleCount) {
  std::vector<ConstraintColorGroup> nextColorGroups;
  std::vector<std::vector<std::size_t>> colorsUsedByParticle(particleCount);
  std::vector<std::size_t> blockedColorGeneration;

  for (std::size_t constraintIndex = 0; constraintIndex < participants.size(); ++constraintIndex) {
    const std::size_t generation = constraintIndex + 1;

    for (const ParticleId particleId : participants[constraintIndex]) {
      const std::size_t particle = static_cast<std::size_t>(particleId);
      if (particle >= particleCount) {
        throw std::invalid_argument("constraint participant is outside the particle table");
      }
      for (const std::size_t color : colorsUsedByParticle[particle]) {
        blockedColorGeneration[color] = generation;
      }
    }

    std::size_t color = 0;
    while (color < blockedColorGeneration.size() && blockedColorGeneration[color] == generation) {
      ++color;
    }

    if (color == blockedColorGeneration.size()) {
      blockedColorGeneration.push_back(0);
      nextColorGroups.emplace_back();
    }

    for (const ParticleId particleId : participants[constraintIndex]) {
      colorsUsedByParticle[static_cast<std::size_t>(particleId)].push_back(color);
    }
    nextColorGroups[color].push_back(static_cast<ConstraintId>(constraintIndex));
  }

  colorGroups_ = std::move(nextColorGroups);
}

}  // namespace apx
