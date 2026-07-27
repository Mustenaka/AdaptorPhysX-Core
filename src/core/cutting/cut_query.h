#pragma once

#include <cstdint>
#include <vector>

#include "core/constraints/cloth_constraint.h"
#include "core/math_types.h"
#include "core/particles.h"

namespace apx {

struct CutQuery final {
  Vec3 start{};
  Vec3 end{};
  Vec3 sideNormal{};
  float radius = 0.0F;
};

struct CutResult final {
  std::uint32_t cutId = 0;
  std::uint32_t cutConstraintCount = 0;
  std::uint32_t splitParticleCount = 0;
  ParticleId firstSplitParticleId = UINT32_MAX;
};

struct CutDetails final {
  std::vector<ClothDistanceConstraintId> deactivatedConstraintIds;
  std::vector<ParticleId> affectedParticleIds;
  std::vector<ParticleId> activatedParticleIds;
};

enum class CutApplyResult : std::uint8_t {
  kSuccess = 0,
  kInvalidArgument,
  kCapacityExceeded,
  kNumericalFailure,
};

// Mutable, engine-neutral topology snapshot used by both the CPU World and the
// CUDA pipeline's explicit host synchronization boundary. All vectors are
// replaced atomically by the caller only after applyCutQuery succeeds.
struct RuntimeCutState final {
  std::vector<Vec3> positions;
  std::vector<Vec3> previousPositions;
  std::vector<Vec3> velocities;
  std::vector<float> inverseMasses;
  std::vector<std::uint32_t> particleActiveFlags;

  std::vector<ParticleId> clothParticleAIds;
  std::vector<ParticleId> clothParticleBIds;
  std::vector<std::uint32_t> clothActiveFlags;

  std::vector<ParticleId> bendOppositeAIds;
  std::vector<ParticleId> bendOppositeBIds;
  std::vector<ParticleId> bendEdgeAIds;
  std::vector<ParticleId> bendEdgeBIds;

  std::vector<ParticleId> renderParticleAIds;
  std::vector<ParticleId> renderParticleBIds;
  std::vector<ParticleId> renderParticleCIds;

  std::vector<std::uint32_t> splitFlags;
  std::uint32_t initialParticleCount = 0;
  std::uint32_t maximumParticleCount = 0;
};

[[nodiscard]] bool canonicalizeCutQuery(const CutQuery& query, CutQuery* outCanonical) noexcept;

// Applies one query in stable constraint/source-particle order. The input state
// is mutated only on success; invalid input and capacity failure preserve it.
[[nodiscard]] CutApplyResult applyCutQuery(const CutQuery& query, std::uint32_t cutId,
                                           RuntimeCutState* state, CutResult* outResult,
                                           CutDetails* outDetails = nullptr);

}  // namespace apx
