#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/collision/collider_proxy.h"
#include "core/collision/collision_diagnostics.h"
#include "core/collision/self_collision_filter.h"
#include "core/collision/spatial_hash.h"
#include "core/constraints/bend_constraint.h"
#include "core/constraints/cloth_constraint.h"
#include "core/constraints/constraint_graph.h"
#include "core/constraints/distance_constraint.h"
#include "core/cutting/cut_query.h"
#include "core/cutting/dual_grid_mapping.h"
#include "core/interaction/kinematic_target.h"
#include "core/math_types.h"
#include "core/particles.h"

namespace apx {

struct WorldConfig final {
  float fixedTimeStep = 1.0F / 120.0F;
  std::uint32_t solverIterations = 8;
  Vec3 gravity{0.0F, -9.81F, 0.0F};
  std::size_t initialParticleCapacity = 0;
  // A zero radius disables all Phase 0 collision work.
  float particleRadius = 0.0F;
  // Zero preserves the legacy building-only growth path and provides no
  // runtime split slots. Non-zero fixes the sealed particle slot pool.
  std::size_t maximumParticleCapacity = 0;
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
  [[nodiscard]] const DistanceConstraintSchedule& distanceConstraintSchedule() const noexcept {
    return distanceConstraintSchedule_;
  }
  [[nodiscard]] const ClothDistanceConstraintSet& clothDistanceConstraints() const noexcept {
    return clothDistanceConstraints_;
  }
  [[nodiscard]] const ClothDistanceConstraintSchedule& clothDistanceConstraintSchedule()
      const noexcept {
    return clothDistanceConstraintSchedule_;
  }
  [[nodiscard]] const BendConstraintSet& bendConstraints() const noexcept {
    return bendConstraints_;
  }
  [[nodiscard]] const BendConstraintSchedule& bendConstraintSchedule() const noexcept {
    return bendConstraintSchedule_;
  }
  [[nodiscard]] const std::vector<ColliderProxy>& colliderProxies() const noexcept {
    return colliderProxies_;
  }
  [[nodiscard]] const SelfCollisionFilter& selfCollisionFilter() const noexcept {
    return selfCollisionFilter_;
  }
  [[nodiscard]] const RenderVertexBindingSet& renderVertexBindings() const noexcept {
    return renderVertexBindings_;
  }
  [[nodiscard]] const std::vector<Vec3>& renderVertexPositions() const noexcept {
    return renderVertexPositions_;
  }
  [[nodiscard]] const RenderTriangleSet& renderTriangles() const noexcept {
    return renderTriangles_;
  }
  [[nodiscard]] const std::vector<Vec3>& renderVertexNormals() const noexcept {
    return renderVertexNormals_;
  }
  [[nodiscard]] const CutDetails& lastCutDetails() const noexcept { return lastCutDetails_; }
  [[nodiscard]] const std::vector<Vec3>& kinematicTargetPositions() const noexcept {
    return kinematicTargetPositions_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& kinematicTargetActiveFlags() const noexcept {
    return kinematicTargetActiveFlags_;
  }
  [[nodiscard]] float collisionInverseCellWidth() const noexcept {
    return collisionInverseCellWidth_;
  }
  [[nodiscard]] float accumulatedTime() const noexcept { return accumulatedTime_; }
  [[nodiscard]] std::uint64_t completedSubstepCount() const noexcept {
    return completedSubstepCount_;
  }
  // False is terminal: destroy and recreate the World before further use.
  [[nodiscard]] bool isNumericallyValid() const noexcept { return numericallyValid_; }

  // Appends a validated batch in caller order and returns its first stable ID.
  // A zero-length batch is a valid no-op and may use a null particles pointer.
  [[nodiscard]] WorldResult addParticles(const ParticleDesc* particles, std::size_t count,
                                         ParticleId* outFirstParticleId);

  // Appends a validated batch in caller order and returns its first stable ID.
  // Both particle IDs must already exist and refer to different particles.
  [[nodiscard]] WorldResult addDistanceConstraints(const DistanceConstraintDesc* constraints,
                                                   std::size_t count,
                                                   DistanceConstraintId* outFirstConstraintId);
  [[nodiscard]] WorldResult addClothDistanceConstraints(
      const ClothDistanceConstraintDesc* constraints, std::size_t count,
      ClothDistanceConstraintId* outFirstConstraintId);
  [[nodiscard]] WorldResult addBendConstraints(const BendConstraintDesc* constraints,
                                               std::size_t count,
                                               BendConstraintId* outFirstConstraintId);
  [[nodiscard]] WorldResult setRenderVertexBindings(const RenderVertexBindingDesc* bindings,
                                                    std::size_t count);
  [[nodiscard]] WorldResult bindRenderVertices(const Vec3* renderRestPositions,
                                               std::size_t renderVertexCount,
                                               const ParticleId* simulationTriangleParticleIds,
                                               std::size_t simulationTriangleCount);
  [[nodiscard]] WorldResult setRenderTriangles(const RenderVertexId* triangleVertexIds,
                                               std::size_t triangleCount);
  [[nodiscard]] WorldResult cut(const CutQuery& query, CutResult* outResult);
  [[nodiscard]] WorldResult setKinematicTargets(const KinematicTarget* targets, std::size_t count);
  [[nodiscard]] std::vector<ClothDistanceConstraintId> brokenClothDistanceConstraintIds() const;

  // Replaces the complete proxy table after validating the complete input
  // batch. Proxy IDs are the stable indices in caller order.
  [[nodiscard]] WorldResult setColliderProxies(const ColliderProxy* proxies, std::size_t count);

  // Non-hot-path exact contact enumeration used for backend crosschecks.
  [[nodiscard]] WorldResult collectCollisionDiagnostics(CollisionDiagnostics* outDiagnostics) const;

  // Starts a substep. XPBD lambda remains persistent across calls to the
  // iteration method below, but must be reset once before the first iteration.
  void beginDistanceConstraintSubstep() noexcept;

  // Runs exactly one stable color/group-ordered CPU reference solver iteration
  // using WorldConfig.fixedTimeStep.
  [[nodiscard]] WorldResult solveDistanceConstraintsCpu() noexcept;
  [[nodiscard]] WorldResult classifyClothTearsCpu() noexcept;
  [[nodiscard]] WorldResult solveClothDistanceConstraintsCpu() noexcept;
  [[nodiscard]] WorldResult solveBendConstraintsCpu() noexcept;
  [[nodiscard]] WorldResult evaluateRenderVertexBindingsCpu() noexcept;
  [[nodiscard]] WorldResult rebuildRenderVertexNormalsCpu() noexcept;

  // Adds frame time to the accumulator and runs only complete fixed substeps.
  // The optional output is written only on success.
  // A numerical failure poisons the World because earlier stable-order writes
  // may already have committed. A poisoned World rejects all later mutation;
  // callers must destroy and recreate it.
  [[nodiscard]] WorldResult step(float frameDeltaTime,
                                 std::uint32_t* outCompletedSubsteps = nullptr) noexcept;

 private:
  [[nodiscard]] WorldResult poisonNumerically() noexcept;
  [[nodiscard]] WorldResult integrateParticlesCpu() noexcept;
  [[nodiscard]] WorldResult solveDistanceXpbdCpu(ParticleId particleA, ParticleId particleB,
                                                 float restLength, float compliance,
                                                 float* lambda) noexcept;
  [[nodiscard]] WorldResult solveDistanceConstraintCpu(DistanceConstraintId constraintId) noexcept;
  [[nodiscard]] WorldResult solveClothDistanceConstraintCpu(
      ClothDistanceConstraintId constraintId) noexcept;
  [[nodiscard]] WorldResult solveBendConstraintCpu(BendConstraintId constraintId) noexcept;
  [[nodiscard]] WorldResult solveCollisionsCpu() noexcept;
  [[nodiscard]] WorldResult updateVelocitiesCpu() noexcept;
  [[nodiscard]] WorldResult applyKinematicTargetsCpu() noexcept;
  [[nodiscard]] WorldResult runFixedSubstepCpu() noexcept;

  WorldConfig config_;
  ParticleSoA particles_;
  DistanceConstraintSet distanceConstraints_;
  DistanceConstraintSchedule distanceConstraintSchedule_;
  ClothDistanceConstraintSet clothDistanceConstraints_;
  ClothDistanceConstraintSchedule clothDistanceConstraintSchedule_;
  BendConstraintSet bendConstraints_;
  BendConstraintSchedule bendConstraintSchedule_;
  RenderVertexBindingSet renderVertexBindings_;
  std::vector<Vec3> renderVertexPositions_;
  RenderTriangleSet renderTriangles_;
  std::vector<Vec3> renderVertexNormals_;
  std::vector<ColliderProxy> colliderProxies_;
  SelfCollisionFilter selfCollisionFilter_;
  std::vector<Vec3> collisionPositionScratch_;
  std::vector<SpatialHashEntry> collisionSpatialHashEntries_;
  float collisionInverseCellWidth_ = 0.0F;
  float accumulatedTime_ = 0.0F;
  std::uint64_t completedSubstepCount_ = 0;
  std::vector<std::uint32_t> cutSplitFlags_;
  std::vector<Vec3> kinematicTargetPositions_;
  std::vector<std::uint32_t> kinematicTargetActiveFlags_;
  CutDetails lastCutDetails_;
  std::uint32_t cutInitialParticleCount_ = 0;
  std::uint64_t nextCutId_ = 0;
  bool cutTopologySealed_ = false;
  bool numericallyValid_ = true;
};

}  // namespace apx
