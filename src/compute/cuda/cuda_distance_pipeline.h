#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "compute/backend.h"
#include "core/collision/collider_proxy.h"
#include "core/collision/collision_diagnostics.h"
#include "core/cutting/cut_query.h"
#include "core/interaction/kinematic_target.h"
#include "core/math_types.h"

namespace apx {
class World;
}

namespace apx::compute {

struct DistancePipelineSnapshot final {
  std::vector<Vec3> positions;
  std::vector<Vec3> previousPositions;
  std::vector<Vec3> velocities;
  std::vector<float> inverseMasses;
  std::vector<std::uint32_t> particleActiveFlags;
  std::vector<float> lambdas;
  std::vector<std::uint32_t> particleAIds;
  std::vector<std::uint32_t> particleBIds;
  std::vector<std::uint32_t> constraintOrder;
  std::vector<float> clothLambdas;
  std::vector<std::uint32_t> clothParticleAIds;
  std::vector<std::uint32_t> clothParticleBIds;
  std::vector<float> clothRestLengths;
  std::vector<float> clothRestLengthSquared;
  std::vector<float> clothCompliances;
  std::vector<float> clothBreakThresholds;
  std::vector<float> clothBreakLengthSquared;
  std::vector<std::uint32_t> clothDirections;
  std::vector<std::uint32_t> clothActiveFlags;
  std::vector<std::uint32_t> clothConstraintOrder;
  std::vector<float> bendLambdas;
  std::vector<std::uint32_t> bendOppositeAIds;
  std::vector<std::uint32_t> bendOppositeBIds;
  std::vector<std::uint32_t> bendEdgeAIds;
  std::vector<std::uint32_t> bendEdgeBIds;
  std::vector<std::uint32_t> bendSupportingClothConstraintIds;
  std::vector<float> bendK0;
  std::vector<float> bendK1;
  std::vector<float> bendK2;
  std::vector<float> bendK3;
  std::vector<float> bendQScales;
  std::vector<float> bendRestEnergies;
  std::vector<std::uint32_t> bendRestGeometryValidFlags;
  std::vector<float> bendCompliances;
  std::vector<std::uint32_t> bendConstraintOrder;
  std::vector<std::uint32_t> renderParticleAIds;
  std::vector<std::uint32_t> renderParticleBIds;
  std::vector<std::uint32_t> renderParticleCIds;
  std::vector<float> renderWeightsA;
  std::vector<float> renderWeightsB;
  std::vector<float> renderWeightsC;
  std::vector<Vec3> renderPositions;
  std::vector<std::uint32_t> renderTriangleVertexIds;
  std::vector<std::uint32_t> renderVertexTriangleOffsets;
  std::vector<std::uint32_t> renderVertexTriangleIds;
  std::vector<Vec3> renderNormals;
};

// Owns a GPU-resident copy of the Phase 0 particle and distance-constraint
// state. Frame stepping only enqueues backend dispatches; download() is the
// explicit host-visible synchronization/readback boundary.
class CudaDistancePipeline final {
 public:
  static Result create(const World& source,
                       std::unique_ptr<CudaDistancePipeline>* outPipeline) noexcept;

  ~CudaDistancePipeline();

  CudaDistancePipeline(const CudaDistancePipeline&) = delete;
  CudaDistancePipeline& operator=(const CudaDistancePipeline&) = delete;
  CudaDistancePipeline(CudaDistancePipeline&&) = delete;
  CudaDistancePipeline& operator=(CudaDistancePipeline&&) = delete;

  [[nodiscard]] Result step(float frameDeltaTime,
                            std::uint32_t* outCompletedSubsteps = nullptr) noexcept;
  [[nodiscard]] Result sync() noexcept;
  [[nodiscard]] Result download(DistancePipelineSnapshot* outSnapshot) noexcept;
  [[nodiscard]] Result downloadClothActiveFlags(
      std::vector<std::uint32_t>* outActiveFlags) noexcept;
  [[nodiscard]] Result downloadRenderPositions(std::vector<Vec3>* outPositions) noexcept;
  [[nodiscard]] Result downloadRenderNormals(std::vector<Vec3>* outNormals) noexcept;
  [[nodiscard]] Result cut(const CutQuery& query, CutResult* outResult) noexcept;
  [[nodiscard]] Result setKinematicTargets(const KinematicTarget* targets,
                                           std::size_t count) noexcept;
  // Replaces the complete canonical proxy table after synchronizing queued
  // work. Invalid input and allocation failure leave the old table intact.
  [[nodiscard]] Result setColliderProxies(const ColliderProxy* proxies, std::size_t count) noexcept;
  [[nodiscard]] Result collectCollisionDiagnostics(CollisionDiagnostics* outDiagnostics) noexcept;

  [[nodiscard]] std::size_t particleCount() const noexcept;
  [[nodiscard]] std::size_t constraintCount() const noexcept;
  [[nodiscard]] std::size_t clothConstraintCount() const noexcept;
  [[nodiscard]] std::size_t bendConstraintCount() const noexcept;
  [[nodiscard]] std::size_t renderVertexCount() const noexcept;
  [[nodiscard]] RenderOutputBuffers renderOutputBuffers() const noexcept;
  [[nodiscard]] const CutDetails& lastCutDetails() const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& particleActiveFlags() const noexcept;
  [[nodiscard]] BackendStats backendStats() const noexcept;
  [[nodiscard]] float accumulatedTime() const noexcept;
  [[nodiscard]] std::uint64_t completedSubstepCount() const noexcept;
  [[nodiscard]] std::uint64_t enqueuedLambdaClearCount() const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& constraintOrder() const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& colorOffsets() const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& clothConstraintOrder() const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& clothColorOffsets() const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& bendConstraintOrder() const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& bendColorOffsets() const noexcept;

 private:
  class Impl;

  explicit CudaDistancePipeline(std::unique_ptr<Impl> impl) noexcept;

  std::unique_ptr<Impl> impl_;
};

}  // namespace apx::compute
