#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "compute/backend.h"
#include "core/collision/collider_proxy.h"
#include "core/collision/collision_diagnostics.h"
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
  std::vector<float> lambdas;
  std::vector<std::uint32_t> particleAIds;
  std::vector<std::uint32_t> particleBIds;
  std::vector<std::uint32_t> constraintOrder;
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
  // Replaces the complete canonical proxy table after synchronizing queued
  // work. Invalid input and allocation failure leave the old table intact.
  [[nodiscard]] Result setColliderProxies(const ColliderProxy* proxies, std::size_t count) noexcept;
  [[nodiscard]] Result collectCollisionDiagnostics(CollisionDiagnostics* outDiagnostics) noexcept;

  [[nodiscard]] std::size_t particleCount() const noexcept;
  [[nodiscard]] std::size_t constraintCount() const noexcept;
  [[nodiscard]] float accumulatedTime() const noexcept;
  [[nodiscard]] std::uint64_t completedSubstepCount() const noexcept;
  [[nodiscard]] std::uint64_t enqueuedLambdaClearCount() const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& constraintOrder() const noexcept;
  [[nodiscard]] const std::vector<std::uint32_t>& colorOffsets() const noexcept;

 private:
  class Impl;

  explicit CudaDistancePipeline(std::unique_ptr<Impl> impl) noexcept;

  std::unique_ptr<Impl> impl_;
};

}  // namespace apx::compute
