#include "compute/cuda/cuda_distance_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "compute/bend_kernel_args.h"
#include "compute/collision_kernel_args.h"
#include "compute/cuda/cuda_backend.h"
#include "compute/distance_kernel_args.h"
#include "compute/kinematic_target_kernel_args.h"
#include "compute/render_mapping_kernel_args.h"
#include "compute/tear_kernel_args.h"
#include "core/constraints/constraint_graph.h"
#include "core/cutting/cut_query.h"
#include "core/world.h"

namespace apx::compute {
namespace {

constexpr std::uint32_t kDistanceBlockSize = 256;

[[nodiscard]] DispatchDesc makeDispatch(KernelId kernel, const KernelArg* argument,
                                        std::uint32_t elementCount) noexcept {
  const std::uint32_t gridSize =
      elementCount / kDistanceBlockSize + (elementCount % kDistanceBlockSize != 0 ? 1U : 0U);
  return DispatchDesc{
      kernel,
      Dim3{gridSize == 0 ? 1U : gridSize, 1, 1},
      Dim3{kDistanceBlockSize, 1, 1},
      argument,
      1,
      {},
  };
}

template <typename Arguments>
[[nodiscard]] KernelArg asKernelArg(const Arguments& arguments) noexcept {
  return KernelArg{&arguments, sizeof(arguments)};
}

}  // namespace

class CudaDistancePipeline::Impl final {
 public:
  [[nodiscard]] Result initialize(const World& source) {
    if (!source.isNumericallyValid() ||
        source.particles().size() > std::numeric_limits<std::uint32_t>::max() ||
        source.distanceConstraints().size() > std::numeric_limits<std::uint32_t>::max() ||
        source.clothDistanceConstraints().size() > std::numeric_limits<std::uint32_t>::max() ||
        source.bendConstraints().size() > std::numeric_limits<std::uint32_t>::max() ||
        source.renderVertexBindings().size() > std::numeric_limits<std::uint32_t>::max() ||
        source.renderTriangles().triangleCount() > std::numeric_limits<std::uint32_t>::max() ||
        source.colliderProxies().size() > std::numeric_limits<std::uint32_t>::max()) {
      return Result::kInvalidArgument;
    }

    backend_ = createCudaBackend();
    if (backend_ == nullptr) {
      return Result::kBackendError;
    }

    config_ = source.config();
    particleCount_ = static_cast<std::uint32_t>(source.particles().size());
    initialParticleCount_ = particleCount_;
    particleCapacity_ = static_cast<std::uint32_t>(source.config().maximumParticleCapacity != 0
                                                       ? source.config().maximumParticleCapacity
                                                       : source.particles().size());
    if (particleCapacity_ < particleCount_) {
      return Result::kInvalidArgument;
    }
    constraintCount_ = static_cast<std::uint32_t>(source.distanceConstraints().size());
    clothConstraintCount_ = static_cast<std::uint32_t>(source.clothDistanceConstraints().size());
    bendConstraintCount_ = static_cast<std::uint32_t>(source.bendConstraints().size());
    renderVertexCount_ = static_cast<std::uint32_t>(source.renderVertexBindings().size());
    renderTriangleCount_ = static_cast<std::uint32_t>(source.renderTriangles().triangleCount());
    proxyCount_ = static_cast<std::uint32_t>(source.colliderProxies().size());
    excludedClothPairCount_ =
        static_cast<std::uint32_t>(source.selfCollisionFilter().clothPairKeys().size());
    particleRadius_ = source.config().particleRadius;
    collisionInverseCellWidth_ = source.collisionInverseCellWidth();
    accumulatedTime_ = source.accumulatedTime();
    completedSubstepCount_ = source.completedSubstepCount();

    try {
      cutSplitFlags_.resize(initialParticleCount_, 0);
      particleActiveFlags_ = source.particles().activeFlags();
      kinematicTargetPositions_ = source.kinematicTargetPositions();
      kinematicTargetActiveFlags_ = source.kinematicTargetActiveFlags();
      colorOffsets_.reserve(source.distanceConstraintSchedule().colorCount() + 1);
      constraintOrder_.reserve(source.distanceConstraints().size());
      colorOffsets_.push_back(0);
      for (const DistanceConstraintColorGroup& colorGroup :
           source.distanceConstraintSchedule().colorGroups()) {
        constraintOrder_.insert(constraintOrder_.end(), colorGroup.begin(), colorGroup.end());
        colorOffsets_.push_back(static_cast<std::uint32_t>(constraintOrder_.size()));
      }
      clothColorOffsets_.reserve(source.clothDistanceConstraintSchedule().colorCount() + 1);
      clothConstraintOrder_.reserve(source.clothDistanceConstraints().size());
      clothColorOffsets_.push_back(0);
      for (const ConstraintColorGroup& colorGroup :
           source.clothDistanceConstraintSchedule().colorGroups()) {
        clothConstraintOrder_.insert(clothConstraintOrder_.end(), colorGroup.begin(),
                                     colorGroup.end());
        clothColorOffsets_.push_back(static_cast<std::uint32_t>(clothConstraintOrder_.size()));
      }
      bendColorOffsets_.reserve(source.bendConstraintSchedule().colorCount() + 1);
      bendConstraintOrder_.reserve(source.bendConstraints().size());
      bendColorOffsets_.push_back(0);
      for (const ConstraintColorGroup& colorGroup : source.bendConstraintSchedule().colorGroups()) {
        bendConstraintOrder_.insert(bendConstraintOrder_.end(), colorGroup.begin(),
                                    colorGroup.end());
        bendColorOffsets_.push_back(static_cast<std::uint32_t>(bendConstraintOrder_.size()));
      }
    } catch (const std::bad_alloc&) {
      return Result::kOutOfMemory;
    } catch (...) {
      return Result::kBackendError;
    }

    if (constraintOrder_.size() != source.distanceConstraints().size()) {
      return Result::kInvalidArgument;
    }
    if (clothConstraintOrder_.size() != source.clothDistanceConstraints().size() ||
        bendConstraintOrder_.size() != source.bendConstraints().size()) {
      return Result::kInvalidArgument;
    }

    Result result = allocateAndUploadWithCapacity(source.particles().positions(), particleCapacity_,
                                                  &positions_);
    if (result == Result::kSuccess) {
      result = allocateAndUploadWithCapacity(source.particles().previousPositions(),
                                             particleCapacity_, &previousPositions_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUploadWithCapacity(source.particles().velocities(), particleCapacity_,
                                             &velocities_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUploadWithCapacity(source.particles().invMasses(), particleCapacity_,
                                             &inverseMasses_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUploadWithCapacity(kinematicTargetPositions_, particleCapacity_,
                                             &kinematicTargetPositionsBuffer_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUploadWithCapacity(kinematicTargetActiveFlags_, particleCapacity_,
                                             &kinematicTargetActiveFlagsBuffer_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.distanceConstraints().particleAIds(), &particleAIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.distanceConstraints().particleBIds(), &particleBIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.distanceConstraints().restLengths(), &restLengths_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.distanceConstraints().compliances(), &compliances_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.distanceConstraints().lambdas(), &lambdas_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(constraintOrder_, &constraintOrderBuffer_);
    }
    if (result == Result::kSuccess) {
      result =
          allocateAndUpload(source.clothDistanceConstraints().particleAIds(), &clothParticleAIds_);
    }
    if (result == Result::kSuccess) {
      result =
          allocateAndUpload(source.clothDistanceConstraints().particleBIds(), &clothParticleBIds_);
    }
    if (result == Result::kSuccess) {
      result =
          allocateAndUpload(source.clothDistanceConstraints().restLengths(), &clothRestLengths_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.clothDistanceConstraints().restLengthSquared(),
                                 &clothRestLengthSquared_);
    }
    if (result == Result::kSuccess) {
      result =
          allocateAndUpload(source.clothDistanceConstraints().compliances(), &clothCompliances_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.clothDistanceConstraints().breakThresholds(),
                                 &clothBreakThresholds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.clothDistanceConstraints().breakLengthSquared(),
                                 &clothBreakLengthSquared_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.clothDistanceConstraints().directions(), &clothDirections_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.clothDistanceConstraints().lambdas(), &clothLambdas_);
    }
    if (result == Result::kSuccess) {
      result =
          allocateAndUpload(source.clothDistanceConstraints().activeFlags(), &clothActiveFlags_);
    }
    if (result == Result::kSuccess) {
      result =
          allocateAndUpload(source.selfCollisionFilter().clothPairKeys(), &excludedClothPairKeys_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.selfCollisionFilter().clothConstraintIds(),
                                 &excludedClothConstraintIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(clothConstraintOrder_, &clothConstraintOrderBuffer_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().oppositeAIds(), &bendOppositeAIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().oppositeBIds(), &bendOppositeBIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().edgeAIds(), &bendEdgeAIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().edgeBIds(), &bendEdgeBIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().supportingClothConstraintIds(),
                                 &bendSupportingClothConstraintIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().k0(), &bendK0_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().k1(), &bendK1_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().k2(), &bendK2_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().k3(), &bendK3_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().qScales(), &bendQScales_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().restEnergies(), &bendRestEnergies_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().restGeometryValidFlags(),
                                 &bendRestGeometryValidFlags_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().compliances(), &bendCompliances_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.bendConstraints().lambdas(), &bendLambdas_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(bendConstraintOrder_, &bendConstraintOrderBuffer_);
    }
    if (result == Result::kSuccess) {
      result =
          allocateAndUpload(source.renderVertexBindings().particleAIds(), &renderParticleAIds_);
    }
    if (result == Result::kSuccess) {
      result =
          allocateAndUpload(source.renderVertexBindings().particleBIds(), &renderParticleBIds_);
    }
    if (result == Result::kSuccess) {
      result =
          allocateAndUpload(source.renderVertexBindings().particleCIds(), &renderParticleCIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.renderVertexBindings().weightsA(), &renderWeightsA_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.renderVertexBindings().weightsB(), &renderWeightsB_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.renderVertexBindings().weightsC(), &renderWeightsC_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.renderVertexPositions(), &renderPositions_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.renderTriangles().triangleVertexIds(),
                                 &renderTriangleVertexIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.renderTriangles().vertexTriangleOffsets(),
                                 &renderVertexTriangleOffsets_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.renderTriangles().vertexTriangleIds(),
                                 &renderVertexTriangleIds_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.renderVertexNormals(), &renderNormals_);
    }
    if (result == Result::kSuccess) {
      result = allocateAndUpload(source.colliderProxies(), &colliderProxies_);
    }
    if (result == Result::kSuccess && particleRadius_ > 0.0F && particleCount_ != 0) {
      result = allocateAndUploadWithCapacity(source.particles().positions(), particleCapacity_,
                                             &collisionScratchPositions_);
    }
    if (result == Result::kSuccess && particleRadius_ > 0.0F && particleCount_ != 0) {
      result = allocateElements<std::uint64_t>(particleCapacity_, &unsortedSpatialKeys_);
    }
    if (result == Result::kSuccess && particleRadius_ > 0.0F && particleCount_ != 0) {
      result = allocateElements<SpatialHashValue>(particleCapacity_, &unsortedSpatialValues_);
    }
    if (result == Result::kSuccess && particleRadius_ > 0.0F && particleCount_ != 0) {
      result = allocateElements<std::uint64_t>(particleCapacity_, &sortedSpatialKeys_);
    }
    if (result == Result::kSuccess && particleRadius_ > 0.0F && particleCount_ != 0) {
      result = allocateElements<SpatialHashValue>(particleCapacity_, &sortedSpatialValues_);
    }
    if (result == Result::kSuccess && particleRadius_ > 0.0F && particleCount_ != 0) {
      result = allocateElements<std::uint32_t>(particleCapacity_, &pairContactCounts_);
    }
    if (result == Result::kSuccess && particleRadius_ > 0.0F && particleCount_ != 0) {
      result = allocateElements<std::uint32_t>(particleCapacity_, &proxyContactCounts_);
    }
    if (result == Result::kSuccess) {
      result = backend_->allocate(sizeof(std::uint32_t), BufferUsage::kStorage, &numericalStatus_);
    }
    if (result == Result::kSuccess) {
      const std::uint32_t initialStatus = 0;
      result = backend_->upload(numericalStatus_, 0, &initialStatus, sizeof(initialStatus));
    }
    if (result == Result::kSuccess && particleRadius_ > 0.0F && particleCount_ != 0) {
      result = prewarmCollisionSortScratch();
    }
    return result;
  }

  [[nodiscard]] Result step(float frameDeltaTime, std::uint32_t* outCompletedSubsteps) noexcept {
    if (terminalResult_ != Result::kSuccess) {
      return terminalResult_;
    }
    if (!std::isfinite(frameDeltaTime) || frameDeltaTime < 0.0F) {
      return Result::kInvalidArgument;
    }
    if (frameDeltaTime == 0.0F) {
      if (outCompletedSubsteps != nullptr) {
        *outCompletedSubsteps = 0;
      }
      return Result::kSuccess;
    }

    const float pendingTime = accumulatedTime_ + frameDeltaTime;
    if (!std::isfinite(pendingTime)) {
      return setTerminal(Result::kNumericalFailure);
    }

    const float substepQuotient = pendingTime / config_.fixedTimeStep;
    constexpr float kUint32ExclusiveUpperBound = 4294967296.0F;
    if (!std::isfinite(substepQuotient) || substepQuotient >= kUint32ExclusiveUpperBound) {
      return Result::kOutOfBounds;
    }

    std::uint32_t substepCount = static_cast<std::uint32_t>(substepQuotient);
    float remainder = pendingTime - static_cast<float>(substepCount) * config_.fixedTimeStep;
    while (remainder < 0.0F && substepCount > 0) {
      --substepCount;
      remainder += config_.fixedTimeStep;
    }
    while (remainder >= config_.fixedTimeStep) {
      if (substepCount == std::numeric_limits<std::uint32_t>::max()) {
        return Result::kOutOfBounds;
      }
      ++substepCount;
      remainder -= config_.fixedTimeStep;
    }
    if (!std::isfinite(remainder) || remainder < 0.0F) {
      return setTerminal(Result::kNumericalFailure);
    }
    if (substepCount > std::numeric_limits<std::uint64_t>::max() - completedSubstepCount_) {
      return Result::kOutOfBounds;
    }
    // Do not remove: -0.0F/+0.0F have distinct bits and would change deterministic state hashes.
    if (remainder == 0.0F) {
      remainder = 0.0F;
    }

    for (std::uint32_t substep = 0; substep < substepCount; ++substep) {
      const Result result = enqueueFixedSubstep();
      if (result != Result::kSuccess) {
        return setTerminal(result);
      }
    }

    accumulatedTime_ = remainder;
    completedSubstepCount_ += substepCount;
    if (outCompletedSubsteps != nullptr) {
      *outCompletedSubsteps = substepCount;
    }
    return Result::kSuccess;
  }

  [[nodiscard]] Result sync() noexcept { return synchronizeAndCheckNumericalStatus(); }

  [[nodiscard]] Result download(DistancePipelineSnapshot* outSnapshot) noexcept {
    if (outSnapshot == nullptr || backend_ == nullptr) {
      return Result::kInvalidArgument;
    }
    const Result synchronizationResult = synchronizeAndCheckNumericalStatus();
    if (synchronizationResult != Result::kSuccess) {
      return synchronizationResult;
    }

    DistancePipelineSnapshot snapshot;
    try {
      snapshot.positions.resize(particleCount_);
      snapshot.previousPositions.resize(particleCount_);
      snapshot.velocities.resize(particleCount_);
      snapshot.inverseMasses.resize(particleCount_);
      snapshot.particleActiveFlags = particleActiveFlags_;
      snapshot.lambdas.resize(constraintCount_);
      snapshot.particleAIds.resize(constraintCount_);
      snapshot.particleBIds.resize(constraintCount_);
      snapshot.constraintOrder.resize(constraintCount_);
      snapshot.clothLambdas.resize(clothConstraintCount_);
      snapshot.clothParticleAIds.resize(clothConstraintCount_);
      snapshot.clothParticleBIds.resize(clothConstraintCount_);
      snapshot.clothRestLengths.resize(clothConstraintCount_);
      snapshot.clothRestLengthSquared.resize(clothConstraintCount_);
      snapshot.clothCompliances.resize(clothConstraintCount_);
      snapshot.clothBreakThresholds.resize(clothConstraintCount_);
      snapshot.clothBreakLengthSquared.resize(clothConstraintCount_);
      snapshot.clothDirections.resize(clothConstraintCount_);
      snapshot.clothActiveFlags.resize(clothConstraintCount_);
      snapshot.clothConstraintOrder.resize(clothConstraintCount_);
      snapshot.bendLambdas.resize(bendConstraintCount_);
      snapshot.bendOppositeAIds.resize(bendConstraintCount_);
      snapshot.bendOppositeBIds.resize(bendConstraintCount_);
      snapshot.bendEdgeAIds.resize(bendConstraintCount_);
      snapshot.bendEdgeBIds.resize(bendConstraintCount_);
      snapshot.bendSupportingClothConstraintIds.resize(bendConstraintCount_);
      snapshot.bendK0.resize(bendConstraintCount_);
      snapshot.bendK1.resize(bendConstraintCount_);
      snapshot.bendK2.resize(bendConstraintCount_);
      snapshot.bendK3.resize(bendConstraintCount_);
      snapshot.bendQScales.resize(bendConstraintCount_);
      snapshot.bendRestEnergies.resize(bendConstraintCount_);
      snapshot.bendRestGeometryValidFlags.resize(bendConstraintCount_);
      snapshot.bendCompliances.resize(bendConstraintCount_);
      snapshot.bendConstraintOrder.resize(bendConstraintCount_);
      snapshot.renderParticleAIds.resize(renderVertexCount_);
      snapshot.renderParticleBIds.resize(renderVertexCount_);
      snapshot.renderParticleCIds.resize(renderVertexCount_);
      snapshot.renderWeightsA.resize(renderVertexCount_);
      snapshot.renderWeightsB.resize(renderVertexCount_);
      snapshot.renderWeightsC.resize(renderVertexCount_);
      snapshot.renderPositions.resize(renderVertexCount_);
      snapshot.renderTriangleVertexIds.resize(static_cast<std::size_t>(renderTriangleCount_) * 3U);
      snapshot.renderVertexTriangleOffsets.resize(
          renderTriangleCount_ == 0 ? 0U : static_cast<std::size_t>(renderVertexCount_) + 1U);
      snapshot.renderVertexTriangleIds.resize(static_cast<std::size_t>(renderTriangleCount_) * 3U);
      snapshot.renderNormals.resize(renderVertexCount_);
    } catch (const std::bad_alloc&) {
      return Result::kOutOfMemory;
    } catch (...) {
      return Result::kBackendError;
    }

    Result result = downloadBuffer(positions_, &snapshot.positions);
    if (result == Result::kSuccess) {
      result = downloadBuffer(previousPositions_, &snapshot.previousPositions);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(velocities_, &snapshot.velocities);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(inverseMasses_, &snapshot.inverseMasses);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(lambdas_, &snapshot.lambdas);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(particleAIds_, &snapshot.particleAIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(particleBIds_, &snapshot.particleBIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(constraintOrderBuffer_, &snapshot.constraintOrder);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothLambdas_, &snapshot.clothLambdas);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothParticleAIds_, &snapshot.clothParticleAIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothParticleBIds_, &snapshot.clothParticleBIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothRestLengths_, &snapshot.clothRestLengths);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothRestLengthSquared_, &snapshot.clothRestLengthSquared);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothCompliances_, &snapshot.clothCompliances);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothBreakThresholds_, &snapshot.clothBreakThresholds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothBreakLengthSquared_, &snapshot.clothBreakLengthSquared);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothDirections_, &snapshot.clothDirections);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothActiveFlags_, &snapshot.clothActiveFlags);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(clothConstraintOrderBuffer_, &snapshot.clothConstraintOrder);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendLambdas_, &snapshot.bendLambdas);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendOppositeAIds_, &snapshot.bendOppositeAIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendOppositeBIds_, &snapshot.bendOppositeBIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendEdgeAIds_, &snapshot.bendEdgeAIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendEdgeBIds_, &snapshot.bendEdgeBIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendSupportingClothConstraintIds_,
                              &snapshot.bendSupportingClothConstraintIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendK0_, &snapshot.bendK0);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendK1_, &snapshot.bendK1);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendK2_, &snapshot.bendK2);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendK3_, &snapshot.bendK3);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendQScales_, &snapshot.bendQScales);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendRestEnergies_, &snapshot.bendRestEnergies);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendRestGeometryValidFlags_, &snapshot.bendRestGeometryValidFlags);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendCompliances_, &snapshot.bendCompliances);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(bendConstraintOrderBuffer_, &snapshot.bendConstraintOrder);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderParticleAIds_, &snapshot.renderParticleAIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderParticleBIds_, &snapshot.renderParticleBIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderParticleCIds_, &snapshot.renderParticleCIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderWeightsA_, &snapshot.renderWeightsA);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderWeightsB_, &snapshot.renderWeightsB);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderWeightsC_, &snapshot.renderWeightsC);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderPositions_, &snapshot.renderPositions);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderTriangleVertexIds_, &snapshot.renderTriangleVertexIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderVertexTriangleOffsets_, &snapshot.renderVertexTriangleOffsets);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderVertexTriangleIds_, &snapshot.renderVertexTriangleIds);
    }
    if (result == Result::kSuccess) {
      result = downloadBuffer(renderNormals_, &snapshot.renderNormals);
    }
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }

    *outSnapshot = std::move(snapshot);
    return Result::kSuccess;
  }

  [[nodiscard]] Result downloadClothActiveFlags(
      std::vector<std::uint32_t>* outActiveFlags) noexcept {
    if (outActiveFlags == nullptr || backend_ == nullptr) {
      return Result::kInvalidArgument;
    }
    const Result synchronizationResult = synchronizeAndCheckNumericalStatus();
    if (synchronizationResult != Result::kSuccess) {
      return synchronizationResult;
    }
    std::vector<std::uint32_t> activeFlags;
    try {
      activeFlags.resize(clothConstraintCount_);
    } catch (const std::bad_alloc&) {
      return Result::kOutOfMemory;
    } catch (...) {
      return Result::kBackendError;
    }
    const Result result = downloadBuffer(clothActiveFlags_, &activeFlags);
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }
    *outActiveFlags = std::move(activeFlags);
    return Result::kSuccess;
  }

  [[nodiscard]] Result downloadRenderPositions(std::vector<Vec3>* outPositions) noexcept {
    if (outPositions == nullptr || backend_ == nullptr) {
      return Result::kInvalidArgument;
    }
    const Result synchronizationResult = synchronizeAndCheckNumericalStatus();
    if (synchronizationResult != Result::kSuccess) {
      return synchronizationResult;
    }
    std::vector<Vec3> positions;
    try {
      positions.resize(renderVertexCount_);
    } catch (const std::bad_alloc&) {
      return Result::kOutOfMemory;
    } catch (...) {
      return Result::kBackendError;
    }
    const Result result = downloadBuffer(renderPositions_, &positions);
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }
    *outPositions = std::move(positions);
    return Result::kSuccess;
  }

  [[nodiscard]] Result downloadRenderNormals(std::vector<Vec3>* outNormals) noexcept {
    if (outNormals == nullptr || backend_ == nullptr) {
      return Result::kInvalidArgument;
    }
    const Result synchronizationResult = synchronizeAndCheckNumericalStatus();
    if (synchronizationResult != Result::kSuccess) {
      return synchronizationResult;
    }
    std::vector<Vec3> normals;
    try {
      normals.resize(renderVertexCount_);
    } catch (const std::bad_alloc&) {
      return Result::kOutOfMemory;
    } catch (...) {
      return Result::kBackendError;
    }
    const Result result = downloadBuffer(renderNormals_, &normals);
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }
    *outNormals = std::move(normals);
    return Result::kSuccess;
  }

  [[nodiscard]] Result cut(const CutQuery& query, CutResult* outResult) noexcept {
    if (outResult == nullptr) {
      return Result::kInvalidArgument;
    }
    if (terminalResult_ != Result::kSuccess) {
      return terminalResult_;
    }
    if (nextCutId_ > std::numeric_limits<std::uint32_t>::max()) {
      return Result::kOutOfBounds;
    }
    CutQuery canonical;
    if (!canonicalizeCutQuery(query, &canonical)) {
      return Result::kInvalidArgument;
    }

    DistancePipelineSnapshot snapshot;
    Result result = download(&snapshot);
    if (result != Result::kSuccess) {
      return result;
    }

    try {
      RuntimeCutState state;
      state.positions = std::move(snapshot.positions);
      state.previousPositions = std::move(snapshot.previousPositions);
      state.velocities = std::move(snapshot.velocities);
      state.inverseMasses = std::move(snapshot.inverseMasses);
      state.particleActiveFlags = particleActiveFlags_;
      state.clothParticleAIds = std::move(snapshot.clothParticleAIds);
      state.clothParticleBIds = std::move(snapshot.clothParticleBIds);
      state.clothActiveFlags = std::move(snapshot.clothActiveFlags);
      state.bendOppositeAIds = std::move(snapshot.bendOppositeAIds);
      state.bendOppositeBIds = std::move(snapshot.bendOppositeBIds);
      state.bendEdgeAIds = std::move(snapshot.bendEdgeAIds);
      state.bendEdgeBIds = std::move(snapshot.bendEdgeBIds);
      state.renderParticleAIds = std::move(snapshot.renderParticleAIds);
      state.renderParticleBIds = std::move(snapshot.renderParticleBIds);
      state.renderParticleCIds = std::move(snapshot.renderParticleCIds);
      state.splitFlags = cutSplitFlags_;
      state.initialParticleCount = initialParticleCount_;
      state.maximumParticleCount = particleCapacity_;

      CutResult cutResult;
      CutDetails details;
      const CutApplyResult applyResult = applyCutQuery(
          canonical, static_cast<std::uint32_t>(nextCutId_), &state, &cutResult, &details);
      switch (applyResult) {
        case CutApplyResult::kInvalidArgument:
          return Result::kInvalidArgument;
        case CutApplyResult::kCapacityExceeded:
          return Result::kOutOfBounds;
        case CutApplyResult::kNumericalFailure:
          return setTerminal(Result::kNumericalFailure);
        case CutApplyResult::kSuccess:
          break;
      }
      if (state.positions.size() > particleCapacity_) {
        return Result::kOutOfBounds;
      }

      std::vector<std::vector<ParticleId>> clothParticipants(state.clothParticleAIds.size());
      for (std::size_t index = 0; index < clothParticipants.size(); ++index) {
        clothParticipants[index] = {
            state.clothParticleAIds[index],
            state.clothParticleBIds[index],
        };
      }
      ConstraintSchedule clothSchedule;
      clothSchedule.rebuild(clothParticipants, state.positions.size());
      std::vector<std::uint32_t> nextClothOrder;
      std::vector<std::uint32_t> nextClothOffsets;
      nextClothOrder.reserve(clothConstraintCount_);
      nextClothOffsets.reserve(clothSchedule.colorCount() + 1);
      nextClothOffsets.push_back(0);
      for (const ConstraintColorGroup& colorGroup : clothSchedule.colorGroups()) {
        nextClothOrder.insert(nextClothOrder.end(), colorGroup.begin(), colorGroup.end());
        nextClothOffsets.push_back(static_cast<std::uint32_t>(nextClothOrder.size()));
      }

      std::vector<std::vector<ParticleId>> bendParticipants(state.bendOppositeAIds.size());
      for (std::size_t index = 0; index < bendParticipants.size(); ++index) {
        bendParticipants[index] = {
            state.bendOppositeAIds[index],
            state.bendOppositeBIds[index],
            state.bendEdgeAIds[index],
            state.bendEdgeBIds[index],
        };
      }
      ConstraintSchedule bendSchedule;
      bendSchedule.rebuild(bendParticipants, state.positions.size());
      std::vector<std::uint32_t> nextBendOrder;
      std::vector<std::uint32_t> nextBendOffsets;
      nextBendOrder.reserve(bendConstraintCount_);
      nextBendOffsets.reserve(bendSchedule.colorCount() + 1);
      nextBendOffsets.push_back(0);
      for (const ConstraintColorGroup& colorGroup : bendSchedule.colorGroups()) {
        nextBendOrder.insert(nextBendOrder.end(), colorGroup.begin(), colorGroup.end());
        nextBendOffsets.push_back(static_cast<std::uint32_t>(nextBendOrder.size()));
      }
      if (nextClothOrder.size() != clothConstraintCount_ ||
          nextBendOrder.size() != bendConstraintCount_) {
        return setTerminal(Result::kBackendError);
      }
      SelfCollisionFilter nextSelfCollisionFilter;
      if (particleRadius_ > 0.0F) {
        nextSelfCollisionFilter.rebuild(state.clothParticleAIds, state.clothParticleBIds);
        if (nextSelfCollisionFilter.clothPairKeys().size() != excludedClothPairCount_ ||
            nextSelfCollisionFilter.clothConstraintIds().size() != excludedClothPairCount_) {
          return setTerminal(Result::kBackendError);
        }
      }

      result = uploadVector(positions_, state.positions);
      if (result == Result::kSuccess) {
        result = uploadVector(previousPositions_, state.previousPositions);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(velocities_, state.velocities);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(inverseMasses_, state.inverseMasses);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(clothParticleAIds_, state.clothParticleAIds);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(clothParticleBIds_, state.clothParticleBIds);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(clothActiveFlags_, state.clothActiveFlags);
      }
      if (result == Result::kSuccess && excludedClothPairCount_ != 0) {
        result = uploadVector(excludedClothPairKeys_, nextSelfCollisionFilter.clothPairKeys());
      }
      if (result == Result::kSuccess && excludedClothPairCount_ != 0) {
        result =
            uploadVector(excludedClothConstraintIds_, nextSelfCollisionFilter.clothConstraintIds());
      }
      if (result == Result::kSuccess) {
        result = uploadVector(clothConstraintOrderBuffer_, nextClothOrder);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(bendOppositeAIds_, state.bendOppositeAIds);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(bendOppositeBIds_, state.bendOppositeBIds);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(bendEdgeAIds_, state.bendEdgeAIds);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(bendEdgeBIds_, state.bendEdgeBIds);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(bendConstraintOrderBuffer_, nextBendOrder);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(renderParticleAIds_, state.renderParticleAIds);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(renderParticleBIds_, state.renderParticleBIds);
      }
      if (result == Result::kSuccess) {
        result = uploadVector(renderParticleCIds_, state.renderParticleCIds);
      }
      if (result != Result::kSuccess) {
        return setTerminal(result);
      }

      particleCount_ = static_cast<std::uint32_t>(state.positions.size());
      clothConstraintOrder_ = std::move(nextClothOrder);
      clothColorOffsets_ = std::move(nextClothOffsets);
      bendConstraintOrder_ = std::move(nextBendOrder);
      bendColorOffsets_ = std::move(nextBendOffsets);
      cutSplitFlags_ = std::move(state.splitFlags);
      particleActiveFlags_ = std::move(state.particleActiveFlags);
      lastCutDetails_ = std::move(details);
      ++nextCutId_;
      *outResult = cutResult;
      return Result::kSuccess;
    } catch (const std::bad_alloc&) {
      return Result::kOutOfMemory;
    } catch (...) {
      return setTerminal(Result::kBackendError);
    }
  }

  [[nodiscard]] Result setKinematicTargets(const KinematicTarget* targets,
                                           std::size_t count) noexcept {
    if (terminalResult_ != Result::kSuccess) {
      return terminalResult_;
    }
    if (targets == nullptr && count != 0) {
      return Result::kInvalidArgument;
    }

    ParticleId previousId = 0;
    for (std::size_t index = 0; index < count; ++index) {
      const KinematicTarget& target = targets[index];
      if (target.particleId >= particleCount_ || particleActiveFlags_[target.particleId] == 0U ||
          target.active > 1U || !isFinite(target.position) ||
          (index != 0 && target.particleId <= previousId)) {
        return Result::kInvalidArgument;
      }
      previousId = target.particleId;
    }

    Result result = synchronizeAndCheckNumericalStatus();
    if (result != Result::kSuccess) {
      return result;
    }
    for (std::size_t index = 0; index < count; ++index) {
      const KinematicTarget& target = targets[index];
      const std::size_t positionOffset = static_cast<std::size_t>(target.particleId) * sizeof(Vec3);
      const std::size_t flagOffset =
          static_cast<std::size_t>(target.particleId) * sizeof(std::uint32_t);
      result = backend_->upload(kinematicTargetPositionsBuffer_, positionOffset, &target.position,
                                sizeof(target.position));
      if (result == Result::kSuccess) {
        result = backend_->upload(kinematicTargetActiveFlagsBuffer_, flagOffset, &target.active,
                                  sizeof(target.active));
      }
      if (result == Result::kSuccess && target.active == 0U) {
        const Vec3 zeroVelocity{};
        result = backend_->upload(velocities_, positionOffset, &zeroVelocity, sizeof(zeroVelocity));
      }
      if (result != Result::kSuccess) {
        return setTerminal(result);
      }
      kinematicTargetPositions_[target.particleId] = target.position;
      kinematicTargetActiveFlags_[target.particleId] = target.active;
    }
    return Result::kSuccess;
  }

  [[nodiscard]] Result setColliderProxies(const ColliderProxy* proxies,
                                          std::size_t count) noexcept {
    if (terminalResult_ != Result::kSuccess) {
      return terminalResult_;
    }
    if ((proxies == nullptr && count != 0) || (count != 0 && particleRadius_ == 0.0F)) {
      return Result::kInvalidArgument;
    }
    if (count > std::numeric_limits<ColliderProxyId>::max()) {
      return Result::kOutOfBounds;
    }

    std::vector<ColliderProxy> canonical;
    try {
      canonical.reserve(count);
      for (std::size_t index = 0; index < count; ++index) {
        ColliderProxy proxy{};
        if (!canonicalizeColliderProxy(proxies[index], &proxy)) {
          return Result::kInvalidArgument;
        }
        if (proxy.type == ColliderProxyType::kSphere || proxy.type == ColliderProxyType::kCapsule) {
          const float targetDistance = particleRadius_ + proxy.data0.w;
          const float targetDistanceSquared = targetDistance * targetDistance;
          if (!std::isfinite(targetDistance) || !std::isfinite(targetDistanceSquared) ||
              targetDistanceSquared <= 0.0F) {
            return Result::kInvalidArgument;
          }
        }
        canonical.push_back(proxy);
      }
    } catch (const std::bad_alloc&) {
      return Result::kOutOfMemory;
    } catch (...) {
      return Result::kBackendError;
    }

    const Result synchronizationResult = synchronizeAndCheckNumericalStatus();
    if (synchronizationResult != Result::kSuccess) {
      return synchronizationResult;
    }

    Buffer replacement{};
    Result result = allocateAndUpload(canonical, &replacement);
    if (result != Result::kSuccess) {
      if (static_cast<bool>(replacement)) {
        const Result cleanupResult = backend_->free(&replacement);
        if (cleanupResult != Result::kSuccess) {
          return setTerminal(cleanupResult);
        }
      }
      return result;
    }
    if (static_cast<bool>(colliderProxies_)) {
      result = backend_->free(&colliderProxies_);
      if (result != Result::kSuccess) {
        if (static_cast<bool>(replacement)) {
          (void)backend_->free(&replacement);
        }
        return setTerminal(result);
      }
    }
    colliderProxies_ = replacement;
    proxyCount_ = static_cast<std::uint32_t>(count);
    return Result::kSuccess;
  }

  [[nodiscard]] Result collectCollisionDiagnostics(CollisionDiagnostics* outDiagnostics) noexcept {
    if (outDiagnostics == nullptr) {
      return Result::kInvalidArgument;
    }
    if (terminalResult_ != Result::kSuccess) {
      return terminalResult_;
    }

    CollisionDiagnostics diagnostics;
    if (particleRadius_ == 0.0F || particleCount_ == 0) {
      *outDiagnostics = std::move(diagnostics);
      return Result::kSuccess;
    }

    Result result = synchronizeAndCheckNumericalStatus();
    if (result != Result::kSuccess) {
      return result;
    }

    const BuildSpatialHashKernelArgs buildArguments{
        positions_,         unsortedSpatialKeys_,       unsortedSpatialValues_,
        sortedSpatialKeys_, sortedSpatialValues_,       numericalStatus_,
        particleCount_,     collisionInverseCellWidth_,
    };
    result = enqueue(KernelId::kBuildSpatialHash, buildArguments, particleCount_);
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }

    const CountCollisionContactsKernelArgs countArguments{
        positions_,
        sortedSpatialKeys_,
        sortedSpatialValues_,
        colliderProxies_,
        pairContactCounts_,
        proxyContactCounts_,
        numericalStatus_,
        particleCount_,
        proxyCount_,
        particleRadius_,
        collisionInverseCellWidth_,
        excludedClothPairKeys_,
        excludedClothConstraintIds_,
        clothActiveFlags_,
        excludedClothPairCount_,
    };
    result = enqueue(KernelId::kCountCollisionContacts, countArguments, particleCount_);
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }
    result = synchronizeAndCheckNumericalStatus();
    if (result != Result::kSuccess) {
      return result;
    }

    std::vector<std::uint32_t> pairCounts;
    std::vector<std::uint32_t> proxyCounts;
    std::vector<std::uint32_t> pairOffsets;
    std::vector<std::uint32_t> proxyOffsets;
    try {
      pairCounts.resize(particleCount_);
      proxyCounts.resize(particleCount_);
      pairOffsets.resize(particleCount_);
      proxyOffsets.resize(particleCount_);
    } catch (const std::bad_alloc&) {
      return Result::kOutOfMemory;
    } catch (...) {
      return Result::kBackendError;
    }

    result = downloadBuffer(pairContactCounts_, &pairCounts);
    if (result == Result::kSuccess) {
      result = downloadBuffer(proxyContactCounts_, &proxyCounts);
    }
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }

    std::uint64_t totalPairCount = 0;
    std::uint64_t totalProxyCount = 0;
    for (std::uint32_t particleIndex = 0; particleIndex < particleCount_; ++particleIndex) {
      if (totalPairCount > std::numeric_limits<std::uint32_t>::max() ||
          totalProxyCount > std::numeric_limits<std::uint32_t>::max()) {
        return Result::kOutOfBounds;
      }
      pairOffsets[particleIndex] = static_cast<std::uint32_t>(totalPairCount);
      proxyOffsets[particleIndex] = static_cast<std::uint32_t>(totalProxyCount);
      totalPairCount += pairCounts[particleIndex];
      totalProxyCount += proxyCounts[particleIndex];
    }
    if (totalPairCount > std::numeric_limits<std::uint32_t>::max() ||
        totalProxyCount > std::numeric_limits<std::uint32_t>::max()) {
      return Result::kOutOfBounds;
    }

    Buffer pairOffsetsBuffer{};
    Buffer proxyOffsetsBuffer{};
    Buffer pairIdsBuffer{};
    Buffer proxyIdsBuffer{};
    const auto cleanup = [&]() noexcept {
      Result firstFailure = Result::kSuccess;
      const auto release = [&](Buffer* buffer) noexcept {
        if (!static_cast<bool>(*buffer)) {
          return;
        }
        const Result releaseResult = backend_->free(buffer);
        if (firstFailure == Result::kSuccess && releaseResult != Result::kSuccess) {
          firstFailure = releaseResult;
        }
      };
      release(&pairOffsetsBuffer);
      release(&proxyOffsetsBuffer);
      release(&pairIdsBuffer);
      release(&proxyIdsBuffer);
      return firstFailure;
    };

    result = allocateAndUpload(pairOffsets, &pairOffsetsBuffer);
    if (result == Result::kSuccess) {
      result = allocateAndUpload(proxyOffsets, &proxyOffsetsBuffer);
    }
    if (result == Result::kSuccess) {
      result = allocateElements<std::uint64_t>(
          static_cast<std::uint32_t>(totalPairCount == 0 ? 1 : totalPairCount), &pairIdsBuffer);
    }
    if (result == Result::kSuccess) {
      result = allocateElements<std::uint64_t>(
          static_cast<std::uint32_t>(totalProxyCount == 0 ? 1 : totalProxyCount), &proxyIdsBuffer);
    }
    if (result != Result::kSuccess) {
      const Result cleanupResult = cleanup();
      if (cleanupResult != Result::kSuccess) {
        return setTerminal(cleanupResult);
      }
      return result;
    }

    const WriteCollisionContactsKernelArgs writeArguments{
        positions_,
        sortedSpatialKeys_,
        sortedSpatialValues_,
        colliderProxies_,
        pairContactCounts_,
        proxyContactCounts_,
        pairOffsetsBuffer,
        proxyOffsetsBuffer,
        pairIdsBuffer,
        proxyIdsBuffer,
        numericalStatus_,
        particleCount_,
        proxyCount_,
        static_cast<std::uint32_t>(totalPairCount),
        static_cast<std::uint32_t>(totalProxyCount),
        particleRadius_,
        collisionInverseCellWidth_,
        excludedClothPairKeys_,
        excludedClothConstraintIds_,
        clothActiveFlags_,
        excludedClothPairCount_,
    };
    result = enqueue(KernelId::kWriteCollisionContacts, writeArguments, particleCount_);
    if (result == Result::kSuccess) {
      result = synchronizeAndCheckNumericalStatus();
    }
    if (result != Result::kSuccess) {
      const Result cleanupResult = cleanup();
      if (cleanupResult != Result::kSuccess) {
        return setTerminal(cleanupResult);
      }
      return result;
    }

    try {
      diagnostics.particlePairIds.resize(static_cast<std::size_t>(totalPairCount));
      diagnostics.particleProxyIds.resize(static_cast<std::size_t>(totalProxyCount));
    } catch (const std::bad_alloc&) {
      const Result cleanupResult = cleanup();
      if (cleanupResult != Result::kSuccess) {
        return setTerminal(cleanupResult);
      }
      return Result::kOutOfMemory;
    } catch (...) {
      const Result cleanupResult = cleanup();
      if (cleanupResult != Result::kSuccess) {
        return setTerminal(cleanupResult);
      }
      return Result::kBackendError;
    }
    if (!diagnostics.particlePairIds.empty()) {
      result =
          backend_->download(pairIdsBuffer, 0, diagnostics.particlePairIds.data(),
                             diagnostics.particlePairIds.size() * sizeof(ParticlePairContactId));
    }
    if (result == Result::kSuccess && !diagnostics.particleProxyIds.empty()) {
      result =
          backend_->download(proxyIdsBuffer, 0, diagnostics.particleProxyIds.data(),
                             diagnostics.particleProxyIds.size() * sizeof(ParticleProxyContactId));
    }
    const Result cleanupResult = cleanup();
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }
    if (cleanupResult != Result::kSuccess) {
      return setTerminal(cleanupResult);
    }

    std::sort(diagnostics.particlePairIds.begin(), diagnostics.particlePairIds.end());
    std::sort(diagnostics.particleProxyIds.begin(), diagnostics.particleProxyIds.end());
    *outDiagnostics = std::move(diagnostics);
    return Result::kSuccess;
  }

  [[nodiscard]] std::size_t particleCount() const noexcept { return particleCount_; }
  [[nodiscard]] std::size_t constraintCount() const noexcept { return constraintCount_; }
  [[nodiscard]] std::size_t clothConstraintCount() const noexcept { return clothConstraintCount_; }
  [[nodiscard]] std::size_t bendConstraintCount() const noexcept { return bendConstraintCount_; }
  [[nodiscard]] std::size_t renderVertexCount() const noexcept { return renderVertexCount_; }
  [[nodiscard]] RenderOutputBuffers renderOutputBuffers() const noexcept {
    return RenderOutputBuffers{renderPositions_, renderNormals_, renderVertexCount_};
  }
  [[nodiscard]] const CutDetails& lastCutDetails() const noexcept { return lastCutDetails_; }
  [[nodiscard]] const std::vector<std::uint32_t>& particleActiveFlags() const noexcept {
    return particleActiveFlags_;
  }
  [[nodiscard]] BackendStats backendStats() const noexcept {
    return backend_ == nullptr ? BackendStats{} : backend_->stats();
  }
  [[nodiscard]] float accumulatedTime() const noexcept { return accumulatedTime_; }
  [[nodiscard]] std::uint64_t completedSubstepCount() const noexcept {
    return completedSubstepCount_;
  }
  [[nodiscard]] std::uint64_t enqueuedLambdaClearCount() const noexcept {
    return enqueuedLambdaClearCount_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& constraintOrder() const noexcept {
    return constraintOrder_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& colorOffsets() const noexcept {
    return colorOffsets_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& clothConstraintOrder() const noexcept {
    return clothConstraintOrder_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& clothColorOffsets() const noexcept {
    return clothColorOffsets_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& bendConstraintOrder() const noexcept {
    return bendConstraintOrder_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& bendColorOffsets() const noexcept {
    return bendColorOffsets_;
  }

 private:
  [[nodiscard]] Result setTerminal(Result result) noexcept {
    terminalResult_ = result;
    return result;
  }

  [[nodiscard]] Result synchronizeAndCheckNumericalStatus() noexcept {
    if (terminalResult_ != Result::kSuccess) {
      return terminalResult_;
    }
    if (backend_ == nullptr || !static_cast<bool>(numericalStatus_)) {
      return setTerminal(Result::kBackendError);
    }

    Result result = backend_->sync();
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }

    std::uint32_t numericalStatus = 0;
    result = backend_->download(numericalStatus_, 0, &numericalStatus, sizeof(numericalStatus));
    if (result != Result::kSuccess) {
      return setTerminal(result);
    }
    if (numericalStatus != 0) {
      return setTerminal(Result::kNumericalFailure);
    }
    return Result::kSuccess;
  }

  [[nodiscard]] Result prewarmCollisionSortScratch() noexcept {
    // Block spatial conversion so initialization can exercise the exact CUB
    // dispatch and reserve its fixed-count scratch without changing when an
    // out-of-range source position becomes a numerical failure. A temporary
    // status buffer preserves the canonical sticky status as write-once zero.
    const std::uint32_t blockedStatus = 1;
    Buffer prewarmStatus{};
    Result result =
        backend_->allocate(sizeof(blockedStatus), BufferUsage::kStorage, &prewarmStatus);
    if (result == Result::kSuccess) {
      result = backend_->upload(prewarmStatus, 0, &blockedStatus, sizeof(blockedStatus));
    }

    if (result == Result::kSuccess) {
      const BuildSpatialHashKernelArgs arguments{
          positions_,         unsortedSpatialKeys_,       unsortedSpatialValues_,
          sortedSpatialKeys_, sortedSpatialValues_,       prewarmStatus,
          particleCount_,     collisionInverseCellWidth_,
      };
      result = enqueue(KernelId::kBuildSpatialHash, arguments, particleCount_);
      if (result == Result::kSuccess) {
        result = backend_->sync();
      }
    }

    if (static_cast<bool>(prewarmStatus)) {
      const Result cleanupResult = backend_->free(&prewarmStatus);
      if (cleanupResult != Result::kSuccess) {
        return cleanupResult;
      }
    }
    return result;
  }

  template <typename Element>
  [[nodiscard]] Result allocateAndUpload(const std::vector<Element>& source,
                                         Buffer* outBuffer) noexcept {
    if (source.empty()) {
      return Result::kSuccess;
    }
    if (source.size() > std::numeric_limits<std::size_t>::max() / sizeof(Element)) {
      return Result::kOutOfBounds;
    }

    const std::size_t sizeBytes = source.size() * sizeof(Element);
    Result result = backend_->allocate(sizeBytes, BufferUsage::kStorage, outBuffer);
    if (result == Result::kSuccess) {
      result = backend_->upload(*outBuffer, 0, source.data(), sizeBytes);
      if (result != Result::kSuccess) {
        const Result uploadResult = result;
        const Result rollbackResult = backend_->free(outBuffer);
        if (rollbackResult != Result::kSuccess) {
          return setTerminal(rollbackResult);
        }
        return setTerminal(uploadResult);
      }
    }
    return result;
  }

  template <typename Element>
  [[nodiscard]] Result allocateAndUploadWithCapacity(const std::vector<Element>& source,
                                                     std::uint32_t capacity,
                                                     Buffer* outBuffer) noexcept {
    if (capacity == 0) {
      return source.empty() ? Result::kSuccess : Result::kOutOfBounds;
    }
    if (source.size() > capacity ||
        capacity > std::numeric_limits<std::size_t>::max() / sizeof(Element)) {
      return Result::kOutOfBounds;
    }
    Result result = backend_->allocate(static_cast<std::size_t>(capacity) * sizeof(Element),
                                       BufferUsage::kStorage, outBuffer);
    if (result == Result::kSuccess && !source.empty()) {
      result = backend_->upload(*outBuffer, 0, source.data(), source.size() * sizeof(Element));
      if (result != Result::kSuccess) {
        const Result uploadResult = result;
        const Result rollbackResult = backend_->free(outBuffer);
        if (rollbackResult != Result::kSuccess) {
          return setTerminal(rollbackResult);
        }
        return setTerminal(uploadResult);
      }
    }
    return result;
  }

  template <typename Element>
  [[nodiscard]] Result uploadVector(const Buffer& destination,
                                    const std::vector<Element>& source) noexcept {
    if (source.empty()) {
      return Result::kSuccess;
    }
    return backend_->upload(destination, 0, source.data(), source.size() * sizeof(Element));
  }

  template <typename Element>
  [[nodiscard]] Result allocateElements(std::uint32_t elementCount, Buffer* outBuffer) noexcept {
    if (elementCount == 0 ||
        elementCount > std::numeric_limits<std::size_t>::max() / sizeof(Element)) {
      return elementCount == 0 ? Result::kSuccess : Result::kOutOfBounds;
    }
    return backend_->allocate(static_cast<std::size_t>(elementCount) * sizeof(Element),
                              BufferUsage::kStorage, outBuffer);
  }

  template <typename Element>
  [[nodiscard]] Result downloadBuffer(const Buffer& source,
                                      std::vector<Element>* destination) noexcept {
    if (destination->empty()) {
      return Result::kSuccess;
    }
    return backend_->download(source, 0, destination->data(),
                              destination->size() * sizeof(Element));
  }

  template <typename Arguments>
  [[nodiscard]] Result enqueue(KernelId kernel, const Arguments& arguments,
                               std::uint32_t elementCount) noexcept {
    const KernelArg kernelArgument = asKernelArg(arguments);
    const DispatchDesc dispatch = makeDispatch(kernel, &kernelArgument, elementCount);
    return backend_->dispatch(dispatch);
  }

  [[nodiscard]] Result enqueueFixedSubstep() noexcept {
    Result result = Result::kSuccess;
    if (constraintCount_ != 0) {
      const ClearLambdasKernelArgs clearArguments{
          lambdas_,
          numericalStatus_,
          constraintCount_,
      };
      result = enqueue(KernelId::kClearLambdas, clearArguments, constraintCount_);
      if (result != Result::kSuccess) {
        return result;
      }
      ++enqueuedLambdaClearCount_;
    }
    if (clothConstraintCount_ != 0) {
      const ClearLambdasKernelArgs clearArguments{
          clothLambdas_,
          numericalStatus_,
          clothConstraintCount_,
      };
      result = enqueue(KernelId::kClearLambdas, clearArguments, clothConstraintCount_);
      if (result != Result::kSuccess) {
        return result;
      }
      ++enqueuedLambdaClearCount_;
    }
    if (bendConstraintCount_ != 0) {
      const ClearLambdasKernelArgs clearArguments{
          bendLambdas_,
          numericalStatus_,
          bendConstraintCount_,
      };
      result = enqueue(KernelId::kClearLambdas, clearArguments, bendConstraintCount_);
      if (result != Result::kSuccess) {
        return result;
      }
      ++enqueuedLambdaClearCount_;
    }

    if (particleCount_ != 0) {
      const IntegrateKernelArgs integrateArguments{
          positions_,       previousPositions_, velocities_,           inverseMasses_,
          numericalStatus_, particleCount_,     config_.fixedTimeStep, config_.gravity,
      };
      result = enqueue(KernelId::kIntegrate, integrateArguments, particleCount_);
      if (result != Result::kSuccess) {
        return result;
      }
    }

    if (particleCount_ != 0) {
      const ApplyKinematicTargetsKernelArgs targetArguments{
          positions_,
          kinematicTargetPositionsBuffer_,
          kinematicTargetActiveFlagsBuffer_,
          numericalStatus_,
          particleCount_,
      };
      result = enqueue(KernelId::kApplyKinematicTargets, targetArguments, particleCount_);
      if (result != Result::kSuccess) {
        return result;
      }
    }

    if (clothConstraintCount_ != 0) {
      const ClassifyClothTearsKernelArgs tearArguments{
          positions_,
          clothParticleAIds_,
          clothParticleBIds_,
          clothRestLengthSquared_,
          clothBreakLengthSquared_,
          clothActiveFlags_,
          numericalStatus_,
          particleCount_,
          clothConstraintCount_,
      };
      result = enqueue(KernelId::kClassifyClothTears, tearArguments, clothConstraintCount_);
      if (result != Result::kSuccess) {
        return result;
      }
    }

    for (std::uint32_t iteration = 0; iteration < config_.solverIterations; ++iteration) {
      for (std::size_t color = 0; color + 1 < colorOffsets_.size(); ++color) {
        const std::uint32_t begin = colorOffsets_[color];
        const std::uint32_t end = colorOffsets_[color + 1];
        const std::uint32_t colorCount = end - begin;
        if (colorCount == 0) {
          continue;
        }
        const SolveDistanceKernelArgs solveArguments{
            positions_,
            inverseMasses_,
            particleAIds_,
            particleBIds_,
            restLengths_,
            compliances_,
            lambdas_,
            {},
            constraintOrderBuffer_,
            numericalStatus_,
            particleCount_,
            constraintCount_,
            begin,
            colorCount,
            0,
            config_.fixedTimeStep,
        };
        result = enqueue(KernelId::kSolveDistance, solveArguments, colorCount);
        if (result != Result::kSuccess) {
          return result;
        }
      }

      for (std::size_t color = 0; color + 1 < clothColorOffsets_.size(); ++color) {
        const std::uint32_t begin = clothColorOffsets_[color];
        const std::uint32_t end = clothColorOffsets_[color + 1];
        const std::uint32_t colorCount = end - begin;
        if (colorCount == 0) {
          continue;
        }
        const SolveDistanceKernelArgs solveArguments{
            positions_,
            inverseMasses_,
            clothParticleAIds_,
            clothParticleBIds_,
            clothRestLengths_,
            clothCompliances_,
            clothLambdas_,
            clothActiveFlags_,
            clothConstraintOrderBuffer_,
            numericalStatus_,
            particleCount_,
            clothConstraintCount_,
            begin,
            colorCount,
            1,
            config_.fixedTimeStep,
        };
        result = enqueue(KernelId::kSolveDistance, solveArguments, colorCount);
        if (result != Result::kSuccess) {
          return result;
        }
      }

      for (std::size_t color = 0; color + 1 < bendColorOffsets_.size(); ++color) {
        const std::uint32_t begin = bendColorOffsets_[color];
        const std::uint32_t end = bendColorOffsets_[color + 1];
        const std::uint32_t colorCount = end - begin;
        if (colorCount == 0) {
          continue;
        }
        const SolveBendKernelArgs solveArguments{
            positions_,
            inverseMasses_,
            bendOppositeAIds_,
            bendOppositeBIds_,
            bendEdgeAIds_,
            bendEdgeBIds_,
            bendSupportingClothConstraintIds_,
            clothActiveFlags_,
            bendK0_,
            bendK1_,
            bendK2_,
            bendK3_,
            bendQScales_,
            bendRestEnergies_,
            bendRestGeometryValidFlags_,
            bendCompliances_,
            bendLambdas_,
            bendConstraintOrderBuffer_,
            numericalStatus_,
            particleCount_,
            bendConstraintCount_,
            clothConstraintCount_,
            begin,
            colorCount,
            config_.fixedTimeStep,
        };
        result = enqueue(KernelId::kSolveBend, solveArguments, colorCount);
        if (result != Result::kSuccess) {
          return result;
        }
      }

      if (particleRadius_ > 0.0F && particleCount_ != 0) {
        const BuildSpatialHashKernelArgs buildArguments{
            positions_,         unsortedSpatialKeys_,       unsortedSpatialValues_,
            sortedSpatialKeys_, sortedSpatialValues_,       numericalStatus_,
            particleCount_,     collisionInverseCellWidth_,
        };
        result = enqueue(KernelId::kBuildSpatialHash, buildArguments, particleCount_);
        if (result != Result::kSuccess) {
          return result;
        }

        const SolveCollisionsKernelArgs solveCollisionArguments{
            positions_,
            collisionScratchPositions_,
            inverseMasses_,
            sortedSpatialKeys_,
            sortedSpatialValues_,
            colliderProxies_,
            numericalStatus_,
            particleCount_,
            proxyCount_,
            particleRadius_,
            collisionInverseCellWidth_,
            excludedClothPairKeys_,
            excludedClothConstraintIds_,
            clothActiveFlags_,
            excludedClothPairCount_,
        };
        result = enqueue(KernelId::kSolveCollisions, solveCollisionArguments, particleCount_);
        if (result != Result::kSuccess) {
          return result;
        }
        std::swap(positions_, collisionScratchPositions_);
      }

      if (particleCount_ != 0) {
        const ApplyKinematicTargetsKernelArgs targetArguments{
            positions_,
            kinematicTargetPositionsBuffer_,
            kinematicTargetActiveFlagsBuffer_,
            numericalStatus_,
            particleCount_,
        };
        result = enqueue(KernelId::kApplyKinematicTargets, targetArguments, particleCount_);
        if (result != Result::kSuccess) {
          return result;
        }
      }
    }

    if (particleCount_ != 0) {
      const UpdateVelocityKernelArgs updateArguments{
          positions_,
          previousPositions_,
          velocities_,
          inverseMasses_,
          numericalStatus_,
          particleCount_,
          1.0F / config_.fixedTimeStep,
      };
      result = enqueue(KernelId::kUpdateVelocity, updateArguments, particleCount_);
    }
    if (result == Result::kSuccess && renderVertexCount_ != 0) {
      const EvaluateRenderBindingsKernelArgs renderArguments{
          positions_,       renderParticleAIds_, renderParticleBIds_, renderParticleCIds_,
          renderWeightsA_,  renderWeightsB_,     renderWeightsC_,     renderPositions_,
          numericalStatus_, particleCount_,      renderVertexCount_,
      };
      result = enqueue(KernelId::kEvaluateRenderBindings, renderArguments, renderVertexCount_);
    }
    if (result == Result::kSuccess && renderVertexCount_ != 0 && renderTriangleCount_ != 0) {
      const RebuildRenderNormalsKernelArgs normalArguments{
          renderPositions_,         renderTriangleVertexIds_, renderVertexTriangleOffsets_,
          renderVertexTriangleIds_, renderNormals_,           numericalStatus_,
          renderVertexCount_,       renderTriangleCount_,
      };
      result = enqueue(KernelId::kRebuildRenderNormals, normalArguments, renderVertexCount_);
    }
    return result;
  }

  std::unique_ptr<Backend> backend_;
  WorldConfig config_{};
  Buffer positions_{};
  Buffer previousPositions_{};
  Buffer velocities_{};
  Buffer inverseMasses_{};
  Buffer kinematicTargetPositionsBuffer_{};
  Buffer kinematicTargetActiveFlagsBuffer_{};
  Buffer particleAIds_{};
  Buffer particleBIds_{};
  Buffer restLengths_{};
  Buffer compliances_{};
  Buffer lambdas_{};
  Buffer constraintOrderBuffer_{};
  Buffer clothParticleAIds_{};
  Buffer clothParticleBIds_{};
  Buffer clothRestLengths_{};
  Buffer clothRestLengthSquared_{};
  Buffer clothCompliances_{};
  Buffer clothBreakThresholds_{};
  Buffer clothBreakLengthSquared_{};
  Buffer clothDirections_{};
  Buffer clothLambdas_{};
  Buffer clothActiveFlags_{};
  Buffer excludedClothPairKeys_{};
  Buffer excludedClothConstraintIds_{};
  Buffer clothConstraintOrderBuffer_{};
  Buffer bendOppositeAIds_{};
  Buffer bendOppositeBIds_{};
  Buffer bendEdgeAIds_{};
  Buffer bendEdgeBIds_{};
  Buffer bendSupportingClothConstraintIds_{};
  Buffer bendK0_{};
  Buffer bendK1_{};
  Buffer bendK2_{};
  Buffer bendK3_{};
  Buffer bendQScales_{};
  Buffer bendRestEnergies_{};
  Buffer bendRestGeometryValidFlags_{};
  Buffer bendCompliances_{};
  Buffer bendLambdas_{};
  Buffer bendConstraintOrderBuffer_{};
  Buffer renderParticleAIds_{};
  Buffer renderParticleBIds_{};
  Buffer renderParticleCIds_{};
  Buffer renderWeightsA_{};
  Buffer renderWeightsB_{};
  Buffer renderWeightsC_{};
  Buffer renderPositions_{};
  Buffer renderTriangleVertexIds_{};
  Buffer renderVertexTriangleOffsets_{};
  Buffer renderVertexTriangleIds_{};
  Buffer renderNormals_{};
  Buffer collisionScratchPositions_{};
  Buffer unsortedSpatialKeys_{};
  Buffer unsortedSpatialValues_{};
  Buffer sortedSpatialKeys_{};
  Buffer sortedSpatialValues_{};
  Buffer colliderProxies_{};
  Buffer pairContactCounts_{};
  Buffer proxyContactCounts_{};
  Buffer numericalStatus_{};
  std::vector<std::uint32_t> constraintOrder_;
  std::vector<std::uint32_t> colorOffsets_;
  std::vector<std::uint32_t> clothConstraintOrder_;
  std::vector<std::uint32_t> clothColorOffsets_;
  std::vector<std::uint32_t> bendConstraintOrder_;
  std::vector<std::uint32_t> bendColorOffsets_;
  std::vector<std::uint32_t> cutSplitFlags_;
  std::vector<std::uint32_t> particleActiveFlags_;
  std::vector<Vec3> kinematicTargetPositions_;
  std::vector<std::uint32_t> kinematicTargetActiveFlags_;
  CutDetails lastCutDetails_;
  std::uint32_t particleCount_ = 0;
  std::uint32_t initialParticleCount_ = 0;
  std::uint32_t particleCapacity_ = 0;
  std::uint32_t constraintCount_ = 0;
  std::uint32_t clothConstraintCount_ = 0;
  std::uint32_t bendConstraintCount_ = 0;
  std::uint32_t renderVertexCount_ = 0;
  std::uint32_t renderTriangleCount_ = 0;
  std::uint32_t proxyCount_ = 0;
  std::uint32_t excludedClothPairCount_ = 0;
  float particleRadius_ = 0.0F;
  float collisionInverseCellWidth_ = 0.0F;
  float accumulatedTime_ = 0.0F;
  std::uint64_t completedSubstepCount_ = 0;
  std::uint64_t enqueuedLambdaClearCount_ = 0;
  std::uint64_t nextCutId_ = 0;
  Result terminalResult_ = Result::kSuccess;
};

Result CudaDistancePipeline::create(const World& source,
                                    std::unique_ptr<CudaDistancePipeline>* outPipeline) noexcept {
  if (outPipeline == nullptr || *outPipeline != nullptr) {
    return Result::kInvalidArgument;
  }

  try {
    auto impl = std::make_unique<Impl>();
    const Result result = impl->initialize(source);
    if (result != Result::kSuccess) {
      return result;
    }
    *outPipeline = std::unique_ptr<CudaDistancePipeline>(new CudaDistancePipeline(std::move(impl)));
    return Result::kSuccess;
  } catch (const std::bad_alloc&) {
    return Result::kOutOfMemory;
  } catch (...) {
    return Result::kBackendError;
  }
}

CudaDistancePipeline::CudaDistancePipeline(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

CudaDistancePipeline::~CudaDistancePipeline() = default;

Result CudaDistancePipeline::step(float frameDeltaTime,
                                  std::uint32_t* outCompletedSubsteps) noexcept {
  return impl_->step(frameDeltaTime, outCompletedSubsteps);
}

Result CudaDistancePipeline::sync() noexcept { return impl_->sync(); }

Result CudaDistancePipeline::download(DistancePipelineSnapshot* outSnapshot) noexcept {
  return impl_->download(outSnapshot);
}

Result CudaDistancePipeline::downloadClothActiveFlags(
    std::vector<std::uint32_t>* outActiveFlags) noexcept {
  return impl_->downloadClothActiveFlags(outActiveFlags);
}

Result CudaDistancePipeline::downloadRenderPositions(std::vector<Vec3>* outPositions) noexcept {
  return impl_->downloadRenderPositions(outPositions);
}

Result CudaDistancePipeline::downloadRenderNormals(std::vector<Vec3>* outNormals) noexcept {
  return impl_->downloadRenderNormals(outNormals);
}

Result CudaDistancePipeline::cut(const CutQuery& query, CutResult* outResult) noexcept {
  return impl_->cut(query, outResult);
}

Result CudaDistancePipeline::setKinematicTargets(const KinematicTarget* targets,
                                                 std::size_t count) noexcept {
  return impl_->setKinematicTargets(targets, count);
}

Result CudaDistancePipeline::setColliderProxies(const ColliderProxy* proxies,
                                                std::size_t count) noexcept {
  return impl_->setColliderProxies(proxies, count);
}

Result CudaDistancePipeline::collectCollisionDiagnostics(
    CollisionDiagnostics* outDiagnostics) noexcept {
  return impl_->collectCollisionDiagnostics(outDiagnostics);
}

std::size_t CudaDistancePipeline::particleCount() const noexcept { return impl_->particleCount(); }

std::size_t CudaDistancePipeline::constraintCount() const noexcept {
  return impl_->constraintCount();
}

std::size_t CudaDistancePipeline::clothConstraintCount() const noexcept {
  return impl_->clothConstraintCount();
}

std::size_t CudaDistancePipeline::bendConstraintCount() const noexcept {
  return impl_->bendConstraintCount();
}

std::size_t CudaDistancePipeline::renderVertexCount() const noexcept {
  return impl_->renderVertexCount();
}

RenderOutputBuffers CudaDistancePipeline::renderOutputBuffers() const noexcept {
  return impl_->renderOutputBuffers();
}

const CutDetails& CudaDistancePipeline::lastCutDetails() const noexcept {
  return impl_->lastCutDetails();
}

const std::vector<std::uint32_t>& CudaDistancePipeline::particleActiveFlags() const noexcept {
  return impl_->particleActiveFlags();
}

BackendStats CudaDistancePipeline::backendStats() const noexcept { return impl_->backendStats(); }

float CudaDistancePipeline::accumulatedTime() const noexcept { return impl_->accumulatedTime(); }

std::uint64_t CudaDistancePipeline::completedSubstepCount() const noexcept {
  return impl_->completedSubstepCount();
}

std::uint64_t CudaDistancePipeline::enqueuedLambdaClearCount() const noexcept {
  return impl_->enqueuedLambdaClearCount();
}

const std::vector<std::uint32_t>& CudaDistancePipeline::constraintOrder() const noexcept {
  return impl_->constraintOrder();
}

const std::vector<std::uint32_t>& CudaDistancePipeline::colorOffsets() const noexcept {
  return impl_->colorOffsets();
}

const std::vector<std::uint32_t>& CudaDistancePipeline::clothConstraintOrder() const noexcept {
  return impl_->clothConstraintOrder();
}

const std::vector<std::uint32_t>& CudaDistancePipeline::clothColorOffsets() const noexcept {
  return impl_->clothColorOffsets();
}

const std::vector<std::uint32_t>& CudaDistancePipeline::bendConstraintOrder() const noexcept {
  return impl_->bendConstraintOrder();
}

const std::vector<std::uint32_t>& CudaDistancePipeline::bendColorOffsets() const noexcept {
  return impl_->bendColorOffsets();
}

}  // namespace apx::compute
