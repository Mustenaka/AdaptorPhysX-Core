#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cub/device/device_radix_sort.cuh>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <utility>

#include "compute/bend_kernel_args.h"
#include "compute/collision_kernel_args.h"
#include "compute/cuda/cuda_backend.h"
#include "compute/distance_kernel_args.h"
#include "compute/kinematic_target_kernel_args.h"
#include "compute/render_mapping_kernel_args.h"
#include "compute/tear_kernel_args.h"
#include "core/collision/collider_proxy.h"
#include "core/collision/spatial_hash.h"

namespace apx::compute {
namespace {

constexpr std::uint32_t kReductionBlockSize = 256;
constexpr std::uint32_t kMaximumReductionBlocks = 65535;
constexpr std::uint32_t kMaximumThreadsPerBlock = 1024;

__global__ void probeKernel() {}

__device__ void reportNumericalFailure(std::uint32_t* numericalStatus) {
  atomicExch(numericalStatus, 1U);
}

__device__ bool isFiniteVec3(Vec3 value) {
  return isfinite(value.x) && isfinite(value.y) && isfinite(value.z);
}

__global__ void integrateKernel(Vec3* positions, Vec3* previousPositions, Vec3* velocities,
                                const float* inverseMasses, std::uint32_t particleCount,
                                float deltaTime, Vec3 gravity, std::uint32_t* numericalStatus) {
  const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (particleIndex >= particleCount || *numericalStatus != 0 ||
      inverseMasses[particleIndex] == 0.0F) {
    return;
  }

  const Vec3 previousPosition = positions[particleIndex];
  const Vec3 previousVelocity = velocities[particleIndex];
  const Vec3 nextVelocity{
      previousVelocity.x + gravity.x * deltaTime,
      previousVelocity.y + gravity.y * deltaTime,
      previousVelocity.z + gravity.z * deltaTime,
  };
  const Vec3 nextPosition{
      previousPosition.x + nextVelocity.x * deltaTime,
      previousPosition.y + nextVelocity.y * deltaTime,
      previousPosition.z + nextVelocity.z * deltaTime,
  };
  if (!isFiniteVec3(nextVelocity) || !isFiniteVec3(nextPosition)) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  previousPositions[particleIndex] = previousPosition;
  velocities[particleIndex] = nextVelocity;
  positions[particleIndex] = nextPosition;
}

__global__ void applyKinematicTargetsKernel(Vec3* positions, const Vec3* targetPositions,
                                            const std::uint32_t* targetActiveFlags,
                                            std::uint32_t particleCount,
                                            std::uint32_t* numericalStatus) {
  const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (particleIndex >= particleCount || *numericalStatus != 0 ||
      targetActiveFlags[particleIndex] == 0U) {
    return;
  }
  const Vec3 target = targetPositions[particleIndex];
  if (!isFiniteVec3(target)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  // One thread owns one stable particle ID; no floating-point atomics.
  positions[particleIndex] = target;
}

__global__ void clearLambdasKernel(float* lambdas, std::uint32_t constraintCount,
                                   const std::uint32_t* numericalStatus) {
  const std::size_t constraintIndex =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (constraintIndex < constraintCount && *numericalStatus == 0) {
    lambdas[constraintIndex] = 0.0F;
  }
}

__global__ void solveDistanceKernel(
    Vec3* positions, const float* inverseMasses, const std::uint32_t* particleAIds,
    const std::uint32_t* particleBIds, const float* restLengths, const float* compliances,
    float* lambdas, const std::uint32_t* activeFlags, const std::uint32_t* constraintOrder,
    std::uint32_t particleCount, std::uint32_t constraintCount, std::uint32_t orderOffset,
    std::uint32_t colorConstraintCount, float deltaTime, std::uint32_t* numericalStatus) {
  const std::size_t colorIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (colorIndex >= colorConstraintCount || *numericalStatus != 0) {
    return;
  }

  const std::uint32_t constraintIndex = constraintOrder[orderOffset + colorIndex];
  if (constraintIndex >= constraintCount) {
    return;
  }
  if (activeFlags != nullptr && activeFlags[constraintIndex] == 0) {
    return;
  }
  const std::uint32_t particleA = particleAIds[constraintIndex];
  const std::uint32_t particleB = particleBIds[constraintIndex];
  if (particleA >= particleCount || particleB >= particleCount) {
    return;
  }

  const Vec3 positionA = positions[particleA];
  const Vec3 positionB = positions[particleB];
  const Vec3 delta{
      positionA.x - positionB.x,
      positionA.y - positionB.y,
      positionA.z - positionB.z,
  };
  const float distanceSquared = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
  if (!isfinite(distanceSquared)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  if (distanceSquared == 0.0F) {
    return;
  }

  const float distance = sqrtf(distanceSquared);
  const Vec3 normal{
      delta.x / distance,
      delta.y / distance,
      delta.z / distance,
  };
  const float inverseMassA = inverseMasses[particleA];
  const float inverseMassB = inverseMasses[particleB];
  const float deltaTimeSquared = deltaTime * deltaTime;
  const float alphaTilde = compliances[constraintIndex] / deltaTimeSquared;
  const float denominator = inverseMassA + inverseMassB + alphaTilde;
  if (!isfinite(alphaTilde) || !isfinite(denominator)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  if (denominator == 0.0F) {
    return;
  }

  const float constraintValue = distance - restLengths[constraintIndex];
  const float previousLambda = lambdas[constraintIndex];
  const float deltaLambda = (-constraintValue - alphaTilde * previousLambda) / denominator;
  const float nextLambda = previousLambda + deltaLambda;
  const Vec3 nextPositionA{
      positionA.x + inverseMassA * deltaLambda * normal.x,
      positionA.y + inverseMassA * deltaLambda * normal.y,
      positionA.z + inverseMassA * deltaLambda * normal.z,
  };
  const Vec3 nextPositionB{
      positionB.x - inverseMassB * deltaLambda * normal.x,
      positionB.y - inverseMassB * deltaLambda * normal.y,
      positionB.z - inverseMassB * deltaLambda * normal.z,
  };
  if (!isfinite(nextLambda) || !isFiniteVec3(nextPositionA) || !isFiniteVec3(nextPositionB)) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  // Graph coloring gives every particle at most one writer in this launch.
  // Fixed particles, including inverse-mass negative zero, remain bit-exact.
  lambdas[constraintIndex] = nextLambda;
  if (inverseMassA > 0.0F) {
    positions[particleA] = nextPositionA;
  }
  if (inverseMassB > 0.0F) {
    positions[particleB] = nextPositionB;
  }
}

__global__ void classifyClothTearsKernel(
    const Vec3* positions, const std::uint32_t* particleAIds, const std::uint32_t* particleBIds,
    const float* restLengthSquared, const float* breakLengthSquared, std::uint32_t* activeFlags,
    std::uint32_t particleCount, std::uint32_t constraintCount, std::uint32_t* numericalStatus) {
  const std::size_t constraintIndex =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (constraintIndex >= constraintCount || activeFlags[constraintIndex] == 0) {
    return;
  }

  const std::uint32_t particleA = particleAIds[constraintIndex];
  const std::uint32_t particleB = particleBIds[constraintIndex];
  if (particleA >= particleCount || particleB >= particleCount || particleA == particleB) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  const Vec3 positionA = positions[particleA];
  const Vec3 positionB = positions[particleB];
  const float deltaX = positionA.x - positionB.x;
  const float deltaY = positionA.y - positionB.y;
  const float deltaZ = positionA.z - positionB.z;
  const float currentLengthSquared = deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ;
  if (!isfinite(currentLengthSquared)) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  if (currentLengthSquared >= restLengthSquared[constraintIndex] &&
      currentLengthSquared >= breakLengthSquared[constraintIndex]) {
    activeFlags[constraintIndex] = 0;
  }
}

__global__ void evaluateRenderBindingsKernel(
    const Vec3* positions, const std::uint32_t* particleAIds, const std::uint32_t* particleBIds,
    const std::uint32_t* particleCIds, const float* weightsA, const float* weightsB,
    const float* weightsC, Vec3* renderPositions, std::uint32_t particleCount,
    std::uint32_t bindingCount, std::uint32_t* numericalStatus) {
  const std::size_t bindingIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bindingIndex >= bindingCount || *numericalStatus != 0) {
    return;
  }

  const std::uint32_t particleA = particleAIds[bindingIndex];
  const std::uint32_t particleB = particleBIds[bindingIndex];
  const std::uint32_t particleC = particleCIds[bindingIndex];
  if (particleA >= particleCount || particleB >= particleCount || particleC >= particleCount ||
      particleA == particleB || particleA == particleC || particleB == particleC) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  const Vec3 positionA = positions[particleA];
  const Vec3 positionB = positions[particleB];
  const Vec3 positionC = positions[particleC];
  const Vec3 renderPosition{
      positionA.x * weightsA[bindingIndex] + positionB.x * weightsB[bindingIndex] +
          positionC.x * weightsC[bindingIndex],
      positionA.y * weightsA[bindingIndex] + positionB.y * weightsB[bindingIndex] +
          positionC.y * weightsC[bindingIndex],
      positionA.z * weightsA[bindingIndex] + positionB.z * weightsB[bindingIndex] +
          positionC.z * weightsC[bindingIndex],
  };
  if (!isFiniteVec3(renderPosition)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  // Every binding ID owns exactly one output element.
  renderPositions[bindingIndex] = renderPosition;
}

__global__ void rebuildRenderNormalsKernel(const Vec3* renderPositions,
                                           const std::uint32_t* triangleVertexIds,
                                           const std::uint32_t* vertexTriangleOffsets,
                                           const std::uint32_t* vertexTriangleIds,
                                           Vec3* renderNormals, std::uint32_t renderVertexCount,
                                           std::uint32_t triangleCount,
                                           std::uint32_t* numericalStatus) {
  const std::size_t vertexIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vertexIndex >= renderVertexCount || *numericalStatus != 0) {
    return;
  }

  Vec3 sum{};
  const std::uint32_t begin = vertexTriangleOffsets[vertexIndex];
  const std::uint32_t end = vertexTriangleOffsets[vertexIndex + 1U];
  for (std::uint32_t adjacencyIndex = begin; adjacencyIndex < end; ++adjacencyIndex) {
    const std::uint32_t triangleIndex = vertexTriangleIds[adjacencyIndex];
    if (triangleIndex >= triangleCount) {
      reportNumericalFailure(numericalStatus);
      return;
    }
    const std::uint32_t vertexA = triangleVertexIds[triangleIndex * 3U];
    const std::uint32_t vertexB = triangleVertexIds[triangleIndex * 3U + 1U];
    const std::uint32_t vertexC = triangleVertexIds[triangleIndex * 3U + 2U];
    if (vertexA >= renderVertexCount || vertexB >= renderVertexCount ||
        vertexC >= renderVertexCount) {
      reportNumericalFailure(numericalStatus);
      return;
    }
    const Vec3 a = renderPositions[vertexA];
    const Vec3 b = renderPositions[vertexB];
    const Vec3 c = renderPositions[vertexC];
    const float abX = b.x - a.x;
    const float abY = b.y - a.y;
    const float abZ = b.z - a.z;
    const float acX = c.x - a.x;
    const float acY = c.y - a.y;
    const float acZ = c.z - a.z;
    const Vec3 face{
        abY * acZ - abZ * acY,
        abZ * acX - abX * acZ,
        abX * acY - abY * acX,
    };
    sum = Vec3{sum.x + face.x, sum.y + face.y, sum.z + face.z};
  }

  const float squaredLength = sum.x * sum.x + sum.y * sum.y + sum.z * sum.z;
  if (!isfinite(squaredLength)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  if (squaredLength == 0.0F) {
    renderNormals[vertexIndex] = Vec3{};
    return;
  }
  const float inverseLength = 1.0F / sqrtf(squaredLength);
  const Vec3 normal{sum.x * inverseLength, sum.y * inverseLength, sum.z * inverseLength};
  if (!isFiniteVec3(normal)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  // Each render vertex is the unique writer; incident triangles are CSR-sorted.
  renderNormals[vertexIndex] = normal;
}

__global__ void updateVelocityKernel(const Vec3* positions, const Vec3* previousPositions,
                                     Vec3* velocities, const float* inverseMasses,
                                     std::uint32_t particleCount, float inverseDeltaTime,
                                     std::uint32_t* numericalStatus) {
  const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (particleIndex >= particleCount || *numericalStatus != 0 ||
      inverseMasses[particleIndex] == 0.0F) {
    return;
  }

  const Vec3 position = positions[particleIndex];
  const Vec3 previousPosition = previousPositions[particleIndex];
  const Vec3 nextVelocity{
      (position.x - previousPosition.x) * inverseDeltaTime,
      (position.y - previousPosition.y) * inverseDeltaTime,
      (position.z - previousPosition.z) * inverseDeltaTime,
  };
  if (!isFiniteVec3(nextVelocity)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  velocities[particleIndex] = nextVelocity;
}

constexpr std::uint64_t kSpatialFnvOffsetBasis = UINT64_C(14695981039346656037);
constexpr std::uint64_t kSpatialFnvPrime = UINT64_C(1099511628211);

__device__ std::uint64_t appendSpatialHashWord(std::uint64_t hash, std::int32_t value) {
  hash ^= static_cast<std::uint32_t>(value);
  return hash * kSpatialFnvPrime;
}

__device__ std::uint64_t spatialCellHashDevice(std::int32_t x, std::int32_t y, std::int32_t z) {
  std::uint64_t hash = kSpatialFnvOffsetBasis;
  hash = appendSpatialHashWord(hash, x);
  hash = appendSpatialHashWord(hash, y);
  return appendSpatialHashWord(hash, z);
}

__device__ bool convertSpatialCoordinate(float scaled, std::int32_t* outCoordinate) {
  if (!isfinite(scaled)) {
    return false;
  }
  const float floored = floorf(scaled);
  const double widened = static_cast<double>(floored);
  if (widened < -2147483648.0 || widened > 2147483647.0) {
    return false;
  }
  *outCoordinate = static_cast<std::int32_t>(floored);
  return true;
}

__device__ bool positionToSpatialCellDevice(Vec3 position, float inverseCellWidth,
                                            SpatialHashValue* outCell) {
  if (!isFiniteVec3(position) || !isfinite(inverseCellWidth) || inverseCellWidth <= 0.0F) {
    return false;
  }
  SpatialHashValue cell{};
  if (!convertSpatialCoordinate(position.x * inverseCellWidth, &cell.x) ||
      !convertSpatialCoordinate(position.y * inverseCellWidth, &cell.y) ||
      !convertSpatialCoordinate(position.z * inverseCellWidth, &cell.z)) {
    return false;
  }
  *outCell = cell;
  return true;
}

__device__ bool offsetSpatialCellDevice(const SpatialHashValue& source, std::int32_t deltaX,
                                        std::int32_t deltaY, std::int32_t deltaZ,
                                        SpatialHashValue* outCell) {
  const long long x = static_cast<long long>(source.x) + deltaX;
  const long long y = static_cast<long long>(source.y) + deltaY;
  const long long z = static_cast<long long>(source.z) + deltaZ;
  if (x < -2147483648LL || x > 2147483647LL || y < -2147483648LL || y > 2147483647LL ||
      z < -2147483648LL || z > 2147483647LL) {
    return false;
  }
  *outCell = SpatialHashValue{static_cast<std::int32_t>(x), static_cast<std::int32_t>(y),
                              static_cast<std::int32_t>(z), source.objectId};
  return true;
}

__global__ void buildSpatialHashKernel(const Vec3* positions, std::uint64_t* keys,
                                       SpatialHashValue* values, std::uint32_t particleCount,
                                       float inverseCellWidth, std::uint32_t* numericalStatus) {
  const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (particleIndex >= particleCount) {
    return;
  }

  // CUB runs after this kernel even when another thread reports failure. Seed
  // every slot first so the sort never observes unwritten device memory.
  keys[particleIndex] = 0;
  values[particleIndex] = SpatialHashValue{0, 0, 0, static_cast<std::uint32_t>(particleIndex)};
  if (*numericalStatus != 0) {
    return;
  }

  SpatialHashValue cell{};
  if (!positionToSpatialCellDevice(positions[particleIndex], inverseCellWidth, &cell)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  cell.objectId = static_cast<std::uint32_t>(particleIndex);
  keys[particleIndex] = spatialCellHashDevice(cell.x, cell.y, cell.z);
  values[particleIndex] = cell;
}

__device__ Vec3 subtractVec3(Vec3 left, Vec3 right) {
  return Vec3{left.x - right.x, left.y - right.y, left.z - right.z};
}

__device__ Vec3 addVec3(Vec3 left, Vec3 right) {
  return Vec3{left.x + right.x, left.y + right.y, left.z + right.z};
}

__device__ Vec3 scaleVec3(Vec3 value, float factor) {
  return Vec3{value.x * factor, value.y * factor, value.z * factor};
}

__device__ float dotVec3(Vec3 left, Vec3 right) {
  return left.x * right.x + left.y * right.y + left.z * right.z;
}

__global__ void solveBendKernel(
    Vec3* positions, const float* inverseMasses, const std::uint32_t* oppositeAIds,
    const std::uint32_t* oppositeBIds, const std::uint32_t* edgeAIds, const std::uint32_t* edgeBIds,
    const std::uint32_t* supportingClothConstraintIds, const std::uint32_t* clothActiveFlags,
    const float* k0, const float* k1, const float* k2, const float* k3, const float* qScales,
    const float* restEnergies, const std::uint32_t* restGeometryValidFlags,
    const float* compliances, float* lambdas, const std::uint32_t* constraintOrder,
    std::uint32_t particleCount, std::uint32_t constraintCount, std::uint32_t clothConstraintCount,
    std::uint32_t orderOffset, std::uint32_t colorConstraintCount, float deltaTime,
    std::uint32_t* numericalStatus) {
  const std::size_t colorIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (colorIndex >= colorConstraintCount || *numericalStatus != 0) {
    return;
  }
  const std::uint32_t constraintIndex = constraintOrder[orderOffset + colorIndex];
  if (constraintIndex >= constraintCount || restGeometryValidFlags[constraintIndex] == 0) {
    return;
  }
  const std::uint32_t support = supportingClothConstraintIds[constraintIndex];
  if (support != UINT32_MAX &&
      (support >= clothConstraintCount || clothActiveFlags[support] == 0)) {
    return;
  }

  const std::uint32_t ids[4] = {
      edgeAIds[constraintIndex],
      edgeBIds[constraintIndex],
      oppositeAIds[constraintIndex],
      oppositeBIds[constraintIndex],
  };
  for (std::uint32_t participant = 0; participant < 4; ++participant) {
    if (ids[participant] >= particleCount) {
      return;
    }
  }
  const Vec3 current[4] = {
      positions[ids[0]],
      positions[ids[1]],
      positions[ids[2]],
      positions[ids[3]],
  };
  for (const Vec3 position : current) {
    if (!isFiniteVec3(position)) {
      reportNumericalFailure(numericalStatus);
      return;
    }
  }

  // Rest validation owns every division, square root, and normalization.
  // The runtime polynomial remains defined for coincident/flat current
  // stencils; finite checks plus the denominator guard are sufficient.
  const Vec3 d1 = subtractVec3(current[1], current[0]);
  const Vec3 d2 = subtractVec3(current[2], current[0]);
  const Vec3 d3 = subtractVec3(current[3], current[0]);
  const float coefficient1 = k1[constraintIndex];
  const float coefficient2 = k2[constraintIndex];
  const float coefficient3 = k3[constraintIndex];
  const float qScale = qScales[constraintIndex];
  const Vec3 h{
      coefficient1 * d1.x + coefficient2 * d2.x + coefficient3 * d3.x,
      coefficient1 * d1.y + coefficient2 * d2.y + coefficient3 * d3.y,
      coefficient1 * d1.z + coefficient2 * d2.z + coefficient3 * d3.z,
  };
  const float energy = 0.5F * qScale * dotVec3(h, h);
  const float constraintValue = energy - restEnergies[constraintIndex];
  Vec3 gradients[4]{};
  gradients[1] = scaleVec3(h, qScale * coefficient1);
  gradients[2] = scaleVec3(h, qScale * coefficient2);
  gradients[3] = scaleVec3(h, qScale * coefficient3);
  gradients[0] = Vec3{
      -(gradients[1].x + gradients[2].x + gradients[3].x),
      -(gradients[1].y + gradients[2].y + gradients[3].y),
      -(gradients[1].z + gradients[2].z + gradients[3].z),
  };

  float weightedGradientSquared = 0.0F;
  float masses[4]{};
  for (std::uint32_t participant = 0; participant < 4; ++participant) {
    masses[participant] = inverseMasses[ids[participant]];
    weightedGradientSquared +=
        masses[participant] * dotVec3(gradients[participant], gradients[participant]);
  }
  const float deltaTimeSquared = deltaTime * deltaTime;
  const float alphaTilde = compliances[constraintIndex] / deltaTimeSquared;
  const float denominator = weightedGradientSquared + alphaTilde;
  if (!isfinite(energy) || !isfinite(constraintValue) || !isfinite(weightedGradientSquared) ||
      !isfinite(alphaTilde) || !isfinite(denominator)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  for (const Vec3 gradient : gradients) {
    if (!isFiniteVec3(gradient)) {
      reportNumericalFailure(numericalStatus);
      return;
    }
  }
  // h=gradient=0 with nonzero curved-rest energy is a deterministic
  // stationary point: rigid constraints no-op here, while compliant ones may
  // accumulate finite lambda without moving positions.
  if (denominator == 0.0F) {
    return;
  }

  const float previousLambda = lambdas[constraintIndex];
  const float deltaLambda = (-constraintValue - alphaTilde * previousLambda) / denominator;
  const float nextLambda = previousLambda + deltaLambda;
  Vec3 candidates[4]{};
  for (std::uint32_t participant = 0; participant < 4; ++participant) {
    candidates[participant] = addVec3(
        current[participant], scaleVec3(gradients[participant], masses[participant] * deltaLambda));
  }
  if (!isfinite(nextLambda)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  for (const Vec3 candidate : candidates) {
    if (!isFiniteVec3(candidate)) {
      reportNumericalFailure(numericalStatus);
      return;
    }
  }

  // Stable coloring gives every participant a unique writer per launch.
  lambdas[constraintIndex] = nextLambda;
  for (std::uint32_t participant = 0; participant < 4; ++participant) {
    if (masses[participant] > 0.0F) {
      positions[ids[participant]] = candidates[participant];
    }
  }
  (void)k0;
}

__device__ Vec3 xyzVec3(Vec4 value) { return Vec3{value.x, value.y, value.z}; }

__device__ bool accumulateCollisionCorrection(Vec3 correction, Vec3* accumulator) {
  const Vec3 next = addVec3(*accumulator, correction);
  if (!isFiniteVec3(next)) {
    return false;
  }
  *accumulator = next;
  return true;
}

__device__ bool sphereCollisionCorrection(Vec3 position, Vec3 center, float targetDistance,
                                          Vec3* outCorrection) {
  const Vec3 delta = subtractVec3(position, center);
  const float distanceSquared = dotVec3(delta, delta);
  const float targetDistanceSquared = targetDistance * targetDistance;
  if (!isfinite(targetDistanceSquared) || isnan(distanceSquared) || distanceSquared < 0.0F) {
    return false;
  }
  if (distanceSquared >= targetDistanceSquared) {
    *outCorrection = {};
    return true;
  }

  Vec3 normal{1.0F, 0.0F, 0.0F};
  float distance = 0.0F;
  if (distanceSquared > 0.0F) {
    distance = sqrtf(distanceSquared);
    normal = scaleVec3(delta, 1.0F / distance);
  }
  const Vec3 correction = scaleVec3(normal, targetDistance - distance);
  if (!isFiniteVec3(correction)) {
    return false;
  }
  *outCorrection = correction;
  return true;
}

__device__ bool colliderProxyCorrection(Vec3 position, float particleRadius,
                                        const ColliderProxy& proxy, Vec3* outCorrection) {
  switch (proxy.type) {
    case ColliderProxyType::kSphere:
      return sphereCollisionCorrection(position, xyzVec3(proxy.data0),
                                       particleRadius + proxy.data0.w, outCorrection);
    case ColliderProxyType::kCapsule: {
      const Vec3 pointA = xyzVec3(proxy.data0);
      const Vec3 pointB = xyzVec3(proxy.data1);
      const Vec3 axis = subtractVec3(pointB, pointA);
      const float axisLengthSquared = dotVec3(axis, axis);
      if (!isfinite(axisLengthSquared)) {
        return false;
      }
      Vec3 closest = pointA;
      if (axisLengthSquared > 0.0F) {
        const float projection = dotVec3(subtractVec3(position, pointA), axis);
        if (isnan(projection)) {
          return false;
        }
        float parameter = 0.0F;
        if (isinf(projection)) {
          parameter = projection > 0.0F ? 1.0F : 0.0F;
        } else {
          parameter = projection / axisLengthSquared;
        }
        parameter = parameter < 0.0F ? 0.0F : parameter;
        parameter = parameter > 1.0F ? 1.0F : parameter;
        closest = addVec3(pointA, scaleVec3(axis, parameter));
        if (!isFiniteVec3(closest)) {
          return false;
        }
      }
      return sphereCollisionCorrection(position, closest, particleRadius + proxy.data0.w,
                                       outCorrection);
    }
    case ColliderProxyType::kPlane: {
      const Vec3 normal = xyzVec3(proxy.data0);
      const float signedDistance = dotVec3(normal, position) - proxy.data0.w;
      if (isnan(signedDistance)) {
        return false;
      }
      if (signedDistance >= particleRadius) {
        *outCorrection = {};
        return true;
      }
      if (!isfinite(signedDistance)) {
        return false;
      }
      const Vec3 correction = scaleVec3(normal, particleRadius - signedDistance);
      if (!isFiniteVec3(correction)) {
        return false;
      }
      *outCorrection = correction;
      return true;
    }
  }
  return false;
}

__device__ bool particlePairCorrection(Vec3 position, Vec3 neighborPosition, float inverseMass,
                                       float neighborInverseMass, float particleDiameter,
                                       std::uint32_t particleId, std::uint32_t neighborId,
                                       Vec3* outCorrection) {
  const Vec3 delta = subtractVec3(position, neighborPosition);
  const float distanceSquared = dotVec3(delta, delta);
  const float diameterSquared = particleDiameter * particleDiameter;
  if (!isfinite(diameterSquared) || isnan(distanceSquared) || distanceSquared < 0.0F) {
    return false;
  }
  if (distanceSquared >= diameterSquared) {
    *outCorrection = {};
    return true;
  }

  Vec3 normal{};
  float distance = 0.0F;
  if (distanceSquared == 0.0F) {
    normal.x = particleId < neighborId ? 1.0F : -1.0F;
  } else {
    distance = sqrtf(distanceSquared);
    normal = scaleVec3(delta, 1.0F / distance);
  }

  const float denominator = inverseMass + neighborInverseMass;
  if (!isfinite(denominator)) {
    return false;
  }
  if (denominator == 0.0F) {
    *outCorrection = {};
    return true;
  }
  const float constraintValue = distance - particleDiameter;
  const float deltaLambda = -constraintValue / denominator;
  const Vec3 correction = scaleVec3(normal, inverseMass * deltaLambda);
  if (!isfinite(deltaLambda) || !isFiniteVec3(correction)) {
    return false;
  }
  *outCorrection = correction;
  return true;
}

__device__ std::uint32_t lowerHashBound(const std::uint64_t* sortedKeys,
                                        std::uint32_t particleCount, std::uint64_t key) {
  std::uint32_t first = 0;
  std::uint32_t count = particleCount;
  while (count != 0) {
    const std::uint32_t step = count / 2;
    const std::uint32_t probe = first + step;
    if (sortedKeys[probe] < key) {
      first = probe + 1;
      count -= step + 1;
    } else {
      count = step;
    }
  }
  return first;
}

__device__ std::uint32_t upperHashBound(const std::uint64_t* sortedKeys,
                                        std::uint32_t particleCount, std::uint64_t key) {
  std::uint32_t first = 0;
  std::uint32_t count = particleCount;
  while (count != 0) {
    const std::uint32_t step = count / 2;
    const std::uint32_t probe = first + step;
    if (!(key < sortedKeys[probe])) {
      first = probe + 1;
      count -= step + 1;
    } else {
      count = step;
    }
  }
  return first;
}

__device__ std::uint64_t selfCollisionPairKey(std::uint32_t particleA, std::uint32_t particleB) {
  const std::uint32_t minimum = particleA < particleB ? particleA : particleB;
  const std::uint32_t maximum = particleA < particleB ? particleB : particleA;
  return (static_cast<std::uint64_t>(minimum) << 32U) | maximum;
}

__device__ bool isSelfCollisionPairExcluded(std::uint32_t particleA, std::uint32_t particleB,
                                            const std::uint64_t* excludedClothPairKeys,
                                            const std::uint32_t* excludedClothConstraintIds,
                                            const std::uint32_t* clothActiveFlags,
                                            std::uint32_t excludedClothPairCount,
                                            std::uint32_t* numericalStatus) {
  const std::uint64_t pairKey = selfCollisionPairKey(particleA, particleB);
  if (excludedClothPairCount == 0) {
    return false;
  }
  std::uint32_t clothIndex = lowerHashBound(excludedClothPairKeys, excludedClothPairCount, pairKey);
  while (clothIndex < excludedClothPairCount && excludedClothPairKeys[clothIndex] == pairKey) {
    const std::uint32_t constraintId = excludedClothConstraintIds[clothIndex];
    if (constraintId >= excludedClothPairCount) {
      reportNumericalFailure(numericalStatus);
      return true;
    }
    if (clothActiveFlags[constraintId] != 0U) {
      return true;
    }
    ++clothIndex;
  }
  return false;
}

__device__ bool sameSpatialCell(const SpatialHashValue& left, const SpatialHashValue& right) {
  return left.x == right.x && left.y == right.y && left.z == right.z;
}

__global__ void solveCollisionsKernel(
    const Vec3* positionsIn, Vec3* positionsOut, const float* inverseMasses,
    const std::uint64_t* sortedKeys, const SpatialHashValue* sortedValues,
    const ColliderProxy* colliderProxies, std::uint32_t particleCount, std::uint32_t proxyCount,
    float particleRadius, float inverseCellWidth, const std::uint64_t* excludedClothPairKeys,
    const std::uint32_t* excludedClothConstraintIds, const std::uint32_t* clothActiveFlags,
    std::uint32_t excludedClothPairCount, std::uint32_t* numericalStatus) {
  const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (particleIndex >= particleCount || *numericalStatus != 0) {
    return;
  }

  const Vec3 position = positionsIn[particleIndex];
  const float inverseMass = inverseMasses[particleIndex];
  if (!isFiniteVec3(position) || !isfinite(inverseMass) || inverseMass < 0.0F) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  if (inverseMass == 0.0F) {
    positionsOut[particleIndex] = position;
    return;
  }

  SpatialHashValue particleCell{};
  if (!positionToSpatialCellDevice(position, inverseCellWidth, &particleCell)) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  const float particleDiameter = particleRadius + particleRadius;
  Vec3 accumulatedCorrection{};
  for (std::int32_t deltaX = -1; deltaX <= 1; ++deltaX) {
    for (std::int32_t deltaY = -1; deltaY <= 1; ++deltaY) {
      for (std::int32_t deltaZ = -1; deltaZ <= 1; ++deltaZ) {
        SpatialHashValue neighborCell{};
        if (!offsetSpatialCellDevice(particleCell, deltaX, deltaY, deltaZ, &neighborCell)) {
          continue;
        }
        const std::uint64_t key =
            spatialCellHashDevice(neighborCell.x, neighborCell.y, neighborCell.z);
        const std::uint32_t begin = lowerHashBound(sortedKeys, particleCount, key);
        const std::uint32_t end = upperHashBound(sortedKeys, particleCount, key);
        for (std::uint32_t sortedIndex = begin; sortedIndex < end; ++sortedIndex) {
          const SpatialHashValue value = sortedValues[sortedIndex];
          if (!sameSpatialCell(value, neighborCell) || value.objectId == particleIndex) {
            continue;
          }
          if (value.objectId >= particleCount) {
            reportNumericalFailure(numericalStatus);
            return;
          }
          if (isSelfCollisionPairExcluded(static_cast<std::uint32_t>(particleIndex), value.objectId,
                                          excludedClothPairKeys, excludedClothConstraintIds,
                                          clothActiveFlags, excludedClothPairCount,
                                          numericalStatus)) {
            continue;
          }
          Vec3 correction{};
          if (!particlePairCorrection(position, positionsIn[value.objectId], inverseMass,
                                      inverseMasses[value.objectId], particleDiameter,
                                      static_cast<std::uint32_t>(particleIndex), value.objectId,
                                      &correction) ||
              !accumulateCollisionCorrection(correction, &accumulatedCorrection)) {
            reportNumericalFailure(numericalStatus);
            return;
          }
        }
      }
    }
  }

  for (std::uint32_t proxyIndex = 0; proxyIndex < proxyCount; ++proxyIndex) {
    Vec3 correction{};
    if (!colliderProxyCorrection(position, particleRadius, colliderProxies[proxyIndex],
                                 &correction) ||
        !accumulateCollisionCorrection(correction, &accumulatedCorrection)) {
      reportNumericalFailure(numericalStatus);
      return;
    }
  }

  const Vec3 nextPosition = addVec3(position, accumulatedCorrection);
  if (!isFiniteVec3(nextPosition)) {
    reportNumericalFailure(numericalStatus);
    return;
  }
  positionsOut[particleIndex] = nextPosition;
}

__device__ bool sphereCollisionContact(Vec3 position, Vec3 center, float targetDistance,
                                       bool* outContact) {
  const Vec3 delta = subtractVec3(position, center);
  const float distanceSquared = dotVec3(delta, delta);
  const float targetDistanceSquared = targetDistance * targetDistance;
  if (!isfinite(targetDistanceSquared) || isnan(distanceSquared) || distanceSquared < 0.0F) {
    return false;
  }
  *outContact = distanceSquared < targetDistanceSquared;
  return true;
}

__device__ bool colliderProxyContact(Vec3 position, float particleRadius,
                                     const ColliderProxy& proxy, bool* outContact) {
  switch (proxy.type) {
    case ColliderProxyType::kSphere:
      return sphereCollisionContact(position, xyzVec3(proxy.data0), particleRadius + proxy.data0.w,
                                    outContact);
    case ColliderProxyType::kCapsule: {
      const Vec3 pointA = xyzVec3(proxy.data0);
      const Vec3 pointB = xyzVec3(proxy.data1);
      const Vec3 axis = subtractVec3(pointB, pointA);
      const float axisLengthSquared = dotVec3(axis, axis);
      if (!isfinite(axisLengthSquared)) {
        return false;
      }
      Vec3 closest = pointA;
      if (axisLengthSquared > 0.0F) {
        const float projection = dotVec3(subtractVec3(position, pointA), axis);
        if (isnan(projection)) {
          return false;
        }
        float parameter = 0.0F;
        if (isinf(projection)) {
          parameter = projection > 0.0F ? 1.0F : 0.0F;
        } else {
          parameter = projection / axisLengthSquared;
        }
        parameter = parameter < 0.0F ? 0.0F : parameter;
        parameter = parameter > 1.0F ? 1.0F : parameter;
        closest = addVec3(pointA, scaleVec3(axis, parameter));
        if (!isFiniteVec3(closest)) {
          return false;
        }
      }
      return sphereCollisionContact(position, closest, particleRadius + proxy.data0.w, outContact);
    }
    case ColliderProxyType::kPlane: {
      const float signedDistance = dotVec3(xyzVec3(proxy.data0), position) - proxy.data0.w;
      if (isnan(signedDistance)) {
        return false;
      }
      if (signedDistance >= particleRadius) {
        *outContact = false;
        return true;
      }
      if (!isfinite(signedDistance)) {
        return false;
      }
      *outContact = true;
      return true;
    }
  }
  return false;
}

__device__ bool particlePairContact(Vec3 positionA, Vec3 positionB, float diameterSquared,
                                    bool* outContact) {
  const Vec3 delta = subtractVec3(positionA, positionB);
  const float distanceSquared = dotVec3(delta, delta);
  if (!isfinite(diameterSquared) || isnan(distanceSquared) || distanceSquared < 0.0F) {
    return false;
  }
  *outContact = distanceSquared < diameterSquared;
  return true;
}

__global__ void countCollisionContactsKernel(
    const Vec3* positions, const std::uint64_t* sortedKeys, const SpatialHashValue* sortedValues,
    const ColliderProxy* colliderProxies, std::uint32_t* pairCounts, std::uint32_t* proxyCounts,
    std::uint32_t particleCount, std::uint32_t proxyCount, float particleRadius,
    float inverseCellWidth, const std::uint64_t* excludedClothPairKeys,
    const std::uint32_t* excludedClothConstraintIds, const std::uint32_t* clothActiveFlags,
    std::uint32_t excludedClothPairCount, std::uint32_t* numericalStatus) {
  const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (particleIndex >= particleCount) {
    return;
  }
  pairCounts[particleIndex] = 0;
  proxyCounts[particleIndex] = 0;
  if (*numericalStatus != 0) {
    return;
  }

  const Vec3 position = positions[particleIndex];
  SpatialHashValue particleCell{};
  if (!positionToSpatialCellDevice(position, inverseCellWidth, &particleCell)) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  const float particleDiameter = particleRadius + particleRadius;
  const float diameterSquared = particleDiameter * particleDiameter;
  std::uint32_t pairCount = 0;
  for (std::int32_t deltaX = -1; deltaX <= 1; ++deltaX) {
    for (std::int32_t deltaY = -1; deltaY <= 1; ++deltaY) {
      for (std::int32_t deltaZ = -1; deltaZ <= 1; ++deltaZ) {
        SpatialHashValue neighborCell{};
        if (!offsetSpatialCellDevice(particleCell, deltaX, deltaY, deltaZ, &neighborCell)) {
          continue;
        }
        const std::uint64_t key =
            spatialCellHashDevice(neighborCell.x, neighborCell.y, neighborCell.z);
        const std::uint32_t begin = lowerHashBound(sortedKeys, particleCount, key);
        const std::uint32_t end = upperHashBound(sortedKeys, particleCount, key);
        for (std::uint32_t sortedIndex = begin; sortedIndex < end; ++sortedIndex) {
          const SpatialHashValue value = sortedValues[sortedIndex];
          if (!sameSpatialCell(value, neighborCell) || value.objectId <= particleIndex) {
            continue;
          }
          if (value.objectId >= particleCount) {
            reportNumericalFailure(numericalStatus);
            return;
          }
          if (isSelfCollisionPairExcluded(static_cast<std::uint32_t>(particleIndex), value.objectId,
                                          excludedClothPairKeys, excludedClothConstraintIds,
                                          clothActiveFlags, excludedClothPairCount,
                                          numericalStatus)) {
            continue;
          }
          bool contact = false;
          if (!particlePairContact(position, positions[value.objectId], diameterSquared,
                                   &contact)) {
            reportNumericalFailure(numericalStatus);
            return;
          }
          pairCount += contact ? 1U : 0U;
        }
      }
    }
  }

  std::uint32_t proxyContactCount = 0;
  for (std::uint32_t proxyIndex = 0; proxyIndex < proxyCount; ++proxyIndex) {
    bool contact = false;
    if (!colliderProxyContact(position, particleRadius, colliderProxies[proxyIndex], &contact)) {
      reportNumericalFailure(numericalStatus);
      return;
    }
    proxyContactCount += contact ? 1U : 0U;
  }
  pairCounts[particleIndex] = pairCount;
  proxyCounts[particleIndex] = proxyContactCount;
}

__global__ void writeCollisionContactsKernel(
    const Vec3* positions, const std::uint64_t* sortedKeys, const SpatialHashValue* sortedValues,
    const ColliderProxy* colliderProxies, const std::uint32_t* pairCounts,
    const std::uint32_t* proxyCounts, const std::uint32_t* pairOffsets,
    const std::uint32_t* proxyOffsets, std::uint64_t* pairIds, std::uint64_t* proxyIds,
    std::uint32_t particleCount, std::uint32_t proxyCount, std::uint32_t totalPairCount,
    std::uint32_t totalProxyCount, float particleRadius, float inverseCellWidth,
    const std::uint64_t* excludedClothPairKeys, const std::uint32_t* excludedClothConstraintIds,
    const std::uint32_t* clothActiveFlags, std::uint32_t excludedClothPairCount,
    std::uint32_t* numericalStatus) {
  const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (particleIndex >= particleCount || *numericalStatus != 0) {
    return;
  }

  const Vec3 position = positions[particleIndex];
  SpatialHashValue particleCell{};
  if (!positionToSpatialCellDevice(position, inverseCellWidth, &particleCell)) {
    reportNumericalFailure(numericalStatus);
    return;
  }

  const float particleDiameter = particleRadius + particleRadius;
  const float diameterSquared = particleDiameter * particleDiameter;
  std::uint32_t pairIndex = 0;
  for (std::int32_t deltaX = -1; deltaX <= 1; ++deltaX) {
    for (std::int32_t deltaY = -1; deltaY <= 1; ++deltaY) {
      for (std::int32_t deltaZ = -1; deltaZ <= 1; ++deltaZ) {
        SpatialHashValue neighborCell{};
        if (!offsetSpatialCellDevice(particleCell, deltaX, deltaY, deltaZ, &neighborCell)) {
          continue;
        }
        const std::uint64_t key =
            spatialCellHashDevice(neighborCell.x, neighborCell.y, neighborCell.z);
        const std::uint32_t begin = lowerHashBound(sortedKeys, particleCount, key);
        const std::uint32_t end = upperHashBound(sortedKeys, particleCount, key);
        for (std::uint32_t sortedIndex = begin; sortedIndex < end; ++sortedIndex) {
          const SpatialHashValue value = sortedValues[sortedIndex];
          if (!sameSpatialCell(value, neighborCell)) {
            continue;
          }
          if (value.objectId >= particleCount) {
            reportNumericalFailure(numericalStatus);
            return;
          }
          if (value.objectId <= particleIndex) {
            continue;
          }
          if (isSelfCollisionPairExcluded(static_cast<std::uint32_t>(particleIndex), value.objectId,
                                          excludedClothPairKeys, excludedClothConstraintIds,
                                          clothActiveFlags, excludedClothPairCount,
                                          numericalStatus)) {
            continue;
          }
          bool contact = false;
          if (!particlePairContact(position, positions[value.objectId], diameterSquared,
                                   &contact)) {
            reportNumericalFailure(numericalStatus);
            return;
          }
          if (!contact) {
            continue;
          }
          const std::uint64_t outputIndex =
              static_cast<std::uint64_t>(pairOffsets[particleIndex]) + pairIndex;
          if (pairIndex >= pairCounts[particleIndex] || outputIndex >= totalPairCount) {
            reportNumericalFailure(numericalStatus);
            return;
          }
          pairIds[outputIndex] =
              (static_cast<std::uint64_t>(particleIndex) << 32U) | value.objectId;
          ++pairIndex;
        }
      }
    }
  }

  std::uint32_t proxyIndexOut = 0;
  for (std::uint32_t proxyIndex = 0; proxyIndex < proxyCount; ++proxyIndex) {
    bool contact = false;
    if (!colliderProxyContact(position, particleRadius, colliderProxies[proxyIndex], &contact)) {
      reportNumericalFailure(numericalStatus);
      return;
    }
    if (!contact) {
      continue;
    }
    const std::uint64_t outputIndex =
        static_cast<std::uint64_t>(proxyOffsets[particleIndex]) + proxyIndexOut;
    if (proxyIndexOut >= proxyCounts[particleIndex] || outputIndex >= totalProxyCount) {
      reportNumericalFailure(numericalStatus);
      return;
    }
    proxyIds[outputIndex] = (static_cast<std::uint64_t>(particleIndex) << 32U) | proxyIndex;
    ++proxyIndexOut;
  }

  if (pairIndex != pairCounts[particleIndex] || proxyIndexOut != proxyCounts[particleIndex]) {
    reportNumericalFailure(numericalStatus);
  }
}

__global__ void reducePairLayerKernel(const float* input, float* output, std::size_t inputCount) {
  const std::size_t outputCount = inputCount / 2 + inputCount % 2;
  const std::size_t firstOutput = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t outputStride =
      static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);

  for (std::size_t outputIndex = firstOutput; outputIndex < outputCount;
       outputIndex += outputStride) {
    const std::size_t inputIndex = outputIndex * 2;
    const float left = input[inputIndex];
    const float right = inputIndex + 1 < inputCount ? input[inputIndex + 1] : 0.0F;
    output[outputIndex] = left + right;
  }
}

std::atomic<std::uint64_t> gNextCudaOwnerId{1};

[[nodiscard]] Result cudaResult(cudaError_t result) noexcept {
  if (result == cudaSuccess) {
    return Result::kSuccess;
  }
  if (result == cudaErrorMemoryAllocation) {
    return Result::kOutOfMemory;
  }
  return Result::kBackendError;
}

class CudaBackend final : public Backend {
 public:
  CudaBackend() noexcept : ownerId_(gNextCudaOwnerId.fetch_add(1, std::memory_order_relaxed)) {}

  ~CudaBackend() override {
    (void)cudaDeviceSynchronize();
    for (const auto& [id, allocation] : allocations_) {
      (void)id;
      (void)cudaFree(allocation.deviceData);
    }
    (void)cudaFree(reductionScratchA_);
    (void)cudaFree(reductionScratchB_);
    (void)cudaFree(sortScratch_);
  }

  [[nodiscard]] BackendKind kind() const noexcept override { return BackendKind::kCuda; }
  [[nodiscard]] Stream defaultStream() const noexcept override { return {}; }
  [[nodiscard]] BackendStats stats() const noexcept override {
    return BackendStats{allocations_.size(), allocatedBytes_};
  }

  [[nodiscard]] Result allocate(std::size_t sizeBytes, BufferUsage usage,
                                Buffer* outBuffer) noexcept override {
    if (outBuffer == nullptr || static_cast<bool>(*outBuffer) || sizeBytes == 0 || nextId_ == 0 ||
        sizeBytes > std::numeric_limits<std::size_t>::max() - allocatedBytes_) {
      return Result::kInvalidArgument;
    }

    void* deviceData = nullptr;
    Result result = cudaResult(cudaMalloc(&deviceData, sizeBytes));
    if (result != Result::kSuccess) {
      return result;
    }
    result = cudaResult(cudaMemset(deviceData, 0, sizeBytes));
    if (result != Result::kSuccess) {
      (void)cudaFree(deviceData);
      return result;
    }

    try {
      const std::uint64_t id = nextId_++;
      allocations_.emplace(id, Allocation{deviceData, sizeBytes, usage});
      allocatedBytes_ += sizeBytes;
      *outBuffer = Buffer{id, sizeBytes, BackendKind::kCuda, usage, ownerId_};
      return Result::kSuccess;
    } catch (const std::bad_alloc&) {
      (void)cudaFree(deviceData);
      return Result::kOutOfMemory;
    } catch (...) {
      (void)cudaFree(deviceData);
      return Result::kBackendError;
    }
  }

  [[nodiscard]] Result free(Buffer* buffer) noexcept override {
    if (buffer == nullptr || !static_cast<bool>(*buffer)) {
      return Result::kInvalidArgument;
    }

    Allocation* allocation = find(*buffer);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }

    Result result = sync();
    if (result != Result::kSuccess) {
      return result;
    }
    result = cudaResult(cudaFree(allocation->deviceData));
    if (result != Result::kSuccess) {
      return result;
    }

    allocatedBytes_ -= allocation->sizeBytes;
    allocations_.erase(buffer->id);
    *buffer = {};
    return Result::kSuccess;
  }

  [[nodiscard]] Result upload(const Buffer& destination, std::size_t destinationOffset,
                              const void* source, std::size_t sizeBytes,
                              Stream stream) noexcept override {
    if (!isDefaultStream(stream) || (source == nullptr && sizeBytes != 0)) {
      return Result::kInvalidArgument;
    }

    Allocation* allocation = find(destination);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }
    if (!isRangeValid(allocation->sizeBytes, destinationOffset, sizeBytes)) {
      return Result::kOutOfBounds;
    }
    if (sizeBytes == 0) {
      return Result::kSuccess;
    }

    auto* destinationBytes = static_cast<std::byte*>(allocation->deviceData);
    return cudaResult(cudaMemcpy(destinationBytes + destinationOffset, source, sizeBytes,
                                 cudaMemcpyHostToDevice));
  }

  [[nodiscard]] Result download(const Buffer& source, std::size_t sourceOffset, void* destination,
                                std::size_t sizeBytes, Stream stream) noexcept override {
    if (!isDefaultStream(stream) || (destination == nullptr && sizeBytes != 0)) {
      return Result::kInvalidArgument;
    }

    const Allocation* allocation = find(source);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }
    if (!isRangeValid(allocation->sizeBytes, sourceOffset, sizeBytes)) {
      return Result::kOutOfBounds;
    }
    if (sizeBytes == 0) {
      return sync();
    }

    const auto* sourceBytes = static_cast<const std::byte*>(allocation->deviceData);
    return cudaResult(
        cudaMemcpy(destination, sourceBytes + sourceOffset, sizeBytes, cudaMemcpyDeviceToHost));
  }

  [[nodiscard]] Result mapForInterop(const Buffer& buffer, MappedBuffer* outMapped,
                                     Stream stream) noexcept override {
    if (!isDefaultStream(stream) || outMapped == nullptr) {
      return Result::kInvalidArgument;
    }
    if (find(buffer) == nullptr) {
      return Result::kInvalidHandle;
    }
    // Phase 0 owns ordinary cudaMalloc allocations; no graphics resource is
    // registered yet, so exposing a host pointer would violate the API.
    return Result::kUnsupported;
  }

  [[nodiscard]] Result unmap(const Buffer& buffer, Stream stream) noexcept override {
    if (!isDefaultStream(stream)) {
      return Result::kInvalidArgument;
    }
    if (find(buffer) == nullptr) {
      return Result::kInvalidHandle;
    }
    return Result::kUnsupported;
  }

  [[nodiscard]] Result dispatch(const DispatchDesc& dispatch) noexcept override {
    if (!isDefaultStream(dispatch.stream) ||
        (dispatch.arguments == nullptr && dispatch.argumentCount != 0) || dispatch.grid.x == 0 ||
        dispatch.grid.y == 0 || dispatch.grid.z == 0 || dispatch.block.x == 0 ||
        dispatch.block.y == 0 || dispatch.block.z == 0 || dispatch.grid.y != 1 ||
        dispatch.grid.z != 1 || dispatch.block.y != 1 || dispatch.block.z != 1 ||
        dispatch.block.x > kMaximumThreadsPerBlock) {
      return Result::kInvalidArgument;
    }

    switch (dispatch.kernel) {
      case KernelId::kIntegrate:
        return dispatchIntegrate(dispatch);
      case KernelId::kClearLambdas:
        return dispatchClearLambdas(dispatch);
      case KernelId::kSolveDistance:
        return dispatchSolveDistance(dispatch);
      case KernelId::kSolveBend:
        return dispatchSolveBend(dispatch);
      case KernelId::kUpdateVelocity:
        return dispatchUpdateVelocity(dispatch);
      case KernelId::kBuildSpatialHash:
        return dispatchBuildSpatialHash(dispatch);
      case KernelId::kSolveCollisions:
        return dispatchSolveCollisions(dispatch);
      case KernelId::kCountCollisionContacts:
        return dispatchCountCollisionContacts(dispatch);
      case KernelId::kWriteCollisionContacts:
        return dispatchWriteCollisionContacts(dispatch);
      case KernelId::kClassifyClothTears:
        return dispatchClassifyClothTears(dispatch);
      case KernelId::kEvaluateRenderBindings:
        return dispatchEvaluateRenderBindings(dispatch);
      case KernelId::kRebuildRenderNormals:
        return dispatchRebuildRenderNormals(dispatch);
      case KernelId::kApplyKinematicTargets:
        return dispatchApplyKinematicTargets(dispatch);
    }
    return Result::kUnsupported;
  }

  [[nodiscard]] Result reduce(const ReduceDesc& reduce) noexcept override {
    if (!isDefaultStream(reduce.stream)) {
      return Result::kInvalidArgument;
    }
    if (reduce.operation != ReduceOperation::kSumFloat32) {
      return Result::kUnsupported;
    }

    const Allocation* input = find(reduce.input);
    Allocation* output = find(reduce.output);
    if (input == nullptr || output == nullptr) {
      return Result::kInvalidHandle;
    }
    if (reduce.input.id == reduce.output.id) {
      return Result::kInvalidArgument;
    }
    if (reduce.elementCount > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      return Result::kOutOfBounds;
    }

    const std::size_t inputBytes = reduce.elementCount * sizeof(float);
    if (inputBytes > input->sizeBytes || output->sizeBytes < sizeof(float)) {
      return Result::kOutOfBounds;
    }

    if (reduce.elementCount == 0) {
      return cudaResult(cudaMemsetAsync(output->deviceData, 0, sizeof(float)));
    }
    if (reduce.elementCount == 1) {
      return cudaResult(cudaMemcpyAsync(output->deviceData, input->deviceData, sizeof(float),
                                        cudaMemcpyDeviceToDevice));
    }

    const std::size_t scratchCount = reduce.elementCount / 2 + reduce.elementCount % 2;
    Result result = ensureReductionScratch(scratchCount);
    if (result != Result::kSuccess) {
      return result;
    }

    const float* layerInput = static_cast<const float*>(input->deviceData);
    float* layerOutput = reductionScratchA_;
    std::size_t layerCount = reduce.elementCount;
    bool outputIsA = true;

    while (layerCount > 1) {
      const std::size_t nextCount = layerCount / 2 + layerCount % 2;
      const std::size_t requiredBlocks =
          nextCount / kReductionBlockSize + (nextCount % kReductionBlockSize != 0 ? 1 : 0);
      const auto blockCount = static_cast<std::uint32_t>(
          std::min<std::size_t>(requiredBlocks, kMaximumReductionBlocks));

      reducePairLayerKernel<<<blockCount, kReductionBlockSize>>>(layerInput, layerOutput,
                                                                 layerCount);
      result = cudaResult(cudaGetLastError());
      if (result != Result::kSuccess) {
        return result;
      }

      layerCount = nextCount;
      layerInput = layerOutput;
      outputIsA = !outputIsA;
      layerOutput = outputIsA ? reductionScratchA_ : reductionScratchB_;
    }

    return cudaResult(
        cudaMemcpyAsync(output->deviceData, layerInput, sizeof(float), cudaMemcpyDeviceToDevice));
  }

  [[nodiscard]] Result sync(Stream stream = {}) noexcept override {
    if (!isDefaultStream(stream)) {
      return Result::kInvalidArgument;
    }
    return cudaResult(cudaDeviceSynchronize());
  }

 private:
  struct Allocation final {
    void* deviceData = nullptr;
    std::size_t sizeBytes = 0;
    BufferUsage usage = BufferUsage::kStorage;
  };

  [[nodiscard]] Allocation* find(const Buffer& buffer) noexcept {
    if (!static_cast<bool>(buffer) || buffer.backend != BackendKind::kCuda ||
        buffer.ownerId != ownerId_) {
      return nullptr;
    }
    auto allocation = allocations_.find(buffer.id);
    if (allocation == allocations_.end() || allocation->second.sizeBytes != buffer.sizeBytes ||
        allocation->second.usage != buffer.usage) {
      return nullptr;
    }
    return &allocation->second;
  }

  [[nodiscard]] const Allocation* find(const Buffer& buffer) const noexcept {
    if (!static_cast<bool>(buffer) || buffer.backend != BackendKind::kCuda ||
        buffer.ownerId != ownerId_) {
      return nullptr;
    }
    const auto allocation = allocations_.find(buffer.id);
    if (allocation == allocations_.end() || allocation->second.sizeBytes != buffer.sizeBytes ||
        allocation->second.usage != buffer.usage) {
      return nullptr;
    }
    return &allocation->second;
  }

  template <typename Args>
  [[nodiscard]] static bool copySingleArgument(const DispatchDesc& dispatch,
                                               Args* outArguments) noexcept {
    if (dispatch.argumentCount != 1 || dispatch.arguments == nullptr ||
        dispatch.arguments[0].data == nullptr || dispatch.arguments[0].sizeBytes != sizeof(Args)) {
      return false;
    }
    std::memcpy(outArguments, dispatch.arguments[0].data, sizeof(Args));
    return true;
  }

  [[nodiscard]] static bool hasLaunchCoverage(const DispatchDesc& dispatch,
                                              std::uint32_t elementCount) noexcept {
    const std::uint64_t threadCount =
        static_cast<std::uint64_t>(dispatch.grid.x) * dispatch.block.x;
    return threadCount >= elementCount;
  }

  template <typename Element>
  [[nodiscard]] Result resolveMutable(const Buffer& buffer, std::uint32_t elementCount,
                                      Element** outPointer) noexcept {
    Allocation* allocation = find(buffer);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }
    const std::size_t requiredBytes = static_cast<std::size_t>(elementCount) * sizeof(Element);
    if (requiredBytes > allocation->sizeBytes) {
      return Result::kOutOfBounds;
    }
    *outPointer = static_cast<Element*>(allocation->deviceData);
    return Result::kSuccess;
  }

  template <typename Element>
  [[nodiscard]] Result resolveConst(const Buffer& buffer, std::uint32_t elementCount,
                                    const Element** outPointer) const noexcept {
    const Allocation* allocation = find(buffer);
    if (allocation == nullptr) {
      return Result::kInvalidHandle;
    }
    const std::size_t requiredBytes = static_cast<std::size_t>(elementCount) * sizeof(Element);
    if (requiredBytes > allocation->sizeBytes) {
      return Result::kOutOfBounds;
    }
    *outPointer = static_cast<const Element*>(allocation->deviceData);
    return Result::kSuccess;
  }

  template <typename... Buffers>
  [[nodiscard]] static bool areDistinct(const Buffer& first, const Buffers&... remaining) noexcept {
    if constexpr (sizeof...(remaining) == 0) {
      return true;
    } else {
      const bool differsFromAll =
          (((first.ownerId != remaining.ownerId) || (first.id != remaining.id)) && ...);
      return differsFromAll && areDistinct(remaining...);
    }
  }

  [[nodiscard]] Result dispatchIntegrate(const DispatchDesc& dispatch) noexcept {
    IntegrateKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments)) {
      return Result::kInvalidArgument;
    }
    const float deltaTimeSquared = arguments.deltaTime * arguments.deltaTime;
    if (!hasLaunchCoverage(dispatch, arguments.particleCount) ||
        !std::isfinite(arguments.deltaTime) || arguments.deltaTime <= 0.0F ||
        !std::isfinite(deltaTimeSquared) || deltaTimeSquared <= 0.0F ||
        !isFinite(arguments.gravity) ||
        !areDistinct(arguments.positions, arguments.previousPositions, arguments.velocities,
                     arguments.inverseMasses, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    Vec3* positions = nullptr;
    Vec3* previousPositions = nullptr;
    Vec3* velocities = nullptr;
    const float* inverseMasses = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveMutable(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result =
          resolveMutable(arguments.previousPositions, arguments.particleCount, &previousPositions);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.velocities, arguments.particleCount, &velocities);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.inverseMasses, arguments.particleCount, &inverseMasses);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    integrateKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, previousPositions, velocities, inverseMasses, arguments.particleCount,
        arguments.deltaTime, arguments.gravity, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchApplyKinematicTargets(const DispatchDesc& dispatch) noexcept {
    ApplyKinematicTargetsKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments) ||
        !hasLaunchCoverage(dispatch, arguments.particleCount) ||
        !areDistinct(arguments.positions, arguments.targetPositions, arguments.targetActiveFlags,
                     arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    Vec3* positions = nullptr;
    const Vec3* targetPositions = nullptr;
    const std::uint32_t* targetActiveFlags = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveMutable(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.targetPositions, arguments.particleCount, &targetPositions);
    }
    if (result == Result::kSuccess) {
      result =
          resolveConst(arguments.targetActiveFlags, arguments.particleCount, &targetActiveFlags);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    applyKinematicTargetsKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, targetPositions, targetActiveFlags, arguments.particleCount, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchClearLambdas(const DispatchDesc& dispatch) noexcept {
    ClearLambdasKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments) ||
        !hasLaunchCoverage(dispatch, arguments.constraintCount) ||
        !areDistinct(arguments.lambdas, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    float* lambdas = nullptr;
    const std::uint32_t* numericalStatus = nullptr;
    Result result = resolveMutable(arguments.lambdas, arguments.constraintCount, &lambdas);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    clearLambdasKernel<<<dispatch.grid.x, dispatch.block.x>>>(lambdas, arguments.constraintCount,
                                                              numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchClassifyClothTears(const DispatchDesc& dispatch) noexcept {
    ClassifyClothTearsKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments) ||
        !hasLaunchCoverage(dispatch, arguments.constraintCount) ||
        !areDistinct(arguments.positions, arguments.particleAIds, arguments.particleBIds,
                     arguments.restLengthSquared, arguments.breakLengthSquared,
                     arguments.activeFlags, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    const Vec3* positions = nullptr;
    const std::uint32_t* particleAIds = nullptr;
    const std::uint32_t* particleBIds = nullptr;
    const float* restLengthSquared = nullptr;
    const float* breakLengthSquared = nullptr;
    std::uint32_t* activeFlags = nullptr;
    std::uint32_t* numericalStatus = nullptr;

    Result result = resolveConst(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.particleAIds, arguments.constraintCount, &particleAIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.particleBIds, arguments.constraintCount, &particleBIds);
    }
    if (result == Result::kSuccess) {
      result =
          resolveConst(arguments.restLengthSquared, arguments.constraintCount, &restLengthSquared);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.breakLengthSquared, arguments.constraintCount,
                            &breakLengthSquared);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.activeFlags, arguments.constraintCount, &activeFlags);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    classifyClothTearsKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, particleAIds, particleBIds, restLengthSquared, breakLengthSquared, activeFlags,
        arguments.particleCount, arguments.constraintCount, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchEvaluateRenderBindings(const DispatchDesc& dispatch) noexcept {
    EvaluateRenderBindingsKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments) ||
        !hasLaunchCoverage(dispatch, arguments.bindingCount) ||
        !areDistinct(arguments.positions, arguments.particleAIds, arguments.particleBIds,
                     arguments.particleCIds, arguments.weightsA, arguments.weightsB,
                     arguments.weightsC, arguments.renderPositions, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    const Vec3* positions = nullptr;
    const std::uint32_t* particleAIds = nullptr;
    const std::uint32_t* particleBIds = nullptr;
    const std::uint32_t* particleCIds = nullptr;
    const float* weightsA = nullptr;
    const float* weightsB = nullptr;
    const float* weightsC = nullptr;
    Vec3* renderPositions = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveConst(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.particleAIds, arguments.bindingCount, &particleAIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.particleBIds, arguments.bindingCount, &particleBIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.particleCIds, arguments.bindingCount, &particleCIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.weightsA, arguments.bindingCount, &weightsA);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.weightsB, arguments.bindingCount, &weightsB);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.weightsC, arguments.bindingCount, &weightsC);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.renderPositions, arguments.bindingCount, &renderPositions);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    evaluateRenderBindingsKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, particleAIds, particleBIds, particleCIds, weightsA, weightsB, weightsC,
        renderPositions, arguments.particleCount, arguments.bindingCount, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchRebuildRenderNormals(const DispatchDesc& dispatch) noexcept {
    RebuildRenderNormalsKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments) ||
        !hasLaunchCoverage(dispatch, arguments.renderVertexCount) ||
        !areDistinct(arguments.renderPositions, arguments.triangleVertexIds,
                     arguments.vertexTriangleOffsets, arguments.vertexTriangleIds,
                     arguments.renderNormals, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    const Vec3* renderPositions = nullptr;
    const std::uint32_t* triangleVertexIds = nullptr;
    const std::uint32_t* vertexTriangleOffsets = nullptr;
    const std::uint32_t* vertexTriangleIds = nullptr;
    Vec3* renderNormals = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result =
        resolveConst(arguments.renderPositions, arguments.renderVertexCount, &renderPositions);
    if (result == Result::kSuccess) {
      result =
          resolveConst(arguments.triangleVertexIds,
                       static_cast<std::size_t>(arguments.triangleCount) * 3U, &triangleVertexIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.vertexTriangleOffsets,
                            static_cast<std::size_t>(arguments.renderVertexCount) + 1U,
                            &vertexTriangleOffsets);
    }
    if (result == Result::kSuccess) {
      result =
          resolveConst(arguments.vertexTriangleIds,
                       static_cast<std::size_t>(arguments.triangleCount) * 3U, &vertexTriangleIds);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.renderNormals, arguments.renderVertexCount, &renderNormals);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    rebuildRenderNormalsKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        renderPositions, triangleVertexIds, vertexTriangleOffsets, vertexTriangleIds, renderNormals,
        arguments.renderVertexCount, arguments.triangleCount, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchSolveDistance(const DispatchDesc& dispatch) noexcept {
    SolveDistanceKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments)) {
      return Result::kInvalidArgument;
    }
    const float deltaTimeSquared = arguments.deltaTime * arguments.deltaTime;
    if (!hasLaunchCoverage(dispatch, arguments.colorConstraintCount) ||
        !std::isfinite(arguments.deltaTime) || arguments.deltaTime <= 0.0F ||
        !std::isfinite(deltaTimeSquared) || deltaTimeSquared <= 0.0F ||
        arguments.orderOffset > arguments.constraintCount ||
        arguments.colorConstraintCount > arguments.constraintCount - arguments.orderOffset ||
        arguments.useActiveFlags > 1 ||
        !areDistinct(arguments.positions, arguments.inverseMasses, arguments.particleAIds,
                     arguments.particleBIds, arguments.restLengths, arguments.compliances,
                     arguments.lambdas, arguments.constraintOrder, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    Vec3* positions = nullptr;
    const float* inverseMasses = nullptr;
    const std::uint32_t* particleAIds = nullptr;
    const std::uint32_t* particleBIds = nullptr;
    const float* restLengths = nullptr;
    const float* compliances = nullptr;
    float* lambdas = nullptr;
    const std::uint32_t* activeFlags = nullptr;
    const std::uint32_t* constraintOrder = nullptr;
    std::uint32_t* numericalStatus = nullptr;

    Result result = resolveMutable(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.inverseMasses, arguments.particleCount, &inverseMasses);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.particleAIds, arguments.constraintCount, &particleAIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.particleBIds, arguments.constraintCount, &particleBIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.restLengths, arguments.constraintCount, &restLengths);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.compliances, arguments.constraintCount, &compliances);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.lambdas, arguments.constraintCount, &lambdas);
    }
    if (result == Result::kSuccess && arguments.useActiveFlags != 0) {
      result = resolveConst(arguments.activeFlags, arguments.constraintCount, &activeFlags);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.constraintOrder, arguments.constraintCount, &constraintOrder);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }
    if (arguments.useActiveFlags != 0 &&
        !areDistinct(arguments.activeFlags, arguments.positions, arguments.inverseMasses,
                     arguments.particleAIds, arguments.particleBIds, arguments.restLengths,
                     arguments.compliances, arguments.lambdas, arguments.constraintOrder,
                     arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    solveDistanceKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, inverseMasses, particleAIds, particleBIds, restLengths, compliances, lambdas,
        activeFlags, constraintOrder, arguments.particleCount, arguments.constraintCount,
        arguments.orderOffset, arguments.colorConstraintCount, arguments.deltaTime,
        numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchSolveBend(const DispatchDesc& dispatch) noexcept {
    SolveBendKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments)) {
      return Result::kInvalidArgument;
    }
    const float deltaTimeSquared = arguments.deltaTime * arguments.deltaTime;
    if (!hasLaunchCoverage(dispatch, arguments.colorConstraintCount) ||
        !std::isfinite(arguments.deltaTime) || arguments.deltaTime <= 0.0F ||
        !std::isfinite(deltaTimeSquared) || deltaTimeSquared <= 0.0F ||
        arguments.orderOffset > arguments.constraintCount ||
        arguments.colorConstraintCount > arguments.constraintCount - arguments.orderOffset ||
        !areDistinct(arguments.positions, arguments.inverseMasses, arguments.oppositeAIds,
                     arguments.oppositeBIds, arguments.edgeAIds, arguments.edgeBIds,
                     arguments.supportingClothConstraintIds, arguments.k0, arguments.k1,
                     arguments.k2, arguments.k3, arguments.qScales, arguments.restEnergies,
                     arguments.restGeometryValidFlags, arguments.compliances, arguments.lambdas,
                     arguments.constraintOrder, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    Vec3* positions = nullptr;
    const float* inverseMasses = nullptr;
    const std::uint32_t* oppositeAIds = nullptr;
    const std::uint32_t* oppositeBIds = nullptr;
    const std::uint32_t* edgeAIds = nullptr;
    const std::uint32_t* edgeBIds = nullptr;
    const std::uint32_t* supportingClothConstraintIds = nullptr;
    const std::uint32_t* clothActiveFlags = nullptr;
    const float* coefficient0 = nullptr;
    const float* coefficient1 = nullptr;
    const float* coefficient2 = nullptr;
    const float* coefficient3 = nullptr;
    const float* qScales = nullptr;
    const float* restEnergies = nullptr;
    const std::uint32_t* restGeometryValidFlags = nullptr;
    const float* compliances = nullptr;
    float* lambdas = nullptr;
    const std::uint32_t* constraintOrder = nullptr;
    std::uint32_t* numericalStatus = nullptr;

    Result result = resolveMutable(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.inverseMasses, arguments.particleCount, &inverseMasses);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.oppositeAIds, arguments.constraintCount, &oppositeAIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.oppositeBIds, arguments.constraintCount, &oppositeBIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.edgeAIds, arguments.constraintCount, &edgeAIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.edgeBIds, arguments.constraintCount, &edgeBIds);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.supportingClothConstraintIds, arguments.constraintCount,
                            &supportingClothConstraintIds);
    }
    if (result == Result::kSuccess && arguments.clothConstraintCount != 0) {
      result = resolveConst(arguments.clothActiveFlags, arguments.clothConstraintCount,
                            &clothActiveFlags);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.k0, arguments.constraintCount, &coefficient0);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.k1, arguments.constraintCount, &coefficient1);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.k2, arguments.constraintCount, &coefficient2);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.k3, arguments.constraintCount, &coefficient3);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.qScales, arguments.constraintCount, &qScales);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.restEnergies, arguments.constraintCount, &restEnergies);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.restGeometryValidFlags, arguments.constraintCount,
                            &restGeometryValidFlags);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.compliances, arguments.constraintCount, &compliances);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.lambdas, arguments.constraintCount, &lambdas);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.constraintOrder, arguments.constraintCount, &constraintOrder);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }
    if (arguments.clothConstraintCount != 0 &&
        !areDistinct(arguments.clothActiveFlags, arguments.positions, arguments.inverseMasses,
                     arguments.oppositeAIds, arguments.oppositeBIds, arguments.edgeAIds,
                     arguments.edgeBIds, arguments.supportingClothConstraintIds, arguments.k0,
                     arguments.k1, arguments.k2, arguments.k3, arguments.qScales,
                     arguments.restEnergies, arguments.restGeometryValidFlags,
                     arguments.compliances, arguments.lambdas, arguments.constraintOrder,
                     arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    solveBendKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, inverseMasses, oppositeAIds, oppositeBIds, edgeAIds, edgeBIds,
        supportingClothConstraintIds, clothActiveFlags, coefficient0, coefficient1, coefficient2,
        coefficient3, qScales, restEnergies, restGeometryValidFlags, compliances, lambdas,
        constraintOrder, arguments.particleCount, arguments.constraintCount,
        arguments.clothConstraintCount, arguments.orderOffset, arguments.colorConstraintCount,
        arguments.deltaTime, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchUpdateVelocity(const DispatchDesc& dispatch) noexcept {
    UpdateVelocityKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments) ||
        !hasLaunchCoverage(dispatch, arguments.particleCount) ||
        !std::isfinite(arguments.inverseDeltaTime) || arguments.inverseDeltaTime <= 0.0F ||
        !areDistinct(arguments.positions, arguments.previousPositions, arguments.velocities,
                     arguments.inverseMasses, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    const Vec3* positions = nullptr;
    const Vec3* previousPositions = nullptr;
    Vec3* velocities = nullptr;
    const float* inverseMasses = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveConst(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result =
          resolveConst(arguments.previousPositions, arguments.particleCount, &previousPositions);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.velocities, arguments.particleCount, &velocities);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.inverseMasses, arguments.particleCount, &inverseMasses);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    updateVelocityKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, previousPositions, velocities, inverseMasses, arguments.particleCount,
        arguments.inverseDeltaTime, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchBuildSpatialHash(const DispatchDesc& dispatch) noexcept {
    BuildSpatialHashKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments) ||
        !hasLaunchCoverage(dispatch, arguments.particleCount) ||
        arguments.particleCount > static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
        !std::isfinite(arguments.inverseCellWidth) || arguments.inverseCellWidth <= 0.0F ||
        !areDistinct(arguments.positions, arguments.unsortedKeys, arguments.unsortedValues,
                     arguments.sortedKeys, arguments.sortedValues, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    const Vec3* positions = nullptr;
    std::uint64_t* unsortedKeys = nullptr;
    SpatialHashValue* unsortedValues = nullptr;
    std::uint64_t* sortedKeys = nullptr;
    SpatialHashValue* sortedValues = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveConst(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.unsortedKeys, arguments.particleCount, &unsortedKeys);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.unsortedValues, arguments.particleCount, &unsortedValues);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.sortedKeys, arguments.particleCount, &sortedKeys);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.sortedValues, arguments.particleCount, &sortedValues);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    buildSpatialHashKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, unsortedKeys, unsortedValues, arguments.particleCount,
        arguments.inverseCellWidth, numericalStatus);
    result = cudaResult(cudaGetLastError());
    if (result != Result::kSuccess) {
      return result;
    }

    std::size_t requiredScratchBytes = 0;
    result = cudaResult(cub::DeviceRadixSort::SortPairs(nullptr, requiredScratchBytes, unsortedKeys,
                                                        sortedKeys, unsortedValues, sortedValues,
                                                        static_cast<int>(arguments.particleCount)));
    if (result == Result::kSuccess) {
      result = ensureSortScratch(requiredScratchBytes);
    }
    if (result != Result::kSuccess) {
      return result;
    }
    return cudaResult(cub::DeviceRadixSort::SortPairs(
        sortScratch_, requiredScratchBytes, unsortedKeys, sortedKeys, unsortedValues, sortedValues,
        static_cast<int>(arguments.particleCount)));
  }

  [[nodiscard]] Result dispatchSolveCollisions(const DispatchDesc& dispatch) noexcept {
    SolveCollisionsKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments)) {
      return Result::kInvalidArgument;
    }
    const float particleDiameter = arguments.particleRadius + arguments.particleRadius;
    const float diameterSquared = particleDiameter * particleDiameter;
    if (!hasLaunchCoverage(dispatch, arguments.particleCount) ||
        !std::isfinite(arguments.particleRadius) || arguments.particleRadius <= 0.0F ||
        !std::isfinite(particleDiameter) || particleDiameter <= 0.0F ||
        !std::isfinite(diameterSquared) || diameterSquared <= 0.0F ||
        !std::isfinite(arguments.inverseCellWidth) || arguments.inverseCellWidth <= 0.0F ||
        (arguments.excludedClothPairCount != 0 &&
         (!static_cast<bool>(arguments.excludedClothPairKeys) ||
          !static_cast<bool>(arguments.excludedClothConstraintIds) ||
          !static_cast<bool>(arguments.clothActiveFlags))) ||
        !areDistinct(arguments.positionsIn, arguments.positionsOut, arguments.inverseMasses,
                     arguments.sortedKeys, arguments.sortedValues, arguments.colliderProxies,
                     arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    const Vec3* positionsIn = nullptr;
    Vec3* positionsOut = nullptr;
    const float* inverseMasses = nullptr;
    const std::uint64_t* sortedKeys = nullptr;
    const SpatialHashValue* sortedValues = nullptr;
    const ColliderProxy* colliderProxies = nullptr;
    const std::uint64_t* excludedClothPairKeys = nullptr;
    const std::uint32_t* excludedClothConstraintIds = nullptr;
    const std::uint32_t* clothActiveFlags = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveConst(arguments.positionsIn, arguments.particleCount, &positionsIn);
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.positionsOut, arguments.particleCount, &positionsOut);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.inverseMasses, arguments.particleCount, &inverseMasses);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.sortedKeys, arguments.particleCount, &sortedKeys);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.sortedValues, arguments.particleCount, &sortedValues);
    }
    if (result == Result::kSuccess && arguments.proxyCount != 0) {
      result = resolveConst(arguments.colliderProxies, arguments.proxyCount, &colliderProxies);
    }
    if (result == Result::kSuccess && arguments.excludedClothPairCount != 0) {
      result = resolveConst(arguments.excludedClothPairKeys, arguments.excludedClothPairCount,
                            &excludedClothPairKeys);
    }
    if (result == Result::kSuccess && arguments.excludedClothPairCount != 0) {
      result = resolveConst(arguments.excludedClothConstraintIds, arguments.excludedClothPairCount,
                            &excludedClothConstraintIds);
    }
    if (result == Result::kSuccess && arguments.excludedClothPairCount != 0) {
      result = resolveConst(arguments.clothActiveFlags, arguments.excludedClothPairCount,
                            &clothActiveFlags);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    solveCollisionsKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positionsIn, positionsOut, inverseMasses, sortedKeys, sortedValues, colliderProxies,
        arguments.particleCount, arguments.proxyCount, arguments.particleRadius,
        arguments.inverseCellWidth, excludedClothPairKeys, excludedClothConstraintIds,
        clothActiveFlags, arguments.excludedClothPairCount, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchCountCollisionContacts(const DispatchDesc& dispatch) noexcept {
    CountCollisionContactsKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments)) {
      return Result::kInvalidArgument;
    }
    const float particleDiameter = arguments.particleRadius + arguments.particleRadius;
    const float diameterSquared = particleDiameter * particleDiameter;
    if (!hasLaunchCoverage(dispatch, arguments.particleCount) ||
        !std::isfinite(arguments.particleRadius) || arguments.particleRadius <= 0.0F ||
        !std::isfinite(diameterSquared) || diameterSquared <= 0.0F ||
        !std::isfinite(arguments.inverseCellWidth) || arguments.inverseCellWidth <= 0.0F ||
        (arguments.excludedClothPairCount != 0 &&
         (!static_cast<bool>(arguments.excludedClothPairKeys) ||
          !static_cast<bool>(arguments.excludedClothConstraintIds) ||
          !static_cast<bool>(arguments.clothActiveFlags))) ||
        !areDistinct(arguments.positions, arguments.sortedKeys, arguments.sortedValues,
                     arguments.colliderProxies, arguments.pairCounts, arguments.proxyCounts,
                     arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    const Vec3* positions = nullptr;
    const std::uint64_t* sortedKeys = nullptr;
    const SpatialHashValue* sortedValues = nullptr;
    const ColliderProxy* colliderProxies = nullptr;
    const std::uint64_t* excludedClothPairKeys = nullptr;
    const std::uint32_t* excludedClothConstraintIds = nullptr;
    const std::uint32_t* clothActiveFlags = nullptr;
    std::uint32_t* pairCounts = nullptr;
    std::uint32_t* proxyCounts = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveConst(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.sortedKeys, arguments.particleCount, &sortedKeys);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.sortedValues, arguments.particleCount, &sortedValues);
    }
    if (result == Result::kSuccess && arguments.proxyCount != 0) {
      result = resolveConst(arguments.colliderProxies, arguments.proxyCount, &colliderProxies);
    }
    if (result == Result::kSuccess && arguments.excludedClothPairCount != 0) {
      result = resolveConst(arguments.excludedClothPairKeys, arguments.excludedClothPairCount,
                            &excludedClothPairKeys);
    }
    if (result == Result::kSuccess && arguments.excludedClothPairCount != 0) {
      result = resolveConst(arguments.excludedClothConstraintIds, arguments.excludedClothPairCount,
                            &excludedClothConstraintIds);
    }
    if (result == Result::kSuccess && arguments.excludedClothPairCount != 0) {
      result = resolveConst(arguments.clothActiveFlags, arguments.excludedClothPairCount,
                            &clothActiveFlags);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.pairCounts, arguments.particleCount, &pairCounts);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.proxyCounts, arguments.particleCount, &proxyCounts);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    countCollisionContactsKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, sortedKeys, sortedValues, colliderProxies, pairCounts, proxyCounts,
        arguments.particleCount, arguments.proxyCount, arguments.particleRadius,
        arguments.inverseCellWidth, excludedClothPairKeys, excludedClothConstraintIds,
        clothActiveFlags, arguments.excludedClothPairCount, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result dispatchWriteCollisionContacts(const DispatchDesc& dispatch) noexcept {
    WriteCollisionContactsKernelArgs arguments;
    if (!copySingleArgument(dispatch, &arguments)) {
      return Result::kInvalidArgument;
    }
    const float particleDiameter = arguments.particleRadius + arguments.particleRadius;
    const float diameterSquared = particleDiameter * particleDiameter;
    if (!hasLaunchCoverage(dispatch, arguments.particleCount) ||
        !std::isfinite(arguments.particleRadius) || arguments.particleRadius <= 0.0F ||
        !std::isfinite(diameterSquared) || diameterSquared <= 0.0F ||
        !std::isfinite(arguments.inverseCellWidth) || arguments.inverseCellWidth <= 0.0F ||
        (arguments.excludedClothPairCount != 0 &&
         (!static_cast<bool>(arguments.excludedClothPairKeys) ||
          !static_cast<bool>(arguments.excludedClothConstraintIds) ||
          !static_cast<bool>(arguments.clothActiveFlags))) ||
        !areDistinct(arguments.positions, arguments.sortedKeys, arguments.sortedValues,
                     arguments.colliderProxies, arguments.pairCounts, arguments.proxyCounts,
                     arguments.pairOffsets, arguments.proxyOffsets, arguments.pairIds,
                     arguments.proxyIds, arguments.numericalStatus)) {
      return Result::kInvalidArgument;
    }

    const Vec3* positions = nullptr;
    const std::uint64_t* sortedKeys = nullptr;
    const SpatialHashValue* sortedValues = nullptr;
    const ColliderProxy* colliderProxies = nullptr;
    const std::uint64_t* excludedClothPairKeys = nullptr;
    const std::uint32_t* excludedClothConstraintIds = nullptr;
    const std::uint32_t* clothActiveFlags = nullptr;
    const std::uint32_t* pairCounts = nullptr;
    const std::uint32_t* proxyCounts = nullptr;
    const std::uint32_t* pairOffsets = nullptr;
    const std::uint32_t* proxyOffsets = nullptr;
    std::uint64_t* pairIds = nullptr;
    std::uint64_t* proxyIds = nullptr;
    std::uint32_t* numericalStatus = nullptr;
    Result result = resolveConst(arguments.positions, arguments.particleCount, &positions);
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.sortedKeys, arguments.particleCount, &sortedKeys);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.sortedValues, arguments.particleCount, &sortedValues);
    }
    if (result == Result::kSuccess && arguments.proxyCount != 0) {
      result = resolveConst(arguments.colliderProxies, arguments.proxyCount, &colliderProxies);
    }
    if (result == Result::kSuccess && arguments.excludedClothPairCount != 0) {
      result = resolveConst(arguments.excludedClothPairKeys, arguments.excludedClothPairCount,
                            &excludedClothPairKeys);
    }
    if (result == Result::kSuccess && arguments.excludedClothPairCount != 0) {
      result = resolveConst(arguments.excludedClothConstraintIds, arguments.excludedClothPairCount,
                            &excludedClothConstraintIds);
    }
    if (result == Result::kSuccess && arguments.excludedClothPairCount != 0) {
      result = resolveConst(arguments.clothActiveFlags, arguments.excludedClothPairCount,
                            &clothActiveFlags);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.pairCounts, arguments.particleCount, &pairCounts);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.proxyCounts, arguments.particleCount, &proxyCounts);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.pairOffsets, arguments.particleCount, &pairOffsets);
    }
    if (result == Result::kSuccess) {
      result = resolveConst(arguments.proxyOffsets, arguments.particleCount, &proxyOffsets);
    }
    if (result == Result::kSuccess) {
      result =
          resolveMutable(arguments.pairIds,
                         arguments.totalPairCount == 0 ? 1U : arguments.totalPairCount, &pairIds);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.proxyIds,
                              arguments.totalProxyCount == 0 ? 1U : arguments.totalProxyCount,
                              &proxyIds);
    }
    if (result == Result::kSuccess) {
      result = resolveMutable(arguments.numericalStatus, 1, &numericalStatus);
    }
    if (result != Result::kSuccess) {
      return result;
    }

    writeCollisionContactsKernel<<<dispatch.grid.x, dispatch.block.x>>>(
        positions, sortedKeys, sortedValues, colliderProxies, pairCounts, proxyCounts, pairOffsets,
        proxyOffsets, pairIds, proxyIds, arguments.particleCount, arguments.proxyCount,
        arguments.totalPairCount, arguments.totalProxyCount, arguments.particleRadius,
        arguments.inverseCellWidth, excludedClothPairKeys, excludedClothConstraintIds,
        clothActiveFlags, arguments.excludedClothPairCount, numericalStatus);
    return cudaResult(cudaGetLastError());
  }

  [[nodiscard]] Result ensureSortScratch(std::size_t sizeBytes) noexcept {
    if (sizeBytes <= sortScratchCapacity_) {
      return Result::kSuccess;
    }
    Result result = sync();
    if (result != Result::kSuccess) {
      return result;
    }
    void* newScratch = nullptr;
    result = cudaResult(cudaMalloc(&newScratch, sizeBytes));
    if (result != Result::kSuccess) {
      return result;
    }
    (void)cudaFree(sortScratch_);
    sortScratch_ = newScratch;
    sortScratchCapacity_ = sizeBytes;
    return Result::kSuccess;
  }

  [[nodiscard]] Result ensureReductionScratch(std::size_t elementCount) noexcept {
    if (elementCount <= reductionScratchCapacity_) {
      return Result::kSuccess;
    }
    if (elementCount > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      return Result::kOutOfBounds;
    }

    Result result = sync();
    if (result != Result::kSuccess) {
      return result;
    }

    float* newScratchA = nullptr;
    float* newScratchB = nullptr;
    const std::size_t sizeBytes = elementCount * sizeof(float);
    result = cudaResult(cudaMalloc(&newScratchA, sizeBytes));
    if (result != Result::kSuccess) {
      return result;
    }
    result = cudaResult(cudaMalloc(&newScratchB, sizeBytes));
    if (result != Result::kSuccess) {
      (void)cudaFree(newScratchA);
      return result;
    }

    (void)cudaFree(reductionScratchA_);
    (void)cudaFree(reductionScratchB_);
    reductionScratchA_ = newScratchA;
    reductionScratchB_ = newScratchB;
    reductionScratchCapacity_ = elementCount;
    return Result::kSuccess;
  }

  [[nodiscard]] static bool isDefaultStream(Stream stream) noexcept { return stream.id == 0; }
  [[nodiscard]] static bool isRangeValid(std::size_t capacity, std::size_t offset,
                                         std::size_t sizeBytes) noexcept {
    return offset <= capacity && sizeBytes <= capacity - offset;
  }

  std::map<std::uint64_t, Allocation> allocations_;
  std::uint64_t ownerId_ = 0;
  std::uint64_t nextId_ = 1;
  std::size_t allocatedBytes_ = 0;
  float* reductionScratchA_ = nullptr;
  float* reductionScratchB_ = nullptr;
  std::size_t reductionScratchCapacity_ = 0;
  void* sortScratch_ = nullptr;
  std::size_t sortScratchCapacity_ = 0;
};

}  // namespace

std::unique_ptr<Backend> createCudaBackend() { return std::make_unique<CudaBackend>(); }

namespace cuda {

int backendProbe() noexcept {
  probeKernel<<<1, 1>>>();
  const cudaError_t launchResult = cudaGetLastError();
  if (launchResult != cudaSuccess) {
    return static_cast<int>(launchResult);
  }
  return static_cast<int>(cudaDeviceSynchronize());
}

}  // namespace cuda
}  // namespace apx::compute
