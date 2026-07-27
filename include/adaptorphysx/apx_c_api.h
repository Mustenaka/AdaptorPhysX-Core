#pragma once

#include <stdint.h>

#if defined(_WIN32)
#if defined(APX_C_API_EXPORTS)
#define APX_API __declspec(dllexport)
#else
#define APX_API __declspec(dllimport)
#endif
#define APX_CALL __cdecl
#elif defined(__GNUC__) || defined(__clang__)
#define APX_API __attribute__((visibility("default")))
#define APX_CALL
#else
#define APX_API
#define APX_CALL
#endif

#if defined(__cplusplus)
#define APX_NOEXCEPT noexcept
extern "C" {
#else
#define APX_NOEXCEPT
#endif

#define APX_ABI_VERSION_MAJOR UINT32_C(0)
#define APX_ABI_VERSION_MINOR UINT32_C(6)
#define APX_ABI_VERSION ((APX_ABI_VERSION_MAJOR << UINT32_C(16)) | APX_ABI_VERSION_MINOR)

typedef int32_t ApxResult;

#define APX_RESULT_SUCCESS ((ApxResult)0)
#define APX_RESULT_INVALID_ARGUMENT ((ApxResult)1)
#define APX_RESULT_INVALID_HANDLE ((ApxResult)2)
#define APX_RESULT_INVALID_STATE ((ApxResult)3)
#define APX_RESULT_CAPACITY_EXCEEDED ((ApxResult)4)
#define APX_RESULT_OUT_OF_MEMORY ((ApxResult)5)
#define APX_RESULT_UNSUPPORTED ((ApxResult)6)
#define APX_RESULT_NUMERICAL_FAILURE ((ApxResult)7)
#define APX_RESULT_BACKEND_ERROR ((ApxResult)8)
#define APX_RESULT_INTERNAL_ERROR ((ApxResult)9)
#define APX_RESULT_ALREADY_MAPPED ((ApxResult)10)
#define APX_RESULT_NOT_MAPPED ((ApxResult)11)

typedef uint32_t ApxBackendKind;

#define APX_BACKEND_CPU ((ApxBackendKind)0)
#define APX_BACKEND_CUDA ((ApxBackendKind)1)

typedef uint32_t ApxColliderProxyType;

#define APX_COLLIDER_SPHERE ((ApxColliderProxyType)0)
#define APX_COLLIDER_CAPSULE ((ApxColliderProxyType)1)
#define APX_COLLIDER_PLANE ((ApxColliderProxyType)2)

typedef struct ApxWorld ApxWorld;
typedef ApxWorld* ApxWorldHandle;

typedef struct ApxVec3 {
  float x;
  float y;
  float z;
} ApxVec3;

typedef struct ApxVec4 {
  float x;
  float y;
  float z;
  float w;
} ApxVec4;

typedef struct ApxWorldDesc {
  uint32_t structSize;
  ApxBackendKind backend;
  float fixedTimeStep;
  uint32_t solverIterations;
  ApxVec3 gravity;
  /* Zero disables all Phase 0 collision work. */
  float particleRadius;
  uint32_t initialParticleCapacity;
  /* Reserved fields must be zero. */
  uint32_t reserved[3];
} ApxWorldDesc;

typedef struct ApxParticleDesc {
  ApxVec3 position;
  ApxVec3 velocity;
  float inverseMass;
} ApxParticleDesc;

/*
 * Runtime kinematic state for an existing active particle.
 * active must be 0 or 1. Batches
 * must use strictly ascending, unique
 * particleId values. An active target is applied after
 * integration and after
 * every solver iteration of the next completed fixed substep. Releasing a

 * * target clears its velocity before ordinary integration resumes.
 */
typedef struct ApxKinematicTarget {
  uint32_t particleId;
  uint32_t active;
  ApxVec3 position;
} ApxKinematicTarget;

typedef struct ApxDistanceConstraintDesc {
  uint32_t particleA;
  uint32_t particleB;
  float restLength;
  float compliance;
} ApxDistanceConstraintDesc;

typedef uint32_t ApxClothDirection;

#define APX_CLOTH_DIRECTION_WARP ((ApxClothDirection)0)
#define APX_CLOTH_DIRECTION_WEFT ((ApxClothDirection)1)
#define APX_CLOTH_DIRECTION_SHEAR ((ApxClothDirection)2)
#define APX_NO_SUPPORTING_CLOTH_CONSTRAINT UINT32_MAX

typedef struct ApxClothDistanceConstraintDesc {
  uint32_t particleA;
  uint32_t particleB;
  float restLength;
  float compliance;
  /*
   * Stretch ratio sampled after integration and before the first solver
   * iteration; this
   * is predicted-position data, not post-solve strain.
   */
  float breakThreshold;
  ApxClothDirection direction;
} ApxClothDistanceConstraintDesc;

typedef struct ApxBendConstraintDesc {
  uint32_t oppositeA;
  uint32_t oppositeB;
  uint32_t edgeA;
  uint32_t edgeB;
  uint32_t supportingClothConstraint;
  float compliance;
} ApxBendConstraintDesc;

typedef struct ApxRenderVertexBindingDesc {
  uint32_t particleA;
  uint32_t particleB;
  uint32_t particleC;
  float weightA;
  float weightB;
  float weightC;
} ApxRenderVertexBindingDesc;

typedef struct ApxCutQuery {
  ApxVec3 start;
  ApxVec3 end;
  ApxVec3 sideNormal;
  float radius;
} ApxCutQuery;

typedef struct ApxCutResult {
  uint32_t cutId;
  uint32_t cutConstraintCount;
  uint32_t splitParticleCount;
  uint32_t firstSplitParticleId;
} ApxCutResult;

/*
 * Proxy IDs are their stable caller-array indices.
 * Zero-initialize the full structure before filling it. Reserved and unused
 * fields must remain zero.
 * sphere:  data0=(center.xyz, radius)
 * capsule: data0=(pointA.xyz, radius), data1=(pointB.xyz, 0)
 * plane:   data0=(normal.xyz, offset)
 */
typedef struct ApxColliderProxy {
  ApxColliderProxyType type;
  uint32_t reserved[3];
  ApxVec4 data0;
  ApxVec4 data1;
} ApxColliderProxy;

/*
 * A successful map returns a blocking, host-readable snapshot of contiguous
 * ApxVec3 positions. The pointer is read-only and remains valid until unmap or
 * world destruction. An empty view has a null data pointer and retains the
 * ApxVec3 stride.
 */
typedef struct ApxBufferView {
  const void* data;
  uint64_t sizeBytes;
  uint32_t elementCount;
  uint32_t elementStrideBytes;
} ApxBufferView;

APX_API ApxResult APX_CALL apxGetAbiVersion(uint32_t* outMajor, uint32_t* outMinor) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxCreateWorld(const ApxWorldDesc* desc,
                                          ApxWorldHandle* outWorld) APX_NOEXCEPT;

/*
 * Additive fixed-capacity creation path for sealed runtime particle
 * activation.
 * maximumParticleCapacity must be non-zero and no smaller than
 * desc->initialParticleCapacity.
 * All particle and collision buffers use this
 * immutable upper bound; apxCut never grows it.
 */
APX_API ApxResult APX_CALL
apxCreateWorldWithParticleCapacity(const ApxWorldDesc* desc, uint32_t maximumParticleCapacity,
                                   ApxWorldHandle* outWorld) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxDestroyWorld(ApxWorldHandle world) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxAddParticles(ApxWorldHandle world, const ApxParticleDesc* particles,
                                           uint32_t count,
                                           uint32_t* outFirstParticleId) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxAddDistanceConstraints(ApxWorldHandle world,
                                                     const ApxDistanceConstraintDesc* constraints,
                                                     uint32_t count,
                                                     uint32_t* outFirstConstraintId) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxAddClothDistanceConstraints(
    ApxWorldHandle world, const ApxClothDistanceConstraintDesc* constraints, uint32_t count,
    uint32_t* outFirstConstraintId) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxAddBendConstraints(ApxWorldHandle world,
                                                 const ApxBendConstraintDesc* constraints,
                                                 uint32_t count,
                                                 uint32_t* outFirstConstraintId) APX_NOEXCEPT;

/*
 * Returns all cloth-distance IDs that have broken since world creation in
 * ascending stable-ID
 * order. The query is cumulative and non-consuming.
 */
APX_API ApxResult APX_CALL apxGetBrokenClothDistanceConstraintIds(ApxWorldHandle world,
                                                                  uint32_t* outConstraintIds,
                                                                  uint32_t capacity,
                                                                  uint32_t* outCount) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxSetRenderVertexBindings(ApxWorldHandle world,
                                                      const ApxRenderVertexBindingDesc* bindings,
                                                      uint32_t count) APX_NOEXCEPT;

/*
 * Deterministically binds each render rest vertex to the closest simulation
 * triangle.
 * Triangle particle IDs are a flattened triangleCount*3 array in
 * stable caller order; exact
 * distance ties retain the smaller triangle ID.
 */
APX_API ApxResult APX_CALL apxBindRenderVertices(ApxWorldHandle world,
                                                 const ApxVec3* renderRestPositions,
                                                 uint32_t renderVertexCount,
                                                 const uint32_t* simulationTriangleParticleIds,
                                                 uint32_t simulationTriangleCount) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxGetRenderVertexBindings(ApxWorldHandle world,
                                                      ApxRenderVertexBindingDesc* outBindings,
                                                      uint32_t capacity,
                                                      uint32_t* outCount) APX_NOEXCEPT;

/* Flattened triangleCount*3 stable render vertex IDs. */
APX_API ApxResult APX_CALL apxSetRenderTriangles(ApxWorldHandle world,
                                                 const uint32_t* triangleVertexIds,
                                                 uint32_t triangleCount) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxGetRenderVertexPositions(ApxWorldHandle world, ApxVec3* outPositions,
                                                       uint32_t capacity,
                                                       uint32_t* outCount) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxGetRenderVertexNormals(ApxWorldHandle world, ApxVec3* outNormals,
                                                     uint32_t capacity,
                                                     uint32_t* outCount) APX_NOEXCEPT;

/*
 * Applies one swept-segment cut at a synchronized fixed-substep boundary.
 * The world must already be running. Successful cut IDs are stable and
 * ascending. firstSplitParticleId is UINT32_MAX when no particle was split.
 */
APX_API ApxResult APX_CALL apxCut(ApxWorldHandle world, const ApxCutQuery* query,
                                  ApxCutResult* outResult) APX_NOEXCEPT;

/*
 * Returns the exact stable-ID sets from the most recent successful apxCut.
 * IDs are ascending;
 * queries are cumulative for that event and non-consuming.
 * All three count pointers are
 * required. Passing all three data pointers as null
 * with zero capacities performs a count-only
 * query. Otherwise, a null data
 * pointer is valid only when that event set is empty. If any
 * capacity is
 * insufficient, no data buffer is written and all required counts are returned.
 */
APX_API ApxResult APX_CALL
apxGetLastCutDetails(ApxWorldHandle world, uint32_t* outConstraintIds, uint32_t constraintCapacity,
                     uint32_t* outConstraintCount, uint32_t* outAffectedParticleIds,
                     uint32_t affectedParticleCapacity, uint32_t* outAffectedParticleCount,
                     uint32_t* outActivatedParticleIds, uint32_t activatedParticleCapacity,
                     uint32_t* outActivatedParticleCount) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxSetKinematicTargets(ApxWorldHandle world,
                                                  const ApxKinematicTarget* targets,
                                                  uint32_t count) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxSetColliderProxies(ApxWorldHandle world,
                                                 const ApxColliderProxy* proxies,
                                                 uint32_t count) APX_NOEXCEPT;

/*
 * frameDeltaTime is accumulated and only complete fixed substeps execute.
 * The first successful positive-time step seals particle/constraint topology;
 * step(0) does not seal it.
 */
APX_API ApxResult APX_CALL apxStep(ApxWorldHandle world, float frameDeltaTime) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxMapParticleBuffer(ApxWorldHandle world,
                                                ApxBufferView* outView) APX_NOEXCEPT;

APX_API ApxResult APX_CALL apxUnmapParticleBuffer(ApxWorldHandle world) APX_NOEXCEPT;

#if defined(__cplusplus)
} /* extern "C" */
#endif
