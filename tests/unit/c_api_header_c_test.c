#include <stddef.h>
#include <stdint.h>

#include "adaptorphysx/apx_c_api.h"

_Static_assert(sizeof(ApxResult) == 4, "ApxResult must be fixed-width");
_Static_assert(sizeof(ApxVec3) == 12, "ApxVec3 ABI layout changed");
_Static_assert(sizeof(ApxVec4) == 16, "ApxVec4 ABI layout changed");
_Static_assert(sizeof(ApxWorldDesc) == 48, "ApxWorldDesc ABI layout changed");
_Static_assert(sizeof(ApxParticleDesc) == 28, "ApxParticleDesc ABI layout changed");
_Static_assert(sizeof(ApxDistanceConstraintDesc) == 16,
               "ApxDistanceConstraintDesc ABI layout changed");
_Static_assert(sizeof(ApxColliderProxy) == 48, "ApxColliderProxy ABI layout changed");
_Static_assert(sizeof(void*) != 8 || sizeof(ApxBufferView) == 24,
               "ApxBufferView x64 ABI layout changed");
_Static_assert(offsetof(ApxVec3, x) == 0 && offsetof(ApxVec3, y) == 4 && offsetof(ApxVec3, z) == 8,
               "ApxVec3 field offsets changed");
_Static_assert(offsetof(ApxVec4, w) == 12, "ApxVec4 field offsets changed");
_Static_assert(offsetof(ApxWorldDesc, structSize) == 0 && offsetof(ApxWorldDesc, backend) == 4 &&
                   offsetof(ApxWorldDesc, fixedTimeStep) == 8 &&
                   offsetof(ApxWorldDesc, solverIterations) == 12 &&
                   offsetof(ApxWorldDesc, gravity) == 16 &&
                   offsetof(ApxWorldDesc, particleRadius) == 28 &&
                   offsetof(ApxWorldDesc, initialParticleCapacity) == 32 &&
                   offsetof(ApxWorldDesc, reserved) == 36,
               "ApxWorldDesc field offsets changed");
_Static_assert(offsetof(ApxParticleDesc, position) == 0 &&
                   offsetof(ApxParticleDesc, velocity) == 12 &&
                   offsetof(ApxParticleDesc, inverseMass) == 24,
               "ApxParticleDesc field offsets changed");
_Static_assert(offsetof(ApxDistanceConstraintDesc, particleA) == 0 &&
                   offsetof(ApxDistanceConstraintDesc, particleB) == 4 &&
                   offsetof(ApxDistanceConstraintDesc, restLength) == 8 &&
                   offsetof(ApxDistanceConstraintDesc, compliance) == 12,
               "ApxDistanceConstraintDesc field offsets changed");
_Static_assert(offsetof(ApxColliderProxy, type) == 0 && offsetof(ApxColliderProxy, reserved) == 4 &&
                   offsetof(ApxColliderProxy, data0) == 16 &&
                   offsetof(ApxColliderProxy, data1) == 32,
               "ApxColliderProxy field offsets changed");
_Static_assert(sizeof(void*) != 8 ||
                   (offsetof(ApxBufferView, data) == 0 && offsetof(ApxBufferView, sizeBytes) == 8 &&
                    offsetof(ApxBufferView, elementCount) == 16 &&
                    offsetof(ApxBufferView, elementStrideBytes) == 20),
               "ApxBufferView x64 field offsets changed");

int main(void) {
  uint32_t major = UINT32_MAX;
  uint32_t minor = UINT32_MAX;
  ApxWorldDesc desc = {0};
  ApxWorldHandle world = 0;
  ApxResult result = apxGetAbiVersion(&major, &minor);
  if (result != APX_RESULT_SUCCESS || major != APX_ABI_VERSION_MAJOR ||
      minor != APX_ABI_VERSION_MINOR) {
    return 1;
  }

  desc.structSize = (uint32_t)sizeof(desc);
  desc.backend = APX_BACKEND_CPU;
  desc.fixedTimeStep = 1.0f / 120.0f;
  desc.solverIterations = UINT32_C(8);
  desc.gravity.y = -9.81f;
  result = apxCreateWorld(&desc, &world);
  if (result != APX_RESULT_SUCCESS || world == 0) {
    return 2;
  }
  return apxDestroyWorld(world) == APX_RESULT_SUCCESS ? 0 : 3;
}
