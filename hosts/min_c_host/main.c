#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "adaptorphysx/apx_c_api.h"

_Static_assert(sizeof(ApxVec3) == 12, "ApxVec3 ABI layout changed");
_Static_assert(sizeof(ApxWorldDesc) == 48, "ApxWorldDesc ABI layout changed");
_Static_assert(sizeof(ApxParticleDesc) == 28, "ApxParticleDesc ABI layout changed");
_Static_assert(sizeof(ApxDistanceConstraintDesc) == 16,
               "ApxDistanceConstraintDesc ABI layout changed");
_Static_assert(sizeof(ApxColliderProxy) == 48, "ApxColliderProxy ABI layout changed");

static float absoluteFloat(float value) { return value < 0.0f ? -value : value; }

static int reportFailure(const char* operation, ApxResult result) {
  fprintf(stderr, "%s failed with ApxResult=%d\n", operation, (int)result);
  return 1;
}

int main(int argc, char** argv) {
  ApxBackendKind backend = APX_BACKEND_CPU;
  int usePlane = 0;
  int index = 1;
  ApxWorldHandle world = NULL;
  int mapped = 0;
  int exitCode = 1;

  while (index < argc) {
    if (strcmp(argv[index], "--backend") == 0 && index + 1 < argc) {
      ++index;
      if (strcmp(argv[index], "cpu") == 0) {
        backend = APX_BACKEND_CPU;
      } else if (strcmp(argv[index], "cuda") == 0) {
        backend = APX_BACKEND_CUDA;
      } else {
        fprintf(stderr, "unknown backend: %s\n", argv[index]);
        return 2;
      }
    } else if (strcmp(argv[index], "--plane") == 0) {
      usePlane = 1;
    } else {
      fprintf(stderr, "unknown argument: %s\n", argv[index]);
      return 2;
    }
    ++index;
  }

  {
    uint32_t major = UINT32_MAX;
    uint32_t minor = UINT32_MAX;
    const ApxResult result = apxGetAbiVersion(&major, &minor);
    if (result != APX_RESULT_SUCCESS) {
      return reportFailure("apxGetAbiVersion", result);
    }
    if (major != APX_ABI_VERSION_MAJOR || minor != APX_ABI_VERSION_MINOR) {
      fprintf(stderr, "ABI version mismatch: runtime=%u.%u header=%u.%u\n", major, minor,
              APX_ABI_VERSION_MAJOR, APX_ABI_VERSION_MINOR);
      return 1;
    }
  }

  {
    ApxWorldDesc desc = {0};
    ApxResult result;
    desc.structSize = (uint32_t)sizeof(desc);
    desc.backend = backend;
    desc.fixedTimeStep = 1.0f / 120.0f;
    desc.solverIterations = UINT32_C(8);
    desc.gravity.x = 0.0f;
    desc.gravity.y = -9.81f;
    desc.gravity.z = 0.0f;
    desc.particleRadius = 0.1f;
    desc.initialParticleCapacity = UINT32_C(2);

    result = apxCreateWorld(&desc, &world);
    if (result != APX_RESULT_SUCCESS) {
      return reportFailure("apxCreateWorld", result);
    }
  }

  {
    ApxParticleDesc particles[2] = {0};
    uint32_t firstParticleId = UINT32_MAX;
    ApxResult result;

    particles[0].position.x = -0.5f;
    particles[0].position.y = 2.0f;
    particles[0].inverseMass = 1.0f;
    particles[1].position.x = 0.5f;
    particles[1].position.y = 2.0f;
    particles[1].inverseMass = 1.0f;

    result = apxAddParticles(world, particles, UINT32_C(2), &firstParticleId);
    if (result != APX_RESULT_SUCCESS || firstParticleId != 0) {
      exitCode = reportFailure("apxAddParticles", result);
      goto cleanup;
    }
  }

  {
    ApxDistanceConstraintDesc constraint = {0};
    uint32_t firstConstraintId = UINT32_MAX;
    ApxResult result;
    constraint.particleA = UINT32_C(0);
    constraint.particleB = UINT32_C(1);
    constraint.restLength = 1.0f;
    constraint.compliance = 0.0f;
    result = apxAddDistanceConstraints(world, &constraint, UINT32_C(1), &firstConstraintId);
    if (result != APX_RESULT_SUCCESS || firstConstraintId != 0) {
      exitCode = reportFailure("apxAddDistanceConstraints", result);
      goto cleanup;
    }
  }

  if (usePlane) {
    ApxColliderProxy plane = {0};
    ApxResult result;
    plane.type = APX_COLLIDER_PLANE;
    plane.data0.y = 1.0f;
    plane.data0.w = 0.0f;
    result = apxSetColliderProxies(world, &plane, UINT32_C(1));
    if (result != APX_RESULT_SUCCESS) {
      exitCode = reportFailure("apxSetColliderProxies", result);
      goto cleanup;
    }
  }

  {
    uint32_t frame;
    for (frame = 0; frame < UINT32_C(60); ++frame) {
      const ApxResult result = apxStep(world, 1.0f / 60.0f);
      if (result != APX_RESULT_SUCCESS) {
        exitCode = reportFailure("apxStep", result);
        goto cleanup;
      }
    }
  }

  {
    ApxBufferView view = {0};
    const ApxVec3* positions;
    float deltaX;
    float deltaY;
    float deltaZ;
    float distanceSquared;
    ApxResult result = apxMapParticleBuffer(world, &view);
    if (result != APX_RESULT_SUCCESS) {
      exitCode = reportFailure("apxMapParticleBuffer", result);
      goto cleanup;
    }
    mapped = 1;

    if (view.data == NULL || view.elementCount != UINT32_C(2) ||
        view.elementStrideBytes != sizeof(ApxVec3) ||
        view.sizeBytes != UINT64_C(2) * sizeof(ApxVec3)) {
      fprintf(stderr, "unexpected mapped particle view layout\n");
      goto cleanup;
    }

    positions = (const ApxVec3*)view.data;
    if (!isfinite(positions[0].x) || !isfinite(positions[0].y) || !isfinite(positions[0].z) ||
        !isfinite(positions[1].x) || !isfinite(positions[1].y) || !isfinite(positions[1].z)) {
      fprintf(stderr, "non-finite mapped position\n");
      goto cleanup;
    }
    if (!(positions[0].y < 1.9f && positions[1].y < 1.9f)) {
      fprintf(stderr, "falling scene did not move downward\n");
      goto cleanup;
    }
    if (usePlane && (positions[0].y < 0.099f || positions[1].y < 0.099f)) {
      fprintf(stderr, "plane collision penetration exceeded tolerance\n");
      goto cleanup;
    }

    deltaX = positions[0].x - positions[1].x;
    deltaY = positions[0].y - positions[1].y;
    deltaZ = positions[0].z - positions[1].z;
    distanceSquared = deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ;
    if (absoluteFloat(distanceSquared - 1.0f) > 1.0e-3f) {
      fprintf(stderr, "distance constraint drifted: squared distance=%g\n",
              (double)distanceSquared);
      goto cleanup;
    }

    printf("AdaptorPhysX ABI v%u.%u backend=%s p0=(%.4f, %.4f, %.4f)\n", APX_ABI_VERSION_MAJOR,
           APX_ABI_VERSION_MINOR, backend == APX_BACKEND_CUDA ? "cuda" : "cpu",
           (double)positions[0].x, (double)positions[0].y, (double)positions[0].z);
  }

  exitCode = 0;

cleanup:
  if (mapped) {
    const ApxResult result = apxUnmapParticleBuffer(world);
    if (result != APX_RESULT_SUCCESS) {
      exitCode = reportFailure("apxUnmapParticleBuffer", result);
    }
  }
  if (world != NULL) {
    const ApxResult result = apxDestroyWorld(world);
    if (result != APX_RESULT_SUCCESS) {
      exitCode = reportFailure("apxDestroyWorld", result);
    }
  }
  return exitCode;
}
