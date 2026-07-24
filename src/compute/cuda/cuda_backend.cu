#include <cuda_runtime_api.h>

#include "compute/cuda/cuda_backend.h"

namespace apx::compute::cuda {
namespace {

__global__ void probeKernel() {}

}  // namespace

int backendProbe() noexcept {
  probeKernel<<<1, 1>>>();
  const cudaError_t launchResult = cudaGetLastError();
  if (launchResult != cudaSuccess) {
    return static_cast<int>(launchResult);
  }
  return static_cast<int>(cudaDeviceSynchronize());
}

}  // namespace apx::compute::cuda
