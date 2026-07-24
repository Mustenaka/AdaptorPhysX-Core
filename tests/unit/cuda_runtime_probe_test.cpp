#include <gtest/gtest.h>

#include "compute/cuda/cuda_backend.h"

namespace apx::compute::cuda {
namespace {

TEST(CudaRuntimeProbe, LaunchesLinksAndSynchronizesDeviceKernel) { EXPECT_EQ(backendProbe(), 0); }

}  // namespace
}  // namespace apx::compute::cuda
