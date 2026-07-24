namespace apx::compute::cuda {
namespace {

__global__ void probeKernel() {}

}  // namespace

int backendProbe() noexcept {
  probeKernel<<<1, 1>>>();
  return 0;
}

}  // namespace apx::compute::cuda
