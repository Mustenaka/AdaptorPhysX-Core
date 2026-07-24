#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "compute/backend.h"
#include "compute/cuda/cuda_backend.h"

namespace apx::compute {
namespace {

[[nodiscard]] std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

[[nodiscard]] float runReduction(Backend* backend, const std::vector<float>& values) {
  Buffer input;
  Buffer output;
  const std::size_t inputBytes =
      values.empty() ? 1 : values.size() * static_cast<std::size_t>(sizeof(float));
  EXPECT_EQ(backend->allocate(inputBytes, BufferUsage::kStorage, &input), Result::kSuccess);
  EXPECT_EQ(backend->allocate(sizeof(float), BufferUsage::kStorage, &output), Result::kSuccess);
  if (!values.empty()) {
    EXPECT_EQ(backend->upload(input, 0, values.data(), values.size() * sizeof(float)),
              Result::kSuccess);
  }

  const ReduceDesc reduce{ReduceOperation::kSumFloat32, input, values.size(), output, {}};
  EXPECT_EQ(backend->reduce(reduce), Result::kSuccess);
  float result = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(backend->download(output, 0, &result, sizeof(result)), Result::kSuccess);
  EXPECT_EQ(backend->free(&input), Result::kSuccess);
  EXPECT_EQ(backend->free(&output), Result::kSuccess);
  return result;
}

TEST(ReductionCpuCudaCrosscheck, MatchesEveryOutputBitAcrossLengthsAndCancellation) {
  auto cpu = createCpuBackend();
  auto cuda = createCudaBackend();
  ASSERT_NE(cuda, nullptr);

  std::vector<std::vector<float>> cases{
      {},
      {-0.0F},
      {1.25F, -4.0F},
      {1.0F, 2.0F, 3.0F},
      {1.0e20F, 1.0F, -1.0e20F, 3.0F},
      {8.0F, -1.0F, 0.5F, 2.0F, -3.0F},
      {std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::denorm_min(), -0.0F},
      {std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
       std::numeric_limits<float>::max() * 0.5F, -std::numeric_limits<float>::max() * 0.5F},
  };

  std::vector<float> powerOfTwo(1024);
  for (std::size_t index = 0; index < powerOfTwo.size(); ++index) {
    powerOfTwo[index] = static_cast<float>(static_cast<int>(index % 19) - 9) * 0.25F;
  }
  cases.push_back(std::move(powerOfTwo));

  std::vector<float> largeNonPowerOfTwo(100003);
  for (std::size_t index = 0; index < largeNonPowerOfTwo.size(); ++index) {
    largeNonPowerOfTwo[index] = static_cast<float>(static_cast<int>(index % 37) - 18) * 0.0625F;
  }
  cases.push_back(std::move(largeNonPowerOfTwo));

  for (const auto& values : cases) {
    const std::uint32_t cpuBits = floatBits(runReduction(cpu.get(), values));
    for (int repetition = 0; repetition < 4; ++repetition) {
      EXPECT_EQ(floatBits(runReduction(cuda.get(), values)), cpuBits);
    }
  }
}

TEST(ReductionCpuCudaCrosscheck, ReusesScratchAcrossBackToBackAsynchronousReductions) {
  auto cpu = createCpuBackend();
  auto cuda = createCudaBackend();
  ASSERT_NE(cuda, nullptr);

  std::array<std::vector<float>, 3> values;
  values[0].resize(131071);
  values[1].resize(5);
  values[2].resize(100003);
  for (std::size_t caseIndex = 0; caseIndex < values.size(); ++caseIndex) {
    for (std::size_t index = 0; index < values[caseIndex].size(); ++index) {
      const int centered = static_cast<int>((index + caseIndex * 7) % 41) - 20;
      values[caseIndex][index] = static_cast<float>(centered) * 0.03125F;
    }
  }

  std::array<std::uint32_t, 3> expectedBits{};
  std::array<Buffer, 3> inputs{};
  std::array<Buffer, 3> outputs{};
  for (std::size_t index = 0; index < values.size(); ++index) {
    expectedBits[index] = floatBits(runReduction(cpu.get(), values[index]));
    ASSERT_EQ(
        cuda->allocate(values[index].size() * sizeof(float), BufferUsage::kStorage, &inputs[index]),
        Result::kSuccess);
    ASSERT_EQ(cuda->allocate(sizeof(float), BufferUsage::kStorage, &outputs[index]),
              Result::kSuccess);
    ASSERT_EQ(
        cuda->upload(inputs[index], 0, values[index].data(), values[index].size() * sizeof(float)),
        Result::kSuccess);
  }

  for (std::size_t index = 0; index < values.size(); ++index) {
    const ReduceDesc reduce{
        ReduceOperation::kSumFloat32, inputs[index], values[index].size(), outputs[index], {}};
    ASSERT_EQ(cuda->reduce(reduce), Result::kSuccess);
  }
  ASSERT_EQ(cuda->sync(), Result::kSuccess);

  for (std::size_t index = 0; index < values.size(); ++index) {
    float result = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(cuda->download(outputs[index], 0, &result, sizeof(result)), Result::kSuccess);
    EXPECT_EQ(floatBits(result), expectedBits[index]);
    EXPECT_EQ(cuda->free(&inputs[index]), Result::kSuccess);
    EXPECT_EQ(cuda->free(&outputs[index]), Result::kSuccess);
  }
}

TEST(ReductionCudaBackend, OwnsUploadSourceAndSynchronizesBeforeFree) {
  auto backend = createCudaBackend();
  ASSERT_NE(backend, nullptr);
  EXPECT_EQ(backend->kind(), BackendKind::kCuda);
  EXPECT_EQ(backend->defaultStream(), Stream{});
  EXPECT_EQ(backend->sync(), Result::kSuccess);

  Buffer input;
  Buffer output;
  ASSERT_EQ(backend->allocate(4 * sizeof(float), BufferUsage::kStorage, &input), Result::kSuccess);
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kStorage, &output), Result::kSuccess);
  std::vector<float> source{1.0F, 2.0F, 3.0F, 4.0F};
  ASSERT_EQ(backend->upload(input, 0, source.data(), source.size() * sizeof(float)),
            Result::kSuccess);
  source.assign(source.size(), 1000.0F);

  const ReduceDesc reduce{ReduceOperation::kSumFloat32, input, 4, output, {}};
  ASSERT_EQ(backend->reduce(reduce), Result::kSuccess);
  EXPECT_EQ(backend->free(&input), Result::kSuccess);

  float result = 0.0F;
  EXPECT_EQ(backend->download(output, 0, &result, sizeof(result)), Result::kSuccess);
  EXPECT_EQ(floatBits(result), floatBits(10.0F));
  EXPECT_EQ(backend->free(&output), Result::kSuccess);
}

TEST(ReductionCudaBackend, RejectsInvalidOwnersAliasesBoundsStreamsAndInteropMapping) {
  auto backend = createCudaBackend();
  auto foreignBackend = createCudaBackend();
  ASSERT_NE(backend, nullptr);
  ASSERT_NE(foreignBackend, nullptr);

  Buffer input;
  Buffer output;
  Buffer smallOutput;
  Buffer foreignOutput;
  Buffer interop;
  ASSERT_EQ(backend->allocate(2 * sizeof(float), BufferUsage::kStorage, &input), Result::kSuccess);
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kStorage, &output), Result::kSuccess);
  ASSERT_EQ(backend->allocate(1, BufferUsage::kStorage, &smallOutput), Result::kSuccess);
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kInterop, &interop), Result::kSuccess);
  ASSERT_EQ(foreignBackend->allocate(sizeof(float), BufferUsage::kStorage, &foreignOutput),
            Result::kSuccess);

  ReduceDesc reduce{ReduceOperation::kSumFloat32, input, 2, output, Stream{1}};
  EXPECT_EQ(backend->reduce(reduce), Result::kInvalidArgument);
  reduce.stream = {};
  reduce.operation = static_cast<ReduceOperation>(255);
  EXPECT_EQ(backend->reduce(reduce), Result::kUnsupported);
  reduce.operation = ReduceOperation::kSumFloat32;
  reduce.output = input;
  EXPECT_EQ(backend->reduce(reduce), Result::kInvalidArgument);
  reduce.output = smallOutput;
  EXPECT_EQ(backend->reduce(reduce), Result::kOutOfBounds);
  reduce.output = output;
  reduce.elementCount = 3;
  EXPECT_EQ(backend->reduce(reduce), Result::kOutOfBounds);
  reduce.elementCount = 2;
  reduce.output = foreignOutput;
  EXPECT_EQ(backend->reduce(reduce), Result::kInvalidHandle);

  MappedBuffer mapped;
  EXPECT_EQ(backend->mapForInterop(interop, &mapped), Result::kUnsupported);
  EXPECT_EQ(backend->unmap(interop), Result::kUnsupported);
  EXPECT_EQ(backend->dispatch(DispatchDesc{}), Result::kInvalidArgument);
  EXPECT_EQ(backend->sync(Stream{1}), Result::kInvalidArgument);

  EXPECT_EQ(backend->free(&input), Result::kSuccess);
  EXPECT_EQ(backend->free(&output), Result::kSuccess);
  EXPECT_EQ(backend->free(&smallOutput), Result::kSuccess);
  EXPECT_EQ(backend->free(&interop), Result::kSuccess);
  EXPECT_EQ(foreignBackend->free(&foreignOutput), Result::kSuccess);
}

TEST(ReductionCudaBackend, EnforcesBufferOwnershipBoundsAndStatistics) {
  auto backend = createCudaBackend();
  auto foreignBackend = createCudaBackend();
  ASSERT_NE(backend, nullptr);
  ASSERT_NE(foreignBackend, nullptr);

  Buffer buffer;
  Buffer foreignBuffer;
  ASSERT_EQ(backend->allocate(16, BufferUsage::kStorage, &buffer), Result::kSuccess);
  ASSERT_EQ(foreignBackend->allocate(16, BufferUsage::kStorage, &foreignBuffer), Result::kSuccess);
  EXPECT_EQ(backend->stats().liveBuffers, 1U);
  EXPECT_EQ(backend->stats().allocatedBytes, 16U);

  const std::uint32_t input = 0x12345678U;
  std::uint32_t output = 0;
  EXPECT_EQ(backend->upload(buffer, 4, &input, sizeof(input)), Result::kSuccess);
  EXPECT_EQ(backend->download(buffer, 4, &output, sizeof(output)), Result::kSuccess);
  EXPECT_EQ(output, input);
  EXPECT_EQ(backend->upload(buffer, 16, nullptr, 0), Result::kSuccess);
  EXPECT_EQ(backend->download(buffer, 16, nullptr, 0), Result::kSuccess);
  EXPECT_EQ(backend->upload(buffer, 13, &input, sizeof(input)), Result::kOutOfBounds);
  EXPECT_EQ(backend->download(buffer, 17, &output, 0), Result::kOutOfBounds);
  EXPECT_EQ(backend->upload(foreignBuffer, 0, &input, sizeof(input)), Result::kInvalidHandle);

  Buffer foreignCopy = foreignBuffer;
  EXPECT_EQ(backend->free(&foreignCopy), Result::kInvalidHandle);
  EXPECT_TRUE(static_cast<bool>(foreignCopy));
  EXPECT_EQ(backend->free(&buffer), Result::kSuccess);
  EXPECT_EQ(backend->stats().liveBuffers, 0U);
  EXPECT_EQ(backend->stats().allocatedBytes, 0U);
  EXPECT_EQ(foreignBackend->free(&foreignBuffer), Result::kSuccess);
}

}  // namespace
}  // namespace apx::compute
