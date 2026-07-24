#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "compute/backend.h"

namespace apx::compute {
namespace {

[[nodiscard]] std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

[[nodiscard]] float referenceTreeSum(const std::vector<float>& values) {
  if (values.empty()) {
    return 0.0F;
  }
  if (values.size() == 1) {
    return values.front();
  }

  std::vector<float> current = values;
  std::vector<float> next(current.size() / 2 + current.size() % 2);
  while (current.size() > 1) {
    const std::size_t nextCount = current.size() / 2 + current.size() % 2;
    for (std::size_t outputIndex = 0; outputIndex < nextCount; ++outputIndex) {
      const std::size_t inputIndex = outputIndex * 2;
      const float left = current[inputIndex];
      const float right = inputIndex + 1 < current.size() ? current[inputIndex + 1] : 0.0F;
      next[outputIndex] = left + right;
    }
    current.swap(next);
    current.resize(nextCount);
    next.resize(current.size() / 2 + current.size() % 2);
  }
  return current.front();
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

TEST(DeterministicReduction, DefinesEmptyAndSingleElementBitSemantics) {
  auto backend = createCpuBackend();
  EXPECT_EQ(floatBits(runReduction(backend.get(), {})), 0x00000000U);
  EXPECT_EQ(floatBits(runReduction(backend.get(), {-0.0F})), 0x80000000U);
}

TEST(DeterministicReduction, UsesAdjacentPairTreeForEvenOddAndNonPowerOfTwoCounts) {
  auto backend = createCpuBackend();
  const std::vector<std::vector<float>> cases{
      {1.25F, -4.0F},
      {1.0F, 2.0F, 3.0F},
      {1.0F, 2.0F, 3.0F, 4.0F},
      {8.0F, -1.0F, 0.5F, 2.0F, -3.0F},
      {0.25F, 2.0F, -0.5F, 16.0F, -8.0F, 4.0F, 1.0F},
  };

  for (const auto& values : cases) {
    EXPECT_EQ(floatBits(runReduction(backend.get(), values)), floatBits(referenceTreeSum(values)));
  }

  const std::vector<float> cancellationSensitive{1.0e20F, 1.0F, -1.0e20F, 3.0F};
  EXPECT_EQ(floatBits(runReduction(backend.get(), cancellationSensitive)), floatBits(0.0F));
}

TEST(DeterministicReduction, RepeatsLargeNonPowerOfTwoInputBitExactly) {
  auto backend = createCpuBackend();
  std::vector<float> values(100003);
  for (std::size_t index = 0; index < values.size(); ++index) {
    const auto centered = static_cast<std::int32_t>(index % 31) - 15;
    values[index] = static_cast<float>(centered) * 0.125F;
  }

  const std::uint32_t expectedBits = floatBits(referenceTreeSum(values));
  for (int repetition = 0; repetition < 12; ++repetition) {
    EXPECT_EQ(floatBits(runReduction(backend.get(), values)), expectedBits);
  }
}

TEST(DeterministicReduction, RejectsInvalidDescriptorsBoundsAliasesAndOwners) {
  auto backend = createCpuBackend();
  auto foreignBackend = createCpuBackend();
  Buffer input;
  Buffer output;
  Buffer smallOutput;
  Buffer foreignOutput;
  ASSERT_EQ(backend->allocate(2 * sizeof(float), BufferUsage::kStorage, &input), Result::kSuccess);
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kStorage, &output), Result::kSuccess);
  ASSERT_EQ(backend->allocate(1, BufferUsage::kStorage, &smallOutput), Result::kSuccess);
  ASSERT_EQ(foreignBackend->allocate(sizeof(float), BufferUsage::kStorage, &foreignOutput),
            Result::kSuccess);

  ReduceDesc reduce{ReduceOperation::kSumFloat32, input, 2, output, {}};
  reduce.stream = Stream{1};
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
  reduce.elementCount = std::numeric_limits<std::size_t>::max();
  EXPECT_EQ(backend->reduce(reduce), Result::kOutOfBounds);
  reduce.elementCount = 2;
  reduce.output = foreignOutput;
  EXPECT_EQ(backend->reduce(reduce), Result::kInvalidHandle);

  Buffer forged = input;
  forged.sizeBytes += 1;
  reduce.input = forged;
  reduce.output = output;
  EXPECT_EQ(backend->reduce(reduce), Result::kInvalidHandle);

  EXPECT_EQ(backend->free(&input), Result::kSuccess);
  EXPECT_EQ(backend->free(&output), Result::kSuccess);
  EXPECT_EQ(backend->free(&smallOutput), Result::kSuccess);
  EXPECT_EQ(foreignBackend->free(&foreignOutput), Result::kSuccess);
}

TEST(DeterministicReduction, RefusesMappedBuffersAndSupportsDefaultStreamSync) {
  auto backend = createCpuBackend();
  EXPECT_EQ(backend->defaultStream(), Stream{});
  EXPECT_EQ(backend->sync(), Result::kSuccess);

  Buffer input;
  Buffer output;
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kInterop, &input), Result::kSuccess);
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kInterop, &output), Result::kSuccess);
  MappedBuffer mapped;
  ASSERT_EQ(backend->mapForInterop(input, &mapped), Result::kSuccess);
  const ReduceDesc reduce{ReduceOperation::kSumFloat32, input, 1, output, {}};
  EXPECT_EQ(backend->reduce(reduce), Result::kAlreadyMapped);
  EXPECT_EQ(backend->free(&input), Result::kAlreadyMapped);
  EXPECT_EQ(backend->unmap(input), Result::kSuccess);

  ASSERT_EQ(backend->mapForInterop(output, &mapped), Result::kSuccess);
  EXPECT_EQ(backend->reduce(reduce), Result::kAlreadyMapped);
  EXPECT_EQ(backend->free(&output), Result::kAlreadyMapped);
  EXPECT_EQ(backend->unmap(output), Result::kSuccess);
  EXPECT_EQ(backend->free(&input), Result::kSuccess);
  EXPECT_EQ(backend->free(&output), Result::kSuccess);
}

}  // namespace
}  // namespace apx::compute
