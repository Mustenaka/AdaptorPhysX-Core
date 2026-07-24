#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "compute/backend.h"

namespace apx::compute {
namespace {

TEST(BackendBuffer, AllocateUploadDownloadAndFreeRoundTrip) {
  auto backend = createCpuBackend();
  ASSERT_NE(backend, nullptr);
  EXPECT_EQ(backend->defaultStream(), Stream{});
  EXPECT_EQ(backend->sync(), Result::kSuccess);

  Buffer buffer;
  ASSERT_EQ(backend->allocate(16, BufferUsage::kStorage, &buffer), Result::kSuccess);
  EXPECT_TRUE(static_cast<bool>(buffer));
  EXPECT_EQ(backend->stats().liveBuffers, 1U);
  EXPECT_EQ(backend->stats().allocatedBytes, 16U);

  const std::array<std::uint32_t, 4> input{0x01020304U, 7U, 42U, 0xFFFFFFFFU};
  std::array<std::uint32_t, 4> output{};
  EXPECT_EQ(backend->upload(buffer, 0, input.data(), sizeof(input)), Result::kSuccess);
  EXPECT_EQ(backend->download(buffer, 0, output.data(), sizeof(output)), Result::kSuccess);
  EXPECT_EQ(output, input);

  EXPECT_EQ(backend->free(&buffer), Result::kSuccess);
  EXPECT_FALSE(static_cast<bool>(buffer));
  EXPECT_EQ(backend->stats().liveBuffers, 0U);
  EXPECT_EQ(backend->stats().allocatedBytes, 0U);
}

TEST(BackendBuffer, SupportsDeterministicPartialTransfersAndZeroByteNoOps) {
  auto backend = createCpuBackend();
  Buffer buffer;
  ASSERT_EQ(backend->allocate(8, BufferUsage::kStorage, &buffer), Result::kSuccess);

  const std::array<std::byte, 3> input{std::byte{1}, std::byte{2}, std::byte{3}};
  std::array<std::byte, 8> output{};
  EXPECT_EQ(backend->upload(buffer, 2, input.data(), input.size()), Result::kSuccess);
  EXPECT_EQ(backend->upload(buffer, 8, nullptr, 0), Result::kSuccess);
  EXPECT_EQ(backend->download(buffer, 0, output.data(), output.size()), Result::kSuccess);
  EXPECT_EQ(output[2], std::byte{1});
  EXPECT_EQ(output[3], std::byte{2});
  EXPECT_EQ(output[4], std::byte{3});

  EXPECT_EQ(backend->free(&buffer), Result::kSuccess);
}

TEST(BackendBuffer, RejectsInvalidArgumentsHandlesAndRanges) {
  auto backend = createCpuBackend();
  Buffer buffer;
  EXPECT_EQ(backend->allocate(0, BufferUsage::kStorage, &buffer), Result::kInvalidArgument);
  EXPECT_EQ(backend->allocate(4, BufferUsage::kStorage, nullptr), Result::kInvalidArgument);
  ASSERT_EQ(backend->allocate(4, BufferUsage::kStorage, &buffer), Result::kSuccess);
  EXPECT_EQ(backend->allocate(4, BufferUsage::kStorage, &buffer), Result::kInvalidArgument);

  std::uint32_t value = 1;
  EXPECT_EQ(backend->upload(buffer, 1, &value, sizeof(value)), Result::kOutOfBounds);
  EXPECT_EQ(backend->download(buffer, 5, &value, 0), Result::kOutOfBounds);
  EXPECT_EQ(backend->upload(buffer, 0, nullptr, 1), Result::kInvalidArgument);
  EXPECT_EQ(backend->download(buffer, 0, nullptr, 1), Result::kInvalidArgument);
  EXPECT_EQ(backend->sync(Stream{1}), Result::kInvalidArgument);

  Buffer forged = buffer;
  forged.id += 1000;
  EXPECT_EQ(backend->download(forged, 0, &value, sizeof(value)), Result::kInvalidHandle);
  EXPECT_EQ(backend->free(&forged), Result::kInvalidHandle);
  EXPECT_EQ(backend->free(&buffer), Result::kSuccess);
  EXPECT_EQ(backend->free(&buffer), Result::kInvalidArgument);
}

TEST(BackendBuffer, RejectsHandlesOwnedByAnotherBackendInstance) {
  auto firstBackend = createCpuBackend();
  auto secondBackend = createCpuBackend();
  Buffer firstBuffer;
  Buffer secondBuffer;
  ASSERT_EQ(firstBackend->allocate(4, BufferUsage::kStorage, &firstBuffer), Result::kSuccess);
  ASSERT_EQ(secondBackend->allocate(4, BufferUsage::kStorage, &secondBuffer), Result::kSuccess);
  ASSERT_EQ(firstBuffer.id, secondBuffer.id);
  ASSERT_NE(firstBuffer.ownerId, secondBuffer.ownerId);

  const std::uint32_t value = 1234;
  EXPECT_EQ(secondBackend->upload(firstBuffer, 0, &value, sizeof(value)), Result::kInvalidHandle);
  EXPECT_EQ(secondBackend->download(firstBuffer, 0, nullptr, 0), Result::kInvalidHandle);

  Buffer foreignCopy = firstBuffer;
  EXPECT_EQ(secondBackend->free(&foreignCopy), Result::kInvalidHandle);
  EXPECT_TRUE(static_cast<bool>(foreignCopy));
  EXPECT_EQ(secondBackend->stats().liveBuffers, 1U);

  EXPECT_EQ(firstBackend->free(&firstBuffer), Result::kSuccess);
  EXPECT_EQ(secondBackend->free(&secondBuffer), Result::kSuccess);
}

TEST(BackendBuffer, MapsOnlyInteropBuffersAndTracksMapState) {
  auto backend = createCpuBackend();
  Buffer storage;
  Buffer interop;
  ASSERT_EQ(backend->allocate(4, BufferUsage::kStorage, &storage), Result::kSuccess);
  ASSERT_EQ(backend->allocate(4, BufferUsage::kInterop, &interop), Result::kSuccess);

  MappedBuffer mapped;
  EXPECT_EQ(backend->mapForInterop(storage, &mapped), Result::kUnsupported);
  EXPECT_EQ(backend->mapForInterop(interop, &mapped), Result::kSuccess);
  ASSERT_NE(mapped.data, nullptr);
  EXPECT_EQ(mapped.sizeBytes, 4U);
  EXPECT_EQ(backend->mapForInterop(interop, &mapped), Result::kAlreadyMapped);
  EXPECT_EQ(backend->free(&interop), Result::kAlreadyMapped);
  EXPECT_TRUE(static_cast<bool>(interop));

  const std::uint32_t value = 5;
  EXPECT_EQ(backend->upload(interop, 0, &value, sizeof(value)), Result::kAlreadyMapped);
  EXPECT_EQ(backend->unmap(interop), Result::kSuccess);
  EXPECT_EQ(backend->unmap(interop), Result::kNotMapped);
  EXPECT_EQ(backend->upload(interop, 0, &value, sizeof(value)), Result::kSuccess);

  EXPECT_EQ(backend->free(&storage), Result::kSuccess);
  EXPECT_EQ(backend->free(&interop), Result::kSuccess);
}

TEST(BackendBuffer, DispatchIsUnsupportedAndReductionIsAvailable) {
  auto backend = createCpuBackend();
  DispatchDesc dispatch;
  EXPECT_EQ(backend->dispatch(dispatch), Result::kUnsupported);

  Buffer input;
  Buffer output;
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kStorage, &input), Result::kSuccess);
  ASSERT_EQ(backend->allocate(sizeof(float), BufferUsage::kStorage, &output), Result::kSuccess);
  ReduceDesc reduce;
  reduce.input = input;
  reduce.output = output;
  reduce.elementCount = 1;
  const float value = 7.0F;
  float result = 0.0F;
  ASSERT_EQ(backend->upload(input, 0, &value, sizeof(value)), Result::kSuccess);
  EXPECT_EQ(backend->reduce(reduce), Result::kSuccess);
  EXPECT_EQ(backend->download(output, 0, &result, sizeof(result)), Result::kSuccess);
  EXPECT_EQ(result, value);

  EXPECT_EQ(backend->free(&input), Result::kSuccess);
  EXPECT_EQ(backend->free(&output), Result::kSuccess);
}

}  // namespace
}  // namespace apx::compute
