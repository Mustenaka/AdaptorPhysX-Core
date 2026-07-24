#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/collision/collider_proxy.h"
#include "core/collision/spatial_hash.h"
#include "core/world.h"

namespace apx {
namespace {

void addParticles(World* world, const ParticleDesc* particles, std::size_t count) {
  ParticleId first = std::numeric_limits<ParticleId>::max();
  ASSERT_EQ(world->addParticles(particles, count, &first), WorldResult::kSuccess);
  ASSERT_EQ(first, 0U);
}

[[nodiscard]] WorldConfig collisionConfig(float radius = 0.5F) {
  WorldConfig config{};
  config.fixedTimeStep = 1.0F;
  config.solverIterations = 1;
  config.gravity = Vec3{};
  config.particleRadius = radius;
  return config;
}

[[nodiscard]] ColliderProxy sphere(Vec3 center, float radius) {
  ColliderProxy proxy{};
  proxy.type = ColliderProxyType::kSphere;
  proxy.data0 = Vec4{center.x, center.y, center.z, radius};
  return proxy;
}

[[nodiscard]] ColliderProxy capsule(Vec3 pointA, Vec3 pointB, float radius) {
  ColliderProxy proxy{};
  proxy.type = ColliderProxyType::kCapsule;
  proxy.data0 = Vec4{pointA.x, pointA.y, pointA.z, radius};
  proxy.data1 = Vec4{pointB.x, pointB.y, pointB.z, 0.0F};
  return proxy;
}

[[nodiscard]] ColliderProxy plane(Vec3 normal, float offset) {
  ColliderProxy proxy{};
  proxy.type = ColliderProxyType::kPlane;
  proxy.data0 = Vec4{normal.x, normal.y, normal.z, offset};
  return proxy;
}

[[nodiscard]] std::uint32_t floatBits(float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

TEST(CollisionConfig, ValidatesRadiusAndDerivedCellWidthAtConstruction) {
  EXPECT_TRUE(isValidWorldConfig(WorldConfig{}));

  WorldConfig config{};
  config.particleRadius = -1.0F;
  EXPECT_FALSE(isValidWorldConfig(config));
  config.particleRadius = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(isValidWorldConfig(config));
  config.particleRadius = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(isValidWorldConfig(config));
  config.particleRadius = std::numeric_limits<float>::max();
  EXPECT_FALSE(isValidWorldConfig(config));
  config.particleRadius = std::numeric_limits<float>::denorm_min();
  EXPECT_FALSE(isValidWorldConfig(config));
  config.particleRadius = 1.0e20F;
  EXPECT_FALSE(isValidWorldConfig(config));
  config.particleRadius = 1.0e-19F;
  EXPECT_TRUE(isValidWorldConfig(config));

  WorldConfig invalid{};
  invalid.particleRadius = std::numeric_limits<float>::max();
  EXPECT_THROW({ World world(invalid); }, std::invalid_argument);
}

TEST(ColliderProxy, CanonicalizesLayoutsAndAtomicallyRejectsInvalidBatch) {
  ColliderProxy canonical{};
  ColliderProxy input = capsule(Vec3{-1.0F, 2.0F, 3.0F}, Vec3{4.0F, 5.0F, 6.0F}, 0.25F);
  input.data1.w = 7.0F;
  ASSERT_TRUE(canonicalizeColliderProxy(input, &canonical));
  EXPECT_EQ(canonical.type, ColliderProxyType::kCapsule);
  EXPECT_FLOAT_EQ(canonical.data1.x, 4.0F);
  EXPECT_FLOAT_EQ(canonical.data1.w, 0.0F);

  input = plane(Vec3{0.0F, 2.0F, 0.0F}, 4.0F);
  input.data1 = Vec4{1.0F, 2.0F, 3.0F, 4.0F};
  ASSERT_TRUE(canonicalizeColliderProxy(input, &canonical));
  EXPECT_FLOAT_EQ(canonical.data0.x, 0.0F);
  EXPECT_FLOAT_EQ(canonical.data0.y, 1.0F);
  EXPECT_FLOAT_EQ(canonical.data0.z, 0.0F);
  EXPECT_FLOAT_EQ(canonical.data0.w, 2.0F);
  EXPECT_FLOAT_EQ(canonical.data1.x, 0.0F);

  input = sphere(Vec3{}, 1.0F);
  input.reserved[1] = 1;
  EXPECT_FALSE(canonicalizeColliderProxy(input, &canonical));
  input.reserved[1] = 0;
  input.data1.x = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(canonicalizeColliderProxy(input, &canonical));
  EXPECT_FALSE(canonicalizeColliderProxy(plane(Vec3{}, 0.0F), &canonical));
  input = sphere(Vec3{}, -1.0F);
  EXPECT_FALSE(canonicalizeColliderProxy(input, &canonical));
  input = sphere(Vec3{}, 1.0F);
  input.type = static_cast<ColliderProxyType>(99);
  EXPECT_FALSE(canonicalizeColliderProxy(input, &canonical));
  input = capsule(Vec3{-std::numeric_limits<float>::max(), 0.0F, 0.0F},
                  Vec3{std::numeric_limits<float>::max(), 0.0F, 0.0F}, 1.0F);
  EXPECT_FALSE(canonicalizeColliderProxy(input, &canonical));

  World world(collisionConfig());
  const ColliderProxy initial = sphere(Vec3{1.0F, 0.0F, 0.0F}, 2.0F);
  ASSERT_EQ(world.setColliderProxies(&initial, 1), WorldResult::kSuccess);
  const std::array<ColliderProxy, 2> invalidBatch{{
      plane(Vec3{0.0F, 1.0F, 0.0F}, 0.0F),
      sphere(Vec3{}, -1.0F),
  }};
  EXPECT_EQ(world.setColliderProxies(invalidBatch.data(), invalidBatch.size()),
            WorldResult::kInvalidArgument);
  ASSERT_EQ(world.colliderProxies().size(), 1U);
  EXPECT_FLOAT_EQ(world.colliderProxies()[0].data0.x, 1.0F);
  EXPECT_EQ(world.setColliderProxies(nullptr, 0), WorldResult::kSuccess);
  EXPECT_TRUE(world.colliderProxies().empty());
  const ColliderProxy excessiveRadius = sphere(Vec3{}, 1.0e20F);
  EXPECT_EQ(world.setColliderProxies(&excessiveRadius, 1), WorldResult::kInvalidArgument);
  EXPECT_EQ(
      world.setColliderProxies(
          &initial, static_cast<std::size_t>(std::numeric_limits<ColliderProxyId>::max()) + 1U),
      WorldResult::kCapacityExceeded);

  World collisionDisabled;
  EXPECT_EQ(collisionDisabled.setColliderProxies(&initial, 1), WorldResult::kInvalidArgument);
}

TEST(SpatialHash, UsesFixedHashNegativeFloorAndTotalKeyIdOrder) {
  SpatialHashValue cell{};
  ASSERT_TRUE(positionToSpatialCell(Vec3{-0.01F, 0.5F, -0.5F}, 2.0F, &cell));
  EXPECT_EQ(cell.x, -1);
  EXPECT_EQ(cell.y, 1);
  EXPECT_EQ(cell.z, -1);
  EXPECT_EQ(spatialCellHash(-1, 2, -3), UINT64_C(2918794209286483867));

  EXPECT_FALSE(
      positionToSpatialCell(Vec3{std::numeric_limits<float>::max(), 0.0F, 0.0F}, 1.0F, &cell));
  const SpatialHashValue minimumCell{std::numeric_limits<std::int32_t>::min(), 0, 0, 7};
  EXPECT_FALSE(offsetSpatialCell(minimumCell, -1, 0, 0, &cell));

  std::array<SpatialHashEntry, 4> entries{{
      {5, SpatialHashValue{0, 0, 0, 3}},
      {5, SpatialHashValue{0, 0, 0, 1}},
      {4, SpatialHashValue{0, 0, 0, 9}},
      {5, SpatialHashValue{0, 0, 0, 2}},
  }};
  sortSpatialHashEntries(entries.data(), entries.size());
  EXPECT_EQ(entries[0].key, 4U);
  EXPECT_EQ(entries[1].value.objectId, 1U);
  EXPECT_EQ(entries[2].value.objectId, 2U);
  EXPECT_EQ(entries[3].value.objectId, 3U);
}

TEST(CollisionSolver, ResolvesPairsAcrossNegativeCellBoundaryAndLeavesTangencyUntouched) {
  {
    World world(collisionConfig(0.2F));
    const std::array<ParticleDesc, 2> particles{{
        {Vec3{-0.1F, 0.0F, 0.0F}, Vec3{}, 1.0F},
        {Vec3{0.1F, 0.0F, 0.0F}, Vec3{}, 1.0F},
    }};
    addParticles(&world, particles.data(), particles.size());
    ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
    EXPECT_FLOAT_EQ(world.particles().positions()[0].x, -0.2F);
    EXPECT_FLOAT_EQ(world.particles().positions()[1].x, 0.2F);
  }

  {
    World world(collisionConfig());
    const std::array<ParticleDesc, 2> particles{{
        {Vec3{-0.5F, 0.0F, 0.0F}, Vec3{}, 1.0F},
        {Vec3{0.5F, 0.0F, 0.0F}, Vec3{}, 1.0F},
    }};
    addParticles(&world, particles.data(), particles.size());
    ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
    EXPECT_EQ(floatBits(world.particles().positions()[0].x), floatBits(-0.5F));
    EXPECT_EQ(floatBits(world.particles().positions()[1].x), floatBits(0.5F));
  }
}

TEST(CollisionSolver, UsesStableIdNormalForCoincidentParticlesAndBitCopiesFixedState) {
  World world(collisionConfig());
  const float negativeZero = -0.0F;
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{}, Vec3{}, 1.0F},
      {Vec3{}, Vec3{}, 1.0F},
      {Vec3{negativeZero, 3.0F, negativeZero}, Vec3{}, 0.0F},
  }};
  addParticles(&world, particles.data(), particles.size());
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 0.5F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].x, -0.5F);
  EXPECT_EQ(floatBits(world.particles().positions()[2].x), floatBits(negativeZero));
  EXPECT_EQ(floatBits(world.particles().positions()[2].z), floatBits(negativeZero));
}

TEST(CollisionSolver, AppliesInverseMassWeightedPairProjection) {
  World world(collisionConfig());
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{-0.25F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{0.25F, 0.0F, 0.0F}, Vec3{}, 2.0F},
  }};
  addParticles(&world, particles.data(), particles.size());
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_NEAR(world.particles().positions()[0].x, -0.41666666F, 1.0e-6F);
  EXPECT_NEAR(world.particles().positions()[1].x, 0.58333331F, 1.0e-6F);
}

TEST(CollisionSolver, BitCopiesFixedParticleInsidePairAndProxyPenetration) {
  World world(collisionConfig());
  const float negativeZero = -0.0F;
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{negativeZero, negativeZero, negativeZero}, Vec3{}, 0.0F},
      {Vec3{0.25F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticles(&world, particles.data(), particles.size());
  const ColliderProxy proxy = sphere(Vec3{}, 0.25F);
  ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_EQ(floatBits(world.particles().positions()[0].x), floatBits(negativeZero));
  EXPECT_EQ(floatBits(world.particles().positions()[0].y), floatBits(negativeZero));
  EXPECT_EQ(floatBits(world.particles().positions()[0].z), floatBits(negativeZero));
}

TEST(CollisionSolver, ResolvesSphereCapsuleAndPlaneWithCanonicalSemantics) {
  {
    World world(collisionConfig());
    const ParticleDesc particle{Vec3{}, Vec3{}, 1.0F};
    addParticles(&world, &particle, 1);
    const ColliderProxy proxy = sphere(Vec3{}, 1.0F);
    ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);
    ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
    EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 1.5F);
  }

  {
    World world(collisionConfig());
    const ParticleDesc particle{Vec3{}, Vec3{}, 1.0F};
    addParticles(&world, &particle, 1);
    const ColliderProxy proxy = capsule(Vec3{}, Vec3{}, 0.25F);
    ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);
    ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
    EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 0.75F);
  }

  {
    World world(collisionConfig());
    const ParticleDesc particle{Vec3{}, Vec3{}, 1.0F};
    addParticles(&world, &particle, 1);
    const ColliderProxy proxy = capsule(Vec3{-1.0F, 0.0F, 0.0F}, Vec3{1.0F, 0.0F, 0.0F}, 0.25F);
    ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);
    ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
    EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 0.75F);
  }

  {
    World world(collisionConfig());
    const ParticleDesc particle{Vec3{0.0F, -1.0F, 0.0F}, Vec3{}, 1.0F};
    addParticles(&world, &particle, 1);
    const ColliderProxy proxy = plane(Vec3{0.0F, 2.0F, 0.0F}, 0.0F);
    ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);
    ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
    // normal points toward the free half-space; the opposite side is solid.
    EXPECT_FLOAT_EQ(world.particles().positions()[0].y, 0.5F);
  }
}

TEST(CollisionSolver, SphereCapsuleAndPlaneTangencyAreExactNoContact) {
  const std::array<std::pair<ParticleDesc, ColliderProxy>, 3> cases{{
      {{Vec3{1.5F, 0.0F, 0.0F}, Vec3{}, 1.0F}, sphere(Vec3{}, 1.0F)},
      {{Vec3{0.0F, 0.75F, 0.0F}, Vec3{}, 1.0F},
       capsule(Vec3{-1.0F, 0.0F, 0.0F}, Vec3{1.0F, 0.0F, 0.0F}, 0.25F)},
      {{Vec3{0.0F, 0.5F, 0.0F}, Vec3{}, 1.0F}, plane(Vec3{0.0F, 1.0F, 0.0F}, 0.0F)},
  }};
  for (const auto& [particle, proxy] : cases) {
    World world(collisionConfig());
    addParticles(&world, &particle, 1);
    ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);
    ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
    EXPECT_EQ(floatBits(world.particles().positions()[0].x), floatBits(particle.position.x));
    EXPECT_EQ(floatBits(world.particles().positions()[0].y), floatBits(particle.position.y));
    EXPECT_EQ(floatBits(world.particles().positions()[0].z), floatBits(particle.position.z));
  }
}

TEST(CollisionSolver, AccumulatesMultipleProxyContactsInStableProxyIdOrder) {
  World world(collisionConfig());
  const ParticleDesc particle{Vec3{}, Vec3{}, 1.0F};
  addParticles(&world, &particle, 1);
  const std::array<ColliderProxy, 3> proxies{{
      sphere(Vec3{-0.5F, 0.0F, 0.0F}, 0.5F),
      sphere(Vec3{}, 0.25F),
      plane(Vec3{0.0F, 1.0F, 0.0F}, 0.0F),
  }};
  ASSERT_EQ(world.setColliderProxies(proxies.data(), proxies.size()), WorldResult::kSuccess);
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 1.25F);
  EXPECT_FLOAT_EQ(world.particles().positions()[0].y, 0.5F);
}

TEST(CollisionSolver, SolvesDistanceColorsBeforeEachCollisionJacobiPass) {
  World world(collisionConfig());
  const std::array<ParticleDesc, 2> particles{{
      {Vec3{-0.5F, 0.0F, 0.0F}, Vec3{}, 1.0F},
      {Vec3{0.5F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticles(&world, particles.data(), particles.size());
  const DistanceConstraintDesc constraint{0, 1, 0.0F, 0.0F};
  DistanceConstraintId first = std::numeric_limits<DistanceConstraintId>::max();
  ASSERT_EQ(world.addDistanceConstraints(&constraint, 1, &first), WorldResult::kSuccess);
  ASSERT_EQ(world.step(1.0F), WorldResult::kSuccess);
  EXPECT_FLOAT_EQ(world.particles().positions()[0].x, 0.5F);
  EXPECT_FLOAT_EQ(world.particles().positions()[1].x, -0.5F);
}

TEST(CollisionSolver, ClearlyFarFiniteProxyArithmeticDoesNotPoison) {
  {
    World world(collisionConfig());
    const ParticleDesc particle{Vec3{}, Vec3{}, 1.0F};
    addParticles(&world, &particle, 1);
    const ColliderProxy proxy = sphere(Vec3{std::numeric_limits<float>::max(), 0.0F, 0.0F}, 0.25F);
    ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);
    EXPECT_EQ(world.step(1.0F), WorldResult::kSuccess);
  }

  {
    World world(collisionConfig());
    const ParticleDesc particle{Vec3{}, Vec3{}, 1.0F};
    addParticles(&world, &particle, 1);
    const ColliderProxy proxy =
        capsule(Vec3{1.0e25F, 0.0F, 0.0F}, Vec3{1.0e25F + 1.0e18F, 0.0F, 0.0F}, 0.25F);
    ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);
    EXPECT_EQ(world.step(1.0F), WorldResult::kSuccess);
  }

  {
    World world(collisionConfig(1.0e16F));
    const ParticleDesc particle{Vec3{1.0e25F, 0.0F, 0.0F}, Vec3{}, 1.0F};
    addParticles(&world, &particle, 1);
    const ColliderProxy proxy = plane(Vec3{1.0F, 0.0F, 0.0F}, -std::numeric_limits<float>::max());
    ASSERT_EQ(world.setColliderProxies(&proxy, 1), WorldResult::kSuccess);
    EXPECT_EQ(world.step(1.0F), WorldResult::kSuccess);
  }
}

TEST(CollisionDiagnostics, IncludesFixedContactsAndReturnsCanonicalEncodedIds) {
  World world(collisionConfig());
  const std::array<ParticleDesc, 3> particles{{
      {Vec3{0.0F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{0.25F, 0.0F, 0.0F}, Vec3{}, 0.0F},
      {Vec3{1.0F, 0.0F, 0.0F}, Vec3{}, 1.0F},
  }};
  addParticles(&world, particles.data(), particles.size());
  const std::array<ColliderProxy, 2> proxies{{
      sphere(Vec3{}, 0.25F),
      plane(Vec3{0.0F, 1.0F, 0.0F}, 0.0F),
  }};
  ASSERT_EQ(world.setColliderProxies(proxies.data(), proxies.size()), WorldResult::kSuccess);

  CollisionDiagnostics diagnostics;
  ASSERT_EQ(world.collectCollisionDiagnostics(&diagnostics), WorldResult::kSuccess);
  const std::vector<ParticlePairContactId> expectedPairs{
      makeParticlePairContactId(0, 1),
      makeParticlePairContactId(1, 2),
  };
  const std::vector<ParticleProxyContactId> expectedProxies{
      makeParticleProxyContactId(0, 0), makeParticleProxyContactId(0, 1),
      makeParticleProxyContactId(1, 0), makeParticleProxyContactId(1, 1),
      makeParticleProxyContactId(2, 1),
  };
  EXPECT_EQ(diagnostics.particlePairIds, expectedPairs);
  EXPECT_EQ(diagnostics.particleProxyIds, expectedProxies);

  CollisionDiagnostics repeated;
  ASSERT_EQ(world.collectCollisionDiagnostics(&repeated), WorldResult::kSuccess);
  EXPECT_EQ(repeated.particlePairIds, diagnostics.particlePairIds);
  EXPECT_EQ(repeated.particleProxyIds, diagnostics.particleProxyIds);
}

TEST(CollisionSolver, CellCoordinateFailurePoisonsWorld) {
  World world(collisionConfig());
  const ParticleDesc particle{Vec3{3.0e9F, 0.0F, 0.0F}, Vec3{}, 1.0F};
  addParticles(&world, &particle, 1);
  EXPECT_EQ(world.step(1.0F), WorldResult::kNumericalFailure);
  EXPECT_FALSE(world.isNumericallyValid());
  EXPECT_EQ(world.step(1.0F), WorldResult::kNumericalFailure);
  EXPECT_EQ(world.setColliderProxies(nullptr, 0), WorldResult::kNumericalFailure);
}

}  // namespace
}  // namespace apx
