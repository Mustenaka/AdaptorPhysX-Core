#pragma once

#include <cstdint>
#include <vector>

namespace apx {

using ParticlePairContactId = std::uint64_t;
using ParticleProxyContactId = std::uint64_t;

[[nodiscard]] constexpr ParticlePairContactId makeParticlePairContactId(
    std::uint32_t particleA, std::uint32_t particleB) noexcept {
  const std::uint32_t minimum = particleA < particleB ? particleA : particleB;
  const std::uint32_t maximum = particleA < particleB ? particleB : particleA;
  return (static_cast<std::uint64_t>(minimum) << 32U) | maximum;
}

[[nodiscard]] constexpr ParticleProxyContactId makeParticleProxyContactId(
    std::uint32_t particle, std::uint32_t proxy) noexcept {
  return (static_cast<std::uint64_t>(particle) << 32U) | proxy;
}

// Diagnostics are deliberately outside the solver hot path. They enumerate
// geometric contacts, including fixed-fixed and fixed-proxy contacts, and
// return canonical ascending encoded IDs for exact CPU/CUDA comparison.
struct CollisionDiagnostics final {
  std::vector<ParticlePairContactId> particlePairIds;
  std::vector<ParticleProxyContactId> particleProxyIds;
};

}  // namespace apx
