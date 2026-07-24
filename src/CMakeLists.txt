add_library(
  apx_core STATIC
  core/bootstrap.cpp
  core/collision/collider_proxy.cpp
  core/collision/collider_proxy.h
  core/collision/collision_diagnostics.cpp
  core/collision/collision_diagnostics.h
  core/collision/collision_solver.cpp
  core/collision/spatial_hash.cpp
  core/collision/spatial_hash.h
  core/constraints/constraint_graph.cpp
  core/constraints/constraint_graph.h
  core/constraints/distance_constraint.cpp
  core/constraints/distance_constraint.h
  core/math_types.h
  core/particles.h
  core/world.cpp
  core/world.h)
target_include_directories(
  apx_core
  PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}")
apx_apply_compiler_policy(apx_core)

add_library(apx_backend_cpu STATIC compute/cpu/cpu_backend.cpp)
target_include_directories(apx_backend_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(apx_backend_cpu PUBLIC apx_core)
apx_apply_compiler_policy(apx_backend_cpu)

if(APX_CUDA_ENABLED)
  add_library(
    apx_backend_cuda STATIC
    compute/cuda/cuda_backend.cu
    compute/cuda/cuda_backend.h
    compute/cuda/cuda_distance_pipeline.cpp
    compute/cuda/cuda_distance_pipeline.h
    compute/collision_kernel_args.h
    compute/distance_kernel_args.h)
  target_include_directories(apx_backend_cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(apx_backend_cuda PUBLIC apx_core)
  set_target_properties(
    apx_backend_cuda
    PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED ON
      CUDA_SEPARABLE_COMPILATION ON)
  apx_apply_compiler_policy(apx_backend_cuda)
endif()
