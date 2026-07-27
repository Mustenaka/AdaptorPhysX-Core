add_library(
  apx_core STATIC
  core/bootstrap.cpp
  core/collision/collider_proxy.cpp
  core/collision/collider_proxy.h
  core/collision/collision_diagnostics.cpp
  core/collision/collision_diagnostics.h
  core/collision/collision_solver.cpp
  core/collision/self_collision_filter.cpp
  core/collision/self_collision_filter.h
  core/collision/spatial_hash.cpp
  core/collision/spatial_hash.h
  core/constraints/bend_constraint.cpp
  core/constraints/bend_constraint.h
  core/constraints/cloth_constraint.cpp
  core/constraints/cloth_constraint.h
  core/constraints/constraint_graph.cpp
  core/constraints/constraint_graph.h
  core/constraints/distance_constraint.cpp
  core/constraints/distance_constraint.h
  core/cutting/cut_query.cpp
  core/cutting/cut_query.h
  core/cutting/dual_grid_mapping.cpp
  core/cutting/dual_grid_mapping.h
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
set_target_properties(
  apx_core
  PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON
    VISIBILITY_INLINES_HIDDEN ON)
apx_apply_compiler_policy(apx_core)

add_library(apx_backend_cpu STATIC compute/cpu/cpu_backend.cpp)
target_include_directories(apx_backend_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(apx_backend_cpu PUBLIC apx_core)
set_target_properties(
  apx_backend_cpu
  PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON
    VISIBILITY_INLINES_HIDDEN ON)
apx_apply_compiler_policy(apx_backend_cpu)

if(APX_CUDA_ENABLED)
  add_library(
    apx_backend_cuda STATIC
    compute/cuda/cuda_backend.cu
    compute/cuda/cuda_backend.h
    compute/cuda/cuda_distance_pipeline.cpp
    compute/cuda/cuda_distance_pipeline.h
    compute/bend_kernel_args.h
    compute/collision_kernel_args.h
    compute/distance_kernel_args.h
    compute/render_mapping_kernel_args.h)
  target_include_directories(apx_backend_cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(apx_backend_cuda PUBLIC apx_core)
  set_target_properties(
    apx_backend_cuda
    PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED ON
      CUDA_SEPARABLE_COMPILATION ON)
  set_target_properties(
    apx_backend_cuda
    PROPERTIES
      CUDA_RUNTIME_LIBRARY Shared
      CUDA_VISIBILITY_PRESET hidden
      CXX_VISIBILITY_PRESET hidden
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
      POSITION_INDEPENDENT_CODE ON
      VISIBILITY_INLINES_HIDDEN ON)
  apx_apply_compiler_policy(apx_backend_cuda)
endif()

add_library(apx_c_api SHARED abi/apx_c_api.cpp)
if(WIN32)
  target_sources(apx_c_api PRIVATE abi/apx_c_api.def)
endif()
target_include_directories(
  apx_c_api
  PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(apx_c_api PRIVATE APX_C_API_EXPORTS)
target_link_libraries(apx_c_api PRIVATE apx_core)
if(APX_CUDA_ENABLED)
  target_compile_definitions(apx_c_api PRIVATE APX_HAS_CUDA=1)
  target_link_libraries(apx_c_api PRIVATE apx_backend_cuda)
else()
  target_compile_definitions(apx_c_api PRIVATE APX_HAS_CUDA=0)
endif()
set_target_properties(
  apx_c_api
  PROPERTIES
    CUDA_RUNTIME_LIBRARY Shared
    CXX_VISIBILITY_PRESET hidden
    OUTPUT_NAME adaptorphysx
    VISIBILITY_INLINES_HIDDEN ON)
if(WIN32)
  # GoogleTest discovers tests immediately after each executable is linked.
  # Put the ABI DLL beside all test executables before discovery runs.
  set_target_properties(
    apx_c_api
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests")
endif()
apx_apply_compiler_policy(apx_c_api)
