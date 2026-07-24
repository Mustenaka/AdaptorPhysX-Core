apx_add_gtest(apx_scaffold_tests unit/scaffold_test.cpp)
target_link_libraries(apx_scaffold_tests PRIVATE apx_core apx_backend_cpu)

apx_add_gtest(apx_particle_world_tests unit/particle_world_test.cpp)
target_include_directories(apx_particle_world_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_particle_world_tests PRIVATE apx_core)

apx_add_gtest(apx_backend_buffer_tests unit/backend_buffer_test.cpp)
target_include_directories(apx_backend_buffer_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_backend_buffer_tests PRIVATE apx_backend_cpu)

apx_add_gtest(apx_deterministic_reduction_tests unit/deterministic_reduction_test.cpp)
target_include_directories(apx_deterministic_reduction_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_deterministic_reduction_tests PRIVATE apx_backend_cpu)

if(APX_CUDA_ENABLED)
  apx_add_gtest(apx_cuda_runtime_probe_tests unit/cuda_runtime_probe_test.cpp)
  target_include_directories(apx_cuda_runtime_probe_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_runtime_probe_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_reduction_cpu_cuda_tests
    crosscheck
    crosscheck/reduction_cpu_cuda_test.cpp)
  target_include_directories(apx_reduction_cpu_cuda_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(
    apx_reduction_cpu_cuda_tests
    PRIVATE
      apx_backend_cpu
      apx_backend_cuda)

  apx_add_gtest(apx_cuda_distance_dispatch_tests unit/cuda_distance_dispatch_test.cpp)
  target_include_directories(apx_cuda_distance_dispatch_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_distance_dispatch_tests PRIVATE apx_backend_cuda)

  apx_add_gtest(apx_cuda_collision_dispatch_tests unit/cuda_collision_dispatch_test.cpp)
  target_include_directories(
    apx_cuda_collision_dispatch_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_collision_dispatch_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_distance_cpu_cuda_tests
    crosscheck
    crosscheck/distance_cpu_cuda_test.cpp)
  target_include_directories(apx_distance_cpu_cuda_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_distance_cpu_cuda_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_collision_cpu_cuda_tests
    crosscheck
    crosscheck/collision_cpu_cuda_test.cpp)
  target_include_directories(
    apx_collision_cpu_cuda_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_collision_cpu_cuda_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_distance_determinism_tests
    determinism
    determinism/cuda_distance_determinism_test.cpp)
  target_include_directories(
    apx_cuda_distance_determinism_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_distance_determinism_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_collision_determinism_tests
    determinism
    determinism/cuda_collision_determinism_test.cpp)
  target_include_directories(
    apx_cuda_collision_determinism_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_collision_determinism_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_distance_100k_smoke_tests
    perf
    perf/cuda_distance_100k_smoke_test.cpp)
  target_include_directories(
    apx_cuda_distance_100k_smoke_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_distance_100k_smoke_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_distance_100k_benchmark_tests
    perf
    perf/cuda_distance_100k_benchmark_test.cpp)
  target_include_directories(
    apx_cuda_distance_100k_benchmark_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_distance_100k_benchmark_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_collision_100k_smoke_tests
    perf
    perf/cuda_collision_100k_smoke_test.cpp)
  target_include_directories(
    apx_cuda_collision_100k_smoke_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_collision_100k_smoke_tests PRIVATE apx_backend_cuda)
endif()

apx_add_gtest(apx_distance_constraint_tests unit/distance_constraint_test.cpp)
target_include_directories(apx_distance_constraint_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_distance_constraint_tests PRIVATE apx_core)

apx_add_gtest(apx_fixed_step_coloring_tests unit/fixed_step_coloring_test.cpp)
target_include_directories(apx_fixed_step_coloring_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_fixed_step_coloring_tests PRIVATE apx_core)

apx_add_gtest(apx_collision_tests unit/collision_test.cpp)
target_include_directories(apx_collision_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_collision_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_fixed_step_determinism_tests
  determinism
  determinism/fixed_step_determinism_test.cpp)
target_include_directories(apx_fixed_step_determinism_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_fixed_step_determinism_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_collision_determinism_tests
  determinism
  determinism/collision_determinism_test.cpp)
target_include_directories(apx_collision_determinism_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_collision_determinism_tests PRIVATE apx_core)
