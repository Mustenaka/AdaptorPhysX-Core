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
    apx_cuda_cloth_bend_determinism_tests
    determinism
    determinism/cuda_cloth_bend_determinism_test.cpp)
  target_include_directories(
    apx_cuda_cloth_bend_determinism_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_cloth_bend_determinism_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cloth_bend_cpu_cuda_tests
    crosscheck
    crosscheck/cloth_bend_cpu_cuda_test.cpp)
  target_include_directories(
    apx_cloth_bend_cpu_cuda_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cloth_bend_cpu_cuda_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_tear_determinism_tests
    determinism
    determinism/cuda_tear_determinism_test.cpp)
  target_include_directories(
    apx_cuda_tear_determinism_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_tear_determinism_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_tear_cpu_cuda_tests
    crosscheck
    crosscheck/tear_cpu_cuda_test.cpp)
  target_include_directories(
    apx_tear_cpu_cuda_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_tear_cpu_cuda_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_dual_grid_mapping_determinism_tests
    determinism
    determinism/cuda_dual_grid_mapping_determinism_test.cpp)
  target_include_directories(
    apx_cuda_dual_grid_mapping_determinism_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_dual_grid_mapping_determinism_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_dual_grid_mapping_cpu_cuda_tests
    crosscheck
    crosscheck/dual_grid_mapping_cpu_cuda_test.cpp)
  target_include_directories(
    apx_dual_grid_mapping_cpu_cuda_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_dual_grid_mapping_cpu_cuda_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cut_query_cpu_cuda_tests
    crosscheck
    crosscheck/cut_query_cpu_cuda_test.cpp)
  target_include_directories(
    apx_cut_query_cpu_cuda_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cut_query_cpu_cuda_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_cut_query_determinism_tests
    determinism
    determinism/cuda_cut_query_determinism_test.cpp)
  target_include_directories(
    apx_cuda_cut_query_determinism_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_cut_query_determinism_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_seam_self_collision_cpu_cuda_tests
    crosscheck
    crosscheck/seam_self_collision_cpu_cuda_test.cpp)
  target_include_directories(
    apx_seam_self_collision_cpu_cuda_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_seam_self_collision_cpu_cuda_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_seam_self_collision_determinism_tests
    determinism
    determinism/cuda_seam_self_collision_determinism_test.cpp)
  target_include_directories(
    apx_cuda_seam_self_collision_determinism_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_seam_self_collision_determinism_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_kinematic_target_cpu_cuda_tests
    crosscheck
    crosscheck/kinematic_target_cpu_cuda_test.cpp)
  target_include_directories(
    apx_kinematic_target_cpu_cuda_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_kinematic_target_cpu_cuda_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_kinematic_target_determinism_tests
    determinism
    determinism/cuda_kinematic_target_determinism_test.cpp)
  target_include_directories(
    apx_cuda_kinematic_target_determinism_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_kinematic_target_determinism_tests PRIVATE apx_backend_cuda)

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
    apx_cuda_cloth_bend_100k_benchmark_tests
    perf
    perf/cuda_cloth_bend_100k_benchmark_test.cpp)
  target_include_directories(
    apx_cuda_cloth_bend_100k_benchmark_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_cloth_bend_100k_benchmark_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_collision_100k_smoke_tests
    perf
    perf/cuda_collision_100k_smoke_test.cpp)
  target_include_directories(
    apx_cuda_collision_100k_smoke_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(apx_cuda_collision_100k_smoke_tests PRIVATE apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_seam_self_collision_100k_benchmark_tests
    perf
    perf/cuda_seam_self_collision_100k_benchmark_test.cpp)
  target_include_directories(
    apx_cuda_seam_self_collision_100k_benchmark_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(
    apx_cuda_seam_self_collision_100k_benchmark_tests
    PRIVATE
      apx_backend_cuda)

  apx_add_labeled_gtest(
    apx_cuda_kinematic_target_100k_benchmark_tests
    perf
    perf/cuda_kinematic_target_100k_benchmark_test.cpp)
  target_include_directories(
    apx_cuda_kinematic_target_100k_benchmark_tests
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(
    apx_cuda_kinematic_target_100k_benchmark_tests
    PRIVATE
      apx_backend_cuda)
endif()

apx_add_gtest(apx_distance_constraint_tests unit/distance_constraint_test.cpp)
target_include_directories(apx_distance_constraint_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_distance_constraint_tests PRIVATE apx_core)

apx_add_gtest(apx_cloth_bend_constraint_tests unit/cloth_bend_constraint_test.cpp)
target_include_directories(apx_cloth_bend_constraint_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_cloth_bend_constraint_tests PRIVATE apx_core)

apx_add_gtest(apx_p1_legacy_collision_regression_tests
              unit/p1_legacy_collision_regression_test.cpp)
target_include_directories(apx_p1_legacy_collision_regression_tests
                           PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_p1_legacy_collision_regression_tests PRIVATE apx_core)

apx_add_gtest(apx_tear_classification_tests unit/tear_classification_test.cpp)
target_include_directories(apx_tear_classification_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_tear_classification_tests PRIVATE apx_core)

apx_add_gtest(apx_dual_grid_mapping_tests unit/dual_grid_mapping_test.cpp)
target_include_directories(apx_dual_grid_mapping_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_dual_grid_mapping_tests PRIVATE apx_core)

apx_add_gtest(apx_cut_query_tests unit/cut_query_test.cpp)
target_include_directories(apx_cut_query_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_cut_query_tests PRIVATE apx_core)

apx_add_gtest(apx_fixed_step_coloring_tests unit/fixed_step_coloring_test.cpp)
target_include_directories(apx_fixed_step_coloring_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_fixed_step_coloring_tests PRIVATE apx_core)

apx_add_gtest(apx_collision_tests unit/collision_test.cpp)
target_include_directories(apx_collision_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_collision_tests PRIVATE apx_core)

apx_add_gtest(apx_seam_self_collision_tests unit/seam_self_collision_test.cpp)
target_include_directories(apx_seam_self_collision_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_seam_self_collision_tests PRIVATE apx_core)

apx_add_gtest(apx_kinematic_target_tests unit/kinematic_target_test.cpp)
target_include_directories(apx_kinematic_target_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_kinematic_target_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_fixed_step_determinism_tests
  determinism
  determinism/fixed_step_determinism_test.cpp)
target_include_directories(apx_fixed_step_determinism_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_fixed_step_determinism_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_cloth_bend_determinism_tests
  determinism
  determinism/cloth_bend_determinism_test.cpp)
target_include_directories(
  apx_cloth_bend_determinism_tests
  PRIVATE
    "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_cloth_bend_determinism_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_tear_determinism_tests
  determinism
  determinism/tear_determinism_test.cpp)
target_include_directories(
  apx_tear_determinism_tests
  PRIVATE
    "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_tear_determinism_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_dual_grid_mapping_determinism_tests
  determinism
  determinism/dual_grid_mapping_determinism_test.cpp)
target_include_directories(
  apx_dual_grid_mapping_determinism_tests
  PRIVATE
    "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_dual_grid_mapping_determinism_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_cut_query_determinism_tests
  determinism
  determinism/cut_query_determinism_test.cpp)
target_include_directories(
  apx_cut_query_determinism_tests
  PRIVATE
    "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_cut_query_determinism_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_collision_determinism_tests
  determinism
  determinism/collision_determinism_test.cpp)
target_include_directories(apx_collision_determinism_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_collision_determinism_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_seam_self_collision_determinism_tests
  determinism
  determinism/seam_self_collision_determinism_test.cpp)
target_include_directories(
  apx_seam_self_collision_determinism_tests
  PRIVATE
    "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_seam_self_collision_determinism_tests PRIVATE apx_core)

apx_add_labeled_gtest(
  apx_kinematic_target_determinism_tests
  determinism
  determinism/kinematic_target_determinism_test.cpp)
target_include_directories(
  apx_kinematic_target_determinism_tests
  PRIVATE
    "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(apx_kinematic_target_determinism_tests PRIVATE apx_core)

add_executable(apx_c_api_header_c_test unit/c_api_header_c_test.c)
target_link_libraries(apx_c_api_header_c_test PRIVATE apx_c_api)
if(MSVC)
  target_compile_options(apx_c_api_header_c_test PRIVATE /W4 /WX)
else()
  target_compile_options(apx_c_api_header_c_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME c_api.header_c COMMAND apx_c_api_header_c_test)
set_tests_properties(c_api.header_c PROPERTIES LABELS "unit;abi")

apx_add_gtest(
  apx_c_api_tests
  unit/c_api_test.cpp
  unit/c_api_exception_test.cpp)
target_link_libraries(apx_c_api_tests PRIVATE apx_c_api)
if(APX_CUDA_ENABLED)
  target_compile_definitions(apx_c_api_tests PRIVATE APX_TEST_HAS_CUDA=1)
else()
  target_compile_definitions(apx_c_api_tests PRIVATE APX_TEST_HAS_CUDA=0)
endif()

apx_add_labeled_gtest(
  apx_c_api_determinism_tests
  determinism
  determinism/c_api_determinism_test.cpp)
target_link_libraries(apx_c_api_determinism_tests PRIVATE apx_c_api)
if(APX_CUDA_ENABLED)
  target_compile_definitions(apx_c_api_determinism_tests PRIVATE APX_TEST_HAS_CUDA=1)
else()
  target_compile_definitions(apx_c_api_determinism_tests PRIVATE APX_TEST_HAS_CUDA=0)
endif()

if(APX_CUDA_ENABLED)
  apx_add_labeled_gtest(
    apx_c_api_cpu_cuda_tests
    crosscheck
    crosscheck/c_api_cpu_cuda_test.cpp)
  target_link_libraries(apx_c_api_cpu_cuda_tests PRIVATE apx_c_api)
endif()

if(MSVC)
  find_program(APX_DUMPBIN_EXECUTABLE NAMES dumpbin REQUIRED)
  add_test(
    NAME c_api.exports
    COMMAND
      "${CMAKE_COMMAND}"
      "-DAPX_LIBRARY=$<TARGET_FILE:apx_c_api>"
      "-DAPX_EXPORT_TOOL=${APX_DUMPBIN_EXECUTABLE}"
      "-DAPX_EXPORT_MODE=dumpbin"
      -P
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/verify_c_api_exports.cmake")
  set_tests_properties(c_api.exports PROPERTIES LABELS "unit;abi")
elseif(CMAKE_NM)
  add_test(
    NAME c_api.exports
    COMMAND
      "${CMAKE_COMMAND}"
      "-DAPX_LIBRARY=$<TARGET_FILE:apx_c_api>"
      "-DAPX_EXPORT_TOOL=${CMAKE_NM}"
      "-DAPX_EXPORT_MODE=nm"
      -P
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/verify_c_api_exports.cmake")
  set_tests_properties(c_api.exports PROPERTIES LABELS "unit;abi")
endif()
