include(GoogleTest)

function(apx_add_gtest target)
  add_executable(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE GTest::gtest_main)
  apx_apply_compiler_policy(${target})
  gtest_discover_tests(${target} PROPERTIES LABELS "unit")
endfunction()
