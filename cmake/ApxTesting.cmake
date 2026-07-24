include(GoogleTest)

function(apx_add_labeled_gtest target label)
  add_executable(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE GTest::gtest_main)
  apx_apply_compiler_policy(${target})
  gtest_discover_tests(${target} PROPERTIES LABELS "${label}")
endfunction()

function(apx_add_gtest target)
  apx_add_labeled_gtest(${target} "unit" ${ARGN})
endfunction()
