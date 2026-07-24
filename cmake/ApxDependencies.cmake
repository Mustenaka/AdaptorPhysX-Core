include(FetchContent)

function(apx_configure_test_dependencies)
  if(TARGET GTest::gtest_main)
    return()
  endif()

  if(DEFINED APX_GTEST_ROOT AND NOT APX_GTEST_ROOT STREQUAL "")
    find_package(GTest CONFIG REQUIRED PATHS "${APX_GTEST_ROOT}" NO_DEFAULT_PATH)
    return()
  endif()

  if(NOT APX_FETCH_TEST_DEPS)
    message(FATAL_ERROR "Set APX_GTEST_ROOT or enable APX_FETCH_TEST_DEPS.")
  endif()

  # Do not search the ambient environment: Anaconda and other SDKs often expose
  # release-only GTest binaries whose MSVC runtime is incompatible with Debug.
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(googletest)
endfunction()
