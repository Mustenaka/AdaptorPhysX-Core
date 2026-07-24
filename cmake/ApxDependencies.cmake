include(FetchContent)

function(apx_configure_test_dependencies)
  if(TARGET GTest::gtest_main)
    return()
  endif()

  if(NOT APX_GTEST_SOURCE_DIR STREQUAL "")
    if(NOT EXISTS "${APX_GTEST_SOURCE_DIR}/CMakeLists.txt")
      message(FATAL_ERROR
        "APX_GTEST_SOURCE_DIR does not contain a GoogleTest CMakeLists.txt: "
        "${APX_GTEST_SOURCE_DIR}")
    endif()
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    add_subdirectory(
      "${APX_GTEST_SOURCE_DIR}"
      "${CMAKE_BINARY_DIR}/_deps/googletest-local-build"
      EXCLUDE_FROM_ALL)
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
    GIT_TAG b514bdc898e2951020cbdca1304b75f5950d1f59)
  FetchContent_MakeAvailable(googletest)
endfunction()
