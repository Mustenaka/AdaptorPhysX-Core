set(APX_ENABLE_CUDA "AUTO" CACHE STRING "Build CUDA backend: AUTO, ON, or OFF")
set_property(CACHE APX_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)

option(APX_BUILD_HOSTS "Build standalone host programs" ON)
option(APX_BUILD_TESTS "Build tests" ON)
option(APX_WARNINGS_AS_ERRORS "Treat project warnings as errors" ON)
option(APX_FETCH_TEST_DEPS "Fetch pinned test dependencies when not installed" ON)
set(APX_GTEST_SOURCE_DIR "" CACHE PATH "Offline GoogleTest source directory")

if(NOT APX_ENABLE_CUDA MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "APX_ENABLE_CUDA must be AUTO, ON, or OFF")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
