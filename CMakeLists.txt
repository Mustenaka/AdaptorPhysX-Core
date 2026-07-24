cmake_minimum_required(VERSION 3.30)

project(AdaptorPhysX VERSION 0.0.0 LANGUAGES C CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(ApxBuildOptions)
include(ApxCompilerPolicy)
include(ApxCudaProbe)

apx_probe_cuda()

if(APX_BUILD_TESTS)
  include(CTest)
  enable_testing()
endif()

add_subdirectory(src)

if(APX_BUILD_HOSTS)
  add_subdirectory(hosts/min_c_host)
endif()

if(APX_BUILD_TESTS)
  include(ApxDependencies)
  include(ApxTesting)
  apx_configure_test_dependencies()
  add_subdirectory(tests)
endif()
