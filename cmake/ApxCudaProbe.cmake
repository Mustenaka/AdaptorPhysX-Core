include(CheckLanguage)

macro(apx_probe_cuda)
  set(cuda_enabled OFF)

  if(NOT APX_ENABLE_CUDA STREQUAL "OFF")
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
      enable_language(CUDA)
      set(cuda_enabled ON)
      if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures" FORCE)
      endif()
      message(STATUS "AdaptorPhysX CUDA backend enabled: ${CMAKE_CUDA_COMPILER}")
    elseif(APX_ENABLE_CUDA STREQUAL "ON")
      message(FATAL_ERROR
        "APX_ENABLE_CUDA=ON but no compatible CUDA compiler/host pair was found")
    else()
      message(STATUS "CUDA unavailable; configuring the always-on CPU backend")
    endif()
  endif()

  set(APX_CUDA_ENABLED ${cuda_enabled} CACHE INTERNAL "CUDA backend is enabled" FORCE)
endmacro()
