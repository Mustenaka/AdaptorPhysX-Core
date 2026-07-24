add_executable(min_c_host main.c)
target_link_libraries(min_c_host PRIVATE apx_c_api)

if(MSVC)
  target_compile_options(min_c_host PRIVATE /W4 /WX)
else()
  target_compile_options(min_c_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

if(WIN32)
  add_custom_command(
    TARGET min_c_host
    POST_BUILD
    COMMAND
      "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:apx_c_api>"
      "$<TARGET_FILE_DIR:min_c_host>"
    VERBATIM)
endif()

add_test(NAME min_c_host.smoke COMMAND min_c_host --backend cpu --plane)
set_tests_properties(min_c_host.smoke PROPERTIES LABELS "unit;host")

if(APX_CUDA_ENABLED)
  add_test(NAME min_c_host.cuda_smoke COMMAND min_c_host --backend cuda --plane)
  set_tests_properties(min_c_host.cuda_smoke PROPERTIES LABELS "unit;host;crosscheck")
endif()
