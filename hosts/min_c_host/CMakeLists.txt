add_executable(min_c_host main.c)
target_link_libraries(min_c_host PRIVATE apx_core)
set_target_properties(min_c_host PROPERTIES LINKER_LANGUAGE CXX)

if(MSVC)
  target_compile_options(min_c_host PRIVATE /W4 /WX)
else()
  target_compile_options(min_c_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

add_test(NAME min_c_host.smoke COMMAND min_c_host)
set_tests_properties(min_c_host.smoke PROPERTIES LABELS "unit;host")
