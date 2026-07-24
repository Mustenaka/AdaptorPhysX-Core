function(apx_apply_compiler_policy target)
  target_compile_features(${target} PUBLIC cxx_std_17)

  if(MSVC)
    target_compile_options(
      ${target}
      PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:/W4>
        $<$<COMPILE_LANGUAGE:C,CXX>:/permissive->
        $<$<COMPILE_LANGUAGE:C,CXX>:/fp:strict>
        $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
        $<$<AND:$<BOOL:${APX_WARNINGS_AS_ERRORS}>,$<COMPILE_LANGUAGE:C,CXX>>:/WX>)
  else()
    target_compile_options(
      ${target}
      PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wpedantic>
        $<$<AND:$<BOOL:${APX_WARNINGS_AS_ERRORS}>,$<COMPILE_LANGUAGE:C,CXX>>:-Werror>)
  endif()

  if(APX_CUDA_ENABLED)
    target_compile_options(
      ${target}
      PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
        $<$<COMPILE_LANGUAGE:CUDA>:--prec-div=true>
        $<$<COMPILE_LANGUAGE:CUDA>:--prec-sqrt=true>
        $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>)
  endif()
endfunction()
