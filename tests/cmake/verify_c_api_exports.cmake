if(NOT DEFINED APX_LIBRARY OR NOT EXISTS "${APX_LIBRARY}")
  message(FATAL_ERROR "APX_LIBRARY must name the built C ABI library")
endif()
if(NOT DEFINED APX_EXPORT_TOOL OR NOT EXISTS "${APX_EXPORT_TOOL}")
  message(FATAL_ERROR "APX_EXPORT_TOOL must name dumpbin or nm")
endif()

if(APX_EXPORT_MODE STREQUAL "dumpbin")
  execute_process(
    COMMAND "${APX_EXPORT_TOOL}" /nologo /exports "${APX_LIBRARY}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "dumpbin failed: ${error}")
  endif()
  string(
    REGEX MATCHALL
    "(^|\n)[ \t]+[0-9]+[ \t]+[0-9A-Fa-f]+[ \t]+[0-9A-Fa-f]+[ \t]+[A-Za-z_][A-Za-z0-9_]*"
    rows
    "${output}")
  set(actual)
  foreach(row IN LISTS rows)
    string(REGEX REPLACE ".*[ \t]([A-Za-z_][A-Za-z0-9_]*)$" "\\1" name "${row}")
    list(APPEND actual "${name}")
  endforeach()
elseif(APX_EXPORT_MODE STREQUAL "nm")
  execute_process(
    COMMAND
      "${APX_EXPORT_TOOL}" -D --defined-only --format=just-symbols
      "${APX_LIBRARY}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "nm failed: ${error}")
  endif()
  string(REPLACE "\r\n" "\n" output "${output}")
  string(REPLACE "\r" "\n" output "${output}")
  string(REGEX REPLACE "\n+$" "" output "${output}")
  if(output STREQUAL "")
    set(actual)
  else()
    string(REPLACE "\n" ";" actual "${output}")
  endif()
  list(FILTER actual EXCLUDE REGEX "^$")
else()
  message(FATAL_ERROR "Unknown APX_EXPORT_MODE=${APX_EXPORT_MODE}")
endif()

list(REMOVE_DUPLICATES actual)
list(SORT actual)
set(
  expected
  apxAddBendConstraints
  apxAddClothDistanceConstraints
  apxAddDistanceConstraints
  apxAddParticles
  apxBindRenderVertices
  apxCreateWorld
  apxCreateWorldWithParticleCapacity
  apxCut
  apxDestroyWorld
  apxGetAbiVersion
  apxGetBrokenClothDistanceConstraintIds
  apxGetLastCutDetails
  apxGetRenderVertexBindings
  apxGetRenderVertexNormals
  apxGetRenderVertexPositions
  apxMapParticleBuffer
  apxSetColliderProxies
  apxSetKinematicTargets
  apxSetRenderVertexBindings
  apxSetRenderTriangles
  apxStep
  apxUnmapParticleBuffer)
list(SORT expected)

if(NOT actual STREQUAL expected)
  message(FATAL_ERROR "C ABI exports differ.\nExpected: ${expected}\nActual: ${actual}")
endif()
