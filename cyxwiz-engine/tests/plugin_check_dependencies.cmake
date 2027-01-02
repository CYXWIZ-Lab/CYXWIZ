# cyxwiz-plugin-check on a plugin that needs another one: the check starts the
# needed plugin from the folders on the command line, says which folder to add
# when it is not there, tries a plugin that two others need once, and ends when
# two plugins need each other. Run by ctest:
#   cmake -DCHECK=<cyxwiz-plugin-check> -DPLUGIN=<activation_nodes folder>
#         -DNEEDED=<motor_environment folder> -DWORK=<scratch folder>
#         -P plugin_check_dependencies.cmake
set(plugin_id "com.cyxwiz.examples.activation-nodes")
set(needed_id "com.cyxwiz.examples.motor-environment")
set(needing "${WORK}/activation_nodes")
set(needed "${WORK}/motor_environment")
file(REMOVE_RECURSE "${WORK}")
file(COPY "${PLUGIN}/bin" DESTINATION "${needing}")
file(COPY "${NEEDED}/bin" DESTINATION "${needed}")

# The example's plugin.json with the dependencies after `folder`, in the
# scratch folder
function(write_manifest source folder)
    file(READ "${source}/plugin.json" manifest)
    set(dependencies "")
    foreach(id IN LISTS ARGN)
        list(APPEND dependencies "{\"id\": \"${id}\", \"version\": \">=1.0.0\"}")
    endforeach()
    list(JOIN dependencies ", " dependencies)
    string(JSON manifest SET "${manifest}" dependencies "[${dependencies}]")
    file(WRITE "${folder}/plugin.json" "${manifest}")
endfunction()

# Runs the check on the folders after `expected`; its output (left in
# check_output) must hold every text in `expected`, and its exit code must be
# `code`.
function(check code expected)
    execute_process(COMMAND "${CHECK}" --scratch ${ARGN}
                    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
    message("${output}")
    if(NOT result EQUAL code)
        message(FATAL_ERROR "cyxwiz-plugin-check returned ${result}, not ${code}")
    endif()
    foreach(text IN LISTS expected)
        string(FIND "${output}" "${text}" at)
        if(at EQUAL -1)
            message(FATAL_ERROR "missing from the output: ${text}")
        endif()
    endforeach()
    set(check_output "${output}" PARENT_SCOPE)
endfunction()

write_manifest("${PLUGIN}" "${needing}" "${needed_id}")
file(COPY "${NEEDED}/plugin.json" DESTINATION "${needed}")
# The needing one first: the order of the folders does not matter
check(0 "needs ${needed_id}: started from ;ok   node ;ok   environment MotorTurn-v0;all plugins pass"
      "${needing}" "${needed}")
check(1 "which is not installed (add the folder of ${needed_id} to the command line"
      "${needing}")

# Both need a third one, which has no library: tried once, and said once, for
# each of the two that are checked
set(broken_id "com.example.broken-part")
set(broken "${WORK}/broken_part")
file(WRITE "${broken}/plugin.json"
     "{\"id\": \"${broken_id}\", \"name\": \"Broken Part\", \"version\": \"1.0.0\", \"api_version\": \"1.9.0\"}")
write_manifest("${PLUGIN}" "${needing}" "${needed_id}" "${broken_id}")
write_manifest("${NEEDED}" "${needed}" "${broken_id}")
check(1 "needs ${needed_id}: did not start from ;needs ${broken_id}: did not load from "
      "${needing}" "${needed}" "${broken}")
string(REGEX MATCHALL "needs com\\.example\\.broken-part: did not load from" tries "${check_output}")
list(LENGTH tries tries)
if(NOT tries EQUAL 2)
    message(FATAL_ERROR "the plugin that two others need was tried ${tries} times, not once for each")
endif()

write_manifest("${PLUGIN}" "${needing}" "${needed_id}")
write_manifest("${NEEDED}" "${needed}" "${plugin_id}")
check(1 "${needed_id} needs ${plugin_id} in turn, so neither can start"
      "${needing}" "${needed}")
