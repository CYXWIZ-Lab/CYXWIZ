# cyxwiz-plugin-check on a plugin that needs another one: the check starts the
# needed plugin from the folders on the command line, says which folder to add
# when it is not there, and ends when two plugins need each other. Run by ctest:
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

# The example's plugin.json with one dependency, in the scratch folder
function(write_manifest source folder dependency)
    file(READ "${source}/plugin.json" manifest)
    string(JSON manifest SET "${manifest}" dependencies
           "[{\"id\": \"${dependency}\", \"version\": \">=1.0.0\"}]")
    file(WRITE "${folder}/plugin.json" "${manifest}")
endfunction()

# Runs the check on the folders after `expected`; its output must hold every
# text in `expected`, and its exit code must be `code`.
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
endfunction()

write_manifest("${PLUGIN}" "${needing}" "${needed_id}")
file(COPY "${NEEDED}/plugin.json" DESTINATION "${needed}")
# The needing one first: the order of the folders does not matter
check(0 "needs ${needed_id}: started from ;ok   node ;ok   environment MotorTurn-v0;all plugins pass"
      "${needing}" "${needed}")
check(1 "which is not installed (add the folder of ${needed_id} to the command line"
      "${needing}")

write_manifest("${NEEDED}" "${needed}" "${plugin_id}")
check(1 "${needed_id} needs ${plugin_id} in turn, so neither can start"
      "${needing}" "${needed}")
