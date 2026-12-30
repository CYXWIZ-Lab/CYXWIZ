// cyxwiz-node-starter - starts the node without a window, when its user signs in to
// Windows: see core/start_with_computer.h. What goes wrong is in the node's log.
#include "core/child_process.h"
#include "core/start_with_computer.h"

#include <windows.h>

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    const auto start = cyxwiz::servernode::core::ReadStarterCommand(GetCommandLineW());
    cyxwiz::core::ChildProgramStart node;
    node.program = start.program;
    node.arguments = start.arguments;
    node.environment = start.environment;
    node.working_directory = start.folder;
    node.ends_with_parent = false;
    std::string error;
    return cyxwiz::core::ChildProgram::Start(node, error) ? 0 : 1;
}
