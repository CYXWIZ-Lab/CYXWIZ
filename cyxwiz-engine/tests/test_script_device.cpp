// Run the actual editor and console workers with a project-local interpreter session.
// Each launch must follow the committed Preferences device, including nonzero IDs.
#include "../src/core/engine_config.h"
#include "../src/core/execution_device_preferences.h"
#include "../src/core/project_manager.h"
#include "../src/core/pycyxwiz_device_export.h"
#include "../src/scripting/scripting_engine.h"
#include "computation_truth/test_device_selection.h"
#include "python_test_import_util.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
using namespace std::chrono_literals;
namespace fs = std::filesystem;

scripting::ExecutionResult Run(scripting::ScriptingEngine& engine, const std::string& code, bool console = false,
                               scripting::ScriptingEngine::RunCallbacks callbacks = {}) {
    if (console) {
        engine.ExecuteCommandAsync(code);
    } else if (!engine.ExecuteScriptAsync(code, std::move(callbacks))) {
        throw std::runtime_error("Editor worker did not start");
    }
    const auto deadline = std::chrono::steady_clock::now() + 120s;
    while (console ? engine.IsCommandRunning() : engine.IsScriptRunning()) {
        if (std::chrono::steady_clock::now() > deadline) {
            if (console) engine.StopCommand();
            else engine.StopScript();
            throw std::runtime_error("Timed out waiting for embedded Python");
        }
        std::this_thread::sleep_for(5ms);
    }
    auto result = console ? engine.GetCommandResult() : engine.GetAsyncResult();
    if (!result) throw std::runtime_error("Embedded execution returned no result");
    return *result;
}

void Check(const char* name, const scripting::ExecutionResult& result) {
    if (!result.success) throw std::runtime_error(std::string(name) + ": " + result.error_message);
    std::cout << "PASS " << name << std::endl;
}

void Exercise(scripting::ScriptingEngine& engine, cyxwiz::DeviceType type, int id) {
    cyxwiz::CommitExecutionDeviceSelectionState({type, id, {}});
    const auto backend = cyxwiz::ExecutionDeviceSelectionBackendName(type);
    const std::string kind = backend.substr(backend.find_last_of('_') + 1);
    const auto setup = std::string("import os, sys, pycyxwiz as cx\n") +
        "expected = cx.Device(getattr(cx.DeviceType, '" + kind + "'.upper()), " + std::to_string(id) + ")\n" +
        "assert sys.cyxwiz_engine\n"
        "def verify_selected(stage):\n"
        "    dev = cx.Device.get_current_device()\n"
        "    assert expected.is_active(), (stage, dev.get_type(), dev.get_device_id(), expected.get_type(), expected.get_device_id())\n";
    const std::string check = "verify_selected('worker entry')\n";
    std::cout << "Requested " << backend << " " << id << std::endl;
    const std::string probe = setup + check + cyxwiz::code_export::kPrepareDevice + R"PY(
# A launcher's environment is shared by all scripts, even after a device change.
old_backend = os.environ.get("AF_BACKEND")
old_index = os.environ.get("CYXWIZ_DEVICE_INDEX")
try:
    os.environ["CYXWIZ_DEVICE_INDEX"] = "99999"
    os.environ["AF_BACKEND"] = "cpu" if expected.get_type() != cx.DeviceType.CPU else "opencl"
    _prepare_device()
    verify_selected("before weights")
    layer = cx.Dense(in_features=3, out_features=2)
    result = layer.forward(cx.Tensor.ones([2, 3]))
    assert list(result.shape()) == [2, 2]
    import math
    assert all(math.isfinite(result.at(i, j)) for i in range(2) for j in range(2))
    verify_selected("after forward")
    del result, layer
finally:
    if old_index is None:
        os.environ.pop("CYXWIZ_DEVICE_INDEX", None)
    else:
        os.environ["CYXWIZ_DEVICE_INDEX"] = old_index
    if old_backend is None:
        os.environ.pop("AF_BACKEND", None)
    else:
        os.environ["AF_BACKEND"] = old_backend
)PY";
    Check("editor model", Run(engine, probe));
    scripting::ScriptingEngine::RunCallbacks cell;
    cell.notebook_namespace = "device_selection";
    cell.cell_filename = "Cell In[1]";
    cell.execution_count = 1;
    Check("notebook model", Run(engine, probe, false, cell));
    cell.debug = true;
    cell.stop_on_error = false;
    cell.execution_count = 2;
    cell.cell_filename = "Cell In[2]";
    Check("debugged notebook model", Run(engine, probe, false, cell));
    cell.notebook_namespace.clear();
    Check("debugged editor model", Run(engine, probe, false, cell));
    Check("async console", Run(engine, check, true));
    Check("timed command", engine.ExecuteCommand(check));
    engine.SetConsoleTimeout(0.0);
    Check("direct command", engine.ExecuteCommand(check));
    engine.SetConsoleTimeout(60.0);
}
}  // namespace

int main() {
    try {
        if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;
        const auto* current = cyxwiz::Device::GetCurrentDevice();
        if (!current) throw std::runtime_error("No active device");
        const auto type = current->GetType();
        const int id = current->GetDeviceId();
        auto& config = cyxwiz::core::EngineConfig::Instance();
        config.SetAutoCreateVenv(false);
        config.SetSystemPythonPath(CYXWIZ_TEST_PYTHON_EXECUTABLE);
        const auto original_directory = fs::current_path();
        auto& pm = cyxwiz::ProjectManager::Instance();
        const auto folder = fs::temp_directory_path() /
            ("cyxwiz-script-device-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        if (!pm.CreateProject(folder.filename().string(), folder.parent_path().string()))
            throw std::runtime_error("Cannot create isolated test project");
        {
            scripting::ScriptingEngine engine;
            engine.SetConsoleTimeout(60.0);
            std::string error;
            if (!engine.StartPython(&error)) throw std::runtime_error(error);
            {
                pybind11::gil_scoped_acquire gil;
                cyxwiz::test::AddBuiltPycyxwiz(CYXWIZ_TEST_EXE_DIR, CYXWIZ_TEST_PYCYXWIZ_DIR);
            }
            Exercise(engine, type, id);

            // The saved ordinal can change. Use the resolved identity just as
            // the GUI does, without enumerating every backend in the worker.
            cyxwiz::ExecutionRouteResolution route;
            route.selection = cyxwiz::PendingExecutionDeviceSelection{type, 99999, "test-device"};
            route.type = type;
            route.device_id = id;
            route.route_available = true;
            cyxwiz::CommitExecutionDeviceSelectionState(*route.selection);
            cyxwiz::RememberExecutionRouteResolution(route);
            Check("reordered device", Run(engine, "verify_selected('resolved index')"));
            route.resolved = false;
            route.error = "saved device missing";
            cyxwiz::RememberExecutionRouteResolution(route);
            const auto missing = Run(engine, "unexpected_execution = True", true);
            if (missing.success || missing.error_message.find(route.error) == std::string::npos)
                throw std::runtime_error("Expected saved device refusal: " + missing.error_message);

            cyxwiz::CommitExecutionDeviceSelectionState({type, 99999, {}});
            const auto invalid = Run(engine, "unexpected_execution = True");
            if (invalid.success || invalid.error_message.find("99999") == std::string::npos)
                throw std::runtime_error("Expected an explicit invalid device error: " + invalid.error_message);
            Exercise(engine, cyxwiz::DeviceType::CPU, 0);
            Check("failed activation ran no user code", Run(engine, "assert 'unexpected_execution' not in globals()"));
            if (type != cyxwiz::DeviceType::CPU) Exercise(engine, type, id);
        }
        pm.CloseProject();
        // Executing an editor script sets the working directory to the project.
        fs::current_path(original_directory);
        fs::remove_all(folder);
        std::cout << "PASS embedded script and console device selection" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << std::endl;
        return 1;
    }
}
