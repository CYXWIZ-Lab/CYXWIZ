// The Python sandbox stops code that runs past its timeout: a quick script
// finishes with its output, an endless loop and a long computation stop near
// the limit with timeout_exceeded. Starts its own interpreter on the Python
// the build uses (no project, no configured interpreter needed).

#include "../src/scripting/python_sandbox.h"

#include <pybind11/embed.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>

#ifndef CYXWIZ_TEST_PYTHONHOME
#error "CYXWIZ_TEST_PYTHONHOME must name the Python the build uses"
#endif

namespace py = pybind11;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::cout << "FAIL: " << what << "\n";
}

struct Run {
    scripting::PythonSandbox::ExecutionResult result;
    long long elapsed_ms = 0;
};

Run Execute(scripting::PythonSandbox& sandbox, const std::string& code) {
    const auto start = std::chrono::steady_clock::now();
    Run run{sandbox.Execute(code), 0};
    run.elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    return run;
}

// Stopped by the timeout: not before it, and well before the code would end.
// The upper bound is loose so a loaded machine does not fail the test.
void CheckStopped(const Run& run, const std::string& what) {
    Check(!run.result.success, what + ": does not succeed");
    Check(run.result.timeout_exceeded, what + ": reports the timeout (error: " + run.result.error_message + ")");
    Check(run.elapsed_ms >= 2900 && run.elapsed_ms < 15000,
          what + ": stops near the 3 s limit (took " + std::to_string(run.elapsed_ms) + " ms)");
}

}  // namespace

int main() {
#ifdef _WIN32
    // The build's Python folder holds Lib/. Elsewhere the interpreter finds
    // its own prefix (the executable's folder, such as /usr/bin, is not it).
    _putenv_s("PYTHONHOME", CYXWIZ_TEST_PYTHONHOME);
#endif
    py::scoped_interpreter interpreter;

    scripting::PythonSandbox::Config config;
    config.timeout = std::chrono::seconds(3);
    config.max_memory_mb = 512;
    scripting::PythonSandbox sandbox(config);

    {
        const Run run = Execute(sandbox, "x = 1 + 1\nprint(f'Result: {x}')");
        Check(run.result.success, "a quick script succeeds (error: " + run.result.error_message + ")");
        Check(run.result.output.find("Result: 2") != std::string::npos, "a quick script's output is kept");
        Check(!run.result.timeout_exceeded, "a quick script does not report a timeout");
    }
    CheckStopped(Execute(sandbox, R"(
i = 0
while True:
    i += 1
)"),
                 "an endless loop");
    CheckStopped(Execute(sandbox, R"(
result = 0
for i in range(10**12):
    result += i
)"),
                 "a long computation");
    {
        const Run run = Execute(sandbox, "print('after')");
        Check(run.result.success && run.result.output.find("after") != std::string::npos,
              "the sandbox runs code again after a timeout");
    }

    if (failures) {
        std::cout << failures << " sandbox timeout check(s) failed\n";
        return 1;
    }
    std::cout << "Sandbox timeout checks passed\n";
    return 0;
}
