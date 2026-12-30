#include "../src/core/python_detector.h"
#include "../src/core/child_process.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using cyxwiz::core::PythonDetector;

int interpreter_probes = 0;
bool first_has_venv = true;
int venv_probes = 0;
int pip_probes = 0;

PythonDetector::PythonInstallation MakePython(int major, int minor, bool has_venv = true) {
    PythonDetector::PythonInstallation python;
    python.major = major;
    python.minor = minor;
    python.micro = 0;
    python.version = std::to_string(major) + "." + std::to_string(minor) + ".0";
    python.has_venv_module = has_venv;
    return python;
}

bool Expect(bool condition, const char* message) {
    if (condition) {
        return true;
    }
    std::cerr << "FAILED: " << message << '\n';
    return false;
}

} // namespace

// Resolve all launcher and path aliases to two interpreters. Do not spawn
// the machine's Python installations or depend on their installed modules.
int cyxwiz::core::RunHidden(const std::vector<std::string>& args, std::string* output) {
    if (output) {
        ++interpreter_probes;
        if (args.front() == "/missing/python") return 1;
        *output = args.front() == "python3"
            ? R"({"version":"3.13.1","executable":"/second/python","prefix":"/second"})"
            : R"({"version":"3.12.8","executable":"/first/python","prefix":"/first"})";
        return 0;
    }
    if (args.size() != 4 || args[1] != "-m") return -1;
    if (args[2] == "venv") {
        ++venv_probes;
        return first_has_venv || args[0] != "/first/python" ? 0 : 1;
    }
    if (args[2] == "pip") {
        ++pip_probes;
        return args[0] == "/first/python" ? 0 : 1;
    }
    return -1;
}

int main() {
    bool passed = true;
    const auto found = PythonDetector::FindAllPythonInstallations();
    passed &= Expect(found.size() == 2 && found[0].executable_path == "/first/python" &&
                         found[1].executable_path == "/second/python" && found[0].has_venv_module &&
                         found[1].has_venv_module && found[0].has_pip && !found[1].has_pip,
                     "discovery must keep the first occurrence and each interpreter's own tools");
    passed &= Expect(venv_probes == 2 && pip_probes == 2, "probe each tool once per distinct executable");
    const auto direct = PythonDetector::CheckPython("python");
    passed &= Expect(direct && direct->has_venv_module && direct->has_pip && venv_probes == 3 && pip_probes == 3,
                     "direct checks must revalidate tools independently of earlier scans");

    using Mode = PythonDetector::ScanMode;
    interpreter_probes = venv_probes = pip_probes = 0;
    const auto configured = PythonDetector::DiscoverForSetup("python3", Mode::FirstUsable);
    passed &= Expect(configured.configured_ok && configured.found.size() == 1 &&
                         configured.found.front().executable_path == "/second/python" &&
                         interpreter_probes == 1 && venv_probes == 1 && pip_probes == 1,
                     "startup must stop at the usable configured interpreter, even without pip");
    interpreter_probes = venv_probes = pip_probes = 0;
    const auto automatic = PythonDetector::DiscoverForSetup({}, Mode::FirstUsable);
    passed &= Expect(!automatic.configured_ok && automatic.found.size() == 1 &&
                         automatic.found.front().executable_path == "/first/python" &&
                         interpreter_probes == 1 && venv_probes == 1 && pip_probes == 1,
                     "automatic startup must stop after the first usable candidate");
    const auto missing = PythonDetector::DiscoverForSetup("/missing/python", Mode::FirstUsable);
    passed &= Expect(!missing.configured_ok && missing.found.size() == 1 &&
                         missing.found.front().executable_path == "/first/python",
                     "a missing interpreter must leave discovery available");
    first_has_venv = false;
    venv_probes = pip_probes = 0;
    const auto fallback = PythonDetector::DiscoverForSetup("python", Mode::FirstUsable);
    passed &= Expect(!fallback.configured_ok && fallback.found.size() == 2 &&
                         fallback.found.back().executable_path == "/second/python" &&
                         venv_probes == 2 && pip_probes == 2,
                     "skip missing venv and avoid probing its aliases again");
    first_has_venv = true;
    venv_probes = pip_probes = 0;
    const auto manual = PythonDetector::DiscoverForSetup("python3", Mode::All);
    passed &= Expect(manual.configured_ok && manual.found.size() == 2 &&
                         manual.found.front().executable_path == "/second/python" &&
                         manual.found.back().executable_path == "/first/python" &&
                         venv_probes == 2 && pip_probes == 2,
                     "Scan again must enumerate all interpreters, preferred first and tools once");

    passed &= Expect(!PythonDetector::MeetsRequirements(MakePython(3, 11)),
                     "Python 3.11 must be rejected");
    passed &= Expect(PythonDetector::MeetsRequirements(MakePython(3, 12)),
                     "Python 3.12 must be accepted");
    passed &= Expect(PythonDetector::MeetsRequirements(MakePython(3, 13)),
                     "Python 3.13 must be accepted");
    passed &= Expect(!PythonDetector::MeetsRequirements(MakePython(3, 14)),
                     "Python 3.14 must be rejected until it is explicitly supported");
    passed &= Expect(!PythonDetector::MeetsRequirements(MakePython(3, 12, false)),
                     "Python without venv must be rejected");
    passed &= Expect(PythonDetector::GetRequirementError(MakePython(3, 14)).find("unsupported") != std::string::npos,
                     "Python 3.14 must report an unsupported-version error");

    // An Engine that embeds Python 3.12 names only 3.12, never the 3.12-3.13
    // range (the HP walk showed "supported versions: 3.12-3.13" for 3.14).
    const std::string embedded_314 = PythonDetector::GetRequirementError(MakePython(3, 14), 12);
    passed &= Expect(embedded_314 == "This Engine embeds Python 3.12 and needs a matching 3.12; found 3.14.0",
                     "an embedded-3.12 Engine must ask for 3.12 when it finds 3.14");
    passed &= Expect(PythonDetector::GetRequirementError(MakePython(3, 13), 12).find("matching 3.12") != std::string::npos,
                     "an embedded-3.12 Engine must ask for 3.12 when it finds 3.13");
    passed &= Expect(PythonDetector::GetRequirementError(MakePython(3, 12), 12).empty(),
                     "Python 3.12 must suit an embedded-3.12 Engine");
    passed &= Expect(PythonDetector::GetRequirementError(MakePython(3, 12, false), 12).find("venv") != std::string::npos,
                     "a matching Python without venv must say so");
    passed &= Expect(PythonDetector::SupportedVersionsText() == "3.12-3.13",
                     "without an embedded Python the supported range is 3.12-3.13");

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
