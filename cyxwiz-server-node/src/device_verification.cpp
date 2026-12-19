#include "device_verification.h"

#include "core/execution_device_preferences.h"
#include "core/route_qualification_service.h"

#include <cyxwiz/cyxwiz.h>

#include <ostream>
#include <string>

namespace cyxwiz::servernode {

int VerifyDevices(const std::filesystem::path& program_dir, std::ostream& out,
                  const std::function<bool()>& should_stop) {
    std::string error;
    auto options = InstalledRouteQualificationOptions(program_dir, error);
    if (!options) {
        out << error << "\n";
        return 2;
    }
    options->benchmark_verified_routes = true;

    const auto devices = Device::GetAvailableDevices();
    out << "Verifying " << devices.size() << " device route(s). This can take several minutes.\n" << std::flush;

    RouteQualificationService service;
    size_t announced = devices.size();
    const auto result = service.VerifyAll(devices, *options, [&](const RouteQualificationProgress& progress) {
        if (should_stop()) service.Cancel();
        if (progress.route_index == announced || progress.route_index >= devices.size()) return;
        announced = progress.route_index;
        out << "  " << progress.backend << ":" << progress.device_id << " ...\n" << std::flush;
    });
    if (!result.published || !result.snapshot) {
        out << "The devices were not verified: " << result.message << "\nThe saved results are unchanged.\n";
        return 2;
    }

    size_t passed = 0;
    out << "\n";
    for (const auto& route : result.snapshot->routes) {
        out << (route.certified ? "  OK    " : "  FAIL  ") << ExecutionDeviceSelectionBackendName(route.type) << ":"
            << route.device_id << " " << route.display_name << ": " << route.pass_count << " of " << route.operation_count << " checks passed";
        if (!route.driver_version.empty()) out << ", driver " << route.driver_version;
        if (!route.certified && !route.failure.observed_fact.empty()) out << " - " << route.failure.observed_fact;
        out << "\n";
        passed += route.certified ? 1 : 0;
    }
    out << (passed > 0 ? "\nThis machine can train on the devices marked OK.\n"
                       : "\nNo device passed: this machine cannot take training jobs.\n");
    return passed > 0 ? 0 : 1;
}

}  // namespace cyxwiz::servernode
