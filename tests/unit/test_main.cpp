// The main of the Catch2 suites: their cases run on the test device switch's
// device, selected before main() (cyxwiz-engine/tests/support/
// test_device_switch.h; unset: the CPU). oneAPI execution is qualified by the
// isolated operation probe, where a failed event cannot poison unrelated
// tests in this process.
//
// Every case starts on the switch's device, whatever the case before it
// activated: many cases pin the CPU or walk every accelerator and leave the
// last one active, and the cases after them then ran there instead of on the
// switch's GPU (a full-suite run hid GPU failures that a filtered run showed,
// and its skip count changed between identical runs). A case that ends on
// another device is named on stderr, so it can be found and fixed.

#include "../../cyxwiz-engine/tests/support/test_device_switch.h"

#include <catch2/catch_session.hpp>
#include <catch2/catch_test_case_info.hpp>
#include <catch2/reporters/catch_reporter_event_listener.hpp>
#include <catch2/reporters/catch_reporter_registrars.hpp>

#include <cstdio>
#include <string>

namespace {

class TestDeviceListener : public Catch::EventListenerBase {
public:
    using Catch::EventListenerBase::EventListenerBase;

    void testCaseStarting(const Catch::TestCaseInfo&) override { cyxwiz::test::RestoreTestDevice(); }

    void testCaseEnded(const Catch::TestCaseStats& stats) override {
        const std::string left = cyxwiz::test::RestoreTestDevice();
        if (left.empty()) return;
        std::fprintf(stderr, "test device: \"%s\" left %s active; the switch's device is back\n",
                     stats.testInfo->name.c_str(), left.c_str());
        std::fflush(stderr);
    }
};

}  // namespace

CATCH_REGISTER_LISTENER(TestDeviceListener)

int main(int argc, char* argv[]) {
    return Catch::Session().run(argc, argv);
}
