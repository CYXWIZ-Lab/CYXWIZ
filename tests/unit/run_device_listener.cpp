// Every unit test starts on the device the run was started for
// (CYXWIZ_TEST_ARRAYFIRE_BACKEND, test_device_switch.h). A test may choose
// another one and leave it chosen: the tests after it would compute there, and
// a run for a graphics card would pass on the processor.

#include <arrayfire.h>
#include <catch2/reporters/catch_reporter_event_listener.hpp>
#include <catch2/reporters/catch_reporter_registrars.hpp>

namespace {

class RunDeviceListener : public Catch::EventListenerBase {
public:
    using Catch::EventListenerBase::EventListenerBase;

    void testRunStarting(const Catch::TestRunInfo&) override {
        backend_ = af::getActiveBackend();
        device_ = af::getDevice();
    }

    void testCaseStarting(const Catch::TestCaseInfo&) override {
        if (af::getActiveBackend() != backend_) af::setBackend(backend_);
        if (af::getDevice() != device_) af::setDevice(device_);
    }

private:
    af::Backend backend_ = AF_BACKEND_DEFAULT;
    int device_ = 0;
};

}  // namespace

CATCH_REGISTER_LISTENER(RunDeviceListener)
