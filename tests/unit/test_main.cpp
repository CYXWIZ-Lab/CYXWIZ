// The main of the Catch2 suites: their cases run on the test device switch's
// device, selected before main() (cyxwiz-engine/tests/support/
// test_device_switch.h; unset: the CPU). oneAPI execution is qualified by the
// isolated operation probe, where a failed event cannot poison unrelated
// tests in this process.

#include <catch2/catch_session.hpp>

int main(int argc, char* argv[]) {
    return Catch::Session().run(argc, argv);
}
