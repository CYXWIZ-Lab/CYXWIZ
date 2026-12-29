// AppActivity (core/app_activity.h): work told to macOS so a covered window
// does not slow it down. This program has no application object, as every test
// and command line: nothing is asked of macOS and nothing crashes (the first
// version called Foundation here and died in the allocator). Begun twice it
// stays the first one, ended twice it ends once, and it ends with its scope.

#include "core/app_activity.h"

#include <iostream>
#include <string>

namespace {
int g_failures = 0;
void Check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_failures;
    std::cout << "FAIL: " << what << "\n";
}
}  // namespace

int main() {
    using cyxwiz::AppActivity;
    AppActivity work;
    Check(!work.Active(), "off until begun");
    work.Begin(AppActivity::Kind::Work, "a test");
    work.Begin(AppActivity::Kind::Serving, "the same one");
    Check(work.Active(), "on once begun");
    {
        AppActivity serving;
        serving.Begin(AppActivity::Kind::Serving, "a second one");
        Check(serving.Active() && work.Active(), "two at a time");
    }
    Check(work.Active(), "another one's end is not this one's");
    work.End();
    work.End();
    Check(!work.Active(), "off once ended");
    work.Begin(AppActivity::Kind::Work, "again");
    Check(work.Active(), "it can begin again");
    if (g_failures == 0) std::cout << "App activity passed\n";
    return g_failures == 0 ? 0 : 1;
}
