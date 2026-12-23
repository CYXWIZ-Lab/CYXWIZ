#include "../src/core/studio_compare_presentation.h"
#include <iostream>

int main() {
    using namespace cyxwiz::studio_compare;
    int failures = 0;
    auto check = [&](bool ok, const char* name) {
        if (!ok) { ++failures; std::cerr << name << '\n'; }
    };
    check(Describe(false,false,false,false,true,false,false,false,false).state == State::Unloaded, "initial");
    check(Describe(false,true,false,false,true,false,false,false,false).state == State::Loading, "refresh");
    check(Describe(false,false,true,true,true,false,false,false,false).state == State::Failed, "retry");
    check(Describe(false,false,true,false,false,false,true,true,false).state == State::Unloaded, "stale");
    check(Describe(true,false,true,false,true,false,true,true,false).state == State::Busy, "active");
    check(Describe(false,false,true,false,true,false,false,false,false).state == State::Empty, "empty");
    check(Describe(false,false,true,false,true,true,true,true,false).state == State::Ready, "mixed");
    check(std::string(Describe(false,false,true,false,true,false,false,true,false).hint).find("baseline") != std::string::npos, "saved");
    check(std::string(Describe(false,false,true,false,true,false,false,true,true).hint).find("earlier") != std::string::npos, "live");
    check(InScope("", "") && !InScope("", "12345678") && !InScope("abcdef02", "12345678"), "scope");
    check(Origin("12345678b78f", "12345678b78f") == "This project  12345678", "identity");
    check(Origin("", "") == "Unknown project", "unassigned");
    check(RunTimeKey("10:00", "local-debug-123456789abcdef-1700002858764") >
          RunTimeKey("10:00", "train-1700002815539"), "same minute order");
    check(RunTimeKey("09:59", "fixture") < RunTimeKey("10:00", "train-1700002815539"), "legacy time");
    if (!failures) std::cout << "Studio Compare presentation passed\n";
    return failures ? 1 : 0;
}
