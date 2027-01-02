// Editor palette byte order (TOFIX133 P0 item 5): ARGB hex as written in the
// palette sources becomes ImGui's ABGR, so Monokai pink stays pink.
#include "../src/core/argb_colour.h"

#include <iostream>

static_assert(cyxwiz::ArgbToAbgr(0xFFF92672u) == 0xFF7226F9u, "Monokai keyword pink");
static_assert(cyxwiz::ArgbToAbgr(0x80494440u) == 0x80404449u, "alpha kept");
static_assert(cyxwiz::ArgbToAbgr(cyxwiz::ArgbToAbgr(0x12345678u)) == 0x12345678u, "round trip");
static_assert(cyxwiz::ArgbToAbgr(0xFFFF0000u) == 0xFF0000FFu, "red in the low byte, where ImGui reads it");

int main() {
    std::cout << "argb colour: palette byte order. OK\n";
    return 0;
}
