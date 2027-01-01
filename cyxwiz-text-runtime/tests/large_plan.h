#pragma once

#include <string>

// The plan of a model of any size, for what is measured rather than compared:
// `layers` blocks of an attention of 8 heads with 4 key heads and turned
// positions, and a gated map to twice the width. `width` divides by 16.
std::string LargePlan(int layers, int width, int vocabulary);
