#pragma once
#include "human_feedback.h"
#include <arrayfire.h>

namespace cyxwiz::feedback::detail {
// A column per preference, representing preferred state minus alternative.
struct Features {
    af::array x, length;
    int count = 0;
};
void Fit(const Features& train, const Features& validation, Scorer& result, const Hooks& hooks);
} // namespace cyxwiz::feedback::detail
