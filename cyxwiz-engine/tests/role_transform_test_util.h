#pragma once

// Role transforms for tests that make a batcher by hand (the run's own come
// from BuildRoleTransform, role_transform.h).

#include "../src/core/role_transform.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::test {

inline RoleTransform OneHotTargets(size_t classes) {
    RoleTransform transform;
    transform.form = TargetForm::OneHot;
    transform.classes = classes;
    return transform;
}

inline RoleTransform ClassIndexTargets() {
    RoleTransform transform;
    transform.form = TargetForm::ClassIndex;
    return transform;
}

// The label's value; `width` > 0: a continuous target's columns (the label,
// <label>_1 ...).
inline RoleTransform FloatTargets(size_t width = 0) {
    RoleTransform transform;
    transform.form = TargetForm::Float;
    transform.target_width = width;
    return transform;
}

inline RoleTransform Normalized(RoleTransform transform, float mean, float std_dev) {
    transform.normalize = true;
    transform.norm_mean = mean;
    transform.norm_std = std_dev;
    return transform;
}

inline RoleTransform Excluding(RoleTransform transform, std::vector<std::string> columns) {
    transform.excluded_columns = std::move(columns);
    return transform;
}

}  // namespace cyxwiz::test
