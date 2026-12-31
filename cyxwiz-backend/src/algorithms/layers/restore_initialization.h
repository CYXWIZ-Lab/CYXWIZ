#pragma once
#include <arrayfire.h>
#include <cyxwiz/sequence_replay.h>

namespace cyxwiz {
inline af::array InitialUniform(const af::dim4& shape, af::dtype type = f32) {
    return ParameterRestoreScope::Active() ? af::constant(0.5f, shape, type) : af::randu(shape, type);
}
} // namespace cyxwiz
