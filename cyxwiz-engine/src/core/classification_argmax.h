#pragma once
#include <arrayfire.h>

namespace cyxwiz {
// First index of each row's maximum (std::max_element order); a row without a
// maximum (all NaN) gives 0.
inline af::array FirstArgmaxRows(const af::array& rows) {
    const unsigned width = static_cast<unsigned>(rows.dims(1));
    const af::array maximum = af::tile((af::max)(rows, 1), 1, width);
    const af::array index = af::range(rows.dims(), 1, s32);
    const af::array first = (af::min)(af::select(rows == maximum, index, static_cast<double>(width)), 1);
    return af::select(first >= static_cast<double>(width), 0.0, first).as(s32);
}
} // namespace cyxwiz
