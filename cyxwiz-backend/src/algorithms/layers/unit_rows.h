#pragma once

// The one length rule of the layers that compare by angle (Cosine Dense,
// Paired Embeddings): v / max(|v|, CosineDenseLayer::kNormFloor), and its
// gradient.

#include "cyxwiz/layers/linear.h"

#include <arrayfire.h>

namespace cyxwiz {

// The rows of a matrix divided by their lengths (or by the floor).
struct UnitRows {
    af::array rows;    // [M,D]
    af::array length;  // [M,1], not floored

    explicit UnitRows(const af::array& matrix) {
        length = af::sqrt(af::sum(matrix * matrix, 1));
        rows = matrix / Wide((af::max)(length, static_cast<double>(CosineDenseLayer::kNormFloor)), matrix.dims(1));
        rows.eval();
    }

    // The gradient of the matrix from the gradient of `rows`: across the row
    // only (a longer row gives the same unit row), divided by the length; below
    // the floor the division is by a constant.
    af::array Through(const af::array& to_rows) const {
        const dim_t width = rows.dims(1);
        const af::array along = Wide(af::sum(rows * to_rows, 1), width);
        const double floor = static_cast<double>(CosineDenseLayer::kNormFloor);
        return af::select(Wide(length >= floor, width), to_rows - rows * along, to_rows) /
               Wide((af::max)(length, floor), width);
    }

private:
    static af::array Wide(const af::array& column, dim_t width) {
        return af::tile(column, 1, static_cast<unsigned>(width));
    }
};

}  // namespace cyxwiz
