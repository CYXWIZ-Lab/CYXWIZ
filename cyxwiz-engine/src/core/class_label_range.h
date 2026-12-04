#pragma once

// A class label the model has no output for is refused, in every batcher
// that builds one-hot targets (TOFIX223 0.4). An all-zero target row would
// otherwise be trained on with no error: labels 1..K with K outputs, or
// -1 / +1 labels, lose a class silently.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace cyxwiz {

[[noreturn]] inline void ThrowClassLabelOutsideWidth(const char* batcher, int64_t label, size_t num_classes) {
    throw std::runtime_error(std::string(batcher) + ": class label " + std::to_string(label) +
                             " is outside the model's " + std::to_string(num_classes) +
                             " outputs (class labels must be 0 to " +
                             std::to_string(num_classes == 0 ? 0 : num_classes - 1) +
                             "; check the label column and the last layer's units)");
}

// A negative class label: no output can have it, whatever the model's width.
[[noreturn]] inline void ThrowNegativeClassLabel(const char* batcher, int64_t label) {
    throw std::runtime_error(std::string(batcher) + ": class label " + std::to_string(label) +
                             " is not a class number (class labels are 0, 1, 2, ...; map a -1 / +1 label to "
                             "0 / 1, or check the label column)");
}

// A number label read without the run's label policy (label_policy.h), as a
// class number: a fraction is no class and is refused (it was truncated:
// 1.9 trained as class 1, TAB-04); a value outside int's range (or NaN)
// saturates, so the width check refuses it, instead of an out-of-range cast.
inline int WholeClassLabel(const char* batcher, const std::string& column, float value) {
    if (!(value > -2147483648.0f)) return std::numeric_limits<int>::min();
    if (!(value < 2147483648.0f)) return std::numeric_limits<int>::max();
    if (std::trunc(value) != value) {
        throw std::runtime_error(std::string(batcher) + ": label " + std::to_string(value) + " in column '" + column +
                                 "' is not a class: a class label is a whole number (0, 1, 2 ...) or a text");
    }
    return static_cast<int>(value);
}

inline void CheckClassLabelInWidth(const char* batcher, int64_t label, size_t num_classes) {
    if (label < 0 || static_cast<uint64_t>(label) >= num_classes) ThrowClassLabelOutsideWidth(batcher, label, num_classes);
}

}  // namespace cyxwiz
