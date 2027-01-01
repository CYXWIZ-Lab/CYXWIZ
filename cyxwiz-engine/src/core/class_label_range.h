#pragma once

// A class label the model has no output for is refused, in every batcher
// that builds one-hot targets (TOFIX223 0.4). An all-zero target row would
// otherwise be trained on with no error: labels 1..K with K outputs, or
// -1 / +1 labels, lose a class silently.

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cyxwiz {

[[noreturn]] inline void ThrowClassLabelOutsideWidth(const char* batcher, int64_t label, size_t num_classes) {
    throw std::runtime_error(std::string(batcher) + ": class label " + std::to_string(label) +
                             " is outside the model's " + std::to_string(num_classes) +
                             " outputs (class labels must be 0 to " +
                             std::to_string(num_classes == 0 ? 0 : num_classes - 1) +
                             "; check the label column and the last layer's units)");
}

// Raw class numbers must fit the Int32 target before any narrowing. A
// Float32 intermediate can change an ID or erase a fractional part.
template <typename Number>
inline int32_t WholeClassLabel(const char* batcher, const std::string& column, Number value) {
    if constexpr (std::is_floating_point_v<Number>) {
        if (std::isfinite(value) && std::trunc(value) == value &&
            static_cast<double>(value) >= (std::numeric_limits<int32_t>::min)() &&
            static_cast<double>(value) <= (std::numeric_limits<int32_t>::max)())
            return static_cast<int32_t>(value);
    } else if (std::in_range<int32_t>(value)) {
        return static_cast<int32_t>(value);
    }
    char text[64];
    const auto end = std::to_chars(text, text + sizeof(text), value);
    throw std::runtime_error(std::string(batcher) + ": label " + std::string(text, end.ptr) + " in column '" +
                             column + "' is not a class: a class label is a whole number in the Int32 range");
}

inline size_t OneHotElements(const char* batcher, size_t rows, size_t classes) {
    if (classes == 0 || rows > std::vector<float>().max_size() / classes)
        throw std::overflow_error(std::string(batcher) + ": one-hot targets exceed the tensor size limit");
    return rows * classes;
}

inline void CheckClassLabelInWidth(const char* batcher, int64_t label, size_t num_classes) {
    if (label < 0 || static_cast<uint64_t>(label) >= num_classes) ThrowClassLabelOutsideWidth(batcher, label, num_classes);
}

// A binary loss (BCE, BCE with Logits) reads one target per item, 0 or 1, so
// a dataset whose classes come from its structure (image or audio class
// folders, a labels file) must hold exactly two: with three, the third class
// would train as the target 2. One message for the compile (on the Data
// Input) and the run start (ItemRoleTransform); empty when there are two.
// `holder` names the data ("'Images'", "the audio dataset").
inline std::string BinaryLossClassCountRefusal(const std::string& holder, const std::vector<std::string>& class_names) {
    if (class_names.size() == 2) return {};
    std::string listed;
    for (size_t c = 0; c < class_names.size() && c < 6; ++c) listed += (c ? ", " : "") + class_names[c];
    if (class_names.size() > 6) listed += " ...";
    const std::string count = std::to_string(class_names.size());
    return holder + " holds " + count + " classes (" + listed + "), and a binary loss (BCE) takes 2: use Cross "
           "Entropy with " + count + " outputs, or keep two classes";
}

}  // namespace cyxwiz
