#pragma once

// Evaluating several ArrayFire arrays at once. Use EvalArrays instead of
// af::eval with two or more arrays (scripts/checks/check_carried_state_eval.py
// fails on such a call).
//
// af::eval(a, b, ...) evaluates a and b themselves only when every argument is
// a non-const af::array and there are at most six. Otherwise (one const array,
// a temporary, seven arrays) ArrayFire 3.10's variadic overload takes the
// arrays by value: it evaluates copies and leaves a and b lazy expressions, so
// whatever reads them later computes them again. BatchNorm's running statistics
// updated that way stayed an expression over every training batch so far:
// validation passes got slower epoch after epoch (CPU, 2026-12-06), and a
// kernel built from such an expression can pass a GPU's parameter limit (the
// NVIDIA OpenCL stop with "Kernel parameter size larger than 4352 bytes").

#include <arrayfire.h>

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace cyxwiz {

// A layer count or a batch size must not turn into a kernel argument count.
// Keep runtime lists independent by default. Opt in to a single launch
// only for small outputs sharing a bounded expression (e.g. pitch states).
enum class ArrayEvalMode { Independent, SharedInputs };

namespace detail {

inline void EvalInPlace(af::array* const* arrays, std::size_t count, ArrayEvalMode mode) {
    if (!count) return;
    // Output count alone cannot tell us the bytes in a lazy graph. This
    // guard keeps groups small. Callers must also bound input depth.
    constexpr std::size_t max_shared_outputs = 8;
    if (mode == ArrayEvalMode::SharedInputs && count <= max_shared_outputs) {
        af::eval(static_cast<int>(count), const_cast<af::array**>(arrays));
        return;
    }
    // Preserve the joint evaluation contract across the entire group.
    // Reject a mismatched tail before evaluating any earlier expression.
    const auto dims = arrays[0]->dims();
    const auto type = arrays[0]->type();
    for (std::size_t i = 1; i < count; ++i) {
        if (arrays[i]->dims() != dims)
            throw af::exception("Evaluation requires matching shapes", __FILE__, __LINE__, AF_ERR_SIZE);
        if (arrays[i]->type() != type)
            throw af::exception("Evaluation requires matching types", __FILE__, __LINE__, AF_ERR_TYPE);
    }
    for (std::size_t i = 0; i < count; ++i) arrays[i]->eval();
}

}  // namespace detail

// Evaluate the original arrays, including const handles. All outputs must
// have the same shape and type. Small fixed groups can share a kernel.
template <typename... Arrays>
inline void EvalArrays(const Arrays&... arrays) {
    static_assert(sizeof...(Arrays) > 0, "EvalArrays needs at least one array");
    static_assert((std::is_same_v<Arrays, af::array> && ...), "EvalArrays takes af::array values");
    af::array* list[] = {const_cast<af::array*>(&arrays)...};
    detail::EvalInPlace(list, sizeof...(Arrays), ArrayEvalMode::SharedInputs);
}

inline void EvalArrayList(const std::vector<af::array*>& arrays,
                          ArrayEvalMode mode = ArrayEvalMode::Independent) {
    for (const auto* array : arrays) {
        if (!array) throw std::invalid_argument("EvalArrayList received a null array");
    }
    detail::EvalInPlace(arrays.data(), arrays.size(), mode);
}

}  // namespace cyxwiz
