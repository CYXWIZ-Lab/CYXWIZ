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

#include <algorithm>
#include <type_traits>
#include <vector>

namespace cyxwiz {

// Evaluates the given arrays in place, together (one kernel where they share
// work). An evaluated array keeps its values; only its lazy form goes. All must
// have one shape and one type: ArrayFire throws otherwise (errors 203 and 204).
template <typename... Arrays>
inline void EvalArrays(const Arrays&... arrays) {
    static_assert(sizeof...(Arrays) > 0, "EvalArrays needs at least one array");
    static_assert((std::is_same_v<Arrays, af::array> && ...), "EvalArrays takes af::array values");
    af::array* list[] = {const_cast<af::array*>(&arrays)...};
    af::eval(static_cast<int>(sizeof...(Arrays)), list);
}

// The same for arrays known only at run time (one per weight tensor, say). All
// must have one shape and one type, as for EvalArrays; an empty list does nothing. Up to
// 16 arrays go into one launch: a kernel's inputs and outputs are its
// parameters, and a device caps their size (4352 bytes on NVIDIA OpenCL).
//
// Sixteen is no bound for every device. The cap counts the inputs of all the
// arrays of a launch, and Intel's integrated GPU under macOS takes 1024 bytes
// (CL_DEVICE_MAX_PARAMETER_SIZE; the CPU, as an OpenCL device there, 4096).
// Sixteen running means of three inputs each were refused there
// (CL_INVALID_KERNEL at clCreateKernel; fourteen passed), and training stopped
// at its second progress report (2026-12-30). Keep a list for arrays that share
// work and have few inputs each. Evaluate independent carried values one at a
// time (x.eval()), as TrainingHealthRecorder::OnStep does.
inline void EvalArrayList(const std::vector<af::array*>& arrays) {
    constexpr size_t kPerLaunch = 16;
    for (size_t first = 0; first < arrays.size(); first += kPerLaunch) {
        const size_t count = (std::min)(kPerLaunch, arrays.size() - first);
        af::eval(static_cast<int>(count), const_cast<af::array**>(arrays.data() + first));
    }
}

}  // namespace cyxwiz
