#pragma once
#include "sequence_lengths.h"

namespace cyxwiz {
// A fixed evaluation can observe the device-side lengths actually consumed
// by a module, after windowing. No ownership remains on the training model.
class CYXWIZ_API LengthObservation {
public:
    LengthObservation();
    ~LengthObservation();
    LengthObservation(const LengthObservation&) = delete;
    LengthObservation& operator=(const LengthObservation&) = delete;
    static const Tensor* For(const WindowedSequenceLengthReader* reader);
private:
    friend class WindowedSequenceLengthReader;
    LengthObservation* prior_;
    const WindowedSequenceLengthReader* reader_ = nullptr;
    std::shared_ptr<const SequenceLengths> lengths_;
};

// Constructing a private copy whose weights will all be restored must
// leave the default ArrayFire random stream untouched.
class CYXWIZ_API ParameterRestoreScope {
public:
    ParameterRestoreScope();
    ~ParameterRestoreScope();
    ParameterRestoreScope(const ParameterRestoreScope&) = delete;
    ParameterRestoreScope& operator=(const ParameterRestoreScope&) = delete;
    static bool Active();
};
} // namespace cyxwiz
