#pragma once

#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cyxwiz {

// Canvas settings are serialized as text and consumed as Float32. Both
// Properties and the compiler must check the value after that conversion.
inline std::optional<float> ParseOptimizerParameter(std::string_view key, const std::string& text,
                                                    std::string& error) {
    error.clear();
    if (key == "ns_steps") {
        int iterations = 0;
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, iterations);
        if (parsed.ec == std::errc{} && parsed.ptr == end && iterations >= 1 && iterations <= 10)
            return static_cast<float>(iterations);
        error = "ns_steps must be an integer from 1 to 10";
        return std::nullopt;
    }
    float value = 0.0f;
    size_t used = 0;
    try {
        value = std::stof(text, &used);
    } catch (const std::invalid_argument&) {
        used = 0;
    } catch (const std::out_of_range&) {
        used = 0;
    }

    if (used == 0 || used != text.size() || !std::isfinite(value)) {
        error = "must be a finite Float32 value";
    } else if (key == "learning_rate" || key == "lr" || key == "epsilon" ||
               key == "eps2" || key == "clip_threshold" || key == "trust_coefficient" ||
               key == "min_step" || key == "max_step" || key == "power" || key == "decay_rate") {
        if (value <= 0.0f) error = "must be positive in Float32";
    } else if (key == "eta_plus") {
        if (value <= 1.0f) error = "must exceed 1 in Float32";
    } else if (key == "eta_minus") {
        if (value <= 0.0f || value >= 1.0f) error = "must be in (0, 1) in Float32";
    } else if (key == "weight_decay" || key == "grad_clip_norm" || key == "lambd" || key == "t0") {
        if (value < 0.0f) error = "must be nonnegative in Float32";
    } else if (key == "min_lr_ratio") {
        if (value < 0.0f || value > 1.0f) error = "must be in [0, 1] in Float32";
    } else if (key == "beta1" || key == "beta2" || key == "alpha" ||
               key == "rho" || key == "momentum" || key == "warmup_ratio") {
        if (value < 0.0f || value >= 1.0f) error = "must be in [0, 1) in Float32";
    } else {
        error = "has no numeric optimizer rule";
    }
    if (error.empty()) return value;
    error = std::string(key) + " " + error;
    return std::nullopt;
}

inline bool AdamWDecayOverflows(float rate, float decay) {
    return static_cast<double>(rate) * decay > (std::numeric_limits<float>::max)();
}

}  // namespace cyxwiz
