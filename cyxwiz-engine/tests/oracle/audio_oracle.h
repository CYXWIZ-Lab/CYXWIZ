#pragma once

// What the audio oracle tests share (test_oracle_audio_room, _kaldi, _measures,
// _activity): a fixture's numbers as device arrays, a case's error beside its
// tolerance, and refusals by name.
//
// Error = the largest |actual - expected| over a case divided by its largest
// |expected|; every case prints it beside its tolerance.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "oracle_test.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::test::audio_oracle {

using json = nlohmann::json;

inline int checks = 0;
inline int failures = 0;

inline void Expect(bool condition, const std::string& message) {
    ++checks;
    if (condition) return;
    ++failures;
    std::cout << std::flush;
    std::cerr << "FAIL: " << message << '\n';
}

inline std::vector<float> Floats(const json& j) { return j.get<std::vector<float>>(); }

// The fixture's row-major [d2, d1, d0] as (d0, d1, d2).
inline af::array Device(const json& numbers, dim_t d0, dim_t d1 = 1, dim_t d2 = 1) {
    const std::vector<float> v = Floats(numbers);
    if (static_cast<dim_t>(v.size()) != d0 * d1 * d2)
        throw std::runtime_error("the fixture holds " + std::to_string(v.size()) + " values where " +
                                 std::to_string(d0 * d1 * d2) + " are expected");
    return af::array(d0, d1, d2, v.data());
}

inline af::array Lengths(const std::vector<int>& lengths) {
    return af::array(static_cast<dim_t>(lengths.size()), lengths.data());
}

inline std::vector<float> Host(const af::array& a) {
    std::vector<float> out(static_cast<size_t>(a.elements()));
    if (!out.empty()) a.as(f32).host(out.data());
    return out;
}

inline double Worst(const std::vector<float>& actual, const std::vector<float>& expected) {
    if (actual.size() != expected.size()) return std::numeric_limits<double>::infinity();
    double scale = 0.0, worst = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i])) return std::numeric_limits<double>::infinity();
        scale = std::max(scale, std::fabs(static_cast<double>(expected[i])));
        worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    }
    return scale > 0.0 ? worst / scale : worst;
}

inline void Within(const std::string& name, double error, double tolerance) {
    std::printf("  %-52s error %.3e (tolerance %.1e)\n", name.c_str(), error, tolerance);
    Expect(error <= tolerance, name + ": error " + std::to_string(error));
}

// `actual` must have the shape of `expected` too.
inline void Compare(const std::string& name, const af::array& actual, const af::array& expected, double tolerance) {
    if (actual.dims() != expected.dims()) {
        std::cout << actual.dims() << " against " << expected.dims() << '\n';
        Expect(false, name + ": another shape than expected");
        return;
    }
    Within(name, Worst(Host(actual), Host(expected)), tolerance);
}

// Bit for bit: -0 is not 0, and a NaN is itself.
inline bool SameBits(const af::array& a, const af::array& b) {
    if (a.dims() != b.dims()) return false;
    const auto x = Host(a), y = Host(b);
    return x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) == 0;
}

// The call must throw std::invalid_argument whose message holds `says`.
inline void Refused(const std::string& what, const std::string& says, const std::function<af::array()>& call) {
    std::string message = "NOT refused";
    bool ok = false;
    try {
        call().eval();
    } catch (const std::invalid_argument& e) {
        message = e.what();
        ok = message.find(says) != std::string::npos;
    } catch (const af::exception&) {
        message = "a device error";
    }
    std::printf("  %-44s %s\n", what.c_str(), message.c_str());
    Expect(ok, what + " is not refused by name: " + message);
}

inline audio::AudioFeatureSpec SpecOf(const json& c) {
    audio::AudioFeatureSpec s;
    s.sample_rate = c.value("sample_rate", s.sample_rate);
    s.n_fft = c.value("n_fft", s.n_fft);
    s.win_length = c.value("win_length", 0);
    s.hop_length = c.value("hop_length", 0);
    s.window = c.value("window", std::string("hann")) == "hamming" ? audio::WindowType::Hamming : audio::WindowType::Hann;
    s.center = c.value("center", true);
    const std::string pad = c.value("pad_mode", std::string("reflect"));
    s.pad_mode = pad == "constant"    ? audio::PadMode::Constant
                 : pad == "replicate" ? audio::PadMode::Replicate
                                      : audio::PadMode::Reflect;
    s.power = c.value("power", 2.0f);
    return s;
}

// A main: the test's header and device, the fixture, `run`, the count.
inline int Main(const char* name, const char* path, const std::function<void(const json&)>& run) {
    if (!BeginOracleTest(name)) return 1;
    try {
        std::ifstream in(path);
        if (!in.good()) throw std::runtime_error(std::string("cannot open ") + path);
        const json fixture = json::parse(in);
        for (const auto& [library, version] : fixture.at("versions").items())
            std::cout << library << ' ' << version.get<std::string>() << "  ";
        std::cout << '\n';
        run(fixture);
    } catch (const std::exception& e) {
        std::cout << std::flush;
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    std::cout << name << ": " << checks << " checks, " << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}

}  // namespace cyxwiz::test::audio_oracle
