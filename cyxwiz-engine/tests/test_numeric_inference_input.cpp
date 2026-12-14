#include "inference/numeric_inference_input.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using json = nlohmann::json;
int checks = 0;

void Check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

template <class Function>
void Reject(Function&& function, const std::string& message) {
    bool rejected = false;
    try { function(); } catch (const std::invalid_argument&) { rejected = true; }
    Check(rejected, message);
}

void TestRows() {
    auto parsed = cyxwiz::ParseNumericInferenceRows(json::array({1, 2.5, -3}));
    Check(parsed.shape == std::vector<size_t>({1, 3}), "1D input is a single row");
    Check(parsed.data == std::vector<float>({1, 2.5f, -3}), "1D values are preserved");
    parsed = cyxwiz::ParseNumericInferenceRows(json{{1, 2}, {3, 4}});
    Check(parsed.shape == std::vector<size_t>({2, 2}), "2D input preserves rows");
    Check(parsed.data == std::vector<float>({1, 2, 3, 4}), "2D input is row-major");
    const int64_t large_integer = (int64_t{1} << 60) + (int64_t{1} << 36) + 1;
    parsed = cyxwiz::ParseNumericInferenceRows(json::array({large_integer}));
    Check(parsed.data.front() == static_cast<float>(large_integer),
          "large integer conversion preserves direct Float32 rounding");

    const std::vector<json> invalid = {
        nullptr, 1, "text", json::object(), json::array(),
        json::array({json::array()}),
        json::array({json::array(), json::array({1, 2})}),
        json::array({json::array({1, 2}), json::array()}),
        json{{1, 2}, {3}}, json::array({1, json::array({2})}),
        json::array({json::array({1}), 2}), json::array({true}),
        json::array({"2"}), json::array({nullptr}),
        json::array({json::array({json::array({1})})}),
        json::array({std::numeric_limits<double>::infinity()}),
        json::array({std::numeric_limits<double>::quiet_NaN()}),
        json::array({std::numeric_limits<double>::max()})};
    for (size_t i = 0; i < invalid.size(); ++i) {
        Reject([&] { (void)cyxwiz::ParseNumericInferenceRows(invalid[i]); },
               "invalid numeric row case " + std::to_string(i));
    }
}

void TestLegacyShape() {
    auto parsed = cyxwiz::ParseLegacyNumericInferenceInput({{"input", {{1, 2}, {3, 4}}}});
    Check(parsed.shape == std::vector<size_t>({1, 4}), "legacy default remains flattened");
    parsed = cyxwiz::ParseLegacyNumericInferenceInput(
        {{"input", {{1, 2}, {3, 4}}}, {"shape", {2, 1, 2}}});
    Check(parsed.shape == std::vector<size_t>({2, 1, 2}), "explicit valid shape is preserved");
    Check(parsed.data == std::vector<float>({1, 2, 3, 4}), "legacy nested values are preserved");

    const json input = {1, 2, 3, 4};
    const std::vector<json> invalid_shapes = {
        nullptr, "[2,2]", json::object(), json::array(),
        json::array({0, 4}), json::array({-1, 4}), json::array({2.0, 2}),
        json::array({true, 4}), json::array({"2", 2}), json::array({2, 3}),
        json::array({1, 3}), json::array({std::numeric_limits<uint64_t>::max(), 2}),
        json::array({std::numeric_limits<int64_t>::max(), 2})};
    for (size_t i = 0; i < invalid_shapes.size(); ++i) {
        Reject([&] {
            (void)cyxwiz::ParseLegacyNumericInferenceInput({{"input", input}, {"shape", invalid_shapes[i]}});
        }, "invalid shape case " + std::to_string(i));
    }
    Reject([] { (void)cyxwiz::ParseLegacyNumericInferenceInput(json::object()); }, "missing input");
    Reject([] { (void)cyxwiz::ParseLegacyNumericInferenceInput({{"input", {1, "ignored"}}}); },
           "nonnumeric leaves must not disappear");
    Reject([] { (void)cyxwiz::ParseLegacyNumericInferenceInput({{"input", json::array()}}); },
           "empty input");
    Reject([] {
        (void)cyxwiz::ParseLegacyNumericInferenceInput({{"input", json::array({json::array(), 1})}});
    }, "empty nested arrays");

    json nested = json::array({2});
    for (int i = 0; i < 128; ++i) nested = json::array({std::move(nested)});
    parsed = cyxwiz::ParseLegacyNumericInferenceInput({{"input", nested}});
    Check(parsed.data == std::vector<float>({2}) && parsed.shape == std::vector<size_t>({1, 1}),
          "nested ingress is flattened without recursive parsing");
}
}  // namespace

int main() {
    try {
        TestRows();
        TestLegacyShape();
        std::cout << "Numeric inference input: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
