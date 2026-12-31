#include "inference/numeric_inference_input.h"
#include "inference/sequence_inference_input.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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
    auto parsed = cyxwiz::ParseNumericInferenceInput(json::array({1, 2.5, -3}));
    Check(parsed.shape == std::vector<size_t>({1, 3}), "1D input is a single row");
    Check(parsed.data == std::vector<float>({1, 2.5f, -3}), "1D values are preserved");
    parsed = cyxwiz::ParseNumericInferenceInput(json{{1, 2}, {3, 4}});
    Check(parsed.shape == std::vector<size_t>({2, 2}), "2D input preserves rows");
    Check(parsed.data == std::vector<float>({1, 2, 3, 4}), "2D input is row-major");
    const int64_t large_integer = (int64_t{1} << 60) + (int64_t{1} << 36) + 1;
    parsed = cyxwiz::ParseNumericInferenceInput(json::array({large_integer}));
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
        json{{{1, 2}, {3, 4}}, {{5, 6}}}, json{{{1, 2}, {3}}}, json::array({json{{1, 2}}, json{1, 2}}),
        json::array({json{1, 2}, json{{1}, {2}}}),
        json::array({std::numeric_limits<double>::infinity()}),
        json::array({std::numeric_limits<double>::quiet_NaN()}),
        json::array({std::numeric_limits<double>::max()})};
    for (size_t i = 0; i < invalid.size(); ++i) {
        Reject([&] { (void)cyxwiz::ParseNumericInferenceInput(invalid[i]); },
               "invalid numeric row case " + std::to_string(i));
    }
}

void TestFloat32Range() {
    const float smallest = (std::numeric_limits<float>::denorm_min)();
    const float largest = (std::numeric_limits<float>::max)();
    const auto parsed = cyxwiz::ParseNumericInferenceInput(
        json{{0.0, -0.0, smallest}, {-smallest, largest, -largest}});
    Check(parsed.shape == std::vector<size_t>({2, 3}) &&
              parsed.data == std::vector<float>({0, 0, smallest, -smallest, largest, -largest}) &&
              std::signbit(parsed.data[1]),
          "representable Float32 extremes and signed zeros keep their values and order");

    for (const double tiny : {1e-50, -1e-50}) {
        Reject([&] { (void)cyxwiz::ParseNumericInferenceInput(json{{0, 1}, {2, tiny}}); },
               "nonzero values that round to Float32 zero must not silently replace features");
    }
}

void TestSequenceRows() {
    using cyxwiz::ParseSequenceInferenceInput;
    const auto max_id = (std::numeric_limits<int64_t>::max)();
    const auto min_id = (std::numeric_limits<int64_t>::min)();
    const auto single = ParseSequenceInferenceInput(
        {{"word_ids", {min_id, max_id, "-9223372036854775808", "9223372036854775807", "+7", -0x1p63, 1.0}}});
    Check(single.batch == 1 && single.length == 7 &&
              single.word_ids == std::vector<int64_t>{min_id, max_id, min_id, max_id, 7, min_id, 1},
          "flat request preserves signed Int64 boundaries, integer text and whole floats");
    const auto batch = ParseSequenceInferenceInput(
        {{"word_ids", {{1, 2, 3}, {4, 5, 6}}}, {"pos_ids", {{2, 3, 4}, {5, 6, 7}}},
         {"attention_mask", {{1, 1, 0}, {1, 1, 1}}}, {"sequence_lengths", {0, 3}}});
    Check(batch.batch == 2 && batch.length == 3 && batch.word_ids == std::vector<int64_t>{1, 2, 3, 4, 5, 6} &&
              batch.pos_ids == std::vector<int64_t>{2, 3, 4, 5, 6, 7} &&
              batch.attention_mask == std::vector<int64_t>{1, 1, 0, 1, 1, 1} &&
              batch.sequence_lengths == std::vector<int64_t>{0, 3},
          "row-major words, POS and mask stay aligned and decode lengths include zero and full width");
    Check(ParseSequenceInferenceInput({{"word_ids", json::array({json::array({1})})}}).length == 1,
          "a one-token sequence is valid");

    const auto invalid = [](const char* field, const json& value) {
        json input = {{"word_ids", {{1, 2}, {3, 4}}}};
        input[field] = value;
        Reject([&] { (void)ParseSequenceInferenceInput(input); }, std::string("invalid ") + field + ": " + value.dump());
    };
    for (const json& value : std::vector<json>{
             nullptr, false, 1.1, -1.1, 0x1p63, std::nextafter(-0x1p63, -0x1p64),
             (std::numeric_limits<uint64_t>::max)(), std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::quiet_NaN(), "", "+", "-1x", "+-1", "1.5", " 2", "1 ",
             "9223372036854775808", "-9223372036854775809", std::string("1\0x", 3)}) {
        invalid("word_ids", json::array({value}));
    }
    for (const char* field : {"word_ids", "pos_ids", "attention_mask"}) {
        invalid(field, nullptr);
        invalid(field, json::array());
        invalid(field, json::array({json::array(), json::array({1, 0})}));
        invalid(field, {{1, 0}, {1}});
        invalid(field, json::array({1, json::array({1, 0})}));
        invalid(field, json::array({json::array({1, 0}), 0}));
    }
    invalid("pos_ids", {1, 2, 3, 4});
    invalid("attention_mask", {{1, 2}, {1, 0}});
    invalid("attention_mask", {{1, 1}, {-1, 0}});
    invalid("sequence_lengths", json::array());
    invalid("sequence_lengths", {1});
    invalid("sequence_lengths", {{1}, {2}});
    invalid("sequence_lengths", {-1, 2});
    invalid("sequence_lengths", {2, 3});
    invalid("sequence_lengths", {1.5, 2});
}

void TestShape() {
    auto parsed = cyxwiz::ParseNumericInferenceInput(json{{{1, 2}, {3, 4}, {5, 6}}});
    Check(parsed.shape == std::vector<size_t>({1, 3, 2}), "lists in lists keep their shape");
    Check(parsed.data == std::vector<float>({1, 2, 3, 4, 5, 6}), "and their order");
    const auto with = [](const json& input, const json& shape) {
        return cyxwiz::ParseNumericInferenceInput(input, "input", &shape);
    };
    parsed = with({{1, 2}, {3, 4}}, {2, 1, 2});
    Check(parsed.shape == std::vector<size_t>({2, 1, 2}), "the shape beside the input counts");
    Check(parsed.data == std::vector<float>({1, 2, 3, 4}), "nested values keep their order");
    parsed = with({1, 2, 3, 4}, {2, 2});
    Check(parsed.shape == std::vector<size_t>({2, 2}), "a flat list with a shape");

    const json input = {1, 2, 3, 4};
    const std::vector<json> invalid_shapes = {
        nullptr, "[2,2]", json::object(), json::array(),
        json::array({0, 4}), json::array({-1, 4}), json::array({2.0, 2}),
        json::array({true, 4}), json::array({"2", 2}), json::array({2, 3}),
        json::array({1, 3}), json::array({std::numeric_limits<uint64_t>::max(), 2}),
        json::array({std::numeric_limits<int64_t>::max(), 2}), json::array({1, 1, 1, 1, 1, 1, 1, 1, 4})};
    for (size_t i = 0; i < invalid_shapes.size(); ++i) {
        Reject([&] { (void)with(input, invalid_shapes[i]); }, "invalid shape case " + std::to_string(i));
    }

    // As deep as a shape can be, and no deeper: a request must not take the stack
    json nested = 2;
    for (int i = 0; i < 8; ++i) nested = json::array({std::move(nested)});
    Check(cyxwiz::ParseNumericInferenceInput(nested).shape == std::vector<size_t>(8, 1), "eight dimensions");
    for (int i = 0; i < 100; ++i) nested = json::array({std::move(nested)});
    Reject([&] { (void)cyxwiz::ParseNumericInferenceInput(nested); }, "more dimensions than a tensor has");
}
}  // namespace

int main() {
    try {
        TestRows();
        TestFloat32Range();
        TestShape();
        TestSequenceRows();
        std::cout << "Numeric inference input: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
