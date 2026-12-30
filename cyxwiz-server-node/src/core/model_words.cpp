#include "core/model_words.h"

#include "core/node_status.h"
#include "core/node_words.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>

namespace cyxwiz::servernode::core {

namespace pb = cyxwiz::daemon;

namespace {

// So many numbers are still written out as the model takes them
constexpr std::int64_t kWrittenOut = 32;

std::int64_t Numbers(const pb::ModelInput& input) {
    std::int64_t count = 1;
    for (const auto size : input.shape()) count *= size;
    return count;
}

nlohmann::json Nested(const pb::ModelInput& input, int from) {
    if (from == input.shape_size()) return input.example();
    return nlohmann::json(static_cast<std::size_t>(input.shape(from)), Nested(input, from + 1));
}

std::string Replaced(std::string text, char what, const char* by) {
    for (std::size_t at = 0; (at = text.find(what, at)) != std::string::npos; at += std::char_traits<char>::length(by)) {
        text.replace(at, 1, by);
    }
    return text;
}

}  // namespace

std::string FormatWords(const pb::ServedModel& model) {
    const auto& format = model.format();
    return format == "cyxmodel" ? "CyxWiz model" : format == "onnx" ? "ONNX model" : format == "gguf" ? "GGUF language model"
                                                                                                         : "TorchScript model";
}

std::string StateWords(const pb::ServedModel& model, std::int64_t now) {
    if (model.state() == pb::MODEL_STATE_ANSWERS) return "answers since " + ClockTime(model.since(), now);
    return model.state() == pb::MODEL_STATE_FAILED ? "could not be loaded" : "loads";
}

std::string MegabyteWords(std::uint64_t bytes) {
    constexpr std::uint64_t kMegabyte = 1024 * 1024;
    return Grouped(bytes == 0 ? 0 : std::max<std::uint64_t>(1, (bytes + kMegabyte / 2) / kMegabyte)) + " MB";
}

std::string MemoryWords(const pb::ServedModel& model) {
    return model.memory_bytes() > 0 ? "about " + MegabyteWords(model.memory_bytes()) : "-";
}

std::string RequestWords(const pb::ServedModel& model, std::int64_t now) {
    if (model.requests() == 0) return "none yet";
    const auto since = std::max<std::int64_t>(0, now - model.last_request());
    return Grouped(model.requests()) + ", the last one " +
           (since < 24 * 3600 ? Took(since) + " ago" : ClockTime(model.last_request(), now));
}

std::string TimeWords(const pb::ServedModel& model) {
    if (model.requests() == 0) return "-";
    const double ms = model.average_ms();
    if (ms < 0.1) return "less than 0.1 ms";
    char text[32];
    std::snprintf(text, sizeof(text), ms < 100 ? "%.1f ms" : ms < 10000 ? "%.0f ms" : "%.1f s", ms < 10000 ? ms : ms / 1000);
    return text;
}

std::string ExampleCommand(const pb::ServedModel& model, const std::string& address, bool windows) {
    if (model.state() != pb::MODEL_STATE_ANSWERS || model.inputs().empty()) return {};
    // One word of the shell, whatever is in it
    const auto word = [&](const std::string& text) { return "'" + Replaced(text, '\'', windows ? "''" : "'\\''") + "'"; };

    const std::string name = "{\"model\": " + nlohmann::json(model.name()).dump() + ", ";
    if (model.inputs(0).shape().empty()) {  // it reads a text
        const auto completions = address.substr(0, address.rfind('/')) + "/completions";
        const auto body = word(name + "\"prompt\": \"Once upon a time\", \"max_tokens\": 32}");
        return windows ? "Invoke-RestMethod " + completions + " -Method Post -ContentType 'application/json; charset=utf-8' -Body " + body
                       : "curl -s " + completions + " -H 'Content-Type: application/json' -d " + body;
    }

    // The body in pieces: a large input is not written out, the shell makes it
    struct Piece {
        std::string text;       // as it is
        std::int64_t times = 0;  // and then the number `value` so many times, with commas between
        int value = 0;
    };
    std::vector<Piece> pieces{{name}};
    const bool one = model.inputs_size() == 1;
    pieces.back().text += one ? "\"input\": " : "\"inputs\": {";
    for (int i = 0; i < model.inputs_size(); ++i) {
        const auto& input = model.inputs(i);
        if (!one) pieces.back().text += (i > 0 ? ", " : "") + nlohmann::json(input.name()).dump() + ": ";
        const auto numbers = Numbers(input);
        if (numbers <= kWrittenOut) {
            pieces.back().text += Nested(input, 0).dump();
            continue;
        }
        const std::string shape = nlohmann::json(std::vector<std::int64_t>(input.shape().begin(), input.shape().end())).dump();
        pieces.back().text += one ? "[" : "{\"values\": [";
        pieces.back().times = numbers;
        pieces.back().value = input.example();
        pieces.push_back({"], \"shape\": " + shape + (one ? "" : "}")});
    }
    pieces.back().text += one ? "}" : "}}";

    std::string body;
    const bool made = pieces.size() > 1;
    for (const auto& piece : pieces) {
        const auto value = std::to_string(piece.value);
        if (windows) {
            body += (body.empty() ? "" : " + ") + word(piece.text);
            if (piece.times > 0) body += " + '" + value + ",' * " + std::to_string(piece.times - 1) + " + '" + value + "'";
        } else {
            body += (made ? "printf %s " : "") + word(piece.text) + (made ? "; " : "");
            if (piece.times > 0) body += "yes " + value + " | head -n " + std::to_string(piece.times) + " | paste -sd , -; ";
        }
    }
    if (windows) {
        return "Invoke-RestMethod " + address + " -Method Post -ContentType 'application/json; charset=utf-8' -Body " +
               (made ? "(" + body + ")" : body);
    }
    const std::string ask = "curl -s " + address + " -H 'Content-Type: application/json' -d ";
    return made ? "{ " + body + "} | " + ask + "@-" : ask + body;
}

}  // namespace cyxwiz::servernode::core
