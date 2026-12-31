#pragma once

#include "../core/model_input_normalization.h"
#include "../core/table_input_contract.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cyxwiz {

// The loaded contract is immutable for the lifetime of a request. A pair
// shares one order. Empty order means no permutation or scratch row.
class TableInferenceInput {
public:
    TableInferenceInput() = default;
    TableInferenceInput(const nlohmann::json& body, const TableInputContract* contract,
                        const std::string& problem) {
        const auto mode = body.find("input_mode");
        const auto names = body.find("feature_names");
        if (mode == body.end() || *mode == "model_ready") {
            if (names != body.end())
                throw std::invalid_argument("feature_names requires input_mode raw");
            return;
        }
        if (*mode != "raw") throw std::invalid_argument("input_mode must be model_ready or raw");
        if (!contract)
            throw std::invalid_argument(problem.empty() ? "This model has no saved raw table input contract" : problem);
        if (body.contains("shape"))
            throw std::invalid_argument("Use a row or a batch of rows without a shape override for raw input");
        table_ = contract;
        const auto& trained = table_->feature_names;
        if (trained.empty()) {
            if (names != body.end())
                throw std::invalid_argument("The model has no saved feature_names. Supply raw rows in training order");
            return;
        }
        if (names == body.end() || !names->is_array() || names->size() != trained.size())
            throw std::invalid_argument("Raw input requires one feature_names entry per trained column");
        const auto& given = names->get_ref<const nlohmann::json::array_t&>();
        if (std::equal(given.begin(), given.end(), trained.begin(),
                       [](const auto& value, const std::string& name) { return value == name; })) return;

        std::unordered_map<std::string_view, size_t> positions;
        positions.reserve(given.size());
        for (size_t i = 0; i < given.size(); ++i) {
            if (!given[i].is_string() ||
                !positions.emplace(given[i].get_ref<const std::string&>(), i).second)
                throw std::invalid_argument("feature_names must contain unique column names");
        }
        order_.reserve(trained.size());
        for (const auto& name : trained) {
            const auto found = positions.find(name);
            if (found == positions.end())
                throw std::invalid_argument("feature_names is missing trained column '" + name + "'");
            order_.push_back(found->second);
        }
    }

    bool Raw() const { return table_ != nullptr; }

    // Numeric parsers supply a unique, host-resident Float32 tensor.
    void Align(Tensor& rows) const {
        if (!table_) return;
        const auto& shape = rows.Shape();
        if (shape.size() != 2 || !shape[0] || shape[1] != table_->width)
            throw std::invalid_argument("Raw input needs rows with " + std::to_string(table_->width) + " features");
        if (order_.empty()) return;
        std::vector<float> scratch(table_->width);
        auto* row = rows.MutableData<float>();
        for (size_t r = 0; r < shape[0]; ++r, row += table_->width) {
            for (size_t c = 0; c < order_.size(); ++c) scratch[c] = row[order_[c]];
            std::copy(scratch.begin(), scratch.end(), row);
        }
    }

    // Run in the model's device context. A backend failure here is a
    // computation error, separate from client-side input validation.
    void Normalize(Tensor& rows) const {
        if (table_ && table_->preprocessing.has_normalization)
            rows = NormalizeModelInput(rows, table_->preprocessing, {table_->width}, table_->feature_names);
    }

private:
    const TableInputContract* table_ = nullptr;
    std::vector<size_t> order_;
};

}  // namespace cyxwiz
