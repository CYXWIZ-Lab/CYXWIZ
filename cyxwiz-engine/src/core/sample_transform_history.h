#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <utility>

namespace cyxwiz::backward_history {
struct TransformStep {
    std::string name, before, after;
    std::vector<std::string> decisions;
};
// Filled by the producer before the queue publishes the batch.
struct BatchReceipt {
    std::vector<int64_t> rows;
    std::vector<TransformStep> steps;
    template<class Describe>
    void Add(std::string name, std::string before, std::string after, Describe describe) {
        if (steps.size()>=32) return;
        TransformStep step{std::move(name),std::move(before),std::move(after),{}};
        for (size_t i=0;i<rows.size() && i<128;++i) step.decisions.push_back(describe(i).substr(0,512));
        steps.push_back(std::move(step));
    }
    void Table(size_t width, const std::string& path, bool normalized, bool scaled) {
        const auto shape=std::to_string(width)+" features";
        Add("Read table", "Reader row", shape,[&](size_t i) {
            return path+"   Row "+std::to_string(rows[i]);
        });
        if (normalized) Add("Normalize",shape,shape,[&](size_t) {
            return path+"   Training statistics";
        });
        if (scaled) Add("Target scaling","Source targets","Scaled targets",[](size_t) {
            return std::string("Applied fitted offsets and scales");
        });
    }
    void Tokens(const std::vector<int32_t>& counts, size_t width) {
        Add("Token padding","Prepared tokens",std::to_string(width)+" positions",[&](size_t i) {
            const auto n=static_cast<size_t>(counts.at(i));
            return std::to_string(n)+" real tokens   "+std::to_string(width-n)+" pads   Runtime length "+
                std::to_string(n ? n : 1);
        });
    }
};
} // namespace cyxwiz::backward_history
