#pragma once
#include <arrow/api.h>
#include <optional>
#include <vector>

namespace cyxwiz {
// Retain only counts alongside the actual first token buffer. Arrow slices share
// its identity and offset. Copies, gathers and disk round trips lose the counts
// safely. No extra column can become a feature or change the persisted schema.
class TokenOriginBuffer final : public arrow::Buffer {
public:
    TokenOriginBuffer(const std::shared_ptr<arrow::Buffer>& values,std::vector<uint32_t> counts,size_t width)
        : arrow::Buffer(values,0,values->size()), counts_(std::move(counts)), width_(width) {}

    static std::optional<uint32_t> Original(const arrow::ChunkedArray& tokens,int64_t row,size_t width) {
        if (row<0 || row>=tokens.length()) return {};
        for (const auto& chunk:tokens.chunks()) {
            if (row>=chunk->length()) { row-=chunk->length(); continue; }
            const auto& buffers=chunk->data()->buffers;
            if (buffers.size()<2) return {};
            auto* seen=dynamic_cast<const TokenOriginBuffer*>(buffers[1].get());
            const auto at=static_cast<size_t>(row+chunk->offset());
            if (seen && seen->width_==width && at<seen->counts_.size()) return seen->counts_[at];
            return {};
        }
        return {};
    }
private:
    std::vector<uint32_t> counts_;
    size_t width_;
};
} // namespace cyxwiz
