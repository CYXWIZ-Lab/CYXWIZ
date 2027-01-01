#pragma once

// A plan as a graph of the library underneath, and where every tensor of it
// lies in memory.
//
// The same operations, in the same order, are made for every part: only the
// count of tokens and the count of keys change. So one arrangement of memory,
// worked out for the largest part against a full cache, fits every smaller
// one, tensor by tensor, and nothing is arranged or taken again later.

#include "memory.h"
#include "plan.h"
#include "program.h"

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cyxwiz::text_runtime {

struct ContextDeleter {
    void operator()(ggml_context* context) const { ggml_free(context); }
};
using Context = std::unique_ptr<ggml_context, ContextDeleter>;

// The keys and values one attention holds, a row for each position.
struct Cache {
    ggml_tensor* keys = nullptr;    // {key width, positions}
    ggml_tensor* values = nullptr;  // {key width, positions}, or {positions, key width} when `turned`
    bool turned = false;            // for the way attention with distance slopes is computed
};

// The tensors that stay while parts come and go: the weights and the caches.
// Without memory they serve to work out sizes.
class Store {
public:
    Store(const Plan& plan, const Program& program, const Settings& settings, MemoryCount& count);

    uint64_t WeightsBytes() const { return weights_bytes_; }
    uint64_t CacheBytes() const { return cache_bytes_; }
    size_t DescriptionBytes() const { return description_.Bytes(); }

    // Takes the memory of both and points every tensor into it.
    void TakeMemory(MemoryCount& count);
    uint64_t HeldWeightsBytes() const { return weight_memory_.Bytes(); }
    uint64_t HeldCacheBytes() const { return cache_memory_.Bytes(); }

    ggml_tensor* Weight(int weight) const { return weight < 0 ? nullptr : weights_[static_cast<size_t>(weight)]; }
    // Of the plan's cache number; empty for a cache the scores do not need.
    const Cache& CacheOf(uint64_t cache) const { return caches_[static_cast<size_t>(cache)]; }
    size_t Tensors() const { return weights_.size() + 2 * caches_.size(); }

    // Makes the rows of positions `from` to `to` (not included) zeros in every cache.
    void ZeroRows(uint64_t from, uint64_t to);

private:
    Block description_;
    Context context_;
    std::vector<ggml_tensor*> weights_;
    std::vector<Cache> caches_;
    uint64_t weights_bytes_ = 0;
    uint64_t cache_bytes_ = 0;
    Block weight_memory_;
    Block cache_memory_;
};

// The numbers worked out for a part before it is computed. Null: the program does not read it.
struct GraphInputs {
    ggml_tensor* tokens = nullptr;     // {tokens}, whole numbers
    ggml_tensor* keep = nullptr;       // {1, tokens}: 0 for the token of zeros, else 1
    ggml_tensor* positions = nullptr;  // {tokens}, whole numbers
    std::vector<ggml_tensor*> sines;   // {width, tokens}
    std::vector<ggml_tensor*> cosines_of_turn;  // {head width, 1, tokens}
    std::vector<ggml_tensor*> sines_of_turn;
    std::vector<ggml_tensor*> masks;   // {keys, tokens or 1} of 16-bit floats, or {keys, tokens or 1, heads} of 32-bit ones
};

// A tensor's place in the memory a graph works in. A view has none of its own.
struct Place {
    size_t offset = 0;
    size_t bytes = 0;
};

// What a graph of the largest part needs.
struct Layout {
    size_t graph_size = 0;     // nodes a graph is made for
    size_t context_bytes = 0;  // to describe the graph's tensors
    size_t arena_bytes = 0;    // for their numbers
    size_t work_bytes = 0;     // for the threads
    std::vector<Place> places;  // by the order the tensors are made in
};

class Graph {
public:
    Graph(const Plan& plan, const Program& program, const Store& store);

    // Describes the graph of a part of `tokens` tokens that sees `keys`
    // positions, in `context` (emptied first). Takes no memory.
    void Build(ggml_context* context, size_t graph_size, int64_t tokens, int64_t keys);

    // Works out the memory a built graph needs, computed by `threads`.
    Layout LayOut(ggml_context* context, size_t graph_size, int threads) const;

    // Points a built graph's tensors into `arena`. False when the graph is not
    // the one the layout was made for, or is larger: then nothing may be computed.
    bool Bind(ggml_context* context, const Layout& layout, char* arena) const;

    // Points the writes into the caches at the rows from position `at` on.
    void WriteAt(uint64_t at) const;

    ggml_cgraph* Nodes() const { return graph_; }
    const GraphInputs& Inputs() const { return inputs_; }
    const ggml_tensor* Scores() const { return scores_; }

private:
    // A copy into a cache: both tensors look at the rows it writes.
    struct Write {
        ggml_tensor* rows;
        ggml_tensor* copy;
        const ggml_tensor* cache;
        size_t bytes_of_position;  // from one position to the next
    };

    ggml_tensor* Read(int value, bool all) const;
    ggml_tensor* LastRow(ggml_tensor* rows) const;
    ggml_tensor* LastTurn(ggml_tensor* turns) const;
    ggml_tensor* Map(ggml_tensor* x, int weight, int bias) const;
    ggml_tensor* Activate(ggml_tensor* x, Activation activation, float alpha) const;
    ggml_tensor* Turn(ggml_tensor* x, ggml_tensor* cosines, ggml_tensor* sines, uint64_t rotary_width) const;
    ggml_tensor* MakeValue(const Step& step, const Op& op);
    ggml_tensor* Attend(const Step& step, const Op& op);
    void MakeInputs();
    void WriteRows(ggml_tensor* rows, ggml_tensor* cache, bool turned);

    const Plan& plan_;
    const Program& program_;
    const Store& store_;
    ggml_context* context_ = nullptr;
    ggml_cgraph* graph_ = nullptr;
    int64_t tokens_ = 0;
    int64_t keys_ = 0;
    GraphInputs inputs_;
    std::vector<ggml_tensor*> values_;  // by the plan's value number
    std::vector<bool> all_;             // the value has a row for every token
    std::vector<Write> writes_;
    ggml_tensor* scores_ = nullptr;
};

// The bytes to describe `tensors` tensors and a graph of `graph_size` nodes.
size_t ContextBytes(size_t tensors, size_t graph_size);

// A context that describes tensors in `memory` and never holds their numbers.
Context DescribeIn(const Block& memory);

}  // namespace cyxwiz::text_runtime
