#include "graph.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <utility>

namespace cyxwiz::text_runtime {

namespace {

constexpr float kEluAlphaOfSelu = 1.6732632423543772f;
constexpr float kScaleOfSelu = 1.0507009873554805f;
// 0.5 * (1 + tanh(u)) is sigmoid(2u), and 2u = x * (kTwoRoot + kTwoRoot * 0.044715 * x^2)
constexpr double kTwoRoot = 1.5957691216057308;  // 2 * sqrt(2 / pi)
constexpr float kGeluLinear = static_cast<float>(kTwoRoot);
constexpr float kGeluCubic = static_cast<float>(kTwoRoot * 0.044715);

int64_t Signed(uint64_t count) { return static_cast<int64_t>(count); }

// Written before a graph is computed; every other tensor of its own is computed.
bool IsInput(const ggml_tensor* tensor) { return tensor->op == GGML_OP_NONE && tensor->view_src == nullptr; }

// Whose numbers a tensor looks at: itself, or the one it is a view of.
const ggml_tensor* Root(const ggml_tensor* tensor) { return tensor->view_src != nullptr ? tensor->view_src : tensor; }

bool SameLayout(const ggml_tensor* a, const ggml_tensor* b) {
    return a->type == b->type && std::equal(std::begin(a->ne), std::end(a->ne), std::begin(b->ne)) &&
           std::equal(std::begin(a->nb), std::end(a->nb), std::begin(b->nb));
}

// Operations that may write their result over a source of the same layout:
// each number of the result needs only the source's number at its place, or
// its row once read.
//
// The library does not always compute node by node: a norm of GGML_OP_RMS_NORM
// and the GGML_OP_MUL right after it that alone reads it become one operation
// (ggml_cpu_try_fuse_ops() in ggml-cpu.c, unless the environment variable
// GGML_CPU_DISABLE_FUSION is 1 when the first runtime is made). The product is then worked
// out from what the norm reads, although by the arrangement here that was given
// back at the norm. It is still there, because the product never takes a place
// of its own: nobody else reads the norm, so it goes over the norm's result,
// or over the other factor. Both had their place while what the norm reads was
// kept, so they lie beside it, or exactly over it: then each row is read
// before it is written, one row by one thread. So GGML_OP_MUL must stay in this
// list for both sources, and GGML_OP_RMS_NORM must write over nothing but its
// own source. The tests compute the scores both ways.
bool WritesOver(const ggml_tensor* node, int source) {
    switch (node->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL: return source == 0 || source == 1;
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_UNARY:
        case GGML_OP_RMS_NORM:
        case GGML_OP_SOFT_MAX: return source == 0;
        default: return false;
    }
}

// Memory handed out and given back in the order a graph is computed, to find
// out how much is needed at the worst moment.
class Arena {
public:
    size_t Take(size_t bytes) {
        // The smallest free piece that is large enough
        const auto fits = by_size_.lower_bound({bytes, 0});
        if (fits != by_size_.end()) {
            const auto [size, offset] = *fits;
            by_size_.erase(fits);
            by_offset_.erase(offset);
            if (size > bytes) Keep(offset + bytes, size - bytes);
            return offset;
        }
        // Else more at the end, together with a free piece that reaches it
        size_t offset = end_;
        if (!by_offset_.empty()) {
            const auto last = std::prev(by_offset_.end());
            if (last->first + last->second == end_) {
                offset = last->first;
                by_size_.erase({last->second, last->first});
                by_offset_.erase(last);
            }
        }
        end_ = offset + bytes;
        return offset;
    }

    void Give(size_t offset, size_t bytes) {
        if (bytes == 0) return;
        auto after = by_offset_.lower_bound(offset);
        if (after != by_offset_.end() && offset + bytes == after->first) {
            bytes += after->second;
            by_size_.erase({after->second, after->first});
            after = by_offset_.erase(after);
        }
        if (after != by_offset_.begin()) {
            const auto before = std::prev(after);
            if (before->first + before->second == offset) {
                offset = before->first;
                bytes += before->second;
                by_size_.erase({before->second, before->first});
                by_offset_.erase(before);
            }
        }
        Keep(offset, bytes);
    }

    size_t Bytes() const { return end_; }

private:
    void Keep(size_t offset, size_t bytes) {
        by_offset_.emplace(offset, bytes);
        by_size_.emplace(bytes, offset);
    }

    std::map<size_t, size_t> by_offset_;
    std::set<std::pair<size_t, size_t>> by_size_;
    size_t end_ = 0;
};

}  // namespace

size_t ContextBytes(size_t tensors, size_t graph_size) {
    return Aligned(tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false));
}

Context DescribeIn(const Block& memory) {
    ggml_init_params params = {};
    params.mem_size = memory.Bytes();
    params.mem_buffer = memory.Data();
    params.no_alloc = true;
    return Context(ggml_init(params));
}

Store::Store(const Plan& plan, const Program& program, const Settings& settings, MemoryCount& count)
    : caches_(static_cast<size_t>(plan.caches)) {
    // One more than there are: a plan always has a weight, and room to spare costs a few hundred bytes
    description_.Take(Aligned((plan.weights.size() + 2 * caches_.size() + 1) * ggml_tensor_overhead()), "the list of weights", count);
    context_ = DescribeIn(description_);
    weights_.reserve(plan.weights.size());
    // CheckCounts() has added up the same sizes, and refused what does not fit
    for (const text_runtime::Weight& weight : plan.weights) {
        // A [rows, columns] weight whose columns change fastest is {columns, rows} here
        ggml_tensor* tensor = weight.shape.size() == 2
                                  ? ggml_new_tensor_2d(context_.get(), GGML_TYPE_F32, Signed(weight.shape[1]), Signed(weight.shape[0]))
                                  : ggml_new_tensor_1d(context_.get(), GGML_TYPE_F32, Signed(weight.shape[0]));
        weights_.push_back(tensor);
        weights_bytes_ += Aligned(ggml_nbytes(tensor), settings.rules.alignment);
    }
    for (const Step& step : program.steps) {
        const Op& op = plan.ops[step.op];
        if (op.kind != Op::Kind::Attention) continue;
        const int64_t width = Signed(op.attention.kv_heads * op.attention.head_width);
        const int64_t positions = Signed(settings.CacheRows());
        Cache& cache = caches_[static_cast<size_t>(op.attention.cache)];
        // Read as it is there; where it has to be copied anyway, it is turned on the way
        cache.turned = !op.attention.distance_slopes.empty() && !settings.rules.whole_tables;
        cache.keys = ggml_new_tensor_2d(context_.get(), GGML_TYPE_F32, width, positions);
        cache.values = cache.turned ? ggml_new_tensor_2d(context_.get(), GGML_TYPE_F32, positions, width)
                                    : ggml_new_tensor_2d(context_.get(), GGML_TYPE_F32, width, positions);
        cache_bytes_ += Aligned(ggml_nbytes(cache.keys), settings.rules.alignment) + Aligned(ggml_nbytes(cache.values), settings.rules.alignment);
    }
}

std::vector<ggml_tensor*> Store::CacheTables() const {
    std::vector<ggml_tensor*> tables;
    for (const Cache& cache : caches_)
        if (cache.keys != nullptr) tables.insert(tables.end(), {cache.keys, cache.values});
    return tables;
}

Graph::Graph(const Plan& plan, const Program& program, const Store& store, const GraphRules& rules)
    : plan_(plan),
      program_(program),
      store_(store),
      rules_(rules),
      values_(plan.ops.size(), nullptr),
      all_(plan.ops.size(), false),
      nodes_after_(program.steps.size(), 0) {
    inputs_.sines.assign(program.sine_widths.size(), nullptr);
    inputs_.cosines_of_turn.assign(program.rotaries.size(), nullptr);
    inputs_.sines_of_turn.assign(program.rotaries.size(), nullptr);
    inputs_.masks.assign(program.masks.size(), nullptr);
    writes_.reserve(2 * static_cast<size_t>(plan.caches));
    for (const Step& step : program.steps) all_[step.op] = step.all;
}

void Graph::Build(ggml_context* context, size_t graph_size, int64_t tokens, int64_t keys, size_t steps) {
    ggml_reset(context);
    context_ = context;
    tokens_ = tokens;
    keys_ = keys;
    writes_.clear();
    graph_ = ggml_new_graph_custom(context, graph_size, false);
    MakeInputs();
    for (size_t i = 0; i < (std::min)(steps, program_.steps.size()); ++i) {
        const Step& step = program_.steps[i];
        ggml_tensor* value = MakeValue(step, plan_.ops[step.op]);
        values_[step.op] = value;
        // After every value: the library walks from a value back to what is
        // already in the graph by calling itself, and must not have far to go
        ggml_build_forward_expand(graph_, value);
        nodes_after_[i] = ggml_graph_n_nodes(graph_);
    }
    scores_ = nullptr;
    if (steps < program_.steps.size()) return;
    scores_ = Read(plan_.scores, false);
    ggml_build_forward_expand(graph_, const_cast<ggml_tensor*>(scores_));
}

size_t Graph::OpOf(int node) const {
    const auto step = std::upper_bound(nodes_after_.begin(), nodes_after_.end(), node);
    // Behind the last one is the look at the scores
    return step == nodes_after_.end() ? static_cast<size_t>(plan_.scores) : program_.steps[static_cast<size_t>(step - nodes_after_.begin())].op;
}

void Graph::MakeInputs() {
    inputs_.tokens = ggml_new_tensor_1d(context_, GGML_TYPE_I32, tokens_);
    inputs_.keep = plan_.ops[0].zero_row >= 0 ? ggml_new_tensor_2d(context_, GGML_TYPE_F32, 1, tokens_) : nullptr;
    inputs_.positions = program_.reads_positions ? ggml_new_tensor_1d(context_, GGML_TYPE_I32, tokens_) : nullptr;
    if (rules_.whole_tables) {
        // Not copied out of the others when the graph is computed: the library's Vulkan part copies whole numbers as
        // if they were floats, and the small ones are such small floats that a card may make them 0
        inputs_.last_token = ggml_new_tensor_1d(context_, GGML_TYPE_I32, 1);
        inputs_.last_position = program_.reads_positions ? ggml_new_tensor_1d(context_, GGML_TYPE_I32, 1) : nullptr;
    }
    for (size_t i = 0; i < program_.sine_widths.size(); ++i)
        inputs_.sines[i] = ggml_new_tensor_2d(context_, GGML_TYPE_F32, Signed(program_.sine_widths[i]), tokens_);
    for (size_t i = 0; i < program_.rotaries.size(); ++i) {
        const int64_t head_width = Signed(program_.rotaries[i].head_width);
        inputs_.cosines_of_turn[i] = ggml_new_tensor_3d(context_, GGML_TYPE_F32, head_width, 1, tokens_);
        inputs_.sines_of_turn[i] = ggml_new_tensor_3d(context_, GGML_TYPE_F32, head_width, 1, tokens_);
    }
    for (size_t i = 0; i < program_.masks.size(); ++i) {
        const MaskInput& mask = program_.masks[i];
        const int64_t rows = mask.all ? tokens_ : 1;
        inputs_.masks[i] = mask.slopes.empty()
                               ? ggml_new_tensor_2d(context_, GGML_TYPE_F16, keys_, rows)
                               : ggml_new_tensor_3d(context_, GGML_TYPE_F32, keys_, rows, Signed(mask.slopes.size()));
    }
}

ggml_tensor* Graph::Read(int value, bool all) const {
    ggml_tensor* tensor = values_[static_cast<size_t>(value)];
    return all_[static_cast<size_t>(value)] && !all ? Whole(LastRow(tensor)) : tensor;
}

// A look into a table, for an operation that may want a table of its own: see GraphRules::whole_tables.
ggml_tensor* Graph::Whole(ggml_tensor* view) const { return rules_.whole_tables ? ggml_cont(context_, view) : view; }

ggml_tensor* Graph::LastRow(ggml_tensor* rows) const {
    return ggml_view_2d(context_, rows, rows->ne[0], 1, rows->nb[1], static_cast<size_t>(rows->ne[1] - 1) * rows->nb[1]);
}

// The last of a row of whole numbers, `own` when it was made as an input.
ggml_tensor* Graph::LastOf(ggml_tensor* numbers, ggml_tensor* own) const {
    return own != nullptr ? own : ggml_view_1d(context_, numbers, 1, static_cast<size_t>(numbers->ne[0] - 1) * sizeof(int32_t));
}

ggml_tensor* Graph::LastTurn(ggml_tensor* turns) const {
    return ggml_view_3d(context_, turns, turns->ne[0], 1, 1, turns->nb[1], turns->nb[2],
                        static_cast<size_t>(turns->ne[2] - 1) * turns->nb[2]);
}

ggml_tensor* Graph::Map(ggml_tensor* x, int weight, int bias) const {
    ggml_tensor* out = ggml_mul_mat(context_, Weight(weight), x);
    return bias == kNoWeight ? out : ggml_add(context_, out, Weight(bias));
}

ggml_tensor* Graph::MakeValue(const Step& step, const Op& op) {
    ggml_context* const context = context_;
    switch (op.kind) {
        case Op::Kind::Tokens: {
            ggml_tensor* const which = step.all ? inputs_.tokens : LastOf(inputs_.tokens, inputs_.last_token);
            ggml_tensor* const rows = ggml_get_rows(context, Weight(op.weight), which);
            if (inputs_.keep == nullptr) return rows;
            // The table's own row is left as it is: another operation may read it
            return ggml_mul(context, rows, step.all ? inputs_.keep : LastRow(inputs_.keep));
        }
        case Op::Kind::AddPositionRows: {
            ggml_tensor* const which = step.all ? inputs_.positions : LastOf(inputs_.positions, inputs_.last_position);
            return ggml_add(context, Read(op.a, step.all), ggml_get_rows(context, Weight(op.weight), which));
        }
        case Op::Kind::AddSinePositions: {
            ggml_tensor* const sines = inputs_.sines[static_cast<size_t>(step.sine)];
            return ggml_add(context, Read(op.a, step.all), step.all ? sines : LastRow(sines));
        }
        case Op::Kind::AddRow: {
            ggml_tensor* const table = Weight(op.weight);
            return ggml_add(context, Read(op.a, step.all), ggml_view_1d(context, table, table->ne[0], static_cast<size_t>(op.rows) * table->nb[1]));
        }
        case Op::Kind::Norm: {
            ggml_tensor* const x = Read(op.a, step.all);
            ggml_tensor* out = nullptr;
            if (op.centered && !rules_.mean_first)
                out = ggml_norm(context, x, op.eps);
            else
                out = ggml_rms_norm(context, op.centered ? ggml_sub(context, x, ggml_mean(context, x)) : x, op.eps);
            if (op.weight != kNoWeight) out = ggml_mul(context, out, Weight(op.weight));
            return op.bias != kNoWeight ? ggml_add(context, out, Weight(op.bias)) : out;
        }
        case Op::Kind::Linear: return Map(Read(op.a, step.all), op.weight, op.bias);
        case Op::Kind::Activation: return Activate(Read(op.a, step.all), op.activation, op.alpha);
        case Op::Kind::Add: return ggml_add(context, Read(op.a, step.all), Read(op.b, step.all));
        case Op::Kind::Multiply: return ggml_mul(context, Read(op.a, step.all), Read(op.b, step.all));
        case Op::Kind::Attention: return Attend(step, op);
    }
    throw Refused(OpName(step.op) + " is of a kind this module does not know");
}

ggml_tensor* Graph::Activate(ggml_tensor* x, Activation activation, float alpha) const {
    ggml_context* const context = context_;
    // The library's elu is the one with alpha 1: below 0 its result is below 0, above it is x
    const auto elu = [&](float below) { return ggml_leaky_relu(context, ggml_elu(context, x), below, false); };
    switch (activation) {
        case Activation::Relu: return ggml_relu(context, x);
        case Activation::Sigmoid: return ggml_sigmoid(context, x);
        case Activation::Tanh: return ggml_tanh(context, x);
        case Activation::LeakyRelu: return ggml_leaky_relu(context, x, alpha, false);
        case Activation::Elu: return elu(alpha);
        case Activation::GeluTanh: {
            // The library's own gelu reads a table of 16-bit floats on the processor
            ggml_tensor* const factor = ggml_scale_bias(context, ggml_sqr(context, x), kGeluCubic, kGeluLinear);
            return ggml_mul(context, ggml_sigmoid(context, ggml_mul(context, factor, x)), x);
        }
        case Activation::Gelu: return ggml_gelu_erf(context, x);
        case Activation::Silu: return ggml_silu(context, x);
        case Activation::Mish: return ggml_mul(context, ggml_tanh(context, ggml_softplus(context, x)), x);
        case Activation::HardSwish: return ggml_hardswish(context, x);
        case Activation::Selu: return ggml_scale(context, elu(kEluAlphaOfSelu), kScaleOfSelu);
        case Activation::SquaredRelu: return ggml_sqr(context, ggml_relu(context, x));
        case Activation::HardSigmoid: return ggml_hardsigmoid(context, x);
        // The library's clamp writes over what it reads, so it is given a value of its own
        case Activation::Relu6: return ggml_clamp(context, ggml_relu(context, x), 0.0f, 6.0f);
    }
    throw Refused("an activation this module does not know");
}

// x {head width, heads, tokens}: x * cos + (its two halves changed over) * sin.
// The library's own rotary operation is not used: it multiplies up its angles
// in 32 bits, which drifts over the head's width, and for an odd head width
// that is only partly turned it writes past the row.
ggml_tensor* Graph::Turn(ggml_tensor* x, ggml_tensor* cosines, ggml_tensor* sines, uint64_t rotary_width) const {
    const int64_t half = Signed(rotary_width / 2);
    const auto part = [&](int64_t from, int64_t count) {
        return ggml_view_3d(context_, x, count, x->ne[1], x->ne[2], x->nb[1], x->nb[2], static_cast<size_t>(from) * x->nb[0]);
    };
    ggml_tensor* changed = ggml_concat(context_, part(half, half), part(0, half), 0);
    // Numbers that are not turned have a sine of 0
    const int64_t rest = x->ne[0] - 2 * half;
    if (rest > 0) changed = ggml_concat(context_, changed, part(2 * half, rest), 0);
    return ggml_add(context_, ggml_mul(context_, x, cosines), ggml_mul(context_, changed, sines));
}

// `rows` {key width, tokens} go into the cache's rows of these positions.
void Graph::WriteRows(ggml_tensor* rows, ggml_tensor* cache, bool turned) {
    ggml_tensor* into = nullptr;
    if (turned) {
        into = ggml_view_2d(context_, cache, rows->ne[1], rows->ne[0], cache->nb[1], 0);
        rows = ggml_transpose(context_, rows);
    } else {
        into = ggml_view_2d(context_, cache, rows->ne[0], rows->ne[1], cache->nb[1], 0);
    }
    ggml_tensor* const copy = ggml_cpy(context_, rows, into);
    ggml_build_forward_expand(graph_, copy);
    writes_.push_back({into, copy, cache, turned ? cache->nb[0] : cache->nb[1]});
}

ggml_tensor* Graph::Attend(const Step& step, const Op& op) {
    ggml_context* const context = context_;
    const Attention& attention = op.attention;
    const Cache& cache = store_.Caches()[static_cast<size_t>(attention.cache)];
    const int64_t head = Signed(attention.head_width);
    const int64_t heads = Signed(attention.heads);
    const int64_t kv_heads = Signed(attention.kv_heads);
    const int64_t width = Signed(op.width);
    const int64_t queries = step.all ? tokens_ : 1;

    // 1. The linear maps. Keys and values of every token go into the cache; only the scores that are asked for need a query
    ggml_tensor* const x = Read(op.a, true);
    ggml_tensor* q = Map(Read(op.a, step.all), attention.q_weight, attention.q_bias);
    ggml_tensor* k = Map(x, attention.k_weight, attention.k_bias);
    ggml_tensor* const v = Map(x, attention.v_weight, attention.v_bias);
    q = ggml_reshape_3d(context, q, head, heads, queries);
    k = ggml_reshape_3d(context, k, head, kv_heads, tokens_);

    // 2. The gains
    if (attention.q_gain != kNoWeight) {
        q = ggml_mul(context, ggml_rms_norm(context, q, attention.gain_eps), Weight(attention.q_gain));
        k = ggml_mul(context, ggml_rms_norm(context, k, attention.gain_eps), Weight(attention.k_gain));
    }

    // 3. The rotary turn
    if (step.rotary >= 0) {
        ggml_tensor* const cosines = inputs_.cosines_of_turn[static_cast<size_t>(step.rotary)];
        ggml_tensor* const sines = inputs_.sines_of_turn[static_cast<size_t>(step.rotary)];
        q = Turn(q, step.all ? cosines : LastTurn(cosines), step.all ? sines : LastTurn(sines), attention.rotary_width);
        k = Turn(k, cosines, sines, attention.rotary_width);
    }

    WriteRows(ggml_reshape_2d(context, k, head * kv_heads, tokens_), cache.keys, false);
    WriteRows(v, cache.values, cache.turned);

    // Each head's vectors one below the other, without moving a number. (The
    // library's permute holds strides in 32 bits, too few for a large cache.)
    ggml_tensor* const held_k = ggml_view_3d(context, cache.keys, head, keys_, kv_heads, cache.keys->nb[1],
                                             static_cast<size_t>(head) * sizeof(float), 0);
    ggml_tensor* const q_by_head = ggml_view_3d(context, q, head, queries, heads, q->nb[2], q->nb[1], 0);
    ggml_tensor* const mask = inputs_.masks[static_cast<size_t>(step.mask)];

    // 4 to 8. The library's attention does the scores, the scale, the soft cap,
    // the mask and the softmax in the plan's order, and gives query head h the
    // key head h / (heads / kv_heads)
    ggml_tensor* sums = nullptr;  // {head width, heads, queries}
    const auto values_by_head = [&] {
        return ggml_view_3d(context, cache.values, head, keys_, kv_heads, cache.values->nb[1], static_cast<size_t>(head) * sizeof(float), 0);
    };
    if (InOnePiece(attention, rules_)) {
        sums = ggml_flash_attn_ext(context, q_by_head, held_k, values_by_head(), mask, attention.scale, 0.0f, attention.soft_cap);
    } else {
        ggml_tensor* scores = ggml_mul_mat(context, Whole(held_k), ggml_cont(context, q_by_head));  // {keys, queries, heads}
        float scale = attention.scale;
        if (attention.soft_cap > 0.0f) {
            scores = ggml_tanh(context, ggml_scale(context, scores, attention.scale / attention.soft_cap));
            scale = attention.soft_cap;
        }
        ggml_tensor* const shares = ggml_soft_max_ext(context, scores, mask, scale, 0.0f);
        ggml_tensor* const held_v = cache.turned ? ggml_view_3d(context, cache.values, keys_, head, kv_heads, cache.values->nb[1],
                                                                cache.values->nb[1] * static_cast<size_t>(head), 0)
                                                 : Whole(ggml_transpose(context, values_by_head()));
        ggml_tensor* const by_head = ggml_mul_mat(context, held_v, shares);  // {head width, queries, heads}
        sums = ggml_cont(context, ggml_view_3d(context, by_head, head, heads, queries, by_head->nb[2], by_head->nb[1], 0));
    }
    return Map(ggml_reshape_2d(context, sums, width, queries), attention.out_weight, attention.out_bias);
}

Layout Graph::LayOut(ggml_context* context, size_t graph_size) const {
    std::vector<const ggml_tensor*> tensors;  // in the order they were made: their addresses rise
    for (const ggml_tensor* tensor = ggml_get_first_tensor(context); tensor != nullptr;
         tensor = ggml_get_next_tensor(context, const_cast<ggml_tensor*>(tensor)))
        tensors.push_back(tensor);
    constexpr size_t kOutside = static_cast<size_t>(-1);  // a weight or a cache
    const auto place_of = [&](const ggml_tensor* tensor) {
        const auto found = std::lower_bound(tensors.begin(), tensors.end(), tensor);
        return found != tensors.end() && *found == tensor ? static_cast<size_t>(found - tensors.begin()) : kOutside;
    };

    Layout layout;
    layout.places.assign(tensors.size(), {});
    const int nodes = ggml_graph_n_nodes(graph_);

    // The last node that looks at each tensor's numbers, through itself or through a view
    constexpr int kNever = -1;
    constexpr int kAlways = 0x7fffffff;
    std::vector<int> last_read(tensors.size(), kNever);
    for (int i = 0; i < nodes; ++i) {
        const ggml_tensor* const node = ggml_graph_node(graph_, i);
        const size_t own = place_of(Root(node));
        if (own != kOutside) last_read[own] = i;
        for (const ggml_tensor* const source : node->src) {
            if (source == nullptr) continue;
            const size_t read = place_of(Root(source));
            if (read != kOutside) last_read[read] = i;
        }
    }
    last_read[place_of(Root(scores_))] = kAlways;

    // Inputs are written before the first node and kept to the end, in a piece of their own
    for (size_t i = 0; i < tensors.size(); ++i)
        if (IsInput(tensors[i])) {
            layout.input_bytes += Aligned(ggml_nbytes(tensors[i]), rules_.alignment);
            last_read[i] = kAlways;
        }

    Arena arena;
    std::vector<size_t> read_here;
    for (int i = 0; i < nodes; ++i) {
        const ggml_tensor* const node = ggml_graph_node(graph_, i);
        const size_t own = place_of(node);
        size_t written_over = kOutside;
        if (node->view_src == nullptr) {
            Place& place = layout.places[own];
            place.bytes = Aligned(ggml_nbytes(node), rules_.alignment);
            for (int source = 0; source < 2 && written_over == kOutside; ++source) {
                const ggml_tensor* const over = node->src[source];
                if (over == nullptr || !WritesOver(node, source) || !SameLayout(node, over)) continue;
                const size_t root = place_of(Root(over));
                // Nobody else may still need the numbers, the source must be all of them, and the other
                // source must not look at them too: another part of them could be written over before it is read
                if (root == kOutside || last_read[root] != i || layout.places[root].bytes != place.bytes || over->view_offs != 0) continue;
                const ggml_tensor* const other = node->src[1 - source];
                if (other != nullptr && place_of(Root(other)) == root) continue;
                written_over = root;
            }
            place.offset = written_over != kOutside ? layout.places[written_over].offset : arena.Take(place.bytes);
        }
        // Give back what no later node reads
        read_here.clear();
        for (const ggml_tensor* const source : node->src)
            if (source != nullptr) read_here.push_back(place_of(Root(source)));
        read_here.push_back(place_of(Root(node)));
        std::sort(read_here.begin(), read_here.end());
        read_here.erase(std::unique(read_here.begin(), read_here.end()), read_here.end());
        for (const size_t root : read_here)
            if (root != kOutside && root != written_over && last_read[root] == i)
                arena.Give(layout.places[root].offset, layout.places[root].bytes);
    }

    layout.arena_bytes = arena.Bytes();
    // Leaves are the inputs, the weights and the caches
    layout.graph_size = (std::min)(graph_size, (std::max)(static_cast<size_t>(nodes), tensors.size() + store_.Tensors()) + 1);
    layout.context_bytes = ContextBytes(tensors.size(), layout.graph_size);
    return layout;
}

bool Graph::Bind(ggml_context* context, const Layout& layout, const Ground& ground) {
    size_t made = 0;
    input_bytes_ = 0;
    for (ggml_tensor* tensor = ggml_get_first_tensor(context); tensor != nullptr; tensor = ggml_get_next_tensor(context, tensor), ++made) {
        if (made >= layout.places.size()) return false;
        // What a view looks at was made before it, or lies in the store
        if (tensor->view_src != nullptr) {
            tensor->data = static_cast<char*>(tensor->view_src->data) + tensor->view_offs;
            tensor->buffer = tensor->view_src->buffer;
            continue;
        }
        if (IsInput(tensor)) {
            const size_t bytes = Aligned(ggml_nbytes(tensor), rules_.alignment);
            if (bytes > layout.input_bytes - input_bytes_) return false;
            tensor->data = ground.inputs + input_bytes_;
            tensor->buffer = ground.input_buffer;
            input_bytes_ += bytes;
            continue;
        }
        const Place& place = layout.places[made];
        if (ggml_nbytes(tensor) > place.bytes || place.offset > layout.arena_bytes || place.bytes > layout.arena_bytes - place.offset)
            return false;
        tensor->data = ground.others + place.offset;
        tensor->buffer = ground.other_buffer;
    }
    return made == layout.places.size() || scores_ == nullptr;
}

void Graph::WriteAt(uint64_t at) const {
    for (const Write& write : writes_) {
        const size_t offset = static_cast<size_t>(at) * write.bytes_of_position;
        for (ggml_tensor* tensor : {write.rows, write.copy}) {
            tensor->view_offs = offset;
            tensor->data = static_cast<char*>(write.cache->data) + offset;
        }
    }
}

}  // namespace cyxwiz::text_runtime
