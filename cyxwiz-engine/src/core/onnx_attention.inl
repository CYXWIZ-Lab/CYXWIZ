// Included in OnnxWriter. Lengths come from the executable's compiled routes,
// never from guessing which tensor values represent padding.
using Route = std::pair<size_t, size_t>;  // module, reader slot
std::map<Route, size_t> length_routes;
std::map<size_t, std::string> length_inputs;

void Routes(const IExecutableModel& model) {
    for (const auto& route : model.SequenceLengthRoutes()) {
        if (route.made_by || !length_routes.emplace(Route{route.module_index, route.slot}, route.field).second)
            throw std::invalid_argument("ONNX cannot export computed or duplicate length routes");
    }
}

void LengthInput(size_t field, const std::string& name) {
    auto* input = graph->add_input();
    OnnxBatch(input, name.c_str(), {});
    input->mutable_type()->mutable_tensor_type()->set_elem_type(onnx::TensorProto::INT64);
    length_inputs.emplace(field, name);
}

std::string ReadLength(size_t module, size_t slot, const Value& source) {
    auto route = length_routes.find({module, slot});
    if (route == length_routes.end()) {
        if (source.padded_field) throw std::invalid_argument("Missing ONNX attention length route");
        return {};
    }
    auto field = length_inputs.find(route->second);
    if (field == length_inputs.end() || route->second != source.padded_field)
        throw std::invalid_argument("ONNX length route does not match the attention input");
    length_routes.erase(route);
    return field->second;
}

std::string Op(const char* op, std::initializer_list<std::string> args) {
    auto* node = make_node(op);
    for (const auto& arg : args) node->add_input(arg);
    return node->output(0);
}

// The batch symbol alone cannot prevent unintended broadcasting of one row
// over another input's batch. Reshape with the actual first input's batch.
std::string BatchSize(const std::string& x) {
    const auto shape = Op("Shape", {x});
    auto* first = make_node("Gather");
    first->add_input(shape);
    integers(first, {0});
    return first->output(0);
}

std::string MatchBatch(const std::string& batch, const std::string& x, const Shape& sample) {
    auto* target = make_node("Concat");
    target->add_input(batch);
    auto* dims = graph->add_initializer();
    dims->set_name(target->name() + "_sample");
    dims->set_data_type(onnx::TensorProto::INT64);
    dims->add_dims(ExportDimension(sample.size()));
    for (auto dim : sample) dims->add_int64_data(dim);
    target->add_input(dims->name());
    OnnxInt(target, "axis", 0);
    return Op("Reshape", {x, target->output(0)});
}

std::string MaskScores(const std::string& prefix, const std::string& logits, const std::string& query,
                       int64_t steps, const std::string& key_lengths, const std::string& value_lengths,
                       bool grouped, const MultiHeadAttentionOptions& options) {
    if (key_lengths.empty() && !options.causal) return logits;
    if (!key_lengths.empty() && steps > (std::numeric_limits<int32_t>::max)())
        throw std::invalid_argument(prefix + "padded sequence width exceeds the native Int32 length range");
    const auto scalar = [&](const char* name, int64_t value) {
        auto* init = graph->add_initializer();
        init->set_name(prefix + name);
        init->set_data_type(onnx::TensorProto::INT64);
        init->add_int64_data(value);
        return init->name();
    };
    const auto zero = scalar("zero", 0);
    const auto one = scalar("one", 1);
    const auto count = scalar("steps", steps);
    // Keep the serialized mask independent of sequence size. Broadcast
    // positions across heads instead of materializing a mask per head.
    const auto positions = Op("Range", {zero, count, one});
    std::string allowed;
    if (options.causal) {
        auto* column = make_node("Reshape");
        column->add_input(positions);
        integers(column, {steps, 1});
        allowed = Op("LessOrEqual", {positions, column->output(0)});
        if (options.sliding_window > 0 && options.sliding_window < steps) {
            const auto lower = Op("Sub", {column->output(0), scalar("window", options.sliding_window)});
            allowed = Op("And", {allowed, Op("Greater", {positions, lower})});
        }
    }
    if (!key_lengths.empty()) {
        if (options.sliding_window)
            throw std::invalid_argument("Sliding window attention does not consume padding lengths");
        const auto batch = BatchSize(query);
        const auto lengths = Op("Reshape", {key_lengths, batch});
        auto valid = Op("And", {Op("Greater", {lengths, zero}), Op("LessOrEqual", {lengths, count})});
        if (key_lengths != value_lengths) {
            const auto other = Op("Reshape", {value_lengths, batch});
            valid = Op("And", {valid, Op("Equal", {lengths, other})});
        }
        // The last valid key indexes [0,K). Map invalid or unequal lengths
        // to K so Gather fails instead of wrapping negatives or clipping them.
        const auto safe = Op("Where", {valid, lengths, one});
        const auto index = Op("Where", {valid, Op("Sub", {safe, one}), count});
        const auto last = Op("Gather", {positions, index});
        auto* limit = make_node("Reshape");
        limit->add_input(last);
        if (grouped) integers(limit, {0, 1, 1, 1, 1});
        else integers(limit, {0, 1, 1, 1});
        const auto real = Op("LessOrEqual", {positions, limit->output(0)});
        allowed = allowed.empty() ? real : Op("And", {allowed, real});
    }
    auto* absent = graph->add_initializer();
    absent->set_name(prefix + "excluded");
    absent->set_data_type(onnx::TensorProto::FLOAT);
    absent->add_float_data(-std::numeric_limits<float>::infinity());
    return Op("Where", {allowed, logits, absent->name()});
}

// Encode projections in the native [out, in] layout. Transpose the
// initializer in the graph, without allocating a second host weight.
template<class AttentionModule>
Value Attention(AttentionModule& module, size_t i, const Value& q, const Value& k, const Value& v) {
    if (opset < 13) throw std::invalid_argument("ONNX attention requires opset 13 or later");
    const std::string prefix = "layer" + std::to_string(i) + ".";
    MultiHeadAttentionOptions options;
    std::string key_lengths, value_lengths;
    if constexpr (std::is_same_v<AttentionModule, MultiHeadAttentionModule>) {
        options = module.Options();
        if (options.rope || options.alibi || options.qk_norm || options.logit_softcap != 0.0f)
            throw std::invalid_argument(prefix + "ONNX cannot represent RoPE, ALiBi, QK normalization or softcap here");
        // A causal reader can intentionally leave lengths for a later
        // bidirectional layer. Follow the compiled route for this module.
        if (!options.causal || length_routes.contains({i, 0}))
            key_lengths = value_lengths = ReadLength(i, 0, q);
    } else {
        key_lengths = ReadLength(i, CrossAttentionModule::kKeyLengthsSlot, k);
        value_lengths = ReadLength(i, CrossAttentionModule::kValueLengthsSlot, v);
        if (key_lengths.empty() != value_lengths.empty())
            throw std::invalid_argument(prefix + "Cross Attention requires both Key and Value lengths");
    }
    return ProjectAttention(prefix, q, k, v, options, key_lengths, value_lengths,
                            module.EmbedDim(), module.NumHeads(), module.Projections());
}

// The encoder owns an attention layer directly. Share the projection,
// scale and mask path with standalone attention, without constructing a module.
Value ProjectAttention(const std::string& prefix, const Value& q, const Value& k, const Value& v,
                       const MultiHeadAttentionOptions& options, const std::string& key_lengths,
                       const std::string& value_lengths, size_t embed_dim, size_t num_heads,
                       MultiHeadAttentionLayer::ProjectionViews projections) {
    const int64_t width = ExportDimension(embed_dim);
    const int64_t heads = ExportDimension(num_heads);
    if (!heads || !width || width % heads || q.shape.size() != 2 || k.shape.size() != 2 ||
        q.shape[1] != width || k.shape[1] != width || k.shape != v.shape)
        throw std::invalid_argument(prefix + "Attention needs Query [Q,E] and matching Key and Value [K,E]");
    const int64_t depth = width / heads;
    const int64_t kv = options.num_kv_heads ? options.num_kv_heads : heads;
    if (kv <= 0 || heads % kv) throw std::invalid_argument(prefix + "invalid attention head groups");
    const int64_t groups = heads / kv;
    const bool grouped = groups != 1;
    attention_dimensions::Elements({num_heads, static_cast<size_t>(q.shape[0]),
                                    static_cast<size_t>(k.shape[0])}, "ONNX attention scores");
    const auto project = [&](const std::string& x, const std::string& suffix,
                             MultiHeadAttentionLayer::Projection p, int64_t out) {
        const auto& dims = p.weight.Shape();
        if (dims.size() != 2 || dims[0] != static_cast<size_t>(out) || dims[1] != embed_dim)
            throw std::invalid_argument(prefix + "attention projection has the wrong shape");
        auto* transpose = make_node("Transpose");
        parameter(transpose, prefix + "W_" + suffix, p.weight);
        auto* mm = make_node("MatMul");
        mm->add_input(x);
        mm->add_input(transpose->output(0));
        if (!p.bias) return mm->output(0);
        if (p.bias->Shape().size() != 1 || p.bias->Shape()[0] != static_cast<size_t>(out))
            throw std::invalid_argument(prefix + "attention bias has the wrong width");
        auto* add = make_node("Add");
        add->add_input(mm->output(0));
        parameter(add, prefix + "b_" + suffix, *p.bias);
        return add->output(0);
    };
    const auto transpose = [&](const std::string& x, std::initializer_list<int64_t> axes) {
        auto* node = make_node("Transpose");
        node->add_input(x);
        auto* perm = node->add_attribute();
        perm->set_name("perm");
        perm->set_type(onnx::AttributeProto::INTS);
        for (auto axis : axes) perm->add_ints(axis);
        return node->output(0);
    };
    // [B,KV,G,T,D] broadcasts one K/V head per group without a Tile.
    // Preserve the four-dimensional fast path for ordinary MHA.
    const auto split = [&](const Value& x, const char* suffix, MultiHeadAttentionLayer::Projection p,
                           bool query, bool key) {
        auto projected = project(x.name, suffix, p, query ? width : kv * depth);
        auto* reshape = make_node("Reshape");
        reshape->add_input(projected);
        if (grouped) {
            integers(reshape, {0, x.shape[0], kv, query ? groups : 1, depth});
            if (key) return transpose(reshape->output(0), {0, 2, 3, 4, 1});
            return transpose(reshape->output(0), {0, 2, 3, 1, 4});
        }
        integers(reshape, {0, x.shape[0], heads, depth});
        if (key) return transpose(reshape->output(0), {0, 2, 3, 1});
        return transpose(reshape->output(0), {0, 2, 1, 3});
    };
    const auto queries = split(q, "q", projections.query, true, false);
    const auto keys = split(k, "k", projections.key, false, true);
    const auto values = split(v, "v", projections.value, false, false);
    auto* scores = make_node("MatMul");
    scores->add_input(queries);
    scores->add_input(keys);
    auto* scaled = make_node("Mul");
    scaled->add_input(scores->output(0));
    auto* scale = graph->add_initializer();
    scale->set_name(prefix + "scale");
    scale->set_data_type(onnx::TensorProto::FLOAT);
    scale->add_float_data(1.0f / std::sqrt(static_cast<float>(depth)));
    scaled->add_input(scale->name());
    const auto masked = MaskScores(prefix, scaled->output(0), q.name, k.shape[0], key_lengths,
                                   value_lengths, grouped, options);
    auto* weights = make_node("Softmax");
    weights->add_input(masked);
    OnnxInt(weights, "axis", -1);
    auto* mix = make_node("MatMul");
    mix->add_input(weights->output(0));
    mix->add_input(values);
    const auto merged = grouped ? transpose(mix->output(0), {0, 3, 1, 2, 4})
                                : transpose(mix->output(0), {0, 2, 1, 3});
    auto* reshape = make_node("Reshape");
    reshape->add_input(merged);
    integers(reshape, {0, q.shape[0], width});
    return {project(reshape->output(0), "o", projections.output, width), q.shape, false, q.padded_field};
}
