// Included in OnnxWriter. BuildNodeEdges supplies native input pin order,
// including link order within the optional, variadic Input 3+ pin.
template <class Get>
Value Merge(const CompiledGraphNode& node, const std::vector<CompiledGraphEdge>& incoming, const Get& get) {
    const bool concat = node.type == gui::NodeType::Concatenate;
    const bool bmm = node.type == gui::NodeType::TensorBatchMatMul;
    const bool average = node.type == gui::NodeType::Average;
    if (!concat && !bmm && !IsBroadcastingMerge(node.type))
        throw std::invalid_argument("Unsupported ONNX graph operation at " + node.name);
    const auto& pins = node.input_pin_ids;
    if (node.output_pin_ids.size() != 1 || pins.size() < 2 || incoming.size() < 2 ||
        (bmm && (pins.size() != 2 || incoming.size() != 2)))
        throw std::invalid_argument("Invalid ONNX merge connections at " + node.name);
    size_t edge = 0;
    std::set<int> declared;
    for (int pin : pins) {
        const auto& optional = node.optional_input_pin_ids;
        const bool variadic = !bmm && pins.size() == 3 && pin == pins[2] &&
                              std::find(optional.begin(), optional.end(), pin) != optional.end();
        if (pin < 0 || !declared.insert(pin).second)
            throw std::invalid_argument("Invalid ONNX merge pin at " + node.name);
        if (variadic) {
            while (edge < incoming.size() && incoming[edge].to_pin_id == pin) ++edge;
        } else if (edge >= incoming.size() || incoming[edge++].to_pin_id != pin) {
            throw std::invalid_argument("Missing or duplicate ONNX merge input at " + node.name);
        }
    }
    if (edge != incoming.size())
        throw std::invalid_argument("Unexpected ONNX merge input at " + node.name);

    const Value& first = get(incoming.front());
    if (!Width(first.shape)) throw std::invalid_argument("Missing ONNX shape at " + node.name);
    if (bmm) {
        const Value& second = get(incoming[1]);
        if (first.shape.size() != 2 || second.shape.size() != 2 || first.shape[1] != second.shape[0])
            throw std::invalid_argument("ONNX Batch MatMul needs [B,M,K] and [B,K,N] at " + node.name);
        // RHS row lengths describe K, which is contracted even when M == K.
        if (second.padded_field)
            throw std::invalid_argument("ONNX Batch MatMul cannot preserve padded right-hand rows at " + node.name);
        Shape shape{first.shape[0], second.shape[1]};
        Width(shape);
        auto* op = make_node("MatMul");
        op->add_input(first.name);
        op->add_input(second.name);
        return {op->output(0), std::move(shape)};
    }
    if (concat) {
        const int rank = 1 + static_cast<int>(first.shape.size());
        const int dim = spatial::ParseIntParam(node.parameters, "dim", 1);
        const int axis = dim < 0 ? dim + rank : dim;
        if (axis <= 0 || axis >= rank)
            throw std::invalid_argument("ONNX Concatenate must operate on a sample axis at " + node.name);
        const size_t join = static_cast<size_t>(axis - 1);
        Shape shape = first.shape;
        shape[join] = 0;
        bool probabilities = axis != rank - 1;
        auto* op = make_node("Concat");
        OnnxInt(op, "axis", axis);
        for (const auto& input : incoming) {
            const Value& value = get(input);
            if (value.shape.size() != shape.size())
                throw std::invalid_argument("ONNX Concatenate input ranks differ at " + node.name);
            for (size_t d = 0; d < shape.size(); ++d)
                if (d != join && value.shape[d] != shape[d])
                    throw std::invalid_argument("ONNX Concatenate dimensions differ outside dim at " + node.name);
            if (value.shape[join] <= 0 || value.shape[join] > (std::numeric_limits<int64_t>::max)() - shape[join])
                throw std::overflow_error("Invalid ONNX Concatenate size at " + node.name);
            shape[join] += value.shape[join];
            probabilities = probabilities && value.probabilities;
            op->add_input(value.name);
        }
        Width(shape);
        return {op->output(0), std::move(shape), probabilities};
    }

    // Keep the native left fold and Float32 reciprocal. ONNX Mean and Sum
    // would obscure this rounding order and allow mixed-rank broadcasting.
    std::vector<size_t> shape(first.shape.begin(), first.shape.end());
    bool probabilities = average && first.probabilities;
    std::string current = first.name;
    for (size_t i = 1; i < incoming.size(); ++i) {
        const Value& next = get(incoming[i]);
        Width(next.shape);
        auto merged = MergeBroadcastShape(shape, std::vector<size_t>(next.shape.begin(), next.shape.end()));
        if (!merged) throw std::invalid_argument("ONNX merge needs broadcastable inputs of one rank at " + node.name);
        shape = std::move(*merged);
        probabilities = probabilities && next.probabilities && first.shape.back() == next.shape.back();
        auto* op = make_node(node.type == gui::NodeType::Multiply ? "Mul" : "Add");
        op->add_input(current);
        op->add_input(next.name);
        current = op->output(0);
    }
    if (average) {
        auto* mul = make_node("Mul");
        auto* scale = graph->add_initializer();
        scale->set_name(mul->name() + "_reciprocal");
        scale->set_data_type(onnx::TensorProto::FLOAT);
        scale->add_float_data(1.0f / static_cast<float>(incoming.size()));
        mul->add_input(current);
        mul->add_input(scale->name());
        current = mul->output(0);
    }
    Shape result_shape(shape.begin(), shape.end());
    Width(result_shape);
    return {std::move(current), std::move(result_shape), probabilities};
}
