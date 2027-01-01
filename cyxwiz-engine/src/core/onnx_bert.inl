// Part of OnnxWriter. Fixed sample dimensions, dynamic batch. The encoder
// uses its live parameters and the model's compiled length routes.
// Match SequenceLengthsFromTokenIds. Count only the prefix preceding
// the first pad, with a minimum of one even for a fully padded row.
// Cumulative counts avoid a [steps, steps] mask or a second graph input.
void TokenLengths(const std::string& ids, int32_t pad_id) {
    if (opset < 13) throw std::invalid_argument("ONNX token lengths require opset 13 or later");
    auto* pad = graph->add_initializer();
    pad->set_name("token_pad_id");
    pad->set_data_type(onnx::TensorProto::INT32);
    pad->add_int32_data(pad_id);
    const auto scalar = [&](const char* name, int64_t value) {
        auto* item = graph->add_initializer();
        item->set_name(name);
        item->set_data_type(onnx::TensorProto::INT64);
        item->add_int64_data(value);
        return item->name();
    };
    const auto zero = scalar("prefix_zero", 0);
    const auto one = scalar("prefix_one", 1);
    const auto as_integer = [&](const std::string& value) {
        auto* cast = make_node("Cast");
        cast->add_input(value);
        OnnxInt(cast, "to", onnx::TensorProto::INT64);
        return cast->output(0);
    };
    const auto pads = as_integer(Op("Equal", {ids, pad->name()}));
    const auto previous = Op("CumSum", {pads, one});
    const auto prefix = as_integer(Op("Equal", {previous, zero}));
    auto* sum = make_node("ReduceSum");
    sum->add_input(prefix);
    integers(sum, {1});
    OnnxInt(sum, "keepdims", 0);
    length_inputs.emplace(0, Op("Max", {sum->output(0), one}));
}

Value TokenEmbedding(const std::string& prefix, EmbeddingModule& module, Value input) {
    if (opset < 13 || input.shape.size() != 1 || input.shape[0] > (std::numeric_limits<int32_t>::max)())
        throw std::invalid_argument(prefix + "Embedding needs opset 13+ and a fixed Int32 token sequence [steps]");
    if (module.MaxNorm() != 0.0f)
        throw std::invalid_argument(prefix + "ONNX cannot preserve Embedding max_norm weight updates");
    const auto& layer = module.GetLayer();
    const auto& weight = layer.GetWeight();
    if (weight.Shape() != std::vector<size_t>{module.NumEmbeddings(), module.EmbeddingDim()})
        throw std::invalid_argument(prefix + "Embedding weight must be [vocabulary, features]");
    input.shape.push_back(ExportDimension(module.EmbeddingDim()));
    Width(input.shape);

    // EmbeddingModule validates ids before calling the lookup layer.
    // Gather rejects high ids but wraps negatives, so send negative ids
    // to the first out-of-range row. Padding is valid and always zero.
    const auto index = [&](const char* suffix, int32_t id) {
        auto* scalar = graph->add_initializer();
        scalar->set_name(prefix + suffix);
        scalar->set_data_type(onnx::TensorProto::INT32);
        scalar->add_int32_data(id);
        return scalar->name();
    };
    const auto zero = index("zero", 0);
    const auto end = index("vocabulary", layer.GetNumEmbeddings());
    const auto checked = Op("Where", {Op("Less", {input.name, zero}), end, input.name});
    auto* gather = make_node("Gather");
    parameter(gather, prefix + "weight", weight);
    gather->add_input(checked);
    if (layer.GetPaddingIdx() < 0) {
        input.name = gather->output(0);
        return input;
    }
    const auto pad = index("padding", layer.GetPaddingIdx());
    const auto padded = Op("Equal", {input.name, pad});
    auto* mask = make_node("Unsqueeze");
    mask->add_input(padded);
    integers(mask, {-1});
    auto* missing = graph->add_initializer();
    missing->set_name(prefix + "missing");
    missing->set_data_type(onnx::TensorProto::FLOAT);
    missing->add_float_data(0.0f);
    input.name = Op("Where", {mask->output(0), missing->name(), gather->output(0)});
    return input;
}

Value Positions(const std::string& prefix, const PositionalEncodingModule& module, Value input) {
    if (input.shape.size() != 2 || static_cast<size_t>(input.shape[0]) > module.MaxSequenceLength() ||
        static_cast<size_t>(input.shape[1]) != module.ModelWidth())
        throw std::invalid_argument(prefix + "PositionalEncoding needs [steps, d_model] within max_sequence_length");
    const auto elements = Width(input.shape);
    const auto limit = static_cast<size_t>((std::numeric_limits<int>::max)());
    if (elements > (limit - position_bytes - result.total_tensor_bytes) / sizeof(float))
        throw std::overflow_error(prefix + "position table exceeds the ONNX size limit");
    position_bytes += static_cast<size_t>(elements) * sizeof(float);
    auto* positions = graph->add_initializer();
    positions->set_name(prefix + "positions");
    positions->set_data_type(onnx::TensorProto::FLOAT);
    for (auto dim : input.shape) positions->add_dims(dim);
    if (write_weights) {
        // One [steps, width] constant broadcasts across all rows. Match
        // ForwardAt's paired frequencies, including an unpaired final sine.
        auto* data = positions->mutable_float_data();
        data->Resize(static_cast<int>(elements), 0.0f);
        const size_t width = module.ModelWidth();
        for (size_t j = 0; j < width; j += 2) {
            const double divisor = std::pow(10000.0, static_cast<double>(j) / static_cast<double>(width));
            for (size_t pos = 0; pos < static_cast<size_t>(input.shape[0]); ++pos) {
                const double angle = static_cast<double>(pos) / divisor;
                const auto offset = static_cast<int>(pos * width + j);
                data->Set(offset, static_cast<float>(std::sin(angle)));
                if (j + 1 < width) data->Set(offset + 1, static_cast<float>(std::cos(angle)));
            }
        }
    }
    input.name = Op("Add", {input.name, positions->name()});
    input.probabilities = false;
    return input;
}

// A rank-two weight is [out, in]. Transpose only the weight, so MatMul
// applies the same projection to every [batch, step] without expanding it.
std::string ProjectSteps(const std::string& prefix, const std::string& input, const Tensor& weight,
                         const Tensor* bias, size_t in, size_t out) {
    const auto& dims = weight.Shape();
    if (dims.size() != 2 || dims[0] != out || dims[1] != in ||
        (bias && (bias->Shape().size() != 1 || bias->Shape()[0] != out)))
        throw std::invalid_argument(prefix + "sequence projection width mismatch");
    auto* transpose = make_node("Transpose");
    parameter(transpose, prefix + "weight", weight);
    const auto projected = Op("MatMul", {input, transpose->output(0)});
    if (!bias) return projected;
    auto* add = make_node("Add");
    add->add_input(projected);
    parameter(add, prefix + "bias", *bias);
    return add->output(0);
}

Value TokenClassifier(const std::string& prefix, TimeDistributedDenseModule& module, Value input) {
    if (opset < 13 || input.shape.size() != 2)
        throw std::invalid_argument(prefix + "TimeDistributed requires opset 13+ and [steps, features]");
    const auto params = module.GetParameters();
    const auto& weight = params.at("weight");
    if (weight.Shape().size() != 2)
        throw std::invalid_argument(prefix + "TimeDistributed weights must be [classes, features]");
    const auto bias = params.find("bias");
    const auto width = static_cast<size_t>(input.shape.back());
    const size_t classes = weight.Shape().front();
    input.shape.back() = ExportDimension(classes);
    Width(input.shape);
    input.name = ProjectSteps(prefix, input.name, weight, bias == params.end() ? nullptr : &bias->second,
                              width, classes);
    input.probabilities = false;
    return input;
}

Value Encoder(const std::string& prefix, const TransformerEncoderModule& module, size_t i, Value input) {
    if (opset < 17) throw std::invalid_argument(prefix + "TransformerEncoder requires ONNX opset 17 or later");
    const auto& layer = module.GetLayer();
    const auto& attention = layer.GetSelfAttention();
    const auto block = layer.Block();
    const auto width = static_cast<size_t>(attention.GetEmbedDim());
    const auto hidden = static_cast<size_t>(block.hidden_width);
    if (input.shape.size() != 2 || static_cast<size_t>(input.shape.back()) != width)
        throw std::invalid_argument(prefix + "TransformerEncoder needs [steps, d_model]");
    attention_dimensions::Elements({static_cast<size_t>(input.shape[0]), hidden}, "ONNX encoder feed-forward");
    const auto normalize = [&](const std::string& x, const LayerNormLayer& norm, const char* suffix) {
        const auto affine = norm.Affine();
        const auto& dims = affine.gamma.Shape();
        if (dims.size() != 1 || dims[0] != width || affine.beta.Shape() != dims)
            throw std::invalid_argument(prefix + "encoder LayerNorm affine width mismatch");
        auto* node = make_node("LayerNormalization");
        node->add_input(x);
        parameter(node, prefix + suffix + ".gamma", affine.gamma);
        parameter(node, prefix + suffix + ".beta", affine.beta);
        OnnxInt(node, "axis", -1);
        OnnxFloat(node, "epsilon", affine.epsilon);
        return node->output(0);
    };
    const auto project = [&](const std::string& x, const DenseLayer& projection, const char* suffix,
                             size_t in, size_t out) {
        const auto p = projection.Parameters();
        if (!p.bias) throw std::invalid_argument(prefix + "missing encoder feed-forward bias");
        return ProjectSteps(prefix + suffix + ".", x, p.weight, p.bias, in, out);
    };
    // Inference excludes all three dropout sites. Preserve the encoder's
    // pre/post-norm ordering and its ReLU feed-forward activation.
    const auto lengths = ReadLength(i, 0, input);
    const auto residual = input.name;
    if (block.norm_first) input.name = normalize(input.name, block.norm1, "norm1");
    const auto attended = ProjectAttention(prefix + "self_attn.", input, input, input, {}, lengths, lengths,
                                           width, static_cast<size_t>(attention.GetNumHeads()), attention.Projections());
    input.name = Op("Add", {residual, attended.name});
    if (!block.norm_first) input.name = normalize(input.name, block.norm1, "norm1");
    const auto middle = block.norm_first ? normalize(input.name, block.norm2, "norm2") : input.name;
    const auto activated = Op("Relu", {project(middle, block.linear1, "linear1", width, hidden)});
    input.name = Op("Add", {input.name, project(activated, block.linear2, "linear2", hidden, width)});
    if (!block.norm_first) input.name = normalize(input.name, block.norm2, "norm2");
    input.probabilities = false;
    return input;
}

Value Select(const std::string& prefix, const TensorShapeModule& module, Value input) {
    if (module.Operation() != TensorShapeOp::IndexSelect || opset < 13)
        throw std::invalid_argument(prefix + "ONNX supports TensorIndexSelect at opset 13 or later");
    const auto rank = static_cast<int>(input.shape.size());
    const auto dim = module.SampleAxis() < 0 ? module.SampleAxis() + rank : module.SampleAxis();
    if (dim < 0 || dim >= rank) throw std::invalid_argument(prefix + "TensorIndexSelect axis out of range");
    const auto extent = input.shape[static_cast<size_t>(dim)];
    const auto& values = module.Indices();
    if (extent > (std::numeric_limits<int>::max)() || values.empty() ||
        values.size() > static_cast<size_t>((std::numeric_limits<int>::max)()) / sizeof(int64_t))
        throw std::invalid_argument(prefix + "TensorIndexSelect extent or count out of range");
    auto* node = make_node("Gather");
    node->add_input(input.name);
    OnnxInt(node, "axis", dim + 1);
    auto* indices = graph->add_initializer();
    indices->set_name(prefix + "indices");
    indices->set_data_type(onnx::TensorProto::INT64);
    indices->add_dims(ExportDimension(values.size()));
    for (int index : values) {
        if (index < -extent || index >= extent)
            throw std::invalid_argument(prefix + "TensorIndexSelect index out of range");
        indices->add_int64_data(index);
    }
    node->add_input(indices->name());
    input.shape[static_cast<size_t>(dim)] = ExportDimension(values.size());
    Width(input.shape);
    input.name = node->output(0);
    // Selecting features leaves time in place. Selecting tokens ends
    // the length domain, as in the compiled model's shape operation.
    if (dim == 0) input.padded_field.reset();
    if (dim == rank - 1) input.probabilities = false;
    return input;
}

Value ReshapeSample(const std::string& prefix, const ReshapeModule& module, const Value& input) {
    Shape shape;
    const auto& target = module.TargetSampleShape();
    shape.reserve(target.size());
    for (size_t dim : target) shape.push_back(ExportDimension(dim));
    if (shape.empty() || Width(shape) != Width(input.shape))
        throw std::invalid_argument(prefix + "Reshape must preserve each sample's element count");
    auto* node = make_node("Reshape");
    node->add_input(input.name);
    auto* dims = graph->add_initializer();
    dims->set_name(prefix + "shape");
    dims->set_data_type(onnx::TensorProto::INT64);
    dims->add_dims(1 + static_cast<int64_t>(shape.size()));
    dims->add_int64_data(0);
    for (auto dim : shape) dims->add_int64_data(dim);
    node->add_input(dims->name());
    return {node->output(0), shape, input.probabilities && shape.back() == input.shape.back()};
}
