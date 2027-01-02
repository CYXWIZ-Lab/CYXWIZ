#include "cyxwiz/optimizers/dense.h"
#include "../arrayfire_eval.h"
#include "../arrayfire_matmul.h"
#include "optimizer_norm.h"
#include "optimizer_utils.h"
#include <arrayfire.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cyxwiz {

namespace {

using Type = OptimizerType;
using Field = DenseOptimizerField;
constexpr Field beta1{"beta1", "Beta 1", "0.9", "First moment decay in [0, 1)"};
constexpr Field beta2{"beta2", "Beta 2", "0.999", "Second moment decay in [0, 1)"};
constexpr Field epsilon{"epsilon", "Epsilon", "1e-8", "Positive denominator stability constant"};
constexpr Field decay{"weight_decay", "Weight decay", "0", "Nonnegative weight decay coefficient"};

// The kernels consume rounded Float32 values. Validate their products in
// double before constructing a graph or accepting a scheduler/checkpoint rate.
double Rounded(double x) { return static_cast<float>(x); }

const char* RateError(Type type, const DenseOptions& options, double rate) {
    const double lr = Rounded(rate);
    if (type == Type::Rprop) {
        const double initial = options.at("initial_rate");
        return optimizer_detail::ValidNonNegative(rate / initial) &&
               optimizer_detail::ValidNonNegative(lr / Rounded(initial))
            ? nullptr : "Rprop rate ratio is outside Float32";
    }
    const double wd = options.at("weight_decay");
    if (!optimizer_detail::ValidNonNegative(rate * wd) || !optimizer_detail::ValidNonNegative(lr * Rounded(wd)))
        return "learning_rate times weight_decay is outside Float32";
    if (type == Type::ASGD) {
        const double lambda = options.at("lambd");
        if (!optimizer_detail::ValidNonNegative(rate * lambda) ||
            !optimizer_detail::ValidNonNegative(lr * Rounded(lambda)) ||
            !optimizer_detail::ValidNonNegative(rate * (lambda + wd)) ||
            !optimizer_detail::ValidNonNegative(lr * (Rounded(lambda) + Rounded(wd))))
            return "ASGD learning_rate times lambd and weight decay is outside Float32";
    }
    return nullptr;
}

double AsgdRate(const DenseOptions& options, double rate, int updates) {
    const double lr = Rounded(rate);
    if (updates == 0 || lr == 0.0) return lr;
    const double elapsed_decay = Rounded(options.at("lambd")) * lr * updates;
    return lr * std::exp(-options.at("power") * std::log1p(elapsed_decay));
}

}  // namespace

const DenseOptimizerSpec& GetDenseOptimizerSpec(OptimizerType type) {
    static const DenseOptimizerSpec lion{
        "Lion", "Sign update with one momentum buffer and decoupled weight decay", "0.0001",
        {beta1, {"beta2", "Beta 2", "0.99", "Momentum decay in [0, 1)"}, decay}};
    static const DenseOptimizerSpec adamax{
        "Adamax", "Adam with an exponentially weighted infinity norm", "0.002",
        {beta1, beta2, epsilon, decay}};
    static const DenseOptimizerSpec radam{
        "RAdam", "Rectified Adam with coupled weight decay", "0.001", {beta1, beta2, epsilon, decay}};
    static const DenseOptimizerSpec adafactor{
        "Adafactor", "Factored second moments along the last two axes and RMS-scaled updates", "0.01",
        {{"decay_rate", "Decay exponent", "0.8", "Second moment update weight is step raised to minus this exponent"},
         {"epsilon", "Variance epsilon", "1.1920929e-7", "Positive lower bound for the RMS denominator"},
         {"eps2", "Scale epsilon", "0.001", "Minimum parameter scale"},
         {"clip_threshold", "RMS clip threshold", "1", "Maximum RMS of the normalized update"}, decay}};
    static const DenseOptimizerSpec muon{
        "Muon", "Float32 Nesterov Muon on matrices and AdamW on other ranks", "0.02",
        {{"momentum", "Momentum", "0.95", "Nesterov momentum for matrices in [0, 1)"},
         {"ns_steps", "Newton-Schulz steps", "5", "Orthogonalization iterations from 1 to 10"},
         {"epsilon", "Epsilon", "1e-7", "Minimum matrix norm and AdamW stability constant"},
         {"beta1", "AdamW beta 1", "0.9", "First moment decay for non-matrices"},
         {"beta2", "AdamW beta 2", "0.999", "Second moment decay for non-matrices"},
         {"weight_decay", "Weight decay", "0.1", "Decoupled decay on all parameters"}}};
    static const DenseOptimizerSpec asgd{
        "ASGD", "Averaged SGD. Trains on current weights and keeps running averages in optimizer state", "0.01",
        {{"lambd", "Rate decay", "0.0001", "Coefficient for rate decay and parameter shrinkage"},
         {"power", "Power", "0.75", "Exponent for rate decay"},
         {"t0", "Averaging start", "1000000", "Start averaging after this many updates"}, decay}};
    static const DenseOptimizerSpec rprop{
        "Rprop", "Resilient backpropagation. The schedule scales per-element steps relative to the initial rate", "0.01",
        {{"eta_minus", "Decrease factor", "0.5", "Step multiplier on a sign change, between 0 and 1"},
         {"eta_plus", "Increase factor", "1.2", "Step multiplier on a matching sign, above 1"},
         {"min_step", "Minimum step", "1e-6", "Positive lower step bound before schedule scaling"},
         {"max_step", "Maximum step", "50", "Upper step bound before schedule scaling"}}};
    static const DenseOptimizerSpec lars{
        "LARS", "Layer-wise adaptive rate scaling with momentum and coupled weight decay", "0.1",
        {{"momentum", "Momentum", "0.9", "Momentum decay in [0, 1)"},
         {"trust_coefficient", "Trust coefficient", "0.001", "Positive scale for the parameter to gradient norm ratio"},
         epsilon, decay}};
    switch (type) {
        case Type::Lion: return lion;
        case Type::Adamax: return adamax;
        case Type::RAdam: return radam;
        case Type::Adafactor: return adafactor;
        case Type::Muon: return muon;
        case Type::ASGD: return asgd;
        case Type::Rprop: return rprop;
        case Type::LARS: return lars;
        default: throw std::invalid_argument("Unsupported dense optimizer type");
    }
}

DenseOptions ResolveDenseOptions(Type type, double rate, const DenseOptions& overrides) {
    const auto& spec = GetDenseOptimizerSpec(type);
    optimizer_detail::ValidateNonNegative(rate, spec.name, "learning rate");
    DenseOptions values;
    for (const auto& field : spec.fields) {
        const auto it = overrides.find(field.key);
        const double value = it == overrides.end() ? std::stod(field.initial) : it->second;
        const std::string key(field.key);
        optimizer_detail::ValidateNonNegative(value, spec.name, field.key);
        const float f = static_cast<float>(value);
        if (key == "beta1" || key == "beta2" || key == "momentum") {
            optimizer_detail::ValidateBeta(value, spec.name, field.key);
        } else if (key != "lambd" && key != "t0" && key != "weight_decay" && f <= 0.0f) {
            throw std::invalid_argument(key + " must be positive in Float32");
        }
        if (key == "ns_steps" && (value != std::floor(value) || value > 10))
            throw std::invalid_argument("Muon ns_steps must be an integer from 1 to 10");
        if ((key == "eta_minus" && f >= 1) || (key == "eta_plus" && f <= 1))
            throw std::invalid_argument("Rprop requires 0 < eta_minus < 1 < eta_plus");
        if (type == Type::Adafactor && key == "epsilon" &&
            (!optimizer_detail::ValidNonNegative(value * value) ||
             !optimizer_detail::ValidNonNegative(Rounded(value) * Rounded(value))))
            throw std::invalid_argument("Adafactor epsilon squared is outside Float32");
        values.emplace(key, value);
    }
    for (const auto& [name, _] : overrides)
        if (!values.count(name)) throw std::invalid_argument(std::string(spec.name) + " has no option " + name);
    if (type == Type::Rprop) {
        if (values.at("min_step") > values.at("max_step") || rate == 0)
            throw std::invalid_argument("Rprop requires min_step <= max_step and a positive initial learning rate");
    } else if (const auto* error = RateError(type, values, rate)) {
        throw std::invalid_argument(error);
    }
    return values;
}

DenseOptimizer::DenseOptimizer(Type type, double learning_rate, const DenseOptions& options)
    : type_(type), options_(ResolveDenseOptions(type, learning_rate, options)) {
    learning_rate_ = learning_rate;
    step_count_ = 0;
    if (type == Type::Rprop) options_.emplace("initial_rate", learning_rate);
}

size_t DenseOptimizer::StateTensorsPerParameter() const {
    return type_ == Type::Lion || type_ == Type::LARS || type_ == Type::ASGD ? 1 : 2;
}

namespace {

using Shape = std::vector<size_t>;

bool TwoBuffers(Type type, size_t rank) {
    switch (type) {
        case Type::Adafactor: return rank > 1;
        case Type::Muon: return rank != 2;
        case Type::Lion:
        case Type::LARS:
        case Type::ASGD: return false;
        default: return true;
    }
}

bool Compatible(Type type, const Shape& first, const Shape& second, const Shape& shape) {
    if (shape.empty() || shape.size() > 4 || std::find(shape.begin(), shape.end(), 0) != shape.end()) return false;
    if (type == Type::Adafactor && shape.size() > 1) {
        auto rows = shape, columns = shape;
        rows.back() = 1;
        columns[shape.size() - 2] = 1;
        return first == rows && second == columns;
    }
    return first == shape && (!TwoBuffers(type, shape.size()) || second == shape);
}

af::array SignedUnit(const af::array& x) {
    // ArrayFire sign is a sign bit. A zero gradient must give exactly zero.
    return (x > 0).as(f32) - (x < 0).as(f32);
}

af::array FloorAt(const af::array& x, float threshold) {
    return af::select(x < threshold, threshold, x);
}

af::array Orthogonalize(af::array x, int steps, float eps) {
    // Form the smaller Gram matrix. A tall embedding must never allocate
    // a vocabulary-by-vocabulary product.
    const bool tall = x.dims(0) > x.dims(1);
    if (tall) x = af::transpose(x);
    x.eval();
    x = x / af::tile(FloorAt(optimizer_detail::DeviceL2(x), eps), x.dims());
    for (int i = 0; i < steps; ++i) {
        const auto gram = DeviceMatMulNT(x, x);
        const auto correction = 2.0315f * DeviceMatMul(gram, gram) - 4.7750f * gram;
        x = 3.4445f * x + DeviceMatMul(correction, x);
    }
    return tall ? af::transpose(x) : x;
}

// Keep singleton dimensions so the factored history can be serialized
// without relying on ArrayFire's removal of trailing ones.
af::array FactorVariance(const af::array& g, float mix, float eps, size_t rank,
                         af::array& rows, af::array& columns) {
    const int m = static_cast<int>(rank) - 2, n = m + 1;
    const auto square = g * g;
    rows = (1 - mix) * rows + mix * af::mean(square, n);
    columns = (1 - mix) * columns + mix * af::mean(square, m);
    af::dim4 across_rows(1, 1, 1, 1), across_columns(1, 1, 1, 1);
    across_rows[m] = g.dims(m);
    across_columns[n] = g.dims(n);
    const auto scale = FloorAt(af::mean(rows, m), eps);
    return af::tile(rows / af::tile(scale, across_rows), across_columns) * af::tile(columns, across_rows);
}

}  // namespace

void DenseOptimizer::Step(std::map<std::string, Tensor>& parameters,
                          const std::map<std::string, Tensor>& gradients) {
    const auto* name = GetDenseOptimizerSpec(type_).name;
    optimizer_detail::ValidateStep(step_count_, learning_rate_, name);
    if (const auto* error = RateError(type_, options_, learning_rate_)) throw std::invalid_argument(error);

    // Preflight the whole batch before publishing any parameter or state.
    int most_updates = 0;
    for (const auto& [key, p] : parameters) {
        const auto g = gradients.find(key);
        if (g == gradients.end()) continue;
        optimizer_detail::ValidateOptimizerStepTensors(name, key, p, g->second);
        const auto it = history_.find(key);
        if (key.empty() || p.Shape().empty() || p.Shape().size() > 4 || p.NumElements() == 0 ||
            (it != history_.end() && !Compatible(type_, it->second.first.Shape(), it->second.second.Shape(), p.Shape())))
            throw std::invalid_argument(std::string(name) + " invalid parameter or history shape for '" + key + "'");
        if (type_ == Type::ASGD && it != history_.end())
            most_updates = (std::max)(most_updates, it->second.updates);
    }
    // Eta decreases with the parameter's own update count. Missing gradients
    // leave counts unequal, so test the smallest active eta before any write.
    if (type_ == Type::ASGD && learning_rate_ > 0 && most_updates > 0) {
        const double eta = AsgdRate(options_, learning_rate_, most_updates);
        if (eta == 0 || !optimizer_detail::ValidNonNegative(eta))
            throw std::invalid_argument("ASGD effective learning rate underflows Float32");
    }
    for (auto& [key, p] : parameters) {
        const auto g = gradients.find(key);
        if (g == gradients.end()) continue;
        try {
            Update(p, g->second, history_[key], no_decay_parameters_.count(key) == 0);
        } catch (const af::exception& e) {
            optimizer_detail::ThrowOptimizerDeviceError(name, e);
        }
        ParameterStepped(key, p);
    }
    ++step_count_;
}

void DenseOptimizer::Update(Tensor& parameter, const Tensor& gradient, History& state, bool decays) const {
    const auto& shape = parameter.Shape();
    const bool pair = TwoBuffers(type_, shape.size());
    const bool factored = type_ == Type::Adafactor && pair;
    const int t = state.updates + 1;
    const auto p = parameter.GetSemanticArray();
    const auto g = gradient.GetSemanticArray();
    auto dims1 = p.dims(), dims2 = p.dims();
    if (factored) {
        // Step preflight bounds the semantic rank to ArrayFire's four axes.
        const auto rank = static_cast<unsigned>(shape.size());
        dims1[rank - 1] = 1;
        dims2[rank - 2] = 1;
    }
    af::array a = state.updates ? state.first.GetSemanticArray() : af::constant(0, dims1, f32);
    af::array b;
    const auto opt = [&](const char* key) { return static_cast<float>(options_.at(key)); };
    if (pair) {
        const float start = type_ == Type::Rprop ? opt("initial_rate") : 0.0f;
        b = state.updates ? state.second.GetSemanticArray() : af::constant(start, dims2, f32);
    }
    const float lr = static_cast<float>(learning_rate_);
    const float wd = type_ == Type::Rprop || !decays ? 0 : opt("weight_decay");
    af::array next;
    switch (type_) {
        case Type::Lion: {
            const float b1 = opt("beta1"), b2 = opt("beta2");
            next = (1 - lr * wd) * p - lr * SignedUnit(b1 * a + (1 - b1) * g);
            a = b2 * a + (1 - b2) * g;
            break;
        }
        case Type::Adamax: {
            const float b1 = opt("beta1");
            const auto d = g + wd * p;
            a = b1 * a + (1 - b1) * d;
            b = (af::max)(opt("beta2") * b, af::abs(d) + opt("epsilon"));
            // Neither lr / correction nor lr * a needs to fit Float32.
            const float correction = static_cast<float>(1 - std::pow(b1, t));
            next = p - lr * ((a / b) / correction);
            break;
        }
        case Type::RAdam: {
            const float b1 = opt("beta1"), b2 = opt("beta2");
            const auto d = g + wd * p;
            a = b1 * a + (1 - b1) * d;
            b = b2 * b + (1 - b2) * d * d;
            const double power = std::pow(b2, t);
            const double limit = 2.0 / (1.0 - b2) - 1.0;
            const double rho = limit - 2.0 * t * power / (1.0 - power);
            auto direction = a / static_cast<float>(1.0 - std::pow(b1, t));
            if (rho > 5.0) {
                const double variance = ((rho - 4) * (rho - 2) * limit) / ((limit - 4) * (limit - 2) * rho);
                direction = direction * static_cast<float>(std::sqrt(variance * (1 - power))) /
                            (af::sqrt(b) + opt("epsilon"));
            }
            next = p - lr * direction;
            break;
        }
        case Type::Adafactor: {
            const float eps = opt("epsilon");
            const float mix = static_cast<float>(std::pow(t, -opt("decay_rate")));
            const float relative = (std::min)(lr, 1.0f / std::sqrt(static_cast<float>(t)));
            const auto scale = relative * FloorAt(optimizer_detail::DeviceL2(p, true), opt("eps2"));
            af::array variance;
            if (factored) {
                variance = FactorVariance(g, mix, eps, shape.size(), a, b);
            } else {
                a = (1 - mix) * a + mix * g * g;
                variance = a;
            }
            auto update = g / af::sqrt(FloorAt(variance, eps * eps));
            update.eval();
            const auto divisor = FloorAt(optimizer_detail::DeviceL2(update, true) / opt("clip_threshold"), 1.0f);
            next = (1 - lr * wd) * p - af::tile(scale / divisor, p.dims()) * update;
            break;
        }
        case Type::Muon: {
            af::array direction;
            if (shape.size() == 2) {
                const float mu = opt("momentum");
                a = mu * a + (1 - mu) * g;
                const float ratio = static_cast<float>(shape[0]) / static_cast<float>(shape[1]);
                direction = std::sqrt((std::max)(1.0f, ratio)) *
                    Orthogonalize((1 - mu) * g + mu * a, static_cast<int>(opt("ns_steps")), opt("epsilon"));
            } else {
                const float b1 = opt("beta1"), b2 = opt("beta2");
                a = b1 * a + (1 - b1) * g;
                b = b2 * b + (1 - b2) * g * g;
                direction = (a / static_cast<float>(1 - std::pow(b1, t))) /
                            (af::sqrt(b / static_cast<float>(1 - std::pow(b2, t))) + opt("epsilon"));
            }
            next = (1 - lr * wd) * p - lr * direction;
            break;
        }
        case Type::ASGD: {
            const double k = state.updates;
            const double eta = AsgdRate(options_, learning_rate_, state.updates);
            const float mu = static_cast<float>(1.0 / (std::max)(1.0, k - options_.at("t0")));
            // Apply both shrinkage terms together. Forming wd * p first
            // could overflow and then multiply infinity by a zero rate.
            const float shrink = static_cast<float>(eta * (Rounded(options_.at("lambd")) + wd));
            next = (1 - shrink) * p - static_cast<float>(eta) * g;
            a = mu == 1 ? next : a + mu * (next - a);
            break;
        }
        case Type::Rprop: {
            const auto sign = SignedUnit(g);
            const auto change = a * sign;
            const auto scaled = af::select(change > 0, b * opt("eta_plus"),
                                           af::select(change < 0, b * opt("eta_minus"), b));
            const auto bounded = FloorAt(scaled, opt("min_step"));
            b = af::select(bounded > opt("max_step"), opt("max_step"), bounded);
            a = af::select(change < 0, 0.0, sign);
            next = p - (lr / opt("initial_rate")) * b * a;
            break;
        }
        case Type::LARS: {
            const auto weights = optimizer_detail::DeviceL2(p);
            const auto grads = optimizer_detail::DeviceL2(g);
            const auto use_trust = (weights > 0) && (grads > 0);
            const auto divisor = af::select(use_trust, grads + wd * weights + opt("epsilon"), 1.0);
            const auto magnitude = af::select(use_trust, opt("trust_coefficient") * weights, 1.0);
            const auto direction = (g + wd * p) / af::tile(divisor, p.dims());
            a = opt("momentum") * a + af::tile(magnitude, p.dims()) * direction;
            next = p - lr * a;
            break;
        }
        default: throw std::logic_error("Missing dense optimizer update");
    }
    // Multi-output JIT requires a common shape. Factored statistics
    // have different shapes and were already reduced on device.
    if (factored) {
        a.eval();
        b.eval();
        auto rows = shape, columns = shape;
        rows.back() = 1;
        columns[shape.size() - 2] = 1;
        state.first.SetFromSemanticArray(a, rows);
        state.second.SetFromSemanticArray(b, columns);
    } else {
        if (pair) EvalArrays(next, a, b);
        else EvalArrays(next, a);
        state.first.SetFromSemanticArray(a, shape);
        if (pair) state.second.SetFromSemanticArray(b, shape);
    }
    next.eval();
    parameter.SetFromSemanticArray(next, shape);
    ++state.updates;
}

bool DenseOptimizer::ExportState(OptimizerState& state, std::string& error) const {
    const auto* name = GetDenseOptimizerSpec(type_).name;
    if (!optimizer_detail::ValidateStateRate(learning_rate_, name, error)) return false;
    if (const auto* reason = RateError(type_, options_, learning_rate_)) {
        error = reason;
        return false;
    }
    OptimizerState out;
    out.optimizer_type = name;
    out.hyperparameters = options_;
    out.learning_rate = learning_rate_;
    out.step_count = step_count_;
    for (const auto& [key, h] : history_) {
        out.tensors.emplace("updates/" + key, Tensor({1}, &h.updates, DataType::Int32));
        out.tensors.emplace("first_moment/" + key, h.first);
        if (TwoBuffers(type_, h.first.Shape().size())) out.tensors.emplace("second_moment/" + key, h.second);
    }
    state = std::move(out);
    error.clear();
    return true;
}

bool DenseOptimizer::ImportState(const OptimizerState& state, std::string& error) {
    const auto* name = GetDenseOptimizerSpec(type_).name;
    if (!optimizer_detail::ValidateStateRate(state.learning_rate, name, error)) return false;
    if (const auto* reason = RateError(type_, options_, state.learning_rate)) {
        error = reason;
        return false;
    }
    if (state.schema_version != 1 || state.optimizer_type != name || state.hyperparameters != options_ ||
        state.step_count < 0) {
        error = std::string(name) + " optimizer state does not match its configuration or step count";
        return false;
    }
    std::map<std::string, History> imported;
    size_t consumed = 0;
    error = std::string(name) + " optimizer state has invalid, incomplete or unexpected tensors";
    for (const auto& [path, counter] : state.tensors) {
        if (path.rfind("updates/", 0) != 0) continue;
        const auto key = path.substr(8);
        if (key.empty() || counter.GetDataType() != DataType::Int32 || counter.Shape() != Shape{1}) return false;
        auto& h = imported[key];
        h.updates = *counter.ReadData<int32_t>();
        if (h.updates <= 0 || h.updates > state.step_count) return false;
        const auto first = state.tensors.find("first_moment/" + key);
        if (first == state.tensors.end() || first->second.GetDataType() != DataType::Float32) return false;
        h.first = first->second;
        auto shape = h.first.Shape();
        consumed += 2;
        if (TwoBuffers(type_, shape.size())) {
            const auto second = state.tensors.find("second_moment/" + key);
            if (second == state.tensors.end() || second->second.GetDataType() != DataType::Float32) return false;
            h.second = second->second;
            if (type_ == Type::Adafactor) {
                if (shape.size() != h.second.Shape().size()) return false;
                shape.back() = h.second.Shape().back();
            }
            ++consumed;
        }
        if (!Compatible(type_, h.first.Shape(), h.second.Shape(), shape)) return false;
    }
    if (consumed != state.tensors.size()) return false;
    history_ = std::move(imported);
    learning_rate_ = state.learning_rate;
    step_count_ = state.step_count;
    error.clear();
    return true;
}

}  // namespace cyxwiz
