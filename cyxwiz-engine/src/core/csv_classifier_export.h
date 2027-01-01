#pragma once

#include "code_export.h"
#include "column_role_exclusions.h"
#include "data_parts.h"
#include "loader_settings_export.h"
#include "loss_node_types.h"
#include "pycyxwiz_device_export.h"
#include "python_partition_export.h"
#include "training_input_graph.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyxwiz::csv_export {

// Floating-point from_chars needs macOS 26 in Apple's libc++. Keep the CSV
// settings locale-independent and reject partial numbers on every platform.
template <typename T>
inline bool ReadNumber(const std::string& text, T& value) {
    if (text.empty() || text.front() == '+' || text.find_first_not_of("0123456789eE.+-") != std::string::npos)
        return false;
    std::istringstream stream(text);
    stream.imbue(std::locale::classic());
    if (!(stream >> std::noskipws >> value) || !stream.eof() || !std::isfinite(value)) return false;
    // Some standard libraries round an underflow to zero without setting failbit.
    return value != 0 || text.find_first_of("123456789") >= text.find_first_of("eE");
}

// Numeric CSV -> Split -> Loader -> optional Normalize -> dense classification or regression.
// Keep graph topology and property selection here. The emitted script depends
// only on the chosen framework, NumPy and the Python standard library.
struct Recipe {
    std::string settings;
    std::string error;
};

// The selected optimizer and target-specific keyword arguments, already
// validated and resolved by the graph compiler and code exporter.
struct OptimizerSettings {
    int node_id = -1;
    std::string name;
    float rate = 0;
    nlohmann::json options;
};

// `rows_can_answer`: the Data Loader gives Data and Labels, so its Data wired to
// the loss's Targets is every number the model reads.
inline Recipe Read(const std::vector<const gui::MLNode*>& order, const std::vector<gui::NodeLink>& links,
                   const OptimizerSettings* selected = nullptr, bool rows_can_answer = false) {
    using gui::NodeType;
    using Node = gui::MLNode;
    const auto param = [](const Node& node, const char* key, const char* fallback) -> std::string {
        const auto it = node.parameters.find(key);
        return it == node.parameters.end() || it->second.empty() ? fallback : it->second;
    };
    size_t end = order.size();
    if (end && order.back()->type == NodeType::Output) --end;
    if (end < 6 || order[0]->type != NodeType::DataInput || order[1]->type != NodeType::DataSplit ||
        order[2]->type != NodeType::DataLoader || order[end - 3]->type != NodeType::Dense ||
        (selected ? order[end - 1]->id != selected->node_id
                  : order[end - 1]->type != NodeType::Adam && order[end - 1]->type != NodeType::SGD)) return {};
    const auto& loss = *order[end - 2];
    const char* objective = nullptr;
    switch (loss.type) {
        case NodeType::CrossEntropyLoss: objective = "cross_entropy"; break;
        case NodeType::MSELoss: objective = "mse"; break;
        case NodeType::L1Loss: objective = "l1"; break;
        case NodeType::SmoothL1Loss: objective = "smooth_l1"; break;
        case NodeType::HuberLoss: objective = "huber"; break;
        default: return {};
    }
    const bool regression = loss.type != NodeType::CrossEntropyLoss;
    const auto& input = *order[0];
    const auto& split = *order[1];
    const auto& loader = *order[2];
    const auto& optimizer = *order[end - 1];
    const bool sgd = optimizer.type == NodeType::SGD;
    if (param(input, "file_type", "") != "csv" || param(input, "source_type", "file") != "file") return {};

    const Node* normalize = order[3]->type == NodeType::Normalize ? order[3] : nullptr;
    nlohmann::json layers = nlohmann::json::array();
    for (size_t i = normalize ? 4 : 3; i < end - 2; ++i) {
        const auto& layer = *order[i];
        switch (layer.type) {
            case NodeType::Dense: layers.push_back({"dense", param(layer, "units", "64")}); break;
            case NodeType::ReLU: layers.push_back({"relu", ""}); break;
            case NodeType::Sigmoid: layers.push_back({"sigmoid", ""}); break;
            case NodeType::Tanh: layers.push_back({"tanh", ""}); break;
            case NodeType::Dropout: layers.push_back({"dropout", param(layer, "rate", "0.5")}); break;
            default: return {};
        }
    }

    // The pin the model reads and the label's, wherever a saved list puts them;
    // a Data Loader without a list has Data, then Labels.
    const std::vector<DataPin> pins = ReadablePins(param(loader, kPinsParameter, ""));
    const auto is_label = [&pins](size_t pin) {
        return pins.empty() ? pin == 1 : pin < pins.size() && pins[pin].from == DataPin::From::Label;
    };
    size_t data_pin = loader.outputs.size();
    for (const auto& link : links)
        for (size_t pin = 0; pin < loader.outputs.size(); ++pin)
            if (link.to_node == order[3]->id && link.from_pin == loader.outputs[pin].id) data_pin = pin;
    if (data_pin == loader.outputs.size() || is_label(data_pin)) return {};
    const int data_id = loader.outputs[data_pin].id;
    const auto gives_label = [&](int pin_id) {
        for (size_t pin = 0; pin < loader.outputs.size(); ++pin)
            if (loader.outputs[pin].id == pin_id) return is_label(pin);
        return false;
    };

    // Sorted order alone is insufficient. Check the actual feature and target wires.
    std::unordered_map<int, size_t> position;
    for (size_t i = 0; i < end; ++i) position.emplace(order[i]->id, i);
    std::vector<bool> connected(end);
    bool labels = false, own_rows = false;
    for (const auto& link : links) {
        const auto it = position.find(link.to_node);
        if (it == position.end()) continue;
        const size_t i = it->second;
        const auto& dest = *order[i];
        if (link.to_node == loss.id && link.from_node == loader.id && loss.inputs.size() > 1 &&
            gives_label(link.from_pin) && link.to_pin == loss.inputs[1].id) {
            if (labels) return {};
            labels = true;
            continue;
        }
        if (rows_can_answer && link.to_node == loss.id && loss.inputs.size() > 1 && link.to_pin == loss.inputs[1].id &&
            (link.from_pin == data_id ||
             (normalize && !normalize->outputs.empty() && link.from_pin == normalize->outputs.front().id))) {
            if (labels || loss.type == NodeType::CrossEntropyLoss) return {};
            labels = own_rows = true;
            continue;
        }
        if (i == 0 || connected[i] || link.from_node != order[i - 1]->id || dest.inputs.empty() ||
            order[i - 1]->outputs.empty() || link.to_pin != dest.inputs.front().id ||
            link.from_pin != (order[i - 1] == &loader ? data_id : order[i - 1]->outputs.front().id)) return {};
        connected[i] = true;
    }
    if (!labels || std::find(connected.begin() + 1, connected.end(), false) != connected.end()) return {};

    const auto source_label = param(input, "label_column", "");
    const auto label = param(split, "label_column", source_label.c_str());
    if (!source_label.empty() && source_label != label)
        return {{}, "Data Input and Data Split must use the same label column."};
    const auto zero = [&](const Node& node, const char* key) {
        const auto value = param(node, key, "0");
        double parsed = 0;
        return ReadNumber(value, parsed) && parsed == 0;
    };
    // Parts alike by a column the script does not read: the example loop.
    if (own_rows && !label.empty() && param(split, "stratified", "true") == "true") return {};
    if (label.empty() && !own_rows) return {{}, "CSV training requires a named label column."};
    if (regression && ((!own_rows && param(*order[end - 3], "units", "64") != "1") || LossTargetsLog1p(loss.parameters)))
        return {{}, "CSV regression requires a single Dense output and untransformed numeric targets."};
    bool readable = true;
    auto excluded = RoleKeptOutColumns(input, label, &readable);
    if (!readable) return {{}, "Cannot export CSV training with unreadable Data Input column_roles. Check column roles."};
    // The columns the model's pin names; else every one that no other pin does
    // and that was not chosen to be read as another type of data.
    const std::vector<std::string> columns = data_pin < pins.size() ? pins[data_pin].columns : std::vector<std::string>{};
    if (columns.empty()) {
        for (const DataPin& pin : pins)
            for (const std::string& column : pin.columns)
                if (column != label) excluded.emplace_back(column, "pin");
        std::map<std::string, std::string> types;
        std::string problem;
        if (!ReadColumnTypes(param(input, kColumnTypesParameter, ""), types, problem)) return {{}, problem};
        for (const auto& [column, type] : types)
            if (type != kNumbersType && column != label) excluded.emplace_back(column, "type");
    }
    float beta = 1.0f;
    if (loss.type == NodeType::SmoothL1Loss || loss.type == NodeType::HuberLoss) {
        const auto value = param(loss, "beta", "1.0");
        if (!ReadNumber(value, beta) || beta < 0 || (loss.type == NodeType::HuberLoss && beta == 0))
            return {{}, "Smooth L1 requires finite beta >= 0. Huber requires finite beta > 0."};
    }
    if (sgd) {
        const auto momentum = param(optimizer, "momentum", "0.9");
        const auto nesterov = param(optimizer, "nesterov", "false");
        double value = 0;
        if (!ReadNumber(momentum, value) ||
            !(value >= 0 && value < 1) || (nesterov != "false" && nesterov != "true") ||
            (nesterov == "true" && value == 0))
            return {{}, "SGD requires momentum in [0, 1) and positive momentum for Nesterov."};
    }
    std::string scale = "none";
    if (normalize) {
        const auto statistics = param(*normalize, "statistics", "same");
        if (statistics == "same") scale = "fixed";
        else if (statistics == "training") scale = param(*normalize, "per", "one");
        if ((statistics != "same" && statistics != "training") ||
            (statistics == "training" && scale != "one" && scale != "column"))
            return {{}, "Normalize on a CSV requires typed values or training statistics per table or column."};
        if (scale == "fixed") {
            for (const auto* key : {"mean", "std"}) {
                const auto value = param(*normalize, key, key[0] == 'm' ? "0" : "1");
                float parsed = 0;
                if (!ReadNumber(value, parsed) || (key[0] == 's' && parsed <= 0))
                    return {{}, "Normalize requires a finite mean and a positive finite standard deviation."};
            }
        }
    }
    if (param(input, "has_header", "true") != "true" || param(input, "delimiter", ",") != "," ||
        param(split, "parts_of", "rows") != "rows" || param(loader, "grad_accum_steps", "1") != "1" ||
        param(optimizer, "lr_schedule", "none") != "none" || param(loss, "reduction", "mean") != "mean" ||
        param(loss, "class_weight", "none") != "none" || param(loss, "ignore_index", "-100") != "-100" ||
        !zero(loss, "label_smoothing") || LossWeightOf(loss.parameters).value_or(0.0f) != 1.0f ||
        !zero(optimizer, "grad_clip_norm") || (!zero(optimizer, "weight_decay") &&
                                               (!selected || !selected->options.contains("weight_decay"))))
        return {{}, "CSV training requires a comma-separated header, row split, one batch per optimizer update, "
                    "constant learning rate, supported weight decay, no gradient clipping and an unweighted mean loss."};

    if (const std::string group = training_input::GroupColumnOf(input, &split); !group.empty())
        return {{}, "The split keeps the rows of one '" + group + "' together, which the exported script does not do: train it in Studio, or keep no "
                    "column together (clear the Data Split's Keep together, and give the column another use than Group on the Data Input)."};

    if (std::string refusal = ExportedBatchesRefusal(loader.parameters); !refusal.empty()) return {{}, std::move(refusal)};

    // Most graph fields are strings, even numeric fields. JSON quoting keeps paths
    // and column names data, even with quotes, backslashes or newlines.
    nlohmann::json settings = {
        {"path", param(input, "file_path", "")}, {"label", label}, {"layers", layers},
        {"task", regression ? "regression" : "classification"}, {"scale", scale},
        {"excluded", excluded}, {"objective", objective}, {"beta", beta},
        {"mean", normalize ? param(*normalize, "mean", "0") : "0"},
        {"std", normalize ? param(*normalize, "std", "1") : "1"},
        {"ratios", {param(split, "train_ratio", "0.8"), param(split, "val_ratio", "0.1"),
                    param(split, "test_ratio", "0.1")}},
        {"stratified", own_rows ? "false" : param(split, "stratified", "true")}, {"split_shuffle", param(split, "shuffle", "true")},
        {"split_seed", param(split, "seed", "42")}, {"seed", param(loader, "seed", "42")},
        {"batch_size", param(loader, "batch_size", "32")}, {"epochs", param(loader, "epochs", "10")},
        {"validation_freq", param(loader, "validation_freq", "1")},
        {"shuffle", param(loader, "shuffle", "true")}, {"drop_last", param(loader, "drop_last", "false")}
    };
    if (own_rows) settings["answer"] = "input";  // the loss compares the model with the row it read
    if (!columns.empty()) settings["columns"] = columns;
    if (selected) {
        settings["optimizer"] = selected->name;
        settings["lr"] = selected->rate;
        settings["optimizer_options"] = selected->options;
    } else {
        settings["optimizer"] = sgd ? "sgd" : "adam";
        settings["lr"] = param(optimizer, "learning_rate", sgd ? "0.01" : "0.001");
        settings["momentum"] = param(optimizer, "momentum", "0.9");
        settings["nesterov"] = param(optimizer, "nesterov", "false");
        settings["beta1"] = param(optimizer, "beta1", "0.9");
        settings["beta2"] = param(optimizer, "beta2", "0.999");
        settings["epsilon"] = param(optimizer, "epsilon", "1e-8");
    }
    return {"\n# Numeric CSV training settings from the canvas\nCONFIG = " + settings.dump(4, ' ', true) + "\n", {}};
}

inline constexpr char kLoader[] = R"PY(

OBJECTIVE = CONFIG["objective"]
BETA = CONFIG["beta"]
OWN_ROWS = CONFIG.get("answer") == "input"
COLUMNS = CONFIG.get("columns")  # of the Data Loader's pin. None: every one
def load_csv(path, *, include_names=False):
    from array import array
    features, labels = array("f"), array("d" if REGRESSION else "q")
    classes = int(CONFIG["layers"][-1][1])
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        if len(set(header)) != len(header) or not OWN_ROWS and (len(header) < 2 or CONFIG["label"] not in header):
            raise ValueError(f"Expected distinct feature columns and label {CONFIG['label']!r}")
        label = header.index(CONFIG["label"]) if CONFIG["label"] in header else -1
        excluded = dict(CONFIG["excluded"])
        if COLUMNS and not set(COLUMNS) <= set(header):
            raise ValueError(f"The CSV has no column {sorted(set(COLUMNS) - set(header))}")
        indices = [i for i, name in enumerate(header)
                   if i != label and name not in excluded and (not COLUMNS or name in COLUMNS)]
        if not indices:
            raise ValueError("No CSV features remain after applying Data Input column roles")
        if OWN_ROWS and classes != len(indices):
            raise ValueError(f"The model gives back {classes} numbers, and a row has {len(indices)}")
        if any(excluded.get(name) == "weight" for name in header):
            import warnings
            warnings.warn("Weight columns are excluded. Each row has equal weight, as in Studio.")
        for row in rows:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"CSV line {rows.line_num}: wrong column count")
            try:
                target = 0 if OWN_ROWS else (float if REGRESSION else int)(row[label])
                if excluded or OWN_ROWS or COLUMNS:
                    features.extend(float(row[i]) for i in indices)
                else:
                    row.pop(label)
                    features.extend(map(float, row))
            except (ValueError, OverflowError) as exc:
                kind = "numeric target" if REGRESSION else "integer class ID"
                raise ValueError(f"CSV line {rows.line_num}: expected numeric features and {kind}") from exc
            if REGRESSION and not np.isfinite(target):
                raise ValueError(f"CSV line {rows.line_num}: non-finite regression target")
            if not REGRESSION and not 0 <= target < classes:
                raise ValueError(f"CSV line {rows.line_num}: class ID outside [0, {classes})")
            labels.append(target)
    x = np.frombuffer(features, dtype=np.float32).reshape(-1, len(indices))
    y = np.frombuffer(labels, dtype=np.float64 if REGRESSION else np.int64)
    if not len(y) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty, finite float32 features")
    parts = partitions(y)
    if OWN_ROWS:
        y = x  # the same array: Normalize scales both
    elif REGRESSION:
        if np.max(np.abs(y)) > np.finfo(np.float32).max:
            raise ValueError("Regression target outside float32 range")
        # Match [B, 1] logits exactly. [B] would broadcast MSE across rows.
        y = y.astype(np.float32).reshape(-1, 1)
    return (x, y, parts, tuple(header[i] for i in indices)) if include_names else (x, y, parts)


def fit_normalize(x, parts):
    mode = CONFIG["scale"]
    if mode == "none":
        return None
    if mode == "fixed":
        return np.float32(CONFIG["mean"]), np.float32(CONFIG["std"])
    # Pool bounded chunks with the parallel variance formula. Never make
    # a second full training table or let held-out values affect the fit.
    count, mean, m2 = 0, 0.0, 0.0
    stride = max(1, 262144 // x.shape[1])
    for i in range(0, len(x), stride):
        rows = x[i:i+stride][parts[i:i+stride] == 0]
        if not len(rows):
            continue
        if mode == "one":
            rows = rows.reshape(-1, 1)
        n = len(rows)
        delta = rows.mean(axis=0, dtype=np.float64) - mean
        m2 += rows.var(axis=0, dtype=np.float64) * n + delta**2 * count * n / (count + n)
        mean += delta * n / (count + n)
        count += n
    if not count:
        raise ValueError("Normalize requires training rows")
    variance = m2 / count
    std = np.sqrt(variance)
    if mode == "column":
        eps = np.finfo(np.float64).eps
        std[variance <= count * eps * variance + (count * mean * eps)**2] = 1.0
    std = std.astype(np.float32)
    if not (np.isfinite(std) & (std > 0)).all():
        raise ValueError("Normalize requires positive finite training spread")
    return mean.astype(np.float32), std


class FittedModel:
    """Keep the training transform with the model for raw-row inference."""
    def __init__(self, network, stats, columns):
        self.network, self.stats, self.columns = network, stats, columns

    def predict(self, rows, columns=None):
        if columns is not None and tuple(columns) != self.columns:
            raise ValueError("Feature columns changed or were reordered")
        x = np.asarray(rows, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.columns) or not np.isfinite(x).all():
            raise ValueError("Expected finite rows with the training feature width")
        if self.stats is not None:
            mean, std = self.stats
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                x = (x - mean) / std
        return _predict(self.network, np.ascontiguousarray(x))

    def save(self, path):
        """Save for load_inference in this script. Does not include optimizer state."""
        arrays = _weights(self.network)
        if any(v.dtype != np.float32 or not np.isfinite(v).all() for v in arrays.values()):
            raise ValueError("Expected finite float32 model weights")
        mean, std = self.stats if self.stats is not None else ([], [])
        # Keep the exact path requested and never overwrite the training CSV.
        with open(path, "xb") as stream:
            np.savez(stream, contract=_contract(), columns=self.columns,
                     mean=np.atleast_1d(mean).astype(np.float32),
                     std=np.atleast_1d(std).astype(np.float32), **arrays)


def _contract():
    import json
    contract = ["csv-v1", _FRAMEWORK, CONFIG["task"], CONFIG["label"], CONFIG["scale"], CONFIG["layers"]]
    if CONFIG["excluded"]:
        contract.append(CONFIG["excluded"])
    if COLUMNS:
        contract.append(COLUMNS)
    return json.dumps(contract)


def load_inference(path):
    """Reload weights, feature order and fitted scaling without reading training data."""
    with np.load(path, allow_pickle=False) as saved:
        metadata = {"contract", "columns", "mean", "std"}
        if not metadata.issubset(saved.files) or saved["contract"].item() != _contract():
            raise ValueError("Inference file does not match this exported graph")
        names = saved["columns"]
        if names.ndim != 1 or names.dtype.kind != "U" or not names.size or len(set(names)) != names.size:
            raise ValueError("Invalid feature names")
        width = len(names)
        mean, std = saved["mean"], saved["std"]
        count = {"none": 0, "fixed": 1, "one": 1, "column": width}[CONFIG["scale"]]
        if (any(v.shape != (count,) or v.dtype != np.float32 or not np.isfinite(v).all()
                for v in (mean, std)) or np.any(std <= 0)):
            raise ValueError("Invalid normalization statistics")
        model, _ = make_model(width)
        # Materialize lazy dense layers before checking parameter shapes.
        _predict(model, np.zeros((1, width), dtype=np.float32))
        shapes = _shapes(model)
        if set(saved.files) != metadata.union(shapes) or len(saved.files) != len(shapes) + len(metadata):
            raise ValueError("Unexpected or missing inference weights")
        weights = {}
        for key, shape in shapes.items():
            value = saved[key]
            if value.shape != tuple(shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid inference weight {key}")
            weights[key] = value
        _restore(model, weights)
        return FittedModel(model, (mean, std) if count else None, tuple(names.tolist()))


def predict(model, x):
    return model.predict(x) if isinstance(model, FittedModel) else _predict(model, x)


)PY";

inline constexpr char kPyTorch[] = R"PY(

def make_model(width):
    model = GeneratedModel()
    if CONFIG["optimizer"] == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=float(CONFIG["lr"]), momentum=float(CONFIG["momentum"]),
                              nesterov=CONFIG["nesterov"] == "true")
    elif CONFIG["optimizer"] == "adam":
        optimizer = optim.Adam(model.parameters(), lr=float(CONFIG["lr"]),
                               betas=(float(CONFIG["beta1"]), float(CONFIG["beta2"])), eps=float(CONFIG["epsilon"]))
    else:
        optimizer = getattr(optim, CONFIG["optimizer"])(model.parameters(), lr=CONFIG["lr"],
                                                       **CONFIG["optimizer_options"])
    return model, optimizer


def train_batch(model, optimizer, x, y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    output = model(torch.from_numpy(x))
    target = torch.from_numpy(y)
    if OBJECTIVE == "smooth_l1":
        loss = F.smooth_l1_loss(output, target, beta=BETA)
    elif OBJECTIVE == "huber":
        loss = F.huber_loss(output, target, delta=BETA)
    elif OBJECTIVE == "l1":
        loss = F.l1_loss(output, target)
    else:
        loss = F.mse_loss(output, target) if REGRESSION else F.cross_entropy(output, target)
    loss.backward()
    optimizer.step()
    return loss.detach().item()


@torch.no_grad()
def _predict(model, x):
    model.eval()
    return model(torch.from_numpy(x)).cpu().numpy()


_FRAMEWORK = "pytorch"


def _weights(model):
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def _shapes(model):
    return {k: v.shape for k, v in model.state_dict().items()}


def _restore(model, weights):
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
)PY";

inline constexpr char kPyCyxWiz[] = R"PY(
def make_model(width):
    _prepare_device()
    model = cx.Sequential()
    for kind, value in CONFIG["layers"]:
        if kind == "dense":
            model.add_linear(width, int(value))
            width = int(value)
        elif kind == "relu":
            model.add_relu()
        elif kind == "sigmoid":
            model.add_sigmoid()
        elif kind == "tanh":
            model.add_tanh()
        elif kind == "dropout":
            model.add_dropout(float(value))
    if CONFIG["optimizer"] == "sgd":
        optimizer = cx.SGD(float(CONFIG["lr"]), momentum=float(CONFIG["momentum"]),
                           nesterov=CONFIG["nesterov"] == "true")
    elif CONFIG["optimizer"] == "adam":
        optimizer = cx.Adam(float(CONFIG["lr"]), float(CONFIG["beta1"]),
                            float(CONFIG["beta2"]), float(CONFIG["epsilon"]))
    elif CONFIG["optimizer"] == "Adadelta":
        optimizer = cx.Adadelta(**CONFIG["optimizer_options"])
        optimizer.set_learning_rate(CONFIG["lr"])
    elif CONFIG["optimizer"] == "LAMB":
        optimizer = cx.LAMB(CONFIG["lr"], **CONFIG["optimizer_options"])
    else:
        optimizer = cx.DenseOptimizer(getattr(cx.OptimizerType, CONFIG["optimizer"]),
                                      CONFIG["lr"], CONFIG["optimizer_options"])
    return model, optimizer


def train_batch(model, optimizer, x, y):
    if OBJECTIVE == "smooth_l1":
        criterion = cx.SmoothL1Loss(beta=BETA)
    elif OBJECTIVE == "huber":
        criterion = cx.HuberLoss(delta=BETA)
    elif OBJECTIVE == "l1":
        criterion = cx.L1Loss()
    else:
        criterion = cx.MSELoss() if REGRESSION else cx.CrossEntropyLoss()
    loss = model.train_batch(cx.Tensor.from_numpy(x), cx.Tensor.from_numpy(y), criterion, optimizer)
    return float(loss.to_numpy().item())


def _predict(model, x):
    return model.predict(cx.Tensor.from_numpy(x)).to_numpy()


_FRAMEWORK = "pycyxwiz"


def _weights(model):
    return {k: v.to_numpy() for k, v in model.get_parameters().items()}


def _shapes(model):
    return {k: v.shape() for k, v in model.get_parameters().items()}


def _restore(model, weights):
    model.set_parameters({k: cx.Tensor.from_numpy(v) for k, v in weights.items()})
)PY";

inline constexpr char kTensorFlow[] = R"PY(
    if CONFIG["optimizer"] == "sgd":
        optimizer = tf.keras.optimizers.SGD(learning_rate=float(CONFIG["lr"]), momentum=float(CONFIG["momentum"]),
                                            nesterov=CONFIG["nesterov"] == "true")
    elif CONFIG["optimizer"] == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=float(CONFIG["lr"]), beta_1=float(CONFIG["beta1"]),
                                             beta_2=float(CONFIG["beta2"]), epsilon=float(CONFIG["epsilon"]))
    else:
        optimizer = getattr(tf.keras.optimizers, CONFIG["optimizer"])(learning_rate=CONFIG["lr"],
                                                                      **CONFIG["optimizer_options"])
    return network, optimizer


def train_batch(model, optimizer, x, y):
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        if OBJECTIVE == "l1" or (OBJECTIVE == "smooth_l1" and BETA == 0):
            loss = tf.reduce_mean(tf.abs(logits - y))
        elif OBJECTIVE in ("huber", "smooth_l1"):
            distance = tf.abs(logits - y)
            quadratic = tf.minimum(distance, BETA)
            loss = tf.reduce_mean(0.5 * tf.square(quadratic) + BETA * (distance - quadratic))
            if OBJECTIVE == "smooth_l1":
                loss = loss / BETA
        elif REGRESSION:
            loss = tf.reduce_mean(tf.math.squared_difference(logits, y))
        else:
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits))
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return float(loss.numpy())


def _predict(model, x):
    return model(x, training=False).numpy()


def _weights(model):
    return {f"w{i}": w for i, w in enumerate(model.get_weights())}


def _shapes(model):
    return {f"w{i}": w.shape for i, w in enumerate(model.weights)}


def _restore(model, weights):
    model.set_weights([weights[f"w{i}"] for i in range(len(weights))])
)PY";

inline constexpr char kRun[] = R"PY(

def evaluate(model, x, y, rows):
    if not len(rows):
        return None
    total = 0.0
    size = int(CONFIG["batch_size"])
    for start in range(0, len(rows), size):
        ix = rows[start:start+size]
        output = predict(model, x[ix])
        if REGRESSION:
            errors = output.astype(np.float64) - y[ix]
            total += (np.abs(errors) if OBJECTIVE == "l1" else np.square(errors)).sum() / errors.shape[1]
        else:
            total += int((output.argmax(axis=1) == y[ix]).sum())
    return total / len(rows)


def train_csv(path, *, save_to=None):
    x, y, parts, columns = load_csv(path, include_names=True)
    stats = fit_normalize(x, parts)
    if stats is not None:
        x -= stats[0]
        x /= stats[1]
        if not np.isfinite(x).all():
            raise ValueError("Normalize produced non-finite features")
    metric = ("mae" if OBJECTIVE == "l1" else "mse") if REGRESSION else "accuracy"
    model, optimizer = make_model(x.shape[1])
    val = np.flatnonzero(parts == 1)
    epochs = int(CONFIG["epochs"])
    if epochs <= 0:
        raise ValueError("Data Loader epochs must be positive")
    frequency = int(CONFIG["validation_freq"])
    for epoch in range(1, epochs + 1):
        total, seen = 0.0, 0
        for ix in train_batches(parts, epoch):
            loss = train_batch(model, optimizer, x[ix], y[ix])
            if not np.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in epoch {epoch}")
            total += len(ix) * loss
            seen += len(ix)
        print(f"Epoch {epoch}/{epochs} loss={total / seen:.6f}", end="")
        if len(val) and frequency > 0 and epoch % frequency == 0:
            print(f" validation_{metric}={evaluate(model, x, y, val):.4f}", end="")
        print()
    score = evaluate(model, x, y, np.flatnonzero(parts == 2))
    if score is not None:
        print(f"test_{metric}={score:.4f}")
    fitted = FittedModel(model, stats, columns)
    if save_to is not None:
        fitted.save(save_to)
    return fitted if stats is not None else model


if __name__ == "__main__":
    import sys
    if getattr(sys, "cyxwiz_engine", False):
        # Studio runs scripts in a shared interpreter. Its argv can belong
        # to a previous script, including an unrelated CSV or output path.
        if not CONFIG["path"]:
            raise ValueError("Choose a CSV file on Data Input before running in Studio")
        trained_model = train_csv(CONFIG["path"])
    else:
        import argparse
        parser = argparse.ArgumentParser(description="Train the exported CSV model")
        parser.add_argument("csv", nargs="?", default=CONFIG["path"], help="CSV path (overrides the graph source)")
        parser.add_argument("--save-inference", help="New file for load_inference(path).predict(rows, columns)")
        args = parser.parse_args()
        if not args.csv:
            parser.error("Supply a CSV path")
        trained_model = train_csv(args.csv, save_to=args.save_inference)
)PY";

inline std::string Script(const Recipe& recipe, CodeFramework framework) {
    std::string code = recipe.settings + code_export::kPythonPartition + kLoader;
    switch (framework) {
        case CodeFramework::PyTorch: code += kPyTorch; break;
        case CodeFramework::PyCyxWiz: code += code_export::kPrepareDevice; code += kPyCyxWiz; break;
        case CodeFramework::TensorFlow:
        case CodeFramework::Keras:
            code += "\n\ndef make_model(width):\n    network = ";
            code += framework == CodeFramework::TensorFlow ? "GeneratedModel()" : "keras.models.clone_model(model)";
            code += kTensorFlow;
            code += framework == CodeFramework::TensorFlow ? "\n_FRAMEWORK = 'tensorflow'\n" : "\n_FRAMEWORK = 'keras'\n";
            break;
    }
    return code + kRun;
}

}  // namespace cyxwiz::csv_export
