#pragma once

#include "code_export.h"
#include "loss_node_types.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyxwiz::csv_export {

// Only the direct numeric CSV -> Split -> Loader -> dense classifier recipe.
// Keep graph topology and property selection here. The emitted script depends
// only on the chosen framework, NumPy and the Python standard library.
struct Recipe {
    std::string settings;
    std::string error;
};

inline Recipe Read(const std::vector<const gui::MLNode*>& order, const std::vector<gui::NodeLink>& links) {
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
        order[end - 2]->type != NodeType::CrossEntropyLoss || order[end - 1]->type != NodeType::Adam) return {};
    const auto& input = *order[0];
    const auto& split = *order[1];
    const auto& loader = *order[2];
    const auto& loss = *order[end - 2];
    const auto& adam = *order[end - 1];
    if (param(input, "file_type", "") != "csv" || param(input, "source_type", "file") != "file") return {};

    nlohmann::json layers = nlohmann::json::array();
    for (size_t i = 3; i < end - 2; ++i) {
        const auto& layer = *order[i];
        switch (layer.type) {
            case NodeType::Dense: layers.push_back({"dense", param(layer, "units", "64")}); break;
            case NodeType::ReLU: layers.push_back({"relu", ""}); break;
            case NodeType::Dropout: layers.push_back({"dropout", param(layer, "rate", "0.5")}); break;
            default: return {};
        }
    }

    // Sorted order alone is insufficient. Check the actual feature and target wires.
    std::unordered_map<int, size_t> position;
    for (size_t i = 0; i < end; ++i) position.emplace(order[i]->id, i);
    std::vector<bool> connected(end);
    bool labels = false;
    for (const auto& link : links) {
        const auto it = position.find(link.to_node);
        if (it == position.end()) continue;
        const size_t i = it->second;
        const auto& dest = *order[i];
        if (link.to_node == loss.id && link.from_node == loader.id && loader.outputs.size() > 1 &&
            loss.inputs.size() > 1 && link.from_pin == loader.outputs[1].id && link.to_pin == loss.inputs[1].id) {
            if (labels) return {};
            labels = true;
            continue;
        }
        if (i == 0 || connected[i] || link.from_node != order[i - 1]->id || dest.inputs.empty() ||
            order[i - 1]->outputs.empty() || link.to_pin != dest.inputs.front().id ||
            link.from_pin != order[i - 1]->outputs.front().id) return {};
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
        const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
        return result.ec == std::errc{} && result.ptr == value.data() + value.size() && parsed == 0;
    };
    if (label.empty()) return {{}, "CSV classifier requires a named label column."};
    if (param(input, "has_header", "true") != "true" || param(input, "delimiter", ",") != "," ||
        param(split, "parts_of", "rows") != "rows" || param(loader, "grad_accum_steps", "1") != "1" ||
        param(adam, "lr_schedule", "none") != "none" || param(loss, "reduction", "mean") != "mean" ||
        param(loss, "class_weight", "none") != "none" || param(loss, "ignore_index", "-100") != "-100" ||
        !zero(loss, "label_smoothing") || LossWeightOf(loss.parameters).value_or(0.0f) != 1.0f ||
        !zero(adam, "grad_clip_norm") || !zero(adam, "weight_decay"))
        return {{}, "CSV classifier requires a comma-separated header, row split, one batch per Adam update "
                    "and unweighted mean cross entropy."};

    // These are strings (also for numeric fields). JSON quoting keeps paths
    // and column names data, even with quotes, backslashes or newlines.
    nlohmann::json settings = {
        {"path", param(input, "file_path", "")}, {"label", label}, {"layers", layers},
        {"ratios", {param(split, "train_ratio", "0.8"), param(split, "val_ratio", "0.1"),
                    param(split, "test_ratio", "0.1")}},
        {"stratified", param(split, "stratified", "true")}, {"split_shuffle", param(split, "shuffle", "true")},
        {"split_seed", param(split, "seed", "42")}, {"seed", param(loader, "seed", "42")},
        {"batch_size", param(loader, "batch_size", "32")}, {"epochs", param(loader, "epochs", "10")},
        {"validation_freq", param(loader, "validation_freq", "1")},
        {"shuffle", param(loader, "shuffle", "true")}, {"drop_last", param(loader, "drop_last", "false")},
        {"lr", param(adam, "learning_rate", "0.001")}, {"beta1", param(adam, "beta1", "0.9")},
        {"beta2", param(adam, "beta2", "0.999")}, {"epsilon", param(adam, "epsilon", "1e-8")}
    };
    return {"\n# Numeric CSV classifier settings from the canvas\nCONFIG = " + settings.dump(4, ' ', true) + "\n", {}};
}

inline constexpr char kLoader[] = R"PY(
import csv
import numpy as np

_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _mix(x):
    x &= _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


def _split_words(seed):
    # std::mt19937_64 as used by SplitAssigner. NumPy's MT19937 is 32-bit.
    state = [seed]
    for i in range(1, 312):
        last = state[-1]
        state.append((6364136223846793005 * (last ^ (last >> 62)) + i) & _MASK)
    while True:
        for i in range(312):
            z = (state[i] & 0xFFFFFFFF80000000) | (state[(i+1) % 312] & 0x7FFFFFFF)
            x = state[(i+156) % 312] ^ (z >> 1) ^ (0xB5026F5AA96619E9 if z & 1 else 0)
            state[i] = x
            x ^= (x >> 29) & 0x5555555555555555
            x ^= (x << 17) & 0x71D67FFFEDA60000
            x ^= (x << 37) & 0xFFF7EEE000000000
            yield x ^ (x >> 43)


def partitions(y):
    # Match split_partitioning.h, including largest-remainder ties and
    # class numbering by first appearance, independent of epoch shuffling.
    seed = int(CONFIG["split_seed"])
    ratios = np.asarray(CONFIG["ratios"], dtype=np.float32)
    if not np.isfinite(ratios).all() or min(ratios) < 0 or max(ratios) > 1 or ratios[0] <= 0:
        raise ValueError("Invalid Data Split ratios")
    ratios = (ratios / ratios.sum()).astype(np.float64)
    groups = {}
    stratified = CONFIG["stratified"] == "true"
    ids = [groups.setdefault(int(v) if stratified else 0, len(groups)) for v in y]
    sizes = np.bincount(ids)
    exact = len(y) * ratios
    need = exact.astype(np.int64)
    for p in np.argsort(need - exact, kind="stable")[:len(y) - need.sum()]:
        need[p] += 1
    if not need[0]:
        need[1 + np.argmax(need[1:])] -= 1
        need[0] = 1
    exact = sizes[:, None] * ratios
    counts = exact.astype(np.int64)
    need -= counts.sum(axis=0)
    left = sizes - counts.sum(axis=1)
    order = sorted((counts[c, p] - exact[c, p], _mix((seed << 32) + c + _GOLDEN), c, p)
                   for c in range(len(sizes)) for p in range(3))
    for _, _, c, p in order:
        if left[c] and need[p] > 0:
            counts[c, p] += 1
            left[c] -= 1
            need[p] -= 1
    for c, n in enumerate(left):
        for _ in range(n):
            p = need.argmax()
            counts[c, p] += 1
            need[p] -= 1
    if not counts[:, 0].sum():
        c, p = divmod(int(counts[:, 1:].argmax()), 2)
        counts[c, p+1] -= 1
        counts[c, 0] += 1

    words = _split_words(seed)
    result = np.empty(len(y), dtype=np.int8)
    for i, c in enumerate(ids):
        train, val, test = map(int, counts[c])
        total = train + val + test
        draw = 0
        if CONFIG["split_shuffle"] == "true":
            limit = _MASK - _MASK % total
            word = next(words)
            while word >= limit:
                word = next(words)
            draw = word % total
        p = 0 if draw < train else 1 if draw < train + val else 2
        result[i] = p
        counts[c, p] -= 1
    return result


def load_csv(path):
    from array import array
    features, labels = array("f"), array("q")
    classes = int(CONFIG["layers"][-1][1])
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        if len(header) < 2 or len(set(header)) != len(header) or CONFIG["label"] not in header:
            raise ValueError(f"Expected distinct feature columns and label {CONFIG['label']!r}")
        label = header.index(CONFIG["label"])
        for row in rows:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"CSV line {rows.line_num}: wrong column count")
            try:
                target = int(row.pop(label))
                features.extend(map(float, row))
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"CSV line {rows.line_num}: expected numeric features and integer class ID") from exc
            if not 0 <= target < classes:
                raise ValueError(f"CSV line {rows.line_num}: class ID outside [0, {classes})")
            labels.append(target)
    x = np.frombuffer(features, dtype=np.float32).reshape(-1, len(header)-1)
    y = np.frombuffer(labels, dtype=np.int64)
    if not len(y) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty, finite float32 features")
    return x, y, partitions(y)


def train_batches(parts, epoch):
    rows = np.flatnonzero(parts == 0)
    size = int(CONFIG["batch_size"])
    if size <= 0:
        raise ValueError("Data Loader batch_size must be positive")
    if CONFIG["shuffle"] == "true":
        # TrainingEpochSeed and portable::Shuffle for in-memory Arrow rows.
        seed = _mix(int(CONFIG["seed"]) + _GOLDEN * (epoch + 1))
        words = np.random.RandomState(seed & 0xFFFFFFFF)
        for i in range(len(rows), 1, -1):
            product = int(words.randint(1 << 32, dtype=np.uint32)) * i
            while (product & 0xFFFFFFFF) < (1 << 32) % i:
                product = int(words.randint(1 << 32, dtype=np.uint32)) * i
            j = product >> 32
            rows[i-1], rows[j] = rows[j], rows[i-1]
    stop = len(rows)
    if CONFIG["drop_last"] == "true":
        stop -= stop % size
    if not stop:
        raise ValueError("Data Loader produces no training batches. Check drop_last and batch_size.")
    for start in range(0, stop, size):
        yield rows[start:start+size]
)PY";

inline constexpr char kPyTorch[] = R"PY(

def make_model(width):
    model = GeneratedModel()
    optimizer = optim.Adam(model.parameters(), lr=float(CONFIG["lr"]),
                           betas=(float(CONFIG["beta1"]), float(CONFIG["beta2"])), eps=float(CONFIG["epsilon"]))
    return model, optimizer


def train_batch(model, optimizer, x, y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(torch.from_numpy(x)), torch.from_numpy(y))
    loss.backward()
    optimizer.step()
    return loss.detach().item()


@torch.no_grad()
def predict(model, x):
    model.eval()
    return model(torch.from_numpy(x)).cpu().numpy()
)PY";

inline constexpr char kPyCyxWiz[] = R"PY(

def make_model(width):
    model = cx.Sequential()
    for kind, value in CONFIG["layers"]:
        if kind == "dense":
            model.add_linear(width, int(value))
            width = int(value)
        elif kind == "relu":
            model.add_relu()
        elif kind == "dropout":
            model.add_dropout(float(value))
    optimizer = cx.Adam(float(CONFIG["lr"]), float(CONFIG["beta1"]),
                        float(CONFIG["beta2"]), float(CONFIG["epsilon"]))
    return model, optimizer


def train_batch(model, optimizer, x, y):
    model.train()
    criterion = cx.CrossEntropyLoss()
    target = cx.Tensor.from_numpy(y)
    logits = model.forward(cx.Tensor.from_numpy(x))
    loss = criterion.forward(logits, target)
    model.backward(criterion.backward(logits, target))
    model.update_parameters(optimizer)
    return float(loss.to_numpy().item())


def predict(model, x):
    model.eval()
    return model.forward(cx.Tensor.from_numpy(x)).to_numpy()
)PY";

inline constexpr char kTensorFlow[] = R"PY(
    optimizer = tf.keras.optimizers.Adam(learning_rate=float(CONFIG["lr"]), beta_1=float(CONFIG["beta1"]),
                                         beta_2=float(CONFIG["beta2"]), epsilon=float(CONFIG["epsilon"]))
    return network, optimizer


def train_batch(model, optimizer, x, y):
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits))
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return float(loss.numpy())


def predict(model, x):
    return model(x, training=False).numpy()
)PY";

inline constexpr char kRun[] = R"PY(

def accuracy(model, x, y, rows):
    if not len(rows):
        return None
    correct = 0
    size = int(CONFIG["batch_size"])
    for start in range(0, len(rows), size):
        ix = rows[start:start+size]
        correct += int((predict(model, x[ix]).argmax(axis=1) == y[ix]).sum())
    return correct / len(rows)


def train_csv(path):
    x, y, parts = load_csv(path)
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
            print(f" validation_accuracy={accuracy(model, x, y, val):.4f}", end="")
        print()
    score = accuracy(model, x, y, np.flatnonzero(parts == 2))
    if score is not None:
        print(f"test_accuracy={score:.4f}")
    return model


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the exported CSV classifier")
    parser.add_argument("csv", nargs="?", default=CONFIG["path"], help="CSV path (overrides the graph source)")
    args = parser.parse_args()
    if not args.csv:
        parser.error("Supply a CSV path")
    trained_model = train_csv(args.csv)
)PY";

inline std::string Script(const Recipe& recipe, CodeFramework framework) {
    std::string code = recipe.settings + kLoader;
    switch (framework) {
        case CodeFramework::PyTorch: code += kPyTorch; break;
        case CodeFramework::PyCyxWiz: code += kPyCyxWiz; break;
        case CodeFramework::TensorFlow:
        case CodeFramework::Keras:
            code += "\n\ndef make_model(width):\n    network = ";
            code += framework == CodeFramework::TensorFlow ? "GeneratedModel()" : "keras.models.clone_model(model)";
            code += kTensorFlow;
            break;
    }
    return code + kRun;
}

}  // namespace cyxwiz::csv_export
