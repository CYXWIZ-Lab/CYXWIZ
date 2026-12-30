#include "update_history.h"

#include "debug_run_paths.h"
#include "studio_optimizer_presentation.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

namespace cyxwiz::update_history {
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Branch, node, pin, source, output, loss, label, weight, gradient, reduced,
                                  has_reduced, mean)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Attribution, module, node, call, shape, heads)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Batch, batch, weight, gradient)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Parameter, name, note, module, node, call, step, shape, before, after,
                                  gradient, first, second, applied, frozen, no_decay, batches)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Step, epoch, batch, last_batch, before_step, after_step, total_batches,
                                  accumulated, run, optimizer, note, lr, l1, l2, clip, norm, beta1, beta2,
                                  epsilon, momentum, weight_decay, capture_ms, bytes, omitted, mean, joint,
                                  nesterov, revision, parameters, branches, branch_note)

namespace {
namespace fs = std::filesystem;
constexpr size_t kFileLimit = 512 * 1024;
fs::path File(const std::string& run, int epoch) {
    if (epoch < 1 || epoch > kEpochs || run.empty() || run.size() > 256 || run == "." || run == ".." ||
        run.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") != std::string::npos)
        return {};
    const auto root = GetDebugRunStoreRoot();
    if (root.empty()) return {};
    return root / run / "layers" / ("update-" + std::to_string(epoch) + ".cbor");
}

bool Valid(const Step& s) {
    if (s.batch != 1 || s.last_batch < s.batch || s.accumulated != s.last_batch ||
        s.before_step < 0 || s.after_step <= 0 || s.after_step - 1 != s.before_step ||
        (s.total_batches > 0 && s.last_batch > s.total_batches) ||
        s.optimizer.empty() || s.optimizer.size() > 128 || s.note.size() > 512 || s.branch_note.size() > 512 ||
        s.parameters.empty() || s.parameters.size() > kParameters || s.branches.size() > s.parameters.size() ||
        (s.accumulated != 1 && !s.branches.empty())) return false;
    for (double x : {s.lr, s.l1, s.l2, s.clip, s.beta1, s.beta2, s.epsilon,
                     s.momentum, s.weight_decay, s.capture_ms})
        if (!std::isfinite(x) || x < 0) return false;
    if (s.clip > 0 && s.norm < 0) return false;

    std::set<std::string> names;
    for (const auto& p : s.parameters) {
        auto parsed = studio_optimizer::ParseParameter(p.name);
        if (p.name.size() > 256 || p.note.size() > 512 || !parsed || p.module < 0 ||
            parsed->module != static_cast<size_t>(p.module) || p.node < 0 || p.call != 1 ||
            !names.insert(p.name).second || p.shape.empty() || p.shape.size() > 16 ||
            p.step < -1 || p.step > s.after_step) return false;
        size_t elements = 1;
        for (size_t n : p.shape) {
            if (!n || elements > std::numeric_limits<size_t>::max() / n) return false;
            elements *= n;
        }
        const size_t n = std::min(kValues, elements);
        if (p.before.size() != n || p.after.size() != n || p.batches.size() > kBatches ||
            p.batches.size() > static_cast<size_t>(s.accumulated)) return false;
        for (const auto* v : {&p.gradient, &p.first, &p.second, &p.applied})
            if (!v->empty() && v->size() != n) return false;
        if (p.frozen && (!p.applied.empty() || !p.first.empty() || !p.second.empty() || p.step != -1)) return false;
        int prev = 0;
        for (const auto& b : p.batches) {
            if (b.batch <= prev || b.batch > s.last_batch || b.gradient.size() != n ||
                !std::isfinite(b.weight) || b.weight < 0) return false;
            prev = b.batch;
        }
    }
    for (const auto& [key, a] : s.branches) {
        const auto match = std::find_if(s.parameters.begin(), s.parameters.end(),
                                        [&](const auto& p) { return p.name == key; });
        if (match == s.parameters.end() || match->frozen || match->gradient.empty() ||
            match->shape != a.shape || match->node != a.node || match->module != a.module ||
            match->call != a.call || a.heads.size() < 2 || a.heads.size() > kHeads) return false;
        std::set<int> losses, consumers;
        for (const auto& h : a.heads) {
            if (h.node < 0 || h.pin < 0 || h.loss < 0 || h.source < 0 || h.output < 0 ||
                h.source != a.heads.front().source || h.output != a.heads.front().output ||
                !losses.insert(h.loss).second || !consumers.insert(h.node).second ||
                h.label.size() > 256 || !std::isfinite(h.weight) || h.weight <= 0 ||
                (h.has_reduced && !std::isfinite(h.reduced)) ||
                h.gradient.size() != match->before.size()) return false;
        }
    }
    return true;
}
}  // namespace

// Separate from backward evidence: an incomplete window or an oversized recording never
// replaces a valid backward trace. Readers see the whole optimizer step or no step.
bool Save(const Step& step) {
    const auto file = File(step.run, step.epoch);
    if (file.empty() || !Valid(step)) return false;
    nlohmann::json data = step;
    data["version"] = 1;
    const auto bytes = nlohmann::json::to_cbor(data);
    if (bytes.size() > kFileLimit) return false;
    std::filesystem::create_directories(file.parent_path());
    auto tmp = file;
    tmp += ".tmp";
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(tmp, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    stream.close();
    std::filesystem::rename(tmp, file);
    return true;
}

std::optional<Step> Load(const std::string& run, int epoch) {
    const auto file = File(run, epoch);
    std::error_code ec;
    if (file.empty() || !std::filesystem::is_regular_file(file, ec)) return {};
    if (std::filesystem::file_size(file, ec) > kFileLimit || ec)
        throw std::runtime_error("Cannot read oversized or inaccessible optimizer history");
    std::ifstream stream(file, std::ios::binary);
    const auto data = nlohmann::json::from_cbor(stream);
    if (data.at("version") != 1 || data.at("run") != run || data.at("epoch") != epoch)
        throw std::runtime_error("Optimizer history does not match this run and epoch");
    auto step = data.get<Step>();
    if (!Valid(step)) throw std::runtime_error("Invalid optimizer history");
    return step;
}
}  // namespace cyxwiz::update_history
