#include "rolling_capture.h"
#include "debug_run_paths.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <type_traits>

namespace cyxwiz::rolling {
namespace {
namespace fs = std::filesystem;
constexpr uint32_t kVersion = 0x31574352; // RCW1, little-endian.
struct Header {
    uint64_t revision, dropped, reads, bytes;
    double capture_ms, paused_ms;
    std::array<char, 64> run, project;
    uint32_t magic, flags;
    int32_t layer, node, pin, call, condition;
    float threshold;
    int32_t before, after, kib, keep, state, hit, start, rows, values;
    float prior;
    uint32_t reserved[2];
};
static_assert(sizeof(Header) == kHeader && std::is_trivially_copyable_v<Header>);
static_assert(std::is_trivially_copyable_v<Row>);

fs::path Path(const std::string &run) {
    if (run.empty() || run.size() > 64 || run == "." || run == ".." ||
        run.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") !=
            std::string::npos)
        return {};
    const auto root = GetDebugRunStoreRoot();
    return root.empty() ? fs::path{} : root / run / "rolling.bin";
}

bool Valid(const Window &w) {
    const auto &p = w.plan;
    const auto &t = w.target;
    if (w.hit < 0 || w.hit >= int(w.rows.size()) || w.hit > p.before || w.rows.size() > 25 || w.project.empty() ||
        w.project.size() > 64 || t.pin < 0 || t.node < 0 || t.call < 0 || t.rule.condition < 0 ||
        t.rule.condition > 2 || !std::isfinite(t.rule.threshold) || (t.returning && !t.backward) ||
        p.before < 0 || p.before > 16 || p.after < 0 || p.after > 8 || p.kib < 1 || p.kib > 512 ||
        p.keep < Keep::Page || p.keep > Keep::Summary ||
        (w.state != State::Complete && w.state != State::Partial && w.state != State::Ended) ||
        !std::isfinite(w.capture_ms) || w.capture_ms < 0 || !std::isfinite(w.paused_ms) || w.paused_ms < 0)
        return false;
    const auto &hit = w.rows[w.hit];
    if (!hit.Observed() || hit.offset < 0 || size_t(hit.offset) >= hit.Count() ||
        hit.status != int(PinStatus::Matched) || (w.safe && !std::isfinite(hit.value)) ||
        (t.rule.condition == 2 && std::isfinite(hit.value)) ||
        (t.rule.condition == 1 && !(hit.value > t.rule.threshold)) || (t.rule.condition == 0 && hit.offset != 0))
        return false;
    const auto b = w.Budget();
    if (w.hit > b.before || w.Later() > b.after || (w.Later() && !w.safe) ||
        (w.state == State::Complete && w.Later() != b.after) ||
        w.start != (b.values && b.values != hit.Count() ? hit.offset / 64 * 64 : 0) ||
        (w.values ? w.values->size() : 0) != b.values || w.Used() > b.total)
        return false;
    if (b.values &&
        std::bit_cast<uint32_t>((*w.values)[hit.offset - w.start]) != std::bit_cast<uint32_t>(hit.value))
        return false;
    const Row *prev = nullptr;
    for (const auto &r : w.rows) {
        if (r.epoch < 1 || r.batch < 1 || r.updates < 0 ||
            (prev && (r.epoch < prev->epoch || (r.epoch == prev->epoch && r.batch <= prev->batch) ||
                      r.updates < prev->updates)))
            return false;
        if (r.Observed() && (!r.Count() || r.order < 1 || r.call < 1 || (t.call && r.call != t.call)))
            return false;
        if (&r != &hit && r.offset != -1) return false;
        if (r.status < 0 || r.status > int(PinStatus::Stepped)) return false;
        prev = &r;
    }
    return true;
}
} // namespace

bool Save(const Window &w) {
    const auto path = Path(w.run);
    if (path.empty() || !Valid(w) || std::endian::native != std::endian::little) return false;
    Header h{};
    const auto &t = w.target;
    h.magic = kVersion;
    std::copy(w.run.begin(), w.run.end(), h.run.begin());
    std::copy(w.project.begin(), w.project.end(), h.project.begin());
    h.revision = w.revision;
    h.dropped = w.dropped;
    h.reads = w.reads;
    h.bytes = w.bytes;
    h.capture_ms = w.capture_ms;
    h.paused_ms = w.paused_ms;
    h.flags = unsigned(t.backward) | (unsigned(t.returning) << 1) | (unsigned(w.safe) << 2) |
              (unsigned(w.prior.has_value()) << 3);
    h.prior = w.prior.value_or(0);
    h.layer = t.layer == kGraphWatch ? -1 : int(t.layer);
    h.node = t.node;
    h.pin = t.pin;
    h.call = t.call;
    h.condition = t.rule.condition;
    h.threshold = t.rule.threshold;
    h.before = w.plan.before;
    h.after = w.plan.after;
    h.kib = w.plan.kib;
    h.keep = int(w.plan.keep);
    h.state = int(w.state);
    h.hit = w.hit;
    h.start = w.start;
    h.rows = int(w.rows.size());
    h.values = w.values ? int(w.values->size()) : 0;
    std::error_code ec;
    // Never create an orphan attachment for a transient or aborted run.
    if (!fs::is_regular_file(path.parent_path() / "layers" / "training.json", ec) || fs::exists(path, ec) || ec)
        return false;
    auto temp = path;
    temp += ".tmp";
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char *>(&h), sizeof h);
    out.write(reinterpret_cast<const char *>(w.rows.data()), h.rows * int(kSummary));
    if (h.values) out.write(reinterpret_cast<const char *>(w.values->data()), h.values * 4);
    out.close();
    if (out) fs::rename(temp, path, ec);
    if (out && !ec) return true;
    fs::remove(temp, ec);
    return false;
}

std::optional<Window> Load(const std::string &run, const StudioRecording &graph) {
    const auto path = Path(run);
    if (path.empty() || graph.project.empty() || graph.project.size() > 64) return {};
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const std::streamoff length = in.tellg();
    if (length < 352 || length > 512 * 1024) return {};
    in.seekg(0);
    Header h{};
    in.read(reinterpret_cast<char *>(&h), sizeof h);
    auto matches = [](const auto &a, const auto &text) {
        return std::equal(text.begin(), text.end(), a.begin()) &&
               std::all_of(a.begin() + text.size(), a.end(), [](char c) { return c == 0; });
    };
    if (!in || h.magic != kVersion || h.flags > 15 || h.rows < 1 || h.rows > 25 || h.values < 0 ||
        h.values > 131072 || length != 256 + h.rows * 96 + h.values * 4 || !matches(h.run, run) ||
        !matches(h.project, graph.project) || h.revision != graph.revision)
        return {};
    const auto *n = graph.Find(h.node);
    if (!n || std::none_of(n->pins.begin(), n->pins.end(),
                           [&](const auto &port) { return port[0] == !(h.flags & 2) && port[1] == h.pin; }))
        return {};
    Window w;
    w.run = run;
    w.project = graph.project;
    w.revision = h.revision;
    w.dropped = h.dropped;
    w.bytes = h.bytes;
    w.reads = h.reads;
    w.capture_ms = h.capture_ms;
    w.paused_ms = h.paused_ms;
    w.target = {h.node,
                h.layer < 0 ? kGraphWatch : size_t(h.layer),
                bool(h.flags & 1),
                {h.condition, h.threshold, true},
                h.pin,
                bool(h.flags & 2),
                h.call};
    w.safe = (h.flags & 4) != 0;
    if (h.flags & 8) w.prior = h.prior;
    w.plan = {h.before, h.after, h.kib, Keep(h.keep)};
    w.state = State(h.state);
    w.hit = h.hit;
    w.start = h.start;
    w.saved = true;
    w.rows.resize(h.rows);
    in.read(reinterpret_cast<char *>(w.rows.data()), h.rows * 96);
    if (h.values) {
        auto values = std::make_shared<std::vector<float>>(h.values);
        in.read(reinterpret_cast<char *>(values->data()), h.values * 4);
        w.values = std::move(values);
    }
    if (!in || !Valid(w)) return {};
    return w;
}
} // namespace cyxwiz::rolling
