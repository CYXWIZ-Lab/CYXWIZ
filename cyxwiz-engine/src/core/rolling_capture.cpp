#include "rolling_capture.h"
#include "debug_host_read.h"
#include "tensor_watch.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <spdlog/spdlog.h>
#include <stdexcept>

namespace cyxwiz::rolling {
namespace {
using Clock = std::chrono::steady_clock;
double Millis(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
} // namespace

Allocation Allocate(Plan p, size_t count, size_t match) {
    const size_t cap = size_t(std::clamp(p.kib, 1, 512)) * 1024;
    const size_t page = match < count ? std::min(kPage, count - match / kPage * kPage) : 0;
    const size_t values = p.keep == Keep::Summary                                           ? 0
                          : p.keep == Keep::Full && count <= (cap - kHeader - kSummary) / 4 ? count
                                                                                            : page;
    const int room = int((cap - kHeader - values * 4) / kSummary) - 1;
    const int after = std::min(std::clamp(p.after, 0, 8), room);
    const int before = std::min(std::clamp(p.before, 0, 16), room - after);
    return {before, after, values, kHeader + values * 4 + kSummary * (before + 1 + after)};
}

size_t Row::Count() const {
    if (rank <= 0 || rank > int(shape.size())) return 0;
    size_t n = 1;
    for (int j = 0; j < rank; ++j) {
        if (!shape[j] || n > INT_MAX / shape[j]) return 0;
        n *= shape[j];
    }
    return n;
}

Allocation Window::Budget() const {
    if (hit >= 0) return Allocate(plan, rows[hit].Count(), rows[hit].offset);
    if (!rows.empty() && rows.back().Observed()) return Allocate(plan, rows.back().Count());
    return Allocate(plan, kPage);
}

bool Window::CanFollow() const {
    return state == State::Paused && hit >= 0 && safe && Budget().after > 0;
}

Recorder::Recorder(LiveWatch target, Plan plan) {
    if (target.pin < 0 || !target.rule.enabled || target.call < 0 || plan.before < 0 || plan.before > 16 ||
        plan.after < 0 || plan.after > 8 || plan.kib < 1 || plan.kib > 512)
        throw std::invalid_argument("Invalid rolling watch");
    window_.target = target;
    window_.plan = plan;
}

void Recorder::Bind(const std::string &run, const StudioRecording &graph, bool bound) {
    std::lock_guard guard(mutex_);
    window_.run = run;
    window_.project = graph.project;
    window_.revision = graph.revision;
    if (!bound) window_.state = State::Unavailable;
}

bool Recorder::Accepts(int node, int pin, bool backward, bool returning, size_t call) const {
    const auto &t = Target();
    return t.node == node && t.pin == pin && t.backward == backward && t.returning == returning &&
           (!t.call || size_t(t.call) == call);
}

void Recorder::BeginBatch(int epoch, int batch, int updates) {
    batch_ = {epoch, batch, updates};
    observed_ = false;
}

void Recorder::Append(const Row &row) {
    auto &w = window_;
    if (w.hit < 0) {
        // The live reading has its own slot. At the hit reallocate using the
        // actual tensor size, even if the batch shape changed.
        const auto budget =
            Allocate(w.plan, row.Observed() ? row.Count() : kPage, row.offset >= 0 ? size_t(row.offset) : 0);
        while (int(w.rows.size()) > budget.before) {
            w.rows.erase(w.rows.begin());
            ++w.dropped;
        }
    }
    w.rows.push_back(row);
    observed_ = true;
}

void Recorder::Observe(const Tensor &tensor, Row row, const LiveCall *hit) {
    const auto begin = Clock::now();
    const bool following = Following();
    {
        std::lock_guard guard(mutex_);
        if (window_.state != (following ? State::Following : State::Waiting)) return;
        if (following && row.call != window_.rows[window_.hit].call) return;
        if (observed_ && !hit) return;
    }
    const auto &shape = tensor.Shape();
    if (shape.size() > row.shape.size() || tensor.NumElements() > INT_MAX)
        throw std::length_error("Unsupported rolling tensor shape");
    row.type = int(tensor.GetDataType());
    row.rank = int(shape.size());
    for (int i = 0; i < row.rank; ++i)
        row.shape[i] = uint32_t(shape[i]);
    if (!row.Count()) throw std::length_error("Empty rolling observation");
    size_t reads = 0, bytes = 0;
    auto read = [&](const af::array &a, float *out, const char *label) {
        ReadDebugValues(a, out, "StudioRollingCapture", label);
        ++reads;
        bytes += size_t(a.elements()) * sizeof(float);
    };
    row.status = int(hit ? PinStatus::Matched : PinStatus::NoMatch);
    bool safe = false;
    int start = 0;
    std::shared_ptr<std::vector<float>> values;
    if (hit) {
        row.value = hit->value;
        row.offset = hit->match;
        if (hit->sample) row.sample = int(*hit->sample);
        auto budget = Allocate(window_.plan, row.Count(), row.offset);
        if (budget.after && std::isfinite(row.value)) {
            const auto flat = tensor.GetRowMajorFlatArray();
            float invalid = 0;
            read(af::anyTrue(af::isNaN(flat) || af::isInf(flat), 0), &invalid, "follow-up safety");
            safe = invalid == 0;
        }
        if (budget.values) {
            start = budget.values == row.Count() ? 0 : row.offset / 64 * 64;
            values = std::make_shared<std::vector<float>>(budget.values);
            if (size_t(start) + budget.values <= hit->output.data.size())
                std::copy_n(hit->output.data.begin() + start, budget.values, values->begin());
            else if (budget.values == hit->match_page.size())
                std::copy(hit->match_page.begin(), hit->match_page.end(), values->begin());
            else {
                const auto flat = tensor.GetRowMajorFlatArray();
                read(flat(af::seq(double(start), double(start + budget.values - 1))), values->data(),
                     "trigger values");
            }
        }
    } else {
        const auto flat = tensor.GetRowMajorFlatArray();
        if (Target().rule.condition == 0)
            read(flat(af::seq(0, 0)), &row.value, "arrival value");
        else
            read(af::max(flat, 0), &row.value, "batch maximum");
    }
    std::lock_guard guard(mutex_);
    auto &w = window_;
    if (w.state != (following ? State::Following : State::Waiting)) return;
    if (observed_) w.rows.pop_back(); // Any-call rule matched a later invocation in this pass.
    Append(row);
    w.bytes += bytes;
    w.reads += reads;
    w.capture_ms += Millis(begin);
    if (hit) {
        w.hit = int(w.rows.size()) - 1;
        w.state = State::Paused;
        w.start = start;
        w.safe = safe;
        w.values = std::move(values);
        w.prior = hit->prior;
    }
}

bool Recorder::EndPass(bool backward, PinStatus status) {
    if (backward != Target().backward) return false;
    std::lock_guard guard(mutex_);
    auto &w = window_;
    if (w.state != State::Waiting && w.state != State::Following) return false;
    if (!observed_) {
        batch_.status = int(status);
        Append(batch_);
    }
    if (w.state != State::Following || w.Later() < w.Budget().after) return false;
    w.state = State::Complete;
    following_ = false;
    return true;
}

bool Recorder::Resume(bool follow) {
    std::lock_guard guard(mutex_);
    auto &w = window_;
    if (follow) {
        if (!w.CanFollow()) return false;
        w.state = State::Following;
        following_ = true;
    } else if (w.state == State::Paused || w.state == State::Following) {
        w.state = State::Ended;
        following_ = false;
    } else if (w.state == State::Waiting)
        w.state = State::Clear;
    return true;
}

void Recorder::End() {
    std::lock_guard guard(mutex_);
    if (window_.state == State::Waiting) {
        window_.state = State::Cancelled;
        window_.rows = {};
        window_.dropped = 0;
    } else if (window_.state == State::Paused || window_.state == State::Following) {
        window_.state = State::Ended;
        following_ = false;
    }
}

void Recorder::PausedFor(double ms) {
    std::lock_guard guard(mutex_);
    window_.paused_ms += ms;
}

void Recorder::Finish() {
    {
        std::lock_guard guard(mutex_);
        if (window_.state == State::Following) window_.state = State::Partial;
        if (window_.state == State::Waiting) window_.state = State::Clear;
        following_ = false;
        if (window_.hit < 0) return;
    }
    const auto begin = Clock::now();
    const auto w = Read();
    const bool saved = Save(w);
    std::lock_guard guard(mutex_);
    window_.save_ms = Millis(begin);
    window_.saved = saved;
    window_.failed = !saved;
    if (!saved) spdlog::warn("Cannot save rolling capture for {}", w.run);
}
} // namespace cyxwiz::rolling
