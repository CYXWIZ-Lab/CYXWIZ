#include "studio_health.h"
#include "debug_host_read.h"
#include "debug_run_paths.h"
#include "graph_executable_model.h"
#include "model_builder.h"
#include "studio_pin_binding.h"
#include "training_pass.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <spdlog/spdlog.h>
#include <unordered_map>

namespace cyxwiz::health {
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

namespace {
// A debug-only snapshot of an ArrayFire CPU observation. The same-device
// copy is attributed, capped at 4 MiB, and released before the next check.
// Never reorder the live activation or use this path for an accelerator.
constexpr size_t kWideCpu = 65536;
constexpr char kNonfinite[] =
    "Nonfinite values or reduction overflow. Inspect this tensor.";

void CpuSummary(const af::array &flat, Kind kind, double scale, Point &p) {
  const size_t n = size_t(flat.elements());
  auto values = std::make_unique_for_overwrite<float[]>(n);
  float *begin = values.get(), *end = begin + n;
  ReadDebugValues(flat, begin, "StudioHealth", "wide CPU debug snapshot");
  p.bytes = uint32_t(n * sizeof(float));

  if (kind == Kind::Relu) {
    if (!std::all_of(begin, end, [](float x) { return std::isfinite(x); })) {
      p.reason = kNonfinite;
      return;
    }
    const size_t units = p.shape[1];
    std::array<uint8_t, kUnits> active{};
    for (auto row = begin; row != end; row += units)
      for (size_t u = 0; u < units; ++u)
        active[u] |= row[u] > 0;
    for (size_t u = 0; u < units; ++u)
      if (!active[u])
        p.silent.push_back(uint16_t(u));
    return;
  }

  // Even the sum of a million squared float32 values fits in double.
  // Validate before order selection, which requires a strict ordering.
  if (kind == Kind::Gradient) {
    double squares = 0;
    for (auto it = begin; it != end; ++it)
      squares += double(*it) * *it;
    if (!std::isfinite(squares)) {
      p.reason = kNonfinite;
      return;
    }
    p.raw = std::sqrt(squares);
    p.scale = scale;
    return;
  }
  // Bucket by the leading bits of the ordered IEEE float key. Negative
  // magnitudes run in reverse order. This only prunes candidates. The final
  // ranks are selected from the original floats, with no bin approximation.
  static_assert(std::numeric_limits<float>::is_iec559);
  constexpr unsigned shift = 19;
  constexpr size_t bins = 1u << (32 - shift);
  auto bucket = [](float x) {
    const auto bits = std::bit_cast<uint32_t>(x);
    const auto sign = 0u - (bits >> 31);
    return (bits ^ (sign | 0x80000000u)) >> shift;
  };
  std::array<uint32_t, bins> counts{};
  size_t zeros = 0;
  double sum = 0;
  for (auto it = begin; it != end; ++it) {
    ++counts[bucket(*it)];
    zeros += (std::bit_cast<uint32_t>(*it) & 0x7fffffffu) == 0;
    sum += *it;
  }
  if (!std::isfinite(sum)) {
    p.reason = kNonfinite;
    return;
  }
  // Find the buckets containing the six interpolation endpoints. Skip the
  // signed-zero buckets on sparse outputs only if neither holds other values.
  const bool onlyZeros = counts[bins / 2 - 1] + counts[bins / 2] == zeros;
  const double q[] = {.1 * (n - 1), .5 * (n - 1), .9 * (n - 1)};
  std::array<uint8_t, bins> keep{};
  std::array<size_t, 6> ranks{};
  size_t b = 0, preceding = 0, retained = 0;
  for (size_t i = 0; i < ranks.size(); ++i) {
    const size_t k = size_t(i % 2 ? std::ceil(q[i / 2]) : q[i / 2]);
    while (preceding + counts[b] <= k) {
      preceding += counts[b];
      if (keep[b])
        retained += counts[b];
      ++b;
    }
    if (onlyZeros && (b == bins / 2 - 1 || b == bins / 2)) {
      ranks[i] = n;
    } else {
      keep[b] = 1;
      ranks[i] = retained + (k - preceding);
    }
  }
  const double mean = sum / n;
  double squares = 0;
  auto tail = begin;
  for (auto it = begin; it != end; ++it) {
    const float value = *it;
    const double diff = value - mean;
    squares += diff * diff;
    *tail = value;
    tail += keep[bucket(value)];
  }
  p.stats[0] = mean;
  p.stats[1] = std::sqrt(squares / n);
  std::array<double, 6> valuesAtRank{};
  auto first = begin;
  for (size_t i = 0; i < ranks.size(); ++i) {
    if (ranks[i] == n)
      continue;
    auto nth = begin + ranks[i];
    if (nth >= first) {
      std::nth_element(first, nth, tail);
      first = nth + 1;
    }
    valuesAtRank[i] = *nth;
  }
  for (size_t i = 0; i < 3; ++i)
    p.stats[2 + i] = std::lerp(valuesAtRank[2 * i], valuesAtRank[2 * i + 1],
                               q[i] - std::floor(q[i]));
}
} // namespace

Point Reduce(const Tensor &t, Kind kind, double scale) {
  Point p;
  p.shape = t.Shape();
  const size_t n = t.NumElements();
  if (!n || n > kElements || p.shape.empty() || p.shape.size() > 4) {
    p.reason = "Requires 1 to 1,048,576 values and a known shape.";
    return p;
  }
  if (t.GetDataType() != DataType::Float32) {
    p.reason = "Only float32 observations are supported.";
    return p;
  }
  if (kind == Kind::Relu && (p.shape.size() != 2 || p.shape.back() > kUnits)) {
    p.reason = "ReLU requires rows by units, up to 4,096 units.";
    return p;
  }
  const auto flat = af::flat(t.GetRowMajorFlatArray());
  if (size_t(flat.elements()) != n) {
    p.reason = "Tensor storage does not match the logical shape.";
    return p;
  }
  if (n >= kWideCpu && af::getBackendId(flat) == AF_BACKEND_CPU) {
    CpuSummary(flat, kind, scale, p);
    return p;
  }
  auto finite = af::anyTrue(af::isNaN(flat) || af::isInf(flat), 0).as(f32);
  // A single attributed read per target. No full tensor or device handle leaves
  // the worker.
  auto read = [&](const af::array &packed) {
    std::vector<float> out(size_t(packed.elements()));
    ReadDebugValues(packed, out.data(), "StudioHealth",
                    "selected call summary");
    p.bytes = uint32_t(out.size() * sizeof(float));
    if (out[0] || !std::all_of(out.begin(), out.end(),
                               [](float x) { return std::isfinite(x); }))
      p.reason = kNonfinite;
    return out;
  };
  if (kind == Kind::Relu) {
    const auto units = p.shape[1];
    auto maxima =
        af::max(af::moddims(flat, dim_t(units), dim_t(p.shape[0])), 1);
    auto out = read(af::join(0, finite, af::flat(maxima <= 0).as(f32)));
    if (p.reason.empty())
      for (size_t i = 0; i < units; ++i)
        if (out[i + 1])
          p.silent.push_back(uint16_t(i));
  } else if (kind == Kind::Gradient) {
    // Scale before squaring so tiny finite gradients do not become structural
    // zeros.
    auto peak = af::max(af::abs(flat), 0);
    auto divisor = af::select(peak > 0, peak, 1.0);
    auto normalized = flat / af::tile(divisor, unsigned(n));
    auto out =
        read(af::join(0, finite, peak, af::sum(normalized * normalized, 0)));
    if (p.reason.empty()) {
      p.raw = double(out[1]) * std::sqrt(double(out[2]));
      p.scale = scale;
    }
  } else {
    const auto mean = af::mean(flat, 0);
    const auto diff = flat - af::tile(mean, unsigned(n));
    const auto ordered = af::sort(flat, 0, true);
    auto stats = af::join(0, finite, mean, af::sqrt(af::mean(diff * diff, 0)));
    constexpr double quantiles[]{.1, .5, .9};
    for (const double q : quantiles) {
      const double f = (n - 1) * q;
      const int lo = int(f), hi = int(std::ceil(f));
      af::array a = ordered(af::seq(lo, lo)), b = ordered(af::seq(hi, hi));
      stats = af::join(0, stats, a, b);
    }
    const auto out = read(stats);
    if (p.reason.empty()) {
      p.stats[0] = out[1];
      p.stats[1] = out[2];
      for (int i = 0; i < 3; ++i) {
        double f = (n - 1) * quantiles[i];
        p.stats[i + 2] = std::lerp(double(out[3 + 2 * i]),
                                   double(out[4 + 2 * i]), f - std::floor(f));
      }
    }
  }
  return p;
}

struct Session::State {
  std::mutex mutex;
  History history;
  uint64_t version = 1;
  std::array<size_t, 3> modules{};
  // A row contributes to each trailing window exactly once, at its newest
  // appearance. Do not hash the entire 64-batch window again on every training
  // step.
  std::deque<std::vector<int64_t>> rows;
  std::unordered_map<int64_t, size_t> last;
  std::array<unsigned, kWindow> ages{};
  size_t tick = 0;
  void ClearRows() {
    rows.clear();
    last.clear();
    ages.fill(0);
  }
  std::vector<unsigned> Coverage(const std::vector<int64_t> &ids) {
    ++tick;
    if (rows.size() == kWindow) {
      for (auto id : rows.back()) {
        auto it = last.find(id);
        if (it != last.end() && it->second == tick - kWindow)
          last.erase(it);
      }
      rows.pop_back();
    }
    std::move_backward(ages.begin(), ages.end() - 1, ages.end());
    ages[0] = 0;
    rows.push_front(ids);
    for (auto id : ids) {
      auto [it, inserted] = last.try_emplace(id, tick);
      if (!inserted) {
        --ages[tick - it->second];
        it->second = tick;
      }
      ++ages[0];
    }
    std::vector<unsigned> counts(rows.size());
    std::partial_sum(ages.begin(), ages.begin() + rows.size(), counts.begin());
    return counts;
  }
  bool stopped = false;
  void Halt(const char *why) {
    std::lock_guard lock(mutex);
    history.message = why;
    stopped = true;
    ++version;
  }
};

Session::Session(History plan) : state_(std::make_unique<State>()) {
  state_->history = std::move(plan);
}
Session::~Session() = default;

void Session::Bind(const std::string &run,
                   const std::vector<BuiltModuleProvenance> &modules,
                   const StudioRecording &graph) {
  auto &st = *state_;
  std::lock_guard lock(st.mutex);
  auto &h = st.history;
  h.run = run;
  st.modules.fill(size_t(-1));
  if (!h.streams.empty())
    spdlog::debug("Studio health: wide CPU checks use local debug snapshots "
                  "from {} values, up to {} bytes per check.",
                  kWideCpu, kElements * sizeof(float));
  ++st.version;
  st.stopped = h.streams.empty() || h.streams.size() > 3 || !graph.revision ||
               graph.revision != h.revision;
  if (!st.stopped)
    for (size_t i = 0; i < h.streams.size(); ++i) {
      auto &s = h.streams[i];
      const auto &t = s.target;
      const auto *node = graph.Find(t.node);
      if (!node || t.call < 1 || !s.rule.enabled || !s.points.empty() ||
          (t.kind == Kind::Relu && node->type != int(gui::NodeType::ReLU)) ||
          (t.pin >= 0 && std::none_of(
                             node->pins.begin(), node->pins.end(),
                             [&](auto a) { return a[0] && a[1] == t.pin; }))) {
        st.stopped = true;
        break;
      }
      if (StudioBoundaryPin(graph, *node, false) == t.pin) {
        for (const auto &m : modules)
          if (m.node_id == t.node && m.module_index &&
              m.compiled_layer_index == t.layer)
            st.modules[i] = st.modules[i] == size_t(-1)
                                ? *m.module_index
                                : std::max(st.modules[i], *m.module_index);
      }
    }
  if (st.stopped)
    h.message = "Graph or watch changed. Review the next run targets.";
}

struct Session::Scope final : BackwardObserver {
  State &st;
  IExecutableModel &model;
  GraphExecutableModel *graph = nullptr;
  IExecutableModel::LayerForwardObserver prior_layer;
  GraphExecutableModel::CaptureObserver forward;
  const GraphExecutableModel::CaptureObserver *prior_forward = nullptr;
  BackwardObserver *prior = nullptr;
  bool forwards = false, gradients = false;
  std::array<int, 3> calls{};
  std::array<Point, 3> batch_points;
  const int epoch, batch;
  size_t samples;
  bool spatial;
  Scope(State &state, IExecutableModel &m, const TrainingStepInput &step, int e,
        int b, bool image, bool pairs)
      : st(state), model(m), epoch(e), batch(b), samples(step.size),
        spatial(image) {
    const auto *data = step.batch;
    const char *reason = nullptr;
    if (pairs || !data || data->HasSparseFeatures())
      reason = "Unsupported sparse or preference route.";
    else if (!step.Rows() || data->HasFields() || step.target_lengths ||
             !data->lengths.Shape().empty())
      reason = "Sequence or padded rows require a verified mask.";
    else if (!samples || samples > kRows || data->row_ids.size() != samples ||
             std::any_of(data->row_ids.begin(), data->row_ids.end(),
                         [](auto id) { return id < 0; }))
      reason = "Distinct row IDs unavailable or batch exceeds 512 rows.";
    std::vector<unsigned> coverage;
    if (reason)
      st.ClearRows();
    else
      coverage = st.Coverage(data->row_ids);
    for (size_t i = 0; i < st.history.streams.size(); ++i) {
      auto &p = batch_points[i];
      p.epoch = e;
      p.batch = b;
      p.coverage = coverage;
      p.reason = reason ? reason : "Selected call missing or skipped.";
      if (st.history.streams[i].target.kind == Kind::Gradient)
        gradients = true;
      else
        forwards = true;
    }
    if (reason) {
      gradients = forwards = false;
      return;
    }
    if (forwards) {
      graph = dynamic_cast<GraphExecutableModel *>(&model);
      if (graph) {
        forward = [this](const CompiledGraphNode &node,
                         std::optional<size_t> module,
                         const std::vector<CompiledGraphEdge> &edges, int pin,
                         const Tensor *values, size_t count) {
          if (prior_forward)
            (*prior_forward)(node, module, edges, pin, values, count);
          for (size_t j = 0; j < count; ++j) {
            int id = pin < 0 && j < node.output_pin_ids.size()
                         ? node.output_pin_ids[j]
                         : pin;
            Event(node.node_id, id, 0, false, values + j, "");
          }
        };
        prior_forward = graph->ExchangeCaptureObserver(&forward);
      } else {
        prior_layer = model.ExchangeForwardObserver(
            [this](size_t i, const Tensor &in, const Tensor &out, float ms) {
              if (prior_layer)
                prior_layer(i, in, out, ms);
              Event(-1, -1, i, false, &out, "");
            });
      }
    }
    if (gradients)
      prior = model.ExchangeHistory(this);
  }
  void Skipped(int node) noexcept override {
    if (prior)
      prior->Skipped(node);
  }
  void LossReturn(size_t i, const Tensor &t) noexcept override {
    if (prior)
      prior->LossReturn(i, t);
  }
  void Sequential(size_t module, bool input,
                  const Tensor &t) noexcept override {
    if (prior)
      prior->Sequential(module, input, t);
    if (!input)
      Event(-1, -1, module, true, &t, "");
  }
  void Graph(int node, int pin, int slot, bool input, int src, int out,
             const Tensor *t, int axis, const char *note) noexcept override {
    if (prior)
      prior->Graph(node, pin, slot, input, src, out, t, axis, note);
    if (!input)
      Event(node, pin, 0, true, t, note);
  }
  void Event(int node, int pin, size_t module, bool backward, const Tensor *t,
             const char *note) noexcept {
    for (size_t i = 0; i < st.history.streams.size(); ++i) {
      const auto &s = st.history.streams[i];
      const auto &target = s.target;
      if ((target.kind == Kind::Gradient) != backward)
        continue;
      if (node < 0 ? st.modules[i] != module
                   : (target.node != node || target.pin != pin))
        continue;
      if (++calls[i] != target.call)
        continue;
      auto &p = batch_points[i];
      try {
        if (note && *note) {
          p.reason = note;
          continue;
        }
        if (!t || !t->NumElements()) {
          p.reason = "Tensor unavailable.";
          continue;
        }
        p.shape = t->Shape();
        if (p.shape.empty() ||
            ((spatial && p.shape.size() == 4) ? p.shape.back()
                                              : p.shape.front()) != samples) {
          p.reason = "Sample axis does not match the batch.";
          continue;
        }
        const auto first =
            std::find_if(s.points.begin(), s.points.end(),
                         [](const auto &v) { return v.reason.empty(); });
        if (first != s.points.end() && first->shape != p.shape) {
          p.reason = "Tensor shape changed.";
          continue;
        }
        auto start = Clock::now();
        // RunObjective passes the actual weighted derivative before optimizer
        // accumulation. This route has no dynamic loss scaler.
        auto summary = Reduce(*t, target.kind, 1.);
        summary.ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start)
                .count();
        summary.epoch = epoch;
        summary.batch = batch;
        summary.coverage = std::move(p.coverage);
        p = std::move(summary);
      } catch (...) {
        p.reason = "Device summary unavailable. Training continues.";
      }
    }
  }
  ~Scope() override {
    if (gradients)
      model.ExchangeHistory(prior);
    if (graph)
      graph->ExchangeCaptureObserver(prior_forward);
    else if (forwards)
      model.SetLayerForwardObserver(std::move(prior_layer));
    try {
      std::lock_guard lock(st.mutex);
      for (size_t i = 0; i < st.history.streams.size(); ++i)
        st.history.streams[i].points.push_back(std::move(batch_points[i]));
      if (st.history.streams.front().points.size() >= kPoints) {
        st.ClearRows();
        st.history.full = true;
        st.stopped = true;
      }
      ++st.version;
    } catch (...) {
      st.Halt("Health capture stopped at its memory limit.");
    }
  }
};

std::shared_ptr<Session::Scope> Session::Observe(IExecutableModel &model,
                                                 const TrainingStepInput &step,
                                                 int e, int b, bool spatial,
                                                 bool pairs) noexcept {
  if (state_->stopped)
    return {};
  try {
    return std::make_shared<Scope>(*state_, model, step, e, b, spatial, pairs);
  } catch (...) {
    state_->Halt("Health capture unavailable. Training continues.");
    return {};
  }
}

std::shared_ptr<const History> Session::Read(uint64_t &version) const {
  std::lock_guard lock(state_->mutex);
  if (version == state_->version)
    return {};
  version = state_->version;
  return std::make_shared<const History>(state_->history);
}

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Target, kind, node, pin, call, layer, name)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Rule, limit, window, minimum, reference,
                                   enabled)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Point, epoch, batch, shape, reason, stats,
                                   raw, scale, silent, coverage, bytes, ms)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Series, target, rule, points)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(History, run, revision, streams, full,
                                   message)

static fs::path File(const std::string &id) {
  if (id.empty() || id == "." || id == ".." ||
      id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXY"
                           "Z0123456789._-") != std::string::npos)
    throw std::invalid_argument("Invalid run name");
  return GetDebugRunStoreRoot() / id / "layers" / "health-v1.cbor";
}
constexpr size_t kFileBytes = 6 * 1024 * 1024;
void Session::Finish() noexcept try {
  auto &st = *state_;
  std::unique_lock lock(st.mutex);
  st.ClearRows();
  st.stopped = true;
  const auto &h = st.history;
  if (h.streams.empty() || h.run.empty() || h.streams.front().points.empty())
    return;
  size_t bytes = 0, reads = 0;
  double ms = 0;
  for (const auto &s : h.streams)
    for (const auto &p : s.points) {
      bytes += p.bytes;
      reads += p.bytes != 0;
      ms += p.ms;
    }
  spdlog::info("Studio health run={} batches={} reads={} bytes={} "
               "retained_estimate={} reduction_ms={:.3f}",
               h.run, h.streams.front().points.size(), reads, bytes,
               Retained(h), ms);
  const auto file = File(h.run);
  if (!fs::exists(file.parent_path() / "training.json")) {
    st.history.message = "Session only. This run has no saved training record.";
    ++st.version;
    return;
  }
  // The training worker has finished and h is immutable. UI readers can
  // inspect it while the optional recording is encoded and written.
  lock.unlock();
  const auto blob = nlohmann::json::to_cbor(nlohmann::json(h));
  if (blob.size() > kFileBytes)
    throw std::length_error("Health record too large");
  auto temp = file;
  temp += ".tmp";
  {
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(blob.data()),
              std::streamsize(blob.size()));
    out.close();
    if (!out)
      throw std::runtime_error("Health write failed");
  }
  fs::rename(temp, file);
} catch (...) {
  state_->Halt(
      "Could not save health summaries. Available in this session only.");
}

History Load(const std::string &run, uint64_t revision) try {
  const auto path = File(run);
  if (!fs::exists(path))
    return {};
  if (fs::file_size(path) > kFileBytes)
    throw std::length_error("Invalid size");
  std::ifstream in(path, std::ios::binary);
  auto h = nlohmann::json::from_cbor(in).get<History>();
  if (!revision || h.revision != revision || h.run != run ||
      h.streams.empty() || h.streams.size() > 3)
    throw std::invalid_argument("Run or graph mismatch");
  std::array<bool, 3> seen{};
  for (const auto &s : h.streams) {
    const auto &r = s.rule;
    if (int(s.target.kind) < 0 || int(s.target.kind) > 2 || s.target.call < 1 ||
        s.points.empty() || s.points.size() > kPoints ||
        s.points.size() != h.streams.front().points.size() || r.window < 2 ||
        r.window > int(kWindow) || r.minimum < 1 || !std::isfinite(r.limit) ||
        r.limit <= 0 || r.reference < 0 ||
        size_t(r.reference) >= s.points.size())
      throw std::invalid_argument("Invalid rule");
    if (seen[int(s.target.kind)])
      throw std::invalid_argument("Duplicate check");
    seen[int(s.target.kind)] = true;
    for (const auto &p : s.points) {
      if (p.reason.empty()) {
        size_t count = 1;
        for (auto dim : p.shape) {
          if (!dim || dim > kElements / count)
            throw std::invalid_argument("Invalid dimension");
          count *= dim;
        }
        if (p.shape.empty() ||
            (s.target.kind == Kind::Relu &&
             (p.shape.size() != 2 || p.shape.back() > kUnits)) ||
            p.coverage.empty() ||
            !std::is_sorted(p.coverage.begin(), p.coverage.end()) ||
            p.coverage.back() > p.coverage.size() * kRows || p.raw < 0 ||
            p.scale < 0 || p.stats[1] < 0)
          throw std::invalid_argument("Invalid summary");
      }
      if (p.silent.size() > kUnits || p.coverage.size() > kWindow ||
          p.shape.size() > 8 || !std::isfinite(p.ms) || p.ms < 0 ||
          std::adjacent_find(p.silent.begin(), p.silent.end()) !=
              p.silent.end() ||
          !std::is_sorted(p.silent.begin(), p.silent.end()) ||
          (!p.silent.empty() &&
           (p.shape.size() != 2 || p.silent.back() >= p.shape.back())) ||
          p.batch < 1 || p.epoch < 1 || !std::isfinite(p.raw) ||
          !std::isfinite(p.scale) ||
          !std::all_of(
              p.stats.begin(), p.stats.end(),
              [](double v) { return std::isfinite(v); }))
        throw std::invalid_argument("Invalid observation");
    }
  }
  return h;
} catch (...) {
  History h;
  h.message = "Saved health record is incomplete or belongs to a different run "
              "or revision.";
  return h;
}
} // namespace cyxwiz::health
