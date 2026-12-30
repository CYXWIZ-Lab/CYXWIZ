#include "core/debug_run_paths.h"
#include "core/model_builder.h"
#include "core/studio_health.h"
#include "core/studio_recording.h"
#include "core/training_pass.h"
#include <algorithm>
#include <arrayfire.h>
#include <chrono>
#include <cmath>
#include <cyxwiz/sequential.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
using namespace cyxwiz;
using namespace cyxwiz::health;
namespace {
int checks = 0;
void Check(bool pass, const char *msg) {
  if (!pass)
    throw std::runtime_error(msg);
  ++checks;
}
Series Watch(Kind k) {
  Series s;
  s.target = {k, 44, 91, 1, 0, "Activation"};
  s.rule = Defaults(k);
  s.rule.enabled = true;
  return s;
}
void Rules() {
  auto g = Watch(Kind::Gradient);
  Point p;
  p.shape = {8, 16};
  p.coverage = {8, 16, 24};
  p.raw = .01;
  p.scale = 64;
  g.points.assign(8, p);
  g.points[3].reason = "No derivative";
  g.points[7].scale = 0;
  auto a = Assess(g);
  Check(!a[1].warning && a[2].warning && *a[2].score == .01 / 64,
        "scaled gradient");
  Check(!a[3].score && a[4].span == 1 && !a[5].warning && a[6].warning,
        "gap reset");
  Check(!a[7].score && !a[7].warning, "unknown scale");
  g.rule.enabled = false;
  Check(!Assess(g)[2].warning, "muted");
  auto relu = Watch(Kind::Relu);
  p.silent = {0, 1, 2, 3};
  relu.points.assign(3, p);
  auto r = Assess(relu);
  Check(!r[0].score && r[0].common.empty() && r[2].warning,
        "incomplete window");
  relu.points[1].silent = {4, 5, 6, 7};
  Check(Assess(relu)[2].common.empty(), "rotating ReLU silence");
  relu.points[1].silent = p.silent;
  relu.points[2].coverage = {8, 8, 8};
  Check(!Assess(relu)[2].warning, "repeated row IDs");
  auto full = Watch(Kind::Relu);
  full.rule.window = int(kWindow);
  Point quiet;
  quiet.shape = {256, kUnits};
  quiet.silent.resize(kUnits);
  quiet.coverage.assign(kWindow, 256);
  std::iota(quiet.silent.begin(), quiet.silent.end(), 0);
  full.points.assign(kPoints, quiet);
  full.points[100].reason = "Missing";
  const auto start = std::chrono::steady_clock::now();
  auto dense = Assess(full);
  std::cout << "full_history_review_ms="
            << std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - start)
                   .count()
            << "\n";
  Check(dense[99].common.size() == kUnits && !dense[163].score &&
            dense[164].warning && dense.back().common.size() == kUnits,
        "maximal ReLU review resets at gaps");
  auto shift = Watch(Kind::Shift);
  p.stats = {0, 2, 0, 0, 0};
  shift.points.assign(5, p);
  for (size_t i = 1; i < 5; ++i)
    shift.points[i].stats[4] = 2;
  auto d = Assess(shift);
  Check(d[3].warning && d[3].driver == 4 && !d[2].warning, "quantile shift");
  shift.rule.reference = 1;
  Check(!Assess(shift)[4].warning, "reference change");
  shift.points[1].stats[1] = 0;
  Check(!Assess(shift)[3].score, "flat reference");
}
void Numbers() {
  const float data[]{0, 1, 0, 3, 0, 5, 2, 0};
  Tensor t({2, 4}, data);
  const auto x = Reduce(t, Kind::Shift, 1);
  Check(x.reason.empty() && x.stats[0] == 1.375 &&
            std::abs(x.stats[4] - 3.6) < 1e-5 && x.stats[3] == .5 &&
            x.bytes == 36,
        "complete distribution");
  auto g = Reduce(t, Kind::Gradient, 1);
  Check(std::abs(g.raw - std::sqrt(39.)) < 1e-5 && g.bytes == 12, "full norm");
  Check(Reduce(t, Kind::Relu, 1).silent == std::vector<uint16_t>{0},
        "row-major ReLU");
  float tiny[] = {1.e-26f, 1.e-26f};
  Check(Reduce(Tensor({1, 2}, tiny), Kind::Gradient, 1).raw > 1.e-26,
        "tiny gradients");
  tiny[0] = std::numeric_limits<float>::infinity();
  for (auto k : {Kind::Shift, Kind::Gradient, Kind::Relu})
    Check(!Reduce(Tensor({1, 2}, tiny), k, 1).reason.empty(), "nonfinite");
  std::vector<float> v(4096);
  v.back() = 5;
  Check(Reduce(Tensor({32, 128}, v.data()), Kind::Gradient, 1).raw == 5,
        "past preview");
  Check(Reduce(Tensor({32, 128}, v.data()), Kind::Relu, 1).silent.size() == 127,
        "last unit active");
}
struct Model {
  StudioRecording graph;
  std::vector<BuiltModuleProvenance> modules;
  std::shared_ptr<SequentialModel> network =
      std::make_shared<SequentialModel>();
  SequentialExecutableModel model{network};
  Batch rows;
  TrainingStepInput step;
  Tensor input, grad;
  History plan;
  explicit Model(size_t batch = 32, size_t width = 128) {
    graph.project = "fixture";
    graph.revision = 41;
    graph.nodes = {{44, int(gui::NodeType::ReLU), "Activation", {{1, 91, 1}}}};
    BuiltModuleProvenance m;
    m.node_id = 44;
    m.module_index = 1;
    m.compiled_layer_index = 0;
    m.node_type = gui::NodeType::ReLU;
    modules.push_back(m);
    network->Add<LinearModule>(64, width);
    network->Add<ReLUModule>();
    network->Add<LinearModule>(width, 10);
    std::vector<float> v(batch * 64);
    for (size_t i = 0; i < v.size(); ++i)
      v[i] = float(int(i % 17) - 8) * .01f;
    input = Tensor({batch, 64}, v.data());
    grad = Tensor({batch, 10}, v.data());
    step.batch = &rows;
    step.size = batch;
    rows.size = batch;
    rows.row_ids.resize(batch);
    std::iota(rows.row_ids.begin(), rows.row_ids.end(), 0);
    plan.revision = graph.revision;
    for (auto k : {Kind::Shift, Kind::Gradient, Kind::Relu})
      plan.streams.push_back(Watch(k));
  }
  Tensor Pass(Session *watch, int b) {
    auto scope =
        watch ? watch->Observe(model, step, 1, b, false, false) : nullptr;
    model.Forward(input);
    return model.Backward(grad);
  }
};
void Integration(Model &f) {
  auto root =
      std::filesystem::temp_directory_path() /
      ("studio-health-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  ScopedDebugRunRootOverrideForTesting here(root);
  auto path = GetDebugRunStoreRoot() / "test" / "layers";
  std::filesystem::create_directories(path);
  std::ofstream(path / "training.json") << "{}";
  Session session(f.plan);
  session.Bind("test", f.modules, f.graph);
  for (int i = 0; i < 4; ++i)
    f.Pass(&session, i + 1);
  f.rows.row_ids.clear();
  f.Pass(&session, 5);
  f.rows.row_ids.resize(32);
  std::iota(f.rows.row_ids.begin(), f.rows.row_ids.end(), 32);
  f.Pass(&session, 6);
  uint64_t v = 0;
  auto h = session.Read(v);
  Check(!f.model.History() && !session.Read(v),
        "callbacks restored and unchanged read");
  for (auto &s : h->streams) {
    const auto a = Assess(s);
    Check(a.size() == 6 && a[3].score && a[3].rows == 32,
          "bounded unique rows");
    Check(!a[4].score && a[5].span == 1, "unknown coverage");
  }
  session.Finish();
  auto saved = Load("test", 41);
  Check(saved.streams.size() == 3 &&
            saved.streams[1].points[3].raw == h->streams[1].points[3].raw,
        "saved replay");
  Check(Load("test", 42).streams.empty() && Load("../test", 41).streams.empty(),
        "reject mismatches");
  std::filesystem::remove(path / "health-v1.cbor");
  std::filesystem::remove(path / "training.json");
  std::filesystem::remove(path);
  std::filesystem::remove(path.parent_path());
  std::filesystem::remove(GetDebugRunStoreRoot());
  std::filesystem::remove(root);
  auto missing = f.plan;
  missing.streams[0].target.call = 2;
  Session gap(missing);
  gap.Bind("gap", f.modules, f.graph);
  f.Pass(&gap, 1);
  v = 0;
  Check(!gap.Read(v)->streams[0].points[0].reason.empty(), "missing call");
  auto edited = f.graph;
  ++edited.revision;
  Session stale(f.plan);
  stale.Bind("stale", f.modules, edited);
  Check(!stale.Observe(f.model, f.step, 1, 1, false, false),
        "edited graph disarmed");
}
void Limits(Model &f) {
  Session filtered(f.plan);
  filtered.Bind("mask", f.modules, f.graph);
  f.rows.lengths = Tensor({32, 1}, std::vector<float>(32, 1.f).data());
  f.Pass(&filtered, 1);
  f.rows.lengths = Tensor();
  uint64_t version = 0;
  const auto h = filtered.Read(version);
  for (const auto &stream : h->streams) {
    const auto &point = stream.points.at(0);
    Check(point.bytes == 0 && point.reason.find("mask") != std::string::npos,
          "unverified mask excluded before device access");
  }
  std::vector<float> large(kElements + 1, 1.f);
  Check(!Reduce(Tensor({1, large.size()}, large.data()), Kind::Shift, 1)
             .reason.empty(),
        "over element budget");
  Check(!Reduce(Tensor({1, kUnits + 1}, large.data()), Kind::Relu, 1)
             .reason.empty(),
        "over unit budget");
}
void WideNumbers() {
  const bool cpu = af::getActiveBackend() == AF_BACKEND_CPU;
  auto distribution = [&](std::vector<float> data) {
    const size_t n = data.size();
    const Tensor t({1, n}, data.data());
    const auto x = Reduce(t, Kind::Shift, 1);
    Check(x.reason.empty() &&
              x.bytes == (cpu && n >= 65536 ? n * sizeof(float) : 36),
          "wide distribution read accounting");
    Check(af::max<float>(
              af::abs(t.GetRowMajorFlatArray() -
                      Tensor({1, n}, data.data()).GetRowMajorFlatArray())) == 0,
          "wide selection preserves source order");
    const double mean = std::accumulate(data.begin(), data.end(), 0.) / n;
    double sum = 0;
    for (double v : data)
      sum += (v - mean) * (v - mean);
    Check(std::abs(x.stats[0] - mean) < 1.e-4 &&
              std::abs(x.stats[1] - std::sqrt(sum / n)) < 1.e-4,
          "wide population moments");
    std::sort(data.begin(), data.end());
    size_t i = 2;
    for (double q : {.1, .5, .9}) {
      const double f = (n - 1) * q;
      Check(x.stats[i++] == std::lerp(double(data[size_t(f)]),
                                      double(data[size_t(std::ceil(f))]),
                                      f - std::floor(f)),
            "exact wide percentile vs full sort");
    }
  };
  std::vector<float> v(65535);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = float(int((i * 7919) % 65535) - 32767) / 8192;
  distribution(v);
  v.push_back(-0.f);
  distribution(v);
  v.push_back(0.f);
  distribution(v);
  v.resize(65541);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = i % 3 ? -0.f : float(int(i % 47) - 23);
  distribution(v);
  // Closely spaced values sharing one bucket and repeated integer ranks.
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = -1.f - float(i % 29) * 1.e-5f;
  distribution(v);
  v.assign(65536, 0.f);
  distribution(v);
  v.back() = 1.e-26f;
  const Tensor t({16, kUnits}, v.data());
  const auto g = Reduce(t, Kind::Gradient, 8.);
  Check(std::abs(g.raw - 1.e-26) < 1.e-31 && g.scale == 8. &&
            g.bytes == (cpu ? v.size() * sizeof(float) : 12),
        "wide tiny gradient and scale");
  const auto r = Reduce(t, Kind::Relu, 1.);
  Check(r.silent.size() == kUnits - 1 && r.silent.back() == kUnits - 2 &&
            r.bytes ==
                (cpu ? v.size() * sizeof(float) : (kUnits + 1) * sizeof(float)),
        "wide last row last unit positive");
  for (float bad : {std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
    v.back() = bad;
    const Tensor invalid({16, kUnits}, v.data());
    for (auto k : {Kind::Shift, Kind::Gradient, Kind::Relu})
      Check(!Reduce(invalid, k, 1.).reason.empty(), "wide nonfinite excluded");
  }
}
void Wide() {
  Model f(256, kUnits);
  Session watch(f.plan);
  watch.Bind("wide", f.modules, f.graph);
  auto expected = f.Pass(nullptr, 1);
  f.Pass(&watch, 1);
  auto measure = [&](bool enabled) {
    af::sync();
    auto start = std::chrono::steady_clock::now();
    Tensor actual;
    for (int i = 2; i <= 5; ++i)
      actual = f.Pass(enabled ? &watch : nullptr, i);
    af::sync();
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    Check(af::max<float>(af::abs(expected.GetRowMajorFlatArray() -
                                 actual.GetRowMajorFlatArray())) < 1.e-5,
          "wide gradient parity");
    return ms / 4;
  };
  const auto off = measure(false);
  const auto on = measure(true);
  uint64_t version = 0;
  auto h = watch.Read(version);
  for (const auto &stream : h->streams)
    Check(stream.points.size() == 5 && stream.points.back().reason.empty() &&
              stream.points.back().coverage.back() == 256,
          "maximum width summary and coverage");
  for (const auto &stream : h->streams) {
    double elapsed = 0;
    for (size_t i = 1; i < stream.points.size(); ++i)
      elapsed += stream.points[i].ms;
    std::cout << "wide " << Name(stream.target.kind)
              << " reduction_ms_per_batch="
              << elapsed / (stream.points.size() - 1)
              << " bytes_per_batch=" << stream.points.back().bytes << "\n";
  }
  std::cout << "wide 256x4096 off_ms_per_batch=" << off
            << " on_ms_per_batch=" << on << " overhead=" << on - off
            << " retained_5=" << Retained(*h) << " bytes\n";
}
void Profile(Model &f) {
  const auto expected = f.Pass(nullptr, 1);
  auto run = [&](bool on) {
    Session s(f.plan);
    s.Bind("timing", f.modules, f.graph);
    Tensor actual;
    af::sync();
    auto start = std::chrono::steady_clock::now();
    for (int b = 1; b <= 64; ++b)
      actual = f.Pass(on ? &s : nullptr, b);
    af::sync();
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    Check(af::max<float>(af::abs(expected.GetRowMajorFlatArray() -
                                 actual.GetRowMajorFlatArray())) < 1.e-5,
          "gradient parity");
    return ms;
  };
  run(false);
  run(true);
  std::array<double, 5> off{}, on{};
  for (int i = 0; i < 5; ++i) {
    if (i % 2) {
      on[i] = run(true);
      off[i] = run(false);
    } else {
      off[i] = run(false);
      on[i] = run(true);
    }
    std::cout << "pair " << i << " off=" << off[i] << " on=" << on[i]
              << " ms\n";
  }
  std::sort(off.begin(), off.end());
  std::sort(on.begin(), on.end());
  std::cout << "64 passes off_ms=" << off[2] << " on_ms=" << on[2]
            << " overhead_ms_per_batch=" << (on[2] - off[2]) / 64 << "\n";
  auto memory = [](const char *label) {
    af::sync();
    size_t alloc = 0, buffers = 0, locked = 0, used = 0;
    af::deviceMemInfo(&alloc, &buffers, &locked, &used);
    std::cout << label << " AF_pool_bytes=" << alloc
              << " AF_locked_bytes=" << locked << " locked_buffers=" << used
              << "\n";
    return locked;
  };
  const auto before = memory("warm");
  Session cap(f.plan);
  cap.Bind("cap", f.modules, f.graph);
  std::vector<std::vector<unsigned>> reference;
  std::vector<std::vector<int64_t>> samples;
  for (int i = 1; i <= 257; ++i) {
    for (int j = 0; j < 32; ++j)
      f.rows.row_ids[j] = (i * 15 + j % 29) % 1513;
    samples.push_back(f.rows.row_ids);
    std::unordered_set<int64_t> distinct;
    auto &counts = reference.emplace_back();
    for (int j = i - 1; j >= 0 && i - j <= int(kWindow); --j) {
      distinct.insert(samples[j].begin(), samples[j].end());
      counts.push_back(unsigned(distinct.size()));
    }
    f.Pass(&cap, i);
    if (i == 128)
      memory("half");
  }
  const auto after = memory("capped");
  std::cout << "locked_delta=" << (int64_t(after) - int64_t(before))
            << " bytes\n";
  uint64_t v = 0;
  const auto h = cap.Read(v);
  bool exact = true;
  for (size_t i = 0; i < h->streams.front().points.size(); ++i)
    exact &= h->streams.front().points[i].coverage == reference[i];
  Check(exact,
        "rolling distinct counts with duplicates, eviction and reappearance");
  size_t bytes = 0;
  for (const auto &s : h->streams)
    for (const auto &p : s.points)
      bytes += p.bytes;
  Check(h->full && h->streams.front().points.size() == kPoints &&
            bytes == kPoints * (36 + 12 + 129 * 4),
        "capture cap and transfers");
  std::cout << "256 batches retained_estimate=" << Retained(*h)
            << " bytes debug_readback=" << bytes << " bytes\n";
}
} // namespace
int main() try {
  af::setSeed(761);
  std::cout << af::infoString() << std::endl;
  Rules();
  Numbers();
  Model f;
  Integration(f);
  Limits(f);
  Profile(f);
  Wide();
  WideNumbers();
  std::cout << checks << " health checks passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
