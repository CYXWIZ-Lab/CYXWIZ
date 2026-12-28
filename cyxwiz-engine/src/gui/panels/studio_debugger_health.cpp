#include "../../core/async_task_manager.h"
#include "../../core/backward_history.h"
#include "../../core/layer_capture_store.h"
#include "../../core/live_graph_compile.h"
#include "../../core/studio_capture_device.h"
#include "../../core/studio_health.h"
#include "../../core/studio_pin_presentation.h"
#include "../../core/tensor_watch.h"
#include "../../core/training_manager.h"
#include "../ui_widgets.h"
#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include <algorithm>
#include <cmath>
#include <fmt/format.h>
#include <numeric>

namespace cyxwiz {
using health::History;
using health::Kind;
using health::Rule;
using health::Series;
using health::Target;
namespace {
const char *const checks[]{"Activation shift", "Vanishing gradients",
                           "Inactive ReLU units"};
const char *const sources[]{"Next run", "Live run", "Saved run"};
const char *const measures[]{"Mean", "Std. deviation", "10th percentile",
                             "Median", "90th percentile"};
const char *Tip(Kind k) {
  if (k == Kind::Gradient)
    return "Full incoming L2 norm divided by the verified loss scale. Small "
           "norms alone do not prove a fault.";
  if (k == Kind::Relu)
    return "Count the same ReLU units with no positive responses throughout "
           "the window.";
  return "Largest change in mean, spread or percentiles divided by the "
         "reference standard deviation.";
}
std::string Label(const Target &t) {
  return fmt::format("{} #{}   {}   Call {}", t.name, t.node,
                     t.pin < 0 ? fmt::format("Module {}", t.layer)
                               : fmt::format("OUT {}", t.pin),
                     t.call);
}
std::string When(const health::Point &p) {
  return p.batch ? fmt::format("Epoch {}   Batch {}", p.epoch, p.batch)
                 : fmt::format("Epoch {}", p.epoch);
}
std::string Value(double x) { return fmt::format("{:.5g}", x); }
std::string Score(const health::Result &x, Kind kind) {
  if (!x.score)
    return "Unavailable";
  return Value(*x.score) + (kind == Kind::Shift  ? " SD"
                            : kind == Kind::Relu ? "%"
                                                 : "");
}
std::string Shape(const std::vector<size_t> &dims) {
  std::string out;
  for (auto d : dims) {
    if (!out.empty())
      out += " × ";
    out += std::to_string(d);
  }
  return out.empty() ? "Unavailable" : out;
}
void Detail(const char *label, const std::string &value) {
  ImGui::TextDisabled("%s", label);
  SameLineIfFits(std::max(80.f, ImGui::CalcTextSize(value.c_str()).x + 6.f));
  ImGui::TextWrapped("%s", value.c_str());
}
bool Fields(Kind kind, Rule &r, bool live) {
  bool changed = false;
  const char *label = kind == Kind::Shift  ? "Change above (SD)"
                      : kind == Kind::Relu ? "Inactive share at least (%)"
                                           : "Norm below";
  ImGui::TextWrapped("%s", label);
  ui::NumberFieldOptions opts;
  opts.min = kind == Kind::Relu ? .01 : 1e-12;
  opts.max = kind == Kind::Relu ? 100. : 1.e6;
  opts.format = "%.8g";
  opts.width = std::min(148.f, ImGui::GetContentRegionAvail().x);
  opts.hint = Tip(kind);
  changed |= ui::NumberField("##limit", &r.limit, opts);
  ImGui::TextUnformatted("Window");
  SameLineIfFits(86);
  changed |= ui::NumberField("##span", &r.window, 2, int(health::kWindow), 0,
                             76, "Consecutive comparable observations");
  ImGui::TextUnformatted("Min. rows");
  SameLineIfFits(86);
  changed |= ui::NumberField("##minimum", &r.minimum, 1,
                             int(health::kRows * health::kWindow), 0, 76,
                             "Minimum distinct rows in the window. Repetition "
                             "cannot increase coverage.");
  if (ui::SecondaryButton("Reset")) {
    bool enabled = r.enabled;
    r = health::Defaults(kind);
    if (!live) {
      r.window = 2;
      r.minimum = kind == Kind::Relu ? 16 : 8;
      if (kind == Kind::Shift)
        r.limit = .3;
    }
    r.enabled = enabled;
    changed = true;
  }
  ImGui::SetItemTooltip(
      "Restore the limits and first reference for this check.");
  if (ImGui::TreeNode("How it works")) {
    ImGui::TextWrapped("%s", Tip(kind));
    ImGui::TextWrapped(
        "Gaps restart the window. Warnings leave training running.");
    ImGui::TreePop();
  }
  return changed;
}
struct Inspector {
  int pos = -1;
  bool playing = false, latest = true;
  double tick = 0;
  std::optional<Rule> review;
  std::vector<health::Result> results;
  void At(int i) {
    pos = i;
    playing = latest = false;
  }
};
struct Review {
  std::shared_ptr<const History> data;
  std::array<Inspector, 3> items;
  std::string run;
  bool loading = false;
  void Set(std::shared_ptr<const History> h) {
    data = std::move(h);
    for (auto &i : items)
      i.results.clear();
  }
};
void Plot(const Series &s, Inspector &ui, const Rule &r) {
  const auto kind = s.target.kind;
  const auto &a = ui.results;
  const auto n = a.size();
  double hi = r.limit, lo = hi;
  for (const auto &x : a)
    if (x.score) {
      hi = std::max(hi, *x.score);
      if (*x.score > 0)
        lo = std::min(lo, *x.score);
    }
  const bool log = kind == Kind::Gradient && hi / lo > 20;
  const auto size =
      ImVec2(std::max(70.f, ImGui::GetContentRegionAvail().x), 157.f);
  const auto p = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##trend", size);
  auto *draw = ImGui::GetWindowDrawList();
  const float left = p.x + 8, right = p.x + size.x - 8, top = p.y + 16,
              bottom = p.y + size.y - 23;
  auto X = [&](size_t i) {
    return n == 1 ? (left + right) * .5f
                  : left + (right - left) * float(i) / float(n - 1);
  };
  auto Y = [&](double v) {
    double f =
        log ? (v <= 0 ? 0 : .15 + .85 * std::log(v / lo) / std::log(hi / lo))
            : v / hi;
    return bottom - (bottom - top) * float(f);
  };
  draw->AddRectFilled(p, {p.x + size.x, p.y + size.y},
                      DebuggerU32(DebuggerInputBg()), 5.f);
  const auto chosen = size_t(ui.pos);
  const auto span = a[chosen].span;
  if (span > 1)
    draw->AddRectFilled({X(chosen - span + 1), top}, {X(chosen), bottom},
                        DebuggerU32(DebuggerAccent(), .13f));
  for (int i = 0; i <= 3; ++i) {
    float y = top + (bottom - top) * i / 3;
    draw->AddLine({left, y}, {right, y}, DebuggerU32(DebuggerMuted(), .16f));
  }
  for (float x = left; x < right; x += 9)
    draw->AddLine({x, Y(r.limit)}, {std::min(right, x + 5), Y(r.limit)},
                  DebuggerU32(DebuggerWarning()));
  for (size_t i = 0; i < n; ++i) {
    const auto &x = a[i];
    const ImVec2 at{X(i), Y(x.score.value_or(0))};
    auto color = DebuggerU32(x.warning                 ? DebuggerWarning()
                             : x.reason == "Reference" ? DebuggerInfo()
                             : x.score                 ? DebuggerAccent()
                                                       : DebuggerMuted());
    if (x.score && i && a[i - 1].score)
      draw->AddLine({X(i - 1), Y(*a[i - 1].score)}, at,
                    DebuggerU32(DebuggerAccent()), 2);
    if (x.score || x.reason == "Reference")
      draw->AddCircleFilled(at, n > 75 ? 2.f : 4.f, color);
    else if (x.reason.empty())
      draw->AddCircle(at, 3, color);
    else {
      draw->AddLine({at.x - 3, at.y - 3}, {at.x + 3, at.y + 3}, color);
      draw->AddLine({at.x - 3, at.y + 3}, {at.x + 3, at.y - 3}, color);
    }
    if (i == chosen) {
      draw->AddLine({at.x, top}, {at.x, bottom},
                    DebuggerU32(DebuggerBright(), .5f));
      draw->AddCircle(at, 7, DebuggerU32(DebuggerBright()), 0, 1.5f);
    }
  }
  if (ImGui::IsItemHovered()) {
    const int i = int(std::round(
        std::clamp((ImGui::GetMousePos().x - left) / (right - left), 0.f, 1.f) *
        float(n - 1)));
    ImGui::SetTooltip(
        "%s\n%s\n%s", When(s.points[i]).c_str(), health::Status(a[i], r),
        a[i].reason.empty() ? Score(a[i], kind).c_str() : a[i].reason.c_str());
    if (ImGui::IsItemClicked())
      ui.At(i);
  }
  draw->AddText({left, bottom + 3}, DebuggerU32(DebuggerMuted()), "1");
  const auto last = std::to_string(n);
  if (n > 1)
    draw->AddText({right - ImGui::CalcTextSize(last.c_str()).x, bottom + 3},
                  DebuggerU32(DebuggerMuted()), last.c_str());
  ImGui::TextDisabled("%s",
                      log ? "Log scale   Zero on baseline" : "Linear scale");
  SameLineIfFits(130);
  ImGui::TextColored(DebuggerWarning(), "Limit %s", Value(r.limit).c_str());
  ImGui::SetItemTooltip("Dashed line marks the limit. Crosses are excluded. "
                        "Hollow dots need a longer window.");
}
void Evidence(const Series &s, const Inspector &inspect, const Rule &r) {
  const auto &p = s.points[inspect.pos];
  const auto &x = inspect.results[inspect.pos];
  Kind k = s.target.kind;
  if (!p.reason.empty()) {
    CardHeading("Why this point is excluded");
    ImGui::TextWrapped("%s", p.reason.c_str());
    auto first =
        std::find_if(s.points.begin(), s.points.end(),
                     [](const auto &item) { return item.reason.empty(); });
    if (first != s.points.end())
      Detail("Expected shape", Shape(first->shape));
    Detail("Observed shape", Shape(p.shape));
    ImGui::TextDisabled("Retained values unavailable");
    return;
  }
  if (!x.reason.empty())
    ImGui::TextWrapped("%s", x.reason.c_str());
  else if (x.span < r.window)
    ImGui::TextWrapped("Collecting evidence. A gap restarts the window.");
  else if (x.rows < unsigned(r.minimum))
    ImGui::TextWrapped(
        "More distinct samples needed. Repeated rows count once.");
  else if (x.warning)
    ImGui::TextWrapped(
        "%s", k == Kind::Gradient
                  ? "Inspect the upstream path and loss weights. A small norm "
                    "alone cannot diagnose vanishing gradients."
              : k == Kind::Relu
                  ? "Check more samples before treating these units as dead."
                  : "Compare inputs and loss before attributing this shift to "
                    "instability.");
  if (k == Kind::Gradient) {
    CardHeading("Gradient evidence");
    Detail("Raw L2 norm", Value(p.raw));
    Detail("Loss scale", p.scale > 0 ? Value(p.scale) : "Unverified");
    Detail("Unscaled norm", Score(x, k));
  } else if (k == Kind::Relu) {
    CardHeading("Unit activity");
    const bool ready = x.span == r.window;
    ImGui::TextWrapped("%zu of %zu silent this time.", p.silent.size(),
                       p.shape.back());
    if (ready)
      ImGui::TextWrapped("%zu silent throughout %d observations.",
                         x.common.size(), x.span);
    const float cell = std::max(16.f, ImGui::GetFontSize() + 3.f);
    const int columns =
        std::max(1, int(ImGui::GetContentRegionAvail().x / cell));
    const float height = std::min(
        144.f, cell * float((int(p.shape.back()) + columns - 1) / columns));
    if (ImGui::BeginChild("##units", {0, height + 6})) {
      const int cols =
          std::max(1, int(ImGui::GetContentRegionAvail().x / cell));
      for (size_t j = 0; j < p.shape.back(); ++j) {
        bool common =
            std::binary_search(x.common.begin(), x.common.end(), uint16_t(j));
        bool silent =
            std::binary_search(p.silent.begin(), p.silent.end(), uint16_t(j));
        if (j % cols)
          ImGui::SameLine(0, 2);
        const auto a = ImGui::GetCursorScreenPos();
        ImGui::Dummy({cell - 2, cell - 2});
        ImGui::GetWindowDrawList()->AddRectFilled(
            a, ImGui::GetItemRectMax(),
            DebuggerU32(common   ? DebuggerWarning()
                        : silent ? DebuggerMuted()
                                 : DebuggerSuccess(),
                        .78f),
            3);
        if (ImGui::IsItemHovered())
          ImGui::SetTooltip("Unit %zu   %s", j,
                            common   ? "Silent throughout"
                            : silent ? "Silent this time"
                                     : "Positive");
      }
    }
    ImGui::EndChild();
    ImGui::TextWrapped("%s",
                       ready ? "Green  Positive     Gray  Silent this time     "
                               "Amber  Silent throughout"
                             : "Green  Positive     Gray  Silent this time");
  } else {
    CardHeading("Activation statistics");
    const auto &base = s.points[r.reference];
    if (base.reason.empty() && base.shape == p.shape) {
      for (int i = 0; i < 5; ++i) {
        ImGui::TextColored(i == x.driver ? DebuggerAccent() : DebuggerMuted(),
                           "%s", measures[i]);
        ImGui::TextWrapped("%s   to   %s     Change %s",
                           Value(base.stats[i]).c_str(),
                           Value(p.stats[i]).c_str(),
                           Value(p.stats[i] - base.stats[i]).c_str());
      }
      if (x.driver >= 0)
        ImGui::TextWrapped("%s changed most relative to the reference spread.",
                           measures[x.driver]);
    }
  }
  Detail("Shape", Shape(p.shape));
}
} // namespace

// Settings for the next training run never mutate the worker's immutable plan.
struct StudioHealthView {
  StudioRecording graph;
  std::array<Series, 3> setup;
  int source = 0, kind = 0;
  uint64_t version = 0;
  double next_poll = 0;
  Review live, saved;
  std::string selected, notice, saved_notice;
  StudioRecording saved_graph;
  bool rules = false, chart = false;
  int saved_kind = -1;
  void Reset(const StudioRecording &g) {
    graph = g;
    for (int i = 0; i < 3; ++i) {
      setup[i] = {};
      setup[i].target.kind = Kind(i);
      setup[i].rule = health::Defaults(Kind(i));
    }
  }
};

StudioRecording *StudioDebuggerPanel::NextHealthGraph() {
  if (!health_view_ || health_view_->graph.nodes.empty())
    return nullptr;
  return &health_view_->graph;
}

void StudioDebuggerPanel::RenderHealthInspector() {
  CardHeading("Health over time");
  if (!health_view_)
    return;
  auto &v = *health_view_;
  Detail("Source", sources[v.source]);
  if (v.source == 0) {
    int count = 0;
    for (const auto &s : v.setup)
      if (s.rule.enabled) {
        ++count;
        ImGui::Spacing();
        ImGui::TextWrapped("%s", checks[int(s.target.kind)]);
        ImGui::TextWrapped("%s", Label(s.target).c_str());
        ImGui::TextWrapped("%d observations, %d distinct rows", s.rule.window,
                           s.rule.minimum);
      }
    if (!count)
      ImGui::TextWrapped("Enable a check to record summaries during training.");
    ImGui::Spacing();
    ImGui::TextWrapped("Warnings never pause training. For individual values "
                       "or pauses, open Tensor watches or Breakpoints.");
    return;
  }
  auto &review = v.source == 1 ? v.live : v.saved;
  if (!review.data || review.loading ||
      (v.source == 2 && review.run != layer_capture_run_id_)) {
    ImGui::TextWrapped("Choose a history to inspect its coverage.");
    return;
  }
  const auto &h = *review.data;
  Detail("Run", h.run);
  for (const auto &s : h.streams) {
    const int i = int(s.target.kind);
    auto &item = review.items[i];
    if (item.results.empty() || !item.review)
      continue;
    ImGui::PushID(i);
    ImGui::Spacing();
    ImGui::TextWrapped("%s", checks[i]);
    const auto available =
        std::count_if(s.points.begin(), s.points.end(),
                      [](const auto &p) { return p.reason.empty(); });
    ImGui::TextWrapped("%d of %d observations recorded", int(available),
                       int(s.points.size()));
    const auto first = std::find_if(item.results.begin(), item.results.end(),
                                    [](const auto &x) { return x.warning; });
    if (first != item.results.end()) {
      const int index = int(first - item.results.begin());
      if (ui::LinkButton("First warning")) {
        v.kind = i;
        item.At(index);
        v.chart = true;
      }
      ImGui::SetItemTooltip(
          "Inspect the earliest full warning window for this check.");
      ImGui::TextWrapped("%s", When(s.points[index]).c_str());
    } else
      ImGui::TextDisabled(
          "%s", item.review->enabled ? "No warning in this history" : "Muted");
    ImGui::PopID();
  }
  ImGui::Spacing();
  ImGui::TextWrapped("A gap breaks the window. An incomplete window cannot "
                     "rule out a problem.");
}

void StudioDebuggerPanel::PrepareHealth(const StudioRecording &graph) {
  if (!health_view_)
    return;
  auto &v = *health_view_;
  v.live = {};
  v.version = 0;
  v.notice.clear();
  History plan;
  plan.revision = graph.revision;
  for (const auto &s : v.setup)
    if (s.rule.enabled) {
      if (!MatchStudioGraph(v.graph, graph, s.target.node).allowed) {
        v.notice = "Graph changed. Review and reset the next run checks.";
        v.source = 0;
        return;
      }
      plan.streams.push_back(s);
    }
  if (plan.streams.empty())
    return;
  live_->health_session = std::make_shared<health::Session>(std::move(plan));
  v.source = 1;
  v.rules = v.chart = false;
}

namespace {
void Setup(StudioHealthView &v, const TrainingConfiguration &cfg,
           const StudioRecording &graph) {
  if (!v.graph.revision ||
      (v.graph.revision != graph.revision &&
       std::none_of(v.setup.begin(), v.setup.end(),
                    [](const auto &s) { return s.rule.enabled; })))
    v.Reset(graph);
  int anchor = -1;
  for (const auto &s : v.setup)
    if (s.target.node >= 0) {
      anchor = s.target.node;
      break;
    }
  if (anchor >= 0 && !MatchStudioGraph(v.graph, graph, anchor).allowed) {
    ImGui::TextWrapped("Project, revision or connections changed. Training "
                       "will skip these health checks.");
    if (ui::SecondaryButton("Reset for this graph")) {
      v.Reset(graph);
      v.notice.clear();
    }
    return;
  }
  const auto targets = studio_pins::Targets(cfg, graph);
  bool any = false;
  for (int i = 0; i < 3; ++i) {
    auto &s = v.setup[i];
    auto &t = s.target;
    const auto k = Kind(i);
    ImGui::PushID(i);
    std::vector<Target> choices;
    for (const auto &w : targets) {
      const auto *n = graph.Find(w.node);
      if (w.returning || w.backward != (k == Kind::Gradient) || !n ||
          (k == Kind::Relu && n->type != int(gui::NodeType::ReLU)))
        continue;
      choices.push_back({k, w.node, w.pin, t.call, w.layer,
                         n->name == "Dense N" ? "Dense" : n->name});
    }
    if (BeginCard("setup")) {
      CardHeading(checks[i]);
      ImGui::SetItemTooltip("%s", Tip(k));
      if (choices.empty()) {
        s.rule.enabled = false;
        ImGui::TextWrapped("%s", k == Kind::Relu
                                     ? "No ReLU output in this graph."
                                     : "No eligible output in this graph.");
      } else {
        if (t.node < 0)
          t = k == Kind::Relu ? choices.front() : choices.back();
        ImGui::Checkbox("Enable this check", &s.rule.enabled);
        ImGui::SetItemTooltip("Collect summaries for this output on the next "
                              "run. Never pauses training.");
        any |= s.rule.enabled;
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##target", Label(t).c_str(),
                              ImGuiComboFlags_HeightLarge)) {
          for (const auto &option : choices) {
            auto label = Label(option);
            if (ImGui::Selectable(label.c_str(), t == option))
              t = option;
            ImGui::SetItemTooltip("%s", label.c_str());
          }
          ImGui::EndCombo();
        }
        ImGui::TextWrapped("%s", Tip(k));
        if (ImGui::TreeNode("Rule settings")) {
          ImGui::TextUnformatted("Call");
          SameLineIfFits(85);
          ui::NumberField("##call", &t.call, 1, 65535, 0, 76,
                          "Invocation within the batch, starting at one");
          Fields(k, s.rule, true);
          ImGui::TreePop();
        }
      }
    }
    EndCard();
    ImGui::PopID();
  }
  ImGui::TextWrapped(
      "%s",
      any ? "Start training to collect these checks. The first 256 batches are "
            "retained. Short batches with a different shape are excluded."
          : "Choose an output and enable a check before starting training.");
  if (ImGui::TreeNode("Coverage and cost")) {
    ImGui::TextWrapped(
        "Up to 512 identified rows, 4,096 ReLU units and 1,048,576 float32 "
        "values per output. On CPU, checks of 65,536 values or more use a "
        "temporary local copy of up to 4 MiB per check. Smaller outputs and "
        "GPU checks read only summaries. Percentiles can slow training.");
    ImGui::TextWrapped("Padded, sparse and preference batches are excluded. "
                       "Warnings never interrupt training.");
    ImGui::TreePop();
  }
}

struct RecordedChoice {
  Target target;
  std::string key;
};
History Scan(const std::string &run, const StudioRecording &graph,
             const RecordedChoice &choice) {
  History h;
  h.run = run;
  h.revision = graph.revision;
  const auto k = choice.target.kind;
  Series s;
  s.target = choice.target;
  s.rule = health::Defaults(k);
  s.rule.enabled = true;
  s.rule.window = 2;
  s.rule.minimum = k == Kind::Relu ? 16 : 8;
  if (k == Kind::Shift)
    s.rule.limit = .3;
  const StudioCaptureDevice device;
  if (!device.Ready()) {
    h.message = "Compute device unavailable.";
    return h;
  }
  auto captures = ListLayerCaptureInfo(run);
  std::sort(captures.begin(), captures.end(),
            [](const auto &a, const auto &b) { return a.epoch < b.epoch; });
  size_t budget = 128u << 20;
  int prev = 0;
  std::vector<size_t> expected;
  for (const auto &info : captures) {
    if (!info.epoch)
      continue;
    if (s.points.size() >= 32) {
      h.full = true;
      break;
    }
    if (prev && info.epoch != prev + 1) {
      auto &gap = s.points.emplace_back();
      gap.epoch = prev + 1;
      gap.reason = "Missing epoch. The window restarts.";
      if (s.points.size() >= 32) {
        h.full = true;
        break;
      }
    }
    prev = info.epoch;
    auto &p = s.points.emplace_back();
    p.epoch = info.epoch;
    p.reason = "Selected output or call unavailable.";
    if (k == Kind::Gradient) {
      const auto pass = backward_history::Load(run, info.epoch);
      if (!pass) {
        p.reason = "No backward arrivals recorded for this epoch.";
        continue;
      }
      for (const auto &e : pass->events) {
        if (e.input || e.node != s.target.node || e.pin != s.target.pin ||
            e.call != s.target.call ||
            (e.pin < 0 && size_t(e.module) != s.target.layer))
          continue;
        p.shape = e.shape;
        p.batch = pass->batch;
        if (!e.note.empty())
          p.reason = e.note;
        else if (e.values.empty() || e.values.size() != e.count)
          p.reason = fmt::format("Partial gradient. {} of {} values retained.",
                                 e.values.size(), e.count);
        else {
          Tensor t({1, e.count}, e.values.data());
          p = health::Reduce(t, k, 0);
          p.shape = e.shape;
          p.batch = pass->batch;
          p.epoch = info.epoch;
        }
        break;
      }
      continue;
    }
    if (info.bytes > budget || info.bytes > (32u << 20)) {
      p.reason = "Snapshot exceeds the review budget.";
      continue;
    }
    budget -= info.bytes;
    const auto capture = LoadLayerCapture(run, info.label);
    if (!capture)
      continue;
    const auto &opts = capture->Options();
    if ((opts.selection.revision &&
         opts.selection.revision != graph.revision) ||
        (!opts.selection.project.empty() && !graph.project.empty() &&
         opts.selection.project != graph.project)) {
      p.reason = "Snapshot identity differs from the saved graph.";
      continue;
    }
    for (const auto &layer : capture->Layers())
      for (const auto &value : layer.tensors) {
        if (value.role != CapturedTensorRole::Output ||
            tensor_watch::Key(layer, value) != choice.key)
          continue;
        p.shape = value.tensor.Shape();
        if (expected.empty())
          expected = p.shape;
        if (expected != p.shape) {
          p.reason = "Tensor shape changed.";
          continue;
        }
        p = health::Reduce(value.tensor, k, 0);
        p.epoch = info.epoch;
        if (!p.shape.empty() &&
            (p.shape.size() == 4 ? p.shape.back() : p.shape.front()) ==
                opts.samples)
          p.coverage.assign(health::kWindow, unsigned(opts.samples));
      }
  }
  if (!s.points.empty())
    h.streams.push_back(std::move(s));
  else
    h.message = "No saved training epochs for this output.";
  return h;
}
void HistoryControls(Inspector &ui, const Series &s, Rule &r, bool archived) {
  const auto kind = s.target.kind;
  const int n = int(s.points.size());
  if (kind == Kind::Shift) {
    ImGui::TextDisabled("Reference");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##ref", When(s.points[r.reference]).c_str())) {
      for (int i = 0; i < n - 1; ++i)
        if (s.points[i].reason.empty()) {
          ImGui::PushID(i);
          if (ImGui::Selectable(When(s.points[i]).c_str(), r.reference == i)) {
            r.reference = i;
            ui.results.clear();
          }
          ImGui::PopID();
        }
      ImGui::EndCombo();
    }
  }
  if (ImGui::Checkbox("Enable this check", &r.enabled))
    ui.results.clear();
  ImGui::SetItemTooltip("Reassess the displayed history only. The worker keeps "
                        "its original settings.");
  if (Fields(kind, r, !archived))
    ui.results.clear();
}
} // namespace

void StudioDebuggerPanel::RenderHealth() {
  if (!health_view_)
    health_view_ = std::make_shared<StudioHealthView>();
  auto &v = *health_view_;
  const bool training = TrainingManager::Instance().IsTrainingActive();
  ImGui::TextColored(DebuggerBright(), ICON_FA_BUG "  Health over time");
  if (!v.notice.empty())
    ImGui::TextWrapped("%s", v.notice.c_str());
  SubViewSelector("##healthSource", sources, 3, &v.source);
  if (v.source == 0) {
    if (training) {
      ImGui::TextWrapped("Next run settings unlock when training finishes.");
      return;
    }
    auto *config = live_compile_ ? live_compile_->CleanConfig() : nullptr;
    if (!config || !current_graph) {
      ImGui::TextWrapped("Compile the graph to choose exact outputs.");
      return;
    }
    Setup(v, *config, current_graph());
    return;
  }
  auto &review = v.source == 1 ? v.live : v.saved;
  if (v.source == 1) {
    if (!live_ || !live_->health_session) {
      ImGui::TextWrapped("No health checks were enabled for this run. Choose "
                         "Next run to set them up.");
      return;
    }
    if (ImGui::GetTime() >= v.next_poll) {
      v.next_poll = ImGui::GetTime() + .2;
      if (auto h = live_->health_session->Read(v.version))
        review.Set(h);
    }
  } else {
    const auto run = layer_capture_run_id_;
    if (ui::LinkButton("Choose saved run")) {
      SelectSection(StudioDebuggerSection::Overview);
      section_view_[0] = 1;
    }
    ImGui::SetItemTooltip("Open a training run in Saved runs, then return to "
                          "Runtime and Watches.");
    if (run.empty() || !ShownTrainingRecord()) {
      ImGui::TextWrapped("Choose a saved training run with a graph recording.");
      return;
    }
    if (review.run != run) {
      const auto &next = Recording();
      const bool same =
          !v.saved_graph.nodes.empty() &&
          MatchStudioGraph(v.saved_graph, next, v.saved_graph.nodes.front().id)
              .allowed;
      if (!same)
        v.selected.clear();
      v.saved_graph = next;
      v.saved_notice.clear();
      review = {};
      review.run = run;
      v.saved_kind = -1;
      review.loading = true;
      const auto rev = Recording().revision;
      auto result = std::make_shared<History>();
      AsyncTaskManager::Instance().RunAsync(
          "Health over time",
          [result, run, rev](LambdaTask &) {
            *result = health::Load(run, rev);
          },
          nullptr,
          [weak = std::weak_ptr<StudioHealthView>(health_view_), result,
           run](bool, const std::string &) {
            if (auto a = weak.lock(); a && a->saved.run == run) {
              a->saved.loading = false;
              a->saved_notice = result->message;
              a->saved.Set(result);
            }
          });
    }
    if (review.loading) {
      ImGui::TextDisabled("Reading recorded evidence...");
      return;
    }
    if (!review.data || review.data->streams.empty() || v.saved_kind >= 0) {
      if (!v.saved_notice.empty())
        ImGui::TextWrapped("%s", v.saved_notice.c_str());
      if (!layer_capture_) {
        ImGui::TextWrapped(
            "%s",
            layer_capture_loading_
                ? "Reading layer snapshots..."
                : "No health history or evaluation captures for this run.");

        return;
      }
      ImGui::TextWrapped(
          "Inspect snapshots from this run. Repeated evaluation rows count "
          "once. Older backward previews lack a verified loss scale.");
      SubViewSelector("##recordedKind", checks, 3, &v.kind);
      const auto &graph = Recording();
      std::vector<RecordedChoice> choices;
      for (const auto &layer : layer_capture_->Layers()) {
        const auto *node = graph.Find(layer.node_id);
        if (!node || (v.kind == 2 && node->type != int(gui::NodeType::ReLU)))
          continue;
        for (const auto &value : layer.tensors)
          if (value.role == CapturedTensorRole::Output) {
            choices.push_back(
                {{Kind(v.kind), layer.node_id, tensor_watch::Pin(layer, value),
                  int(layer.invocation) + 1, layer.module_index,
                  layer.node_name},
                 tensor_watch::Key(layer, value)});
          }
      }
      if (choices.empty()) {
        ImGui::TextWrapped("No eligible output in this recording.");
        return;
      }
      auto it =
          std::find_if(choices.begin(), choices.end(), [&](const auto &item) {
            return item.key == v.selected;
          });
      if (it == choices.end()) {
        if (!v.selected.empty() && v.saved_kind < 0)
          v.saved_notice =
              "Previous output unavailable. Review the newly selected output.";
        it = choices.begin();
      }
      ImGui::SetNextItemWidth(-1);
      if (ImGui::BeginCombo("##savedTarget", Label(it->target).c_str())) {
        for (auto a = choices.begin(); a != choices.end(); ++a) {
          ImGui::PushID(a->key.c_str());
          if (ImGui::Selectable(Label(a->target).c_str(), it == a))
            it = a;
          ImGui::PopID();
        }
        ImGui::EndCombo();
      }
      if (v.selected != it->key || v.saved_kind != v.kind) {
        v.selected = it->key;
        v.saved_kind = v.kind;
        review.data.reset();
        review.items = {};
      }
      if (ui::SecondaryButton("Read history", !training,
                              "Wait for training to finish before reading "
                              "evaluation tensors.")) {
        v.saved_notice.clear();
        auto result = std::make_shared<History>();
        review.loading = true;
        AsyncTaskManager::Instance().RunAsync(
            "Read health observations",
            [result, run, graph, choice = *it](LambdaTask &) {
              *result = Scan(run, graph, choice);
            },
            nullptr,
            [weak = std::weak_ptr<StudioHealthView>(health_view_), result,
             run](bool ok, const std::string &) {
              if (auto a = weak.lock(); a && a->saved.run == run) {
                if (!ok)
                  result->message =
                      "Snapshot read failed. Check recording availability.";
                a->saved.loading = false;
                a->saved.Set(result);
              }
            });
        return;
      }
      ImGui::SetItemTooltip("Up to 32 epochs. Read at most 32 MiB per snapshot "
                            "and 128 MiB total.");
      if (!review.data)
        return;
    }
  }
  if (!review.data) {
    ImGui::TextDisabled("Waiting for the worker...");
    return;
  }
  const auto &h = *review.data;
  if (!h.message.empty())
    ImGui::TextWrapped("%s", h.message.c_str());
  if (h.streams.empty())
    return;
  bool archive = v.source == 2 && v.saved_kind >= 0;
  ImGui::PushID(v.source);
  ImGui::PushID(h.run.c_str());
  Detail("Run", h.run.empty() ? "Starting" : h.run);
  if (h.full)
    ImGui::TextWrapped(
        "%s", archive ? "Showing the first 32 observations."
                      : "First 256 batches retained. Collection stopped.");
  auto get = [&](int i) -> const Series * {
    for (const auto &s : h.streams)
      if (int(s.target.kind) == i)
        return &s;
    return nullptr;
  };
  if (!get(v.kind))
    v.kind = int(h.streams.front().target.kind);
  const float width = ImGui::GetContentRegionAvail().x;
  const bool wide = width > 980.f;
  const bool columns =
      wide &&
      ImGui::BeginTable(archive ? "##archivedLayout" : "##healthLayout",
                        archive ? 2 : 3, ImGuiTableFlags_SizingStretchProp);
  if (columns) {
    if (!archive)
      ImGui::TableSetupColumn("Checks", ImGuiTableColumnFlags_WidthFixed, 205);
    ImGui::TableSetupColumn("Observation", ImGuiTableColumnFlags_WidthStretch,
                            1);
    ImGui::TableSetupColumn("Settings", ImGuiTableColumnFlags_WidthFixed, 245);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
  }
  for (int i = 0; i < 3; ++i) {
    const auto *stream = get(i);
    if (!stream)
      continue;
    auto &item = review.items[i];
    if (!item.review)
      item.review = stream->rule;
    if (item.results.empty()) {
      Series copy = *stream;
      copy.rule = *item.review;
      item.results = health::Assess(copy);
    }
    if (item.latest || item.pos >= int(item.results.size()))
      item.pos = int(item.results.size()) - 1;
    ImGui::PushID(i);
    if (!archive) {
      if (ImGui::Selectable(checks[i], v.kind == i))
        v.kind = i;
      ImGui::SetItemTooltip("%s", Tip(Kind(i)));
      if (!item.results.empty()) {
        auto &a = item.results[item.pos];
        ImGui::TextColored(a.warning ? DebuggerWarning() : DebuggerMuted(),
                           "%s", health::Status(a, *item.review));
        if (!a.warning && std::any_of(item.results.begin(), item.results.end(),
                                      [](const auto &x) { return x.warning; }))
          ImGui::TextColored(DebuggerWarning(), "Warning in history");
      }
    }
    ImGui::PopID();
  }
  if (columns && !archive)
    ImGui::TableNextColumn();
  const auto &s = *get(v.kind);
  auto &item = review.items[v.kind];
  auto &r = *item.review;
  const auto kind = s.target.kind;
  ImGui::PushID(v.kind);
  if (v.chart) {
    // Anchor at the card's own top, independent of the previous column.
    ImGui::SetScrollFromPosY(ImGui::GetCursorPosY(), 0.f);
    v.chart = false;
  }
  if (BeginCard("##point")) {
    CardHeading(checks[v.kind]);
    ImGui::TextWrapped("%s", Label(s.target).c_str());
    if (!columns) {
      if (ui::LinkButton("Rules"))
        v.rules = true;
      ImGui::SetItemTooltip("Go to the settings for this observation.");
    }
    if (item.results.empty())
      ImGui::TextWrapped("Waiting for the first completed observation.");
    else {
      const int n = int(item.results.size());
      if (item.playing && ImGui::GetTime() >= item.tick) {
        item.tick = ImGui::GetTime() + 1.;
        item.pos = std::min(item.pos + 1, n - 1);
        if (item.pos == n - 1)
          item.playing = false;
      }
      auto &x = item.results[item.pos];
      DebuggerStatusPill(health::Status(x, r), x.warning ? DebuggerTone::Warning
                                                         : DebuggerTone::Info);
      SameLineIfFits(155);
      ImGui::TextWrapped("%s", When(s.points[item.pos]).c_str());
      Detail(kind == Kind::Gradient ? "Unscaled norm"
             : kind == Kind::Relu   ? "Inactive share"
                                    : "Shift",
             Score(x, kind));
      Detail("Window", fmt::format("{} / {}", x.span, r.window));
      Detail("Distinct rows",
             fmt::format("{}   Minimum {}", x.rows, r.minimum));
      Plot(s, item, r);
      if (ui::SecondaryButton("Previous", item.pos > 0, "First observation"))
        item.At(item.pos - 1);
      SameLineIfFits(68);
      if (ui::SecondaryButton("Next", item.pos < n - 1, "Latest observation"))
        item.At(item.pos + 1);
      SameLineIfFits(116);
      if (ui::PrimaryButton(item.playing ? "Pause" : "Play history", n > 1,
                            "Waiting for more observations")) {
        item.playing = !item.playing;
        item.latest = false;
        item.tick = ImGui::GetTime() + 1.;
        if (item.pos == n - 1)
          item.pos = 0;
      }
      SameLineIfFits(74);
      if (ui::SecondaryButton("Latest")) {
        item.At(n - 1);
        item.latest = true;
      }
      const auto first = std::find_if(item.results.begin(), item.results.end(),
                                      [](const auto &a) { return a.warning; });
      if (first != item.results.end()) {
        const int index = int(first - item.results.begin());
        if (ui::LinkButton("First warning"))
          item.At(index);
        ImGui::SetItemTooltip(
            "Jump to the earliest complete warning window in this history.");
        SameLineIfFits(158);
        ImGui::TextWrapped("%s", When(s.points[index]).c_str());
      }
    }
  }
  EndCard();
  if (!item.results.empty()) {
    if (BeginCard("##evidence"))
      Evidence(s, item, r);
    EndCard();
  }
  if (columns)
    ImGui::TableNextColumn();
  if (v.rules) {
    ImGui::SetScrollFromPosY(ImGui::GetCursorPosY(), 0.f);
    v.rules = false;
  }
  if (BeginCard("##rule")) {
    CardHeading("Rule settings");
    if (!columns && ui::LinkButton("Chart"))
      v.chart = true;
    ImGui::TextWrapped("Review only. Next run settings are separate.");
    if (!item.results.empty())
      HistoryControls(item, s, r, archive);
    if (ImGui::TreeNode("Recording details")) {
      Detail("Revision", std::to_string(h.revision));
      Detail("Phase", kind == Kind::Gradient ? "Training backward"
                      : archive              ? "Evaluation forward"
                                             : "Training forward");
      Detail("Source", Label(s.target));
      Detail("History estimate",
             fmt::format("{:.1f} KiB", health::Retained(h) / 1024.));
      if (!archive) {
        double ms = 0;
        size_t bytes = 0;
        for (const auto &point : s.points) {
          ms += point.ms;
          bytes += point.bytes;
        }
        Detail("Summary time", fmt::format("{:.2f} ms", ms));
        if (bytes >= 1024 * 1024)
          Detail("Readback", fmt::format("{:.2f} MiB", bytes / 1048576.));
        else
          Detail("Readback", fmt::format("{} bytes", bytes));
        if (std::any_of(s.points.begin(), s.points.end(), [](const auto &p) {
              return p.bytes > (health::kUnits + 1) * sizeof(float);
            }))
          ImGui::TextWrapped("Includes local CPU copies. Only the summaries "
                             "are saved.");
        ImGui::TextWrapped(
            "Selected check only. Device waits can contribute to the time.");
      }
      ImGui::TreePop();
    }
  }
  EndCard();
  ImGui::PopID();
  if (columns)
    ImGui::EndTable();
  ImGui::PopID();
  ImGui::PopID();
}
} // namespace cyxwiz
