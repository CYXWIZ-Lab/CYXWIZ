#include "language_graph_panel.h"
#include "../core/active_model_use.h"
#include "../core/async_task_manager.h"
#include "../core/test_manager.h"
#include "../core/project_manager.h"
#include "../core/training_activity.h"
#include "../core/training_manager.h"
#include "separate_windows.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include <atomic>
#include <utility>
#include <cfloat>
#include <chrono>
#include <deque>
#include <imgui.h>
#include <mutex>
#include <optional>
#include <thread>

namespace cyxwiz::language_graph::panel {
namespace {
constexpr auto title = "Language training###LanguageTraining";
struct Job {
  std::weak_ptr<const void> project;
  std::shared_ptr<ActiveModelUse> claim;
  std::optional<TrainingActivity> activity{std::in_place,
                                           TrainingActivity::Kind::RL};
  std::atomic<bool> paused{false}, saving{false}, cancel{false};
  uint64_t task = 0, hash = 0;
  bool debug = false;
  Plan plan;
  std::mutex lock;
  int step = 0;
  Phase phase = Phase::Preparing;
  std::optional<float> loss, reward;
  std::string status = "Preparing training", path;
  std::deque<Update> pending;
  // Only the UI thread reads history and the plot.
  std::deque<Update> history;
  std::vector<float> plot;
  rollout::Result batch;
  Result result;
};
struct View {
  std::shared_ptr<Job> work;
  bool visible = false, active = false;
  std::string error;
  std::optional<DebugResult> debug;
  std::optional<Candidate> candidate;
  std::weak_ptr<const void> candidate_project;
};
View &Get() {
  static View v;
  return v;
}
const char *Label(Method m) {
  return m == Method::Reward ? "Reward model"
         : m == Method::PPO  ? "Language PPO"
                             : "Language GRPO";
}
void Controls() {
  if (!Active())
    return;
  if (Get().work->saving || Get().work->cancel) {
    ImGui::TextDisabled("%s",
                        Get().work->saving ? "Saving checkpoint" : "Stopping");
    return;
  }
  if (ui::SecondaryButton(Paused() ? "Resume" : "Pause"))
    Pause(!Paused());
  if (ImGui::GetContentRegionAvail().x > 140)
    ImGui::SameLine();
  if (ui::SecondaryButton("Stop..."))
    ImGui::OpenPopup("##stop_language");
  if (ImGui::BeginPopup("##stop_language")) {
    if (CanSave() && ImGui::MenuItem("Stop and keep a checkpoint"))
      Stop(true);
    if (ImGui::MenuItem("Stop without saving"))
      Stop(false);
    ImGui::EndPopup();
  }
}
void Text(const std::string &s) { ImGui::TextWrapped("%s", s.c_str()); }
void Draw(Job &w) {
  const auto &p = w.plan;
  std::string status, path;
  rollout::Result batch;
  auto &rows = w.history;
  auto &loss = w.plot;
  int step;
  {
    std::lock_guard guard(w.lock);
    status = w.status;
    path = w.path;
    batch = w.batch;
    step = w.step;
    if (!w.pending.empty()) {
      for (auto &u : w.pending) {
        if (rows.size() == 256) rows.pop_front();
        rows.push_back(std::move(u));
      }
      w.pending.clear();
      loss.clear();
      loss.reserve(256);
      for (const auto &u : rows) loss.push_back(u.loss);
    }
  }
  ImGui::TextColored(ui::CurrentTokens().accent_text, "%s", Label(p.method));
  if (ImGui::GetContentRegionAvail().x > 420)
    ImGui::SameLine();
  Controls();
  if (!Get().error.empty())
    Text(Get().error);
  else if (Active())
    Text(Paused() ? "Pause requested. Resume to continue." : status);
  else
    Text(w.debug ? "Local Debug passed. No weights changed."
         : w.result.restart
             ? "Restart saved. Use Train > Resume a run with this graph."
             : "Saved. Evaluate on independent prompts before use.");
  const bool fit = p.method == Method::Reward;
  if (!fit) {
    int cycle = rows.empty() ? 1 : rows.back().cycle;
    Text("Cycle " + std::to_string(cycle) + " / " + std::to_string(p.cycles) +
         "    Pass " + std::to_string(rows.empty() ? 0 : rows.back().pass) +
         " / " + std::to_string(p.Passes()) + "    Adam updates " +
         std::to_string(step) + " / " + std::to_string(p.Updates()));
  }
  if (!w.debug)
    ImGui::ProgressBar(float(step) / p.Updates(), ImVec2(-1, 5), "");
  if (!path.empty()) {
    if (ui::SecondaryButton(fit ? "Copy reward model path" : "Copy checkpoint path"))
      ImGui::SetClipboardText(path.c_str());
    if (ImGui::TreeNode("Location")) {
      Text(path);
      if (!fit)
        Text("Keep the run directory with its cycle checkpoints together.");
      ImGui::TreePop();
    }
  }
  if (!ImGui::BeginTabBar("##language_tabs",
                          ImGuiTabBarFlags_FittingPolicyScroll))
    return;
  if (ImGui::BeginTabItem(fit ? "Epochs" : "Cycles")) {
    if (!fit)
      Text("Collect fresh answers   >   Verify   >   Update   >   Checkpoint");
    if (!rows.empty()) {
      auto &u = rows.back();
      const int count = fit ? 4 : p.method == Method::PPO ? 5 : 4;
      const int columns = std::clamp(int(ImGui::GetContentRegionAvail().x /
                                     (ImGui::GetFontSize() * 8.5f)), 1, count);
      if (ImGui::BeginTable("##metrics", columns, ImGuiTableFlags_SizingStretchSame)) {
        auto field = [](const char *label, float value) {
          ImGui::TableNextColumn();
          ImGui::TextDisabled("%s", label);
          ImGui::Text("%.6g", value);
        };
        if (fit) {
          field("Epoch", float(u.step));
          field("Training loss", u.loss);
          field("Validation loss", u.value);
          field("Margin", u.reward);
        } else {
          field("Mean reward", u.reward);
          field("Policy loss", u.loss);
          if (p.method == Method::PPO) field("Value loss", u.value);
          field("KL", u.kl);
          ImGui::TableNextColumn();
          ImGui::TextDisabled("Clipped actions");
          ImGui::Text("%zu / %zu", u.clips, u.actions);
        }
        ImGui::EndTable();
      }
      if (loss.size() > 1) {
        ImGui::Spacing();
        ImGui::TextDisabled("%s", fit ? "Training loss by epoch" : "Policy loss by replay");
        ImGui::PlotLines("##loss", loss.data(), int(loss.size()), 0, nullptr, FLT_MAX,
                         FLT_MAX, {-1, std::clamp(ImGui::GetContentRegionAvail().y - 48, 64.f, 190.f)});
      }
      if (batch) {
        Text("Device   " + batch->snapshot.route);
        ImGui::TextWrapped("%zu responses    %zu actions    Seed %u",
                           batch->metrics.responses, u.actions, u.seed);
      }
    }
    ImGui::EndTabItem();
  }
  if (ImGui::BeginTabItem("History")) {
    if (ImGui::BeginTable("##history", 6,
                          ImGuiTableFlags_ScrollX | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_ScrollY,
                          ImVec2(-1, 210))) {
      for (auto name :
           {"Cycle", fit ? "Epoch" : "Pass", "Step", fit ? "Margin" : "Reward",
            "Loss", fit ? "Validation" : "KL"})
        ImGui::TableSetupColumn(name, ImGuiTableColumnFlags_WidthFixed, 86);
      ImGui::TableHeadersRow();
      for (auto i = rows.rbegin(); i != rows.rend(); ++i) {
        ImGui::TableNextRow();
        for (int x : {i->cycle, i->pass, i->step}) {
          ImGui::TableNextColumn();
          ImGui::Text("%d", x);
        }
        for (float x : {i->reward, i->loss, fit ? i->value : i->kl}) {
          ImGui::TableNextColumn();
          ImGui::Text("%.5g", x);
        }
      }
      ImGui::EndTable();
    }
    ImGui::EndTabItem();
  }
  if (!fit && ImGui::BeginTabItem("Rewards")) {
    if (batch) {
      Text("Current batch only. Scores reflect the frozen scorer's "
           "preferences.");
      ImGuiListClipper clip;
      clip.Begin(int(batch->metrics.responses),
                 ImGui::GetTextLineHeightWithSpacing());
      while (clip.Step())
        for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
          auto &g = batch->groups[size_t(i) / batch->snapshot.per_group];
          auto &a = g.answers[size_t(i) % batch->snapshot.per_group];
          std::string line =
              g.id.substr(0, 50) + "    " + std::to_string(a.reward) + "    " +
              rollout::Label(a.stop) + "    " + a.text.substr(0, 120);
          std::replace(line.begin(), line.end(), '\n', ' ');
          ImGui::TextUnformatted(line.c_str());
          if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            Text(g.prompt.substr(0, 500));
            Text(a.text.substr(0, 800));
            ImGui::EndTooltip();
          }
        }
    } else
      Text("Waiting for a verified batch.");
    ImGui::EndTabItem();
  }
  if (ImGui::BeginTabItem("Details")) {
    if (batch) {
      Text("Device   " + batch->snapshot.route);
      Text("Policy   " + batch->snapshot.policy);
      Text("Batch   " + batch->seal);
      ImGui::TextWrapped(
          "Seed %u   Actions %zu   Replay KL %.3g   Ratio error %.3g",
          batch->snapshot.seed, batch->metrics.actions,
          batch->metrics.replay_kl, batch->metrics.ratio_error);
    }
    Text("Input   " + p.input.prompts);
    Text("Output   " + p.output);
    if (!fit)
      Text("Frozen scorer   " + p.input.scorer);
    ImGui::EndTabItem();
  }
  ImGui::EndTabBar();
}
} // namespace
const Candidate* LatestCandidate() {
  const auto& v = Get();
  return v.candidate && !v.candidate_project.expired() ? &*v.candidate : nullptr;
}
bool Active() { return Get().active; }
bool Paused() { return Active() && Get().work->paused; }
training_flow::RunSnapshot FlowSnapshot() {
  training_flow::RunSnapshot run;
  if (!Active()) return run;
  auto &w = *Get().work;
  if (w.debug || w.cancel) return run;
  run.kind = training_flow::RunKind::Language;
  run.state = Paused() ? training_flow::RunState::Paused : training_flow::RunState::Running;
  std::lock_guard guard(w.lock);
  run.phase = w.phase;
  run.reward = w.reward;
  run.loss = w.loss;
  return run;
}
bool CanSave() {
  return Active() && !Get().work->debug &&
         Get().work->plan.method != Method::Reward;
}
void Show() {
  Get().visible = true;
  ::gui::BringToFront(title);
}
void Pause(bool value) {
  if (Active())
    Get().work->paused = value;
}
void Stop(bool keep) {
  if (!Active())
    return;
  if (keep && CanSave())
    Get().work->saving = true;
  else
    Get().work->cancel = true;
  Pause(false);
}
void Shutdown() { Stop(false); }
void Toolbar() {
  if (ui::LinkButton("Language run"))
    Show();
  ImGui::SameLine();
  Controls();
}
bool Start(const std::vector<::gui::MLNode> &nodes,
           const std::vector<::gui::NodeLink> &links, const std::string &root,
           std::string &error, const std::string &restart, bool debug,
           uint64_t hash) {
  if (Active()) {
    error = "A language run is already active.";
    Show();
    return false;
  }
  auto c = Compile(nodes, links, root);
  if (!c.error.empty()) {
    error = c.error;
    return false;
  }
  auto w = std::make_shared<Job>();
  if (!*w->activity) {
    error = "Another run owns the device.";
    return false;
  }
  w->claim = ActiveModelUse::TryClaim(
      "Language graph", TrainingManager::Instance().IsTrainingActive(),
      TestManager::Instance().IsTestingActive(), &error);
  if (!w->claim)
    return false;
  w->project = ProjectManager::Instance().GetSessionToken();
  w->plan = std::move(c.plan);
  w->debug = debug;
  w->hash = hash;
  w->task = AsyncTaskManager::Instance().RunAsync(
      debug ? "Language Local Debug" : Label(w->plan.method),
      [w, restart](LambdaTask &task) {
        Hooks h;
        h.worker.cancelled = [&] {
          while (w->paused && !w->cancel && !w->saving &&
                 !task.IsCancelRequested())
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
          return w->cancel || task.IsCancelRequested();
        };
        h.worker.progress = [&](const std::string &text, size_t count, size_t) {
          std::lock_guard guard(w->lock);
          w->status = text;
          w->step = int(count);
        };
        h.phase = [&](Phase phase) {
          std::lock_guard guard(w->lock);
          w->phase = phase;
        };
        h.report = [&](auto &u, rollout::Result batch) {
          std::lock_guard guard(w->lock);
          if (w->pending.size() == 256)
            w->pending.pop_front();
          w->pending.push_back(u);
          w->batch = std::move(batch);
          w->step = u.step;
          w->reward = u.reward;
          w->loss = u.loss;
        };
        h.save = [&] { return w->saving.load(); };
        h.checkpoint = [&](const auto &path) {
          std::lock_guard guard(w->lock);
          w->path = path;
        };
        w->result = Run(w->plan, h, restart, w->debug);
      },
      nullptr,
      [w](bool ok, const std::string &failure) {
        auto &v = Get();
        w->claim.reset();
        w->activity.reset();
        v.active = false;
        if (!ok)
          v.error = failure.empty() ? "Training stopped." : failure;
        if (w->debug)
          v.debug = DebugResult{w->hash, v.error};
        if (ok) {
          w->path = w->result.path;
          w->step = w->result.updates;
          if (!w->debug && w->plan.method != Method::Reward && !w->result.restart &&
              !w->project.expired() && !w->path.empty() && w->step == w->plan.Updates()) {
            v.candidate = Candidate{w->plan.method, w->path};
            v.candidate_project = w->project;
          }
        }
      },
      std::weak_ptr<const void>(w));
  Get().work = w;
  Get().active = true;
  Get().error.clear();
  Show();
  return true;
}
std::optional<DebugResult> Render() {
  auto &v = Get();
  if (v.visible) {
    ImGui::SetNextWindowSize({720, 440}, ImGuiCond_FirstUseEver);
    ::gui::NextWindowMayLeave(title);
    bool expanded = ImGui::Begin(title, &v.visible);
    ::gui::TabMenu(title, &v.visible);
    if (expanded && v.work) Draw(*v.work);
    else if (expanded) Text("Choose a language workflow on an empty graph, configure each node, then press Train (F5).");
    ImGui::End();
  }
  return std::exchange(v.debug, std::nullopt);
}
} // namespace cyxwiz::language_graph::panel
