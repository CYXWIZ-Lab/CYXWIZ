#include "rl_rules_view.h"

#include "../core/rl/engine_terms.h"
#include "../core/rl_graph_presentation.h"
#include "../plugin/registries/plugin_environment_registry.h"
#include "icons.h"
#include "rl_task_view.h"
#include "ui_buttons.h"
#include "ui_fonts.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace gui {

namespace {

namespace rules = cyxwiz::rl_rules;
namespace ui = cyxwiz::ui;
using cyxwiz::plugin::PluginEnvironmentRegistry;

rules::Inputs ToInputs(std::string key, PluginEnvironmentRegistry::Rules found) {
    rules::Inputs in;
    in.key = std::move(key);
    in.info = std::move(found.info);
    if (found.described) in.rules = std::move(found.rules);
    in.rules_problem = std::move(found.problem);
    in.engine_terms = std::move(found.engine_terms);
    return in;
}

void Wrapped(const ImVec4& colour, const std::string& text) {
    if (!text.empty()) ui::TextWrapAnywhere(text, colour);
}

// A card's collapsible title, open at first
bool Fold(const char* title, const char* help, bool open_at_first) {
    bool open = false;
    {
        ui::FontScope medium(ui::Font::Medium);
        open = ImGui::TreeNodeEx(title, ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanLabelWidth |
                                            (open_at_first ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None));
    }
    ui::Tooltip(help);
    return open;
}

void FlowCard(const rules::FlowFact& fact) {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard(fact.label.c_str());
    Wrapped(t.text_dim, fact.label);
    {
        ui::FontScope medium(ui::Font::Medium);  // ends before its card: ImGui wants fonts popped in their window
        Wrapped(t.text, fact.value);
    }
    ui::EndCard();
}

// What goes round: the environment's observations, the policy's action, the reward and the next state
void RenderFlow(const rules::Page& page) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (ImGui::GetContentRegionAvail().x < 420.0f) {  // one under the other in a narrow window
        for (const auto& fact : page.flow) FlowCard(fact);
        return;
    }
    if (!ImGui::BeginTable("##rl_rules_flow", 5, ImGuiTableFlags_NoPadOuterX)) return;
    const float arrow = ImGui::CalcTextSize(ICON_FA_ARROW_RIGHT).x;
    for (int column = 0; column < 5; ++column)
        ImGui::TableSetupColumn("", column % 2 == 0 ? ImGuiTableColumnFlags_WidthStretch : ImGuiTableColumnFlags_WidthFixed,
                                column % 2 == 0 ? 1.0f : arrow);
    for (size_t i = 0; i < page.flow.size(); ++i) {
        if (i > 0) {
            ImGui::TableNextColumn();  // the arrow, at the middle of the cards' two lines
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + t.card_padding.y + ImGui::GetTextLineHeight() * 0.5f);
            ImGui::TextColored(t.text_dim, "%s", ICON_FA_ARROW_RIGHT);
        }
        ImGui::TableNextColumn();
        FlowCard(page.flow[i]);
    }
    ImGui::EndTable();
}

// A row's label and its rules, each its name and then its text: beside it when that fits, else under it
void RenderRows(const std::vector<rules::Row>& rows) {
    const ui::Tokens& t = ui::CurrentTokens();
    float label_width = 0.0f;
    for (const auto& row : rows) label_width = std::max(label_width, ImGui::CalcTextSize(row.label.c_str()).x);
    if (!ImGui::BeginTable("##rl_rules", 2, ImGuiTableFlags_NoPadOuterX)) return;
    ImGui::TableSetupColumn("##label", ImGuiTableColumnFlags_WidthFixed, label_width + t.space_xl);
    ImGui::TableSetupColumn("##rules", ImGuiTableColumnFlags_WidthStretch);
    for (const auto& row : rows) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextColored(t.text_dim, "%s", row.label.c_str());
        ImGui::TableNextColumn();
        for (const auto& line : row.lines) {
            const float room = ImGui::GetContentRegionAvail().x;
            Wrapped(t.text, line.name);
            if (!line.name.empty() && !line.text.empty() &&
                ImGui::CalcTextSize(line.name.c_str()).x + t.space_md + ImGui::CalcTextSize(line.text.c_str()).x <= room)
                ImGui::SameLine(0.0f, t.space_md);
            Wrapped(t.text_dim, line.text);
        }
    }
    ImGui::EndTable();
}

// Everything the page of GraphRules is made from. Not inside the function: GCC 11
// leaves the == of a map undefined for a defaulted == of a struct in a function.
struct Asked {
    std::string key;
    std::map<std::string, std::string> settings;
    std::string problem;
    NodeType learner = NodeType::Unknown;
    uint64_t environments = 0;
    uint64_t engine_terms = 0;
    bool operator==(const Asked&) const = default;
};

}  // namespace

const rules::Page& GraphRules(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links, int preferred,
                              bool ask_again) {
    static std::optional<Asked> asked;
    static rules::Page page;

    const auto shown = cyxwiz::rl_graph::EnvironmentToShow(nodes, links, preferred);
    if (!shown.node) {
        asked.reset();
        page = rules::NoEnvironment();
        return page;
    }
    const auto& registry = PluginEnvironmentRegistry::Instance();
    Asked now;
    if (const auto it = shown.node->parameters.find("environment"); it != shown.node->parameters.end())
        now.key = it->second;
    PluginEnvironmentRegistry::Environment listed;
    const bool known = registry.Find(now.key, listed);
    now.settings = GraphEnvironmentSettings(nodes, links, *shown.node, listed.info.task_setting, false, &now.problem);
    now.learner = shown.learner;
    now.environments = registry.Changes();
    now.engine_terms = cyxwiz::rl::EngineTermRegistry::Instance().Changes();
    if (!ask_again && asked == now) return page;

    PluginEnvironmentRegistry::Rules found;
    std::string error = now.problem;  // the task as the graph has it: the plugin would only miss it
    if (!error.empty() || !registry.DescribeRules(now.key, now.settings, found, error)) {
        page = rules::Unavailable(known && !listed.info.name.empty() ? listed.info.name : now.key, error);
    } else {
        rules::Inputs in = ToInputs(now.key, std::move(found));
        if (cyxwiz::IsRLLearnerNode(shown.learner)) in.learner = cyxwiz::RLAlgorithmOf(shown.learner);
        page = rules::BuildPage(in);
        page.target = {now.key, now.settings, now.environments, now.engine_terms};
    }
    asked = std::move(now);
    return page;
}

rules::Page RunRules(const cyxwiz::RLTrainingConfiguration& config) {
    PluginEnvironmentRegistry::Rules found;
    std::string error;
    if (!PluginEnvironmentRegistry::Instance().DescribeRules(config.environment_key, config.environment_settings, found,
                                                             error)) {
        // What the run was compiled with is still known
        found = {};
        found.info = config.environment;
        found.problem = error;
    }
    rules::Inputs in = ToInputs(config.environment_key, std::move(found));
    in.from = rules::From::Run;
    in.learner = config.algorithm;
    return rules::BuildPage(in);
}

bool RenderRules(const rules::Page& page, RLCheckCard& check, bool training) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::Spacing();
    if (!page.empty.empty()) {
        Wrapped(t.text_dim, page.empty);
        return false;
    }
    {
        ui::FontScope heading(ui::Font::Heading);
        Wrapped(t.text_bright, page.title);
    }
    Wrapped(t.text_dim, page.subtitle);
    Wrapped(t.text_dim, page.description);
    Wrapped(t.text_faint, page.from);
    ImGui::Spacing();
    if (!page.problem.empty()) ui::NoticeLine(page.problem, t.caution);
    if (!page.rows.empty()) {
        RenderFlow(page);
        check.Draw(page, training);
        ui::BeginCard("##rl_rules_environment");
        if (Fold("What the environment controls", "How an episode starts, what the policy sees and does, the reward and what ends it", true)) RenderRows(page.rows);
        ui::EndCard();
        ui::BeginCard("##rl_rules_learner");
        if (Fold("What the Engine learns", "The part of the task the training changes", true)) Wrapped(t.text, page.learns);
        ui::EndCard();
        ui::BeginCard("##rl_rules_source");
        if (Fold("Where the rules come from", "The plugin, the physics and the files behind these rules, and how to change them", false)) {
            std::vector<ui::KeyValue> facts;
            for (const auto& fact : page.source) facts.push_back({fact.label, fact.value});
            ui::FactsTable("##rl_rules_facts", facts);
            Wrapped(t.text_dim,
                    "The environment's plugin sets the rules, and the Engine keeps every action it sends within the "
                    "action's bounds. A penalty in the reward teaches the policy to avoid something, but cannot stop "
                    "it. To change a task, use the "
                    "Environment node's settings, or build one from task nodes where the environment takes it from "
                    "the graph.");
        }
        ui::EndCard();
    }
    const bool train = ui::PrimaryButton("Review training plan " ICON_FA_ARROW_RIGHT);
    ui::Tooltip("Opens the Train tab: the run, its figures and its charts");
    return train;
}

}  // namespace gui
