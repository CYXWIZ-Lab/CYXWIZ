#include "media_row_filter.h"

#include "audio_clip_policy.h"
#include "audio_manifest.h"
#include "count_text.h"
#include "error_codes.h"
#include "graph_compiler.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_node_factory.h"

#include <algorithm>
#include <memory>
#include <unordered_set>
#include <utility>

namespace cyxwiz {

namespace {

const gui::MLNode* NodeOf(const std::vector<gui::MLNode>& nodes, int id) {
    const auto found = std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& node) { return node.id == id; });
    return found == nodes.end() ? nullptr : &*found;
}

// A step that keeps some of a set's files out of training and changes none.
bool LeavesFilesOut(gui::NodeType type) {
    return type == gui::NodeType::FilterRows || type == gui::NodeType::QualityAnalyzer;
}

const gui::MLNode* Feeds(int node_id, int pin_id, const std::vector<gui::MLNode>& nodes,
                         const std::vector<gui::NodeLink>& links) {
    const auto link = std::find_if(links.begin(), links.end(), [&](const gui::NodeLink& l) {
        return l.to_node == node_id && l.to_pin == pin_id;
    });
    return link == links.end() ? nullptr : NodeOf(nodes, link->from_node);
}

// The nodes from the Data Input to this input; empty when a step on the way
// does more than leave files out, or the Data Input's rows are a table's.
std::vector<const gui::MLNode*> FileSteps(const gui::MLNode* node, const std::vector<gui::MLNode>& nodes,
                                          const std::vector<gui::NodeLink>& links) {
    std::vector<const gui::MLNode*> steps;
    while (node && LeavesFilesOut(node->type) && steps.size() < nodes.size()) {
        steps.push_back(node);
        node = node->inputs.empty() ? nullptr : Feeds(node->id, node->inputs.front().id, nodes, links);
    }
    if (!node || node->type != gui::NodeType::DataInput) return {};
    const auto category = node->parameters.find("file_category");
    if (category == node->parameters.end()) return {};
    const auto domain = GraphCategoryPreprocessingDomain(category->second);
    if (domain != PreprocessingDomain::Image && domain != PreprocessingDomain::Audio) return {};
    std::reverse(steps.begin(), steps.end());
    return steps;
}

}  // namespace

bool ReadsMediaFiles(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                     const std::vector<gui::NodeLink>& links) {
    return LeavesFilesOut(node.type) && !FileSteps(&node, nodes, links).empty();
}

std::vector<const gui::MLNode*> MediaRowFiltersInto(const gui::MLNode& reader, int pin_id,
                                                    const std::vector<gui::MLNode>& nodes,
                                                    const std::vector<gui::NodeLink>& links) {
    std::vector<const gui::MLNode*> steps = FileSteps(Feeds(reader.id, pin_id, nodes, links), nodes, links);
    std::erase_if(steps, [](const gui::MLNode* step) { return step->type != gui::NodeType::FilterRows; });
    return steps;
}

void AddExcludedFiles(std::vector<std::string>& files, const std::vector<std::string>& more) {
    if (more.empty()) return;
    if (files.empty()) {
        files = more;
        return;
    }
    const std::unordered_set<std::string> held(files.begin(), files.end());
    for (const std::string& file : more)
        if (!held.contains(file)) files.push_back(file);
}

void CompileMediaRowFilters(const std::vector<const gui::MLNode*>& filters, TrainingConfiguration& config) {
    if (filters.empty()) return;
    const auto issue = [&config](IssueLevel level, std::string message, const gui::MLNode& node,
                                std::string code = errors::Compiler::GenericIssue) {
        config.issues.push_back({level, node.id, node.name, std::move(message), std::move(code)});
    };
    const bool pictures = GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Image);
    // A set that is not loaded is the data checks' to report.
    if (!pictures && !GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Audio)) return;
    const std::string many = pictures ? "pictures" : "recordings";
    std::vector<std::string> conditions;
    conditions.reserve(filters.size());
    for (const gui::MLNode* node : filters) {
        const auto condition = node->parameters.find("condition");
        conditions.push_back(condition == node->parameters.end() ? std::string() : condition->second);
    }
    const auto answer = GraphRowFilter(config.dataset_name, conditions);
    if (!answer) {
        issue(IssueLevel::Error, "'" + filters.front()->name + "': this host has no index of the " + many +
                                     " to filter by; train it in the Engine", *filters.front());
        return;
    }
    if (!answer->no_index.empty()) {
        issue(IssueLevel::Error, "'" + filters.front()->name + "' filters by the index of the " + many + ", and " +
                                     answer->no_index, *filters.front(), errors::Compiler::DataNotLoaded);
        return;
    }
    size_t kept = 0;
    bool wrong = false;
    for (size_t i = 0; i < filters.size(); ++i) {
        const GraphRowFilterResult::Step& step = answer->steps.at(i);
        const gui::MLNode& node = *filters[i];
        if (!step.error.empty()) {
            issue(IssueLevel::Error, "'" + node.name + "': " + step.error, node, errors::Compiler::InvalidParameter);
            wrong = true;
            continue;
        }
        config.row_filters.push_back({node.id, node.name, step.read, step.left_out});
        kept = step.read - step.left_out;
        issue(IssueLevel::Info,
              "'" + node.name + "' leaves out " + CountText(step.left_out) + " of " + CountText(step.read) + " " + many, node);
    }
    if (wrong) return;
    AddExcludedFiles(config.excluded_files, answer->left_out);
    const gui::MLNode& last = *filters.back();
    if (kept == 0) {
        issue(IssueLevel::Error, "'" + last.name + "' leaves nothing to train on: change its condition", last,
              errors::Compiler::InvalidParameter);
        return;
    }
    if (answer->emptied_classes.empty()) return;
    std::string names;
    constexpr size_t kNamed = 5;
    for (size_t i = 0; i < answer->emptied_classes.size() && i < kNamed; ++i)
        names += (i ? ", '" : "'") + answer->emptied_classes[i] + "'";
    if (answer->emptied_classes.size() > kNamed)
        names += " and " + CountText(answer->emptied_classes.size() - kNamed) + " more";
    issue(IssueLevel::Warning,
          "The filters leave no " + many + " of the class" + (answer->emptied_classes.size() == 1 ? " " : "es ") + names +
              ": the model keeps an output for " + (answer->emptied_classes.size() == 1 ? "it" : "them") +
              " and never learns it",
          last);
}

DataRegistry::AudioDatasetEntry WithoutExcludedFiles(DataRegistry::AudioDatasetEntry entry, const std::string& dataset,
                                                     const TrainingConfiguration& config) {
    if (config.excluded_files.empty() || dataset != config.dataset_name || !entry.manifest) return entry;
    const std::unordered_set<std::string> left_out(config.excluded_files.begin(), config.excluded_files.end());
    auto manifest = std::make_shared<AudioManifest>(*entry.manifest);
    entry.num_samples = 0;
    for (AudioManifestRow& row : manifest->rows) {
        if (row.Usable() && left_out.contains(row.path)) row.unusable = "a step of the graph leaves it out";
        if (row.Usable()) ++entry.num_samples;
    }
    if (!manifest->whole) manifest->whole = std::move(entry.manifest);
    entry.manifest = std::move(manifest);
    return entry;
}

std::optional<GraphAudioClips> ClipsWithoutExcludedFiles(const TrainingConfiguration& config) {
    if (config.excluded_files.empty()) return std::nullopt;
    auto clips = GraphAudioClipsOf(config.dataset_name);
    if (!clips || !clips->manifest) return std::nullopt;
    DataRegistry::AudioDatasetEntry entry;
    entry.target_sr = clips->sample_rate;
    entry.clip_mode = clips->clip_mode;
    entry.manifest = clips->manifest;
    entry = WithoutExcludedFiles(std::move(entry), config.dataset_name, config);
    clips->manifest = entry.manifest;
    if (clips->clip_mode == AudioClipMode::Whole) {
        const AudioClipBounds bounds = AudioSetClipBounds(entry);
        clips->samples = bounds.samples;
        clips->shortest = bounds.shortest;
    }
    return clips;
}

}  // namespace cyxwiz
