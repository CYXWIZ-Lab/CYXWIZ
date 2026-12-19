#include "new_node_graph_defaults.h"

#include "arrow_dataset.h"
#include "graph_compiler.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_topology_utils.h"
#include "normalize_from_training.h"

#include <algorithm>

namespace cyxwiz {

namespace {

// The node types Compile reads as audio preprocessing (its kPreprocessingSpecs).
bool IsAudioStep(const gui::MLNode& node) {
    return GraphCompiler::GetPreprocessingNodeDomain(node.type) == PreprocessingDomain::Audio;
}

// The data kind of a Data Input; Unknown for other nodes. Audio and paired
// speech both load through the audio loader, whose domain is Audio.
DatasetModality SourceModality(const gui::MLNode& node) {
    return node.type == gui::NodeType::DataInput ? DatasetModalityFromNode(node) : DatasetModality::Unknown;
}

bool IsAudio(DatasetModality modality) {
    return modality == DatasetModality::Audio || modality == DatasetModality::PairedSpeech;
}

const gui::MLNode* FindNode(const std::vector<gui::MLNode>& nodes, int id) {
    const auto it = std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& node) { return node.id == id; });
    return it == nodes.end() ? nullptr : &*it;
}

// A step that makes the rows something other than a table's feature columns:
// audio or image preprocessing, or a Text Tokenizer (tokens, Compile's text).
bool TurnsRowsAway(const gui::MLNode& node) {
    const auto domain = GraphCompiler::GetPreprocessingNodeDomain(node.type);
    return node.type == gui::NodeType::TextTokenizer || domain == PreprocessingDomain::Audio ||
           domain == PreprocessingDomain::Image || domain == PreprocessingDomain::Text;
}

}  // namespace

bool NewNormalizeReadsAudio(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                            int upstream_node_id) {
    if (upstream_node_id >= 0 && FindNode(nodes, upstream_node_id)) {
        bool other_source = false;
        for (const int id : CollectAncestorNodeIds(upstream_node_id, links)) {
            const gui::MLNode* node = FindNode(nodes, id);
            if (!node) continue;
            if (IsAudioStep(*node)) return true;
            const DatasetModality modality = SourceModality(*node);
            if (IsAudio(modality)) return true;
            if (modality != DatasetModality::Unknown) other_source = true;
        }
        if (other_source) return false;
    }
    if (const gui::MLNode* source = FindTrainingDataInput(nodes, links)) {
        const DatasetModality modality = SourceModality(*source);
        if (modality != DatasetModality::Unknown) return IsAudio(modality);
    }
    return std::any_of(nodes.begin(), nodes.end(), IsAudioStep);
}

const gui::MLNode* NewNormalizeTableSource(const std::vector<gui::MLNode>& nodes,
                                           const std::vector<gui::NodeLink>& links, int upstream_node_id) {
    // Compile's rule: a Text Tokenizer anywhere on the training path makes
    // the rows text (graph_compiler.h), wherever the Normalize is added.
    if (TextTokenizerOnTrainingPath(nodes, links)) return nullptr;
    if (upstream_node_id >= 0 && FindNode(nodes, upstream_node_id)) {
        const gui::MLNode* table = nullptr;
        bool other_source = false;
        for (const int id : CollectAncestorNodeIds(upstream_node_id, links)) {
            const gui::MLNode* node = FindNode(nodes, id);
            if (!node) continue;
            if (TurnsRowsAway(*node)) return nullptr;
            const DatasetModality modality = SourceModality(*node);
            if (modality == DatasetModality::Tabular) table = table ? table : node;
            else if (modality != DatasetModality::Unknown) other_source = true;
        }
        if (table || other_source) return other_source ? nullptr : table;
    }
    const gui::MLNode* source = FindTrainingDataInput(nodes, links);
    return source && SourceModality(*source) == DatasetModality::Tabular ? source : nullptr;
}

bool TableColumnsOfOneKind(const gui::MLNode& data_input) {
    const std::string name = DatasetNameFromNode(data_input);
    const auto dataset = GraphArrowDataset(name);
    const auto table = dataset ? dataset->GetArrowTable() : nullptr;
    const auto sample = table ? LastTableColumnSample(name, table.get()) : nullptr;
    return sample && ColumnsOfOneKind(sample->columns) != ColumnsKind::Mixed;
}

void ApplyNewNodeGraphDefaults(gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                               const std::vector<gui::NodeLink>& links, int upstream_node_id) {
    if (node.type != gui::NodeType::Normalize) return;
    if (NewNormalizeReadsAudio(nodes, links, upstream_node_id)) {
        node.parameters["statistics"] = "per_bin";
    } else if (const gui::MLNode* table = NewNormalizeTableSource(nodes, links, upstream_node_id)) {
        // Pixels kept as a table stay at One value (ColumnsOfOneKind).
        if (!TableColumnsOfOneKind(*table)) node.parameters["per"] = "column";
    }
}

}  // namespace cyxwiz
