#include "new_node_graph_defaults.h"

#include "graph_compiler.h"
#include "graph_topology_utils.h"
#include "normalize_from_training.h"

#include <algorithm>

namespace cyxwiz {

namespace {

// The node types Compile reads as audio preprocessing (its kPreprocessingSpecs).
bool IsAudioStep(const gui::MLNode& node) {
    return GraphCompiler::GetPreprocessingNodeDomain(node.type) == PreprocessingDomain::Audio;
}

// The data kind of a Data Input; Unknown for other nodes.
DatasetModality SourceModality(const gui::MLNode& node) {
    return node.type == gui::NodeType::DataInput ? DatasetModalityFromNode(node) : DatasetModality::Unknown;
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
            if (modality == DatasetModality::Audio) return true;
            if (modality != DatasetModality::Unknown) other_source = true;
        }
        if (other_source) return false;
    }
    if (const gui::MLNode* source = FindTrainingDataInput(nodes, links)) {
        const DatasetModality modality = SourceModality(*source);
        if (modality == DatasetModality::Tabular) {
            // The sounds that its rows name, when a feature node reads them.
            const auto after = CollectReachableNodeIds(source->id, links);
            return std::any_of(nodes.begin(), nodes.end(), [&after](const gui::MLNode& node) { return IsAudioStep(node) && after.count(node.id) > 0; });
        }
        if (modality != DatasetModality::Unknown) return modality == DatasetModality::Audio;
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

bool TableColumnsOfOneKind(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                           const gui::MLNode& data_input) {
    // No file is read here (the GUI thread): a table on disk is known once
    // the background compile has looked at it.
    const auto sample = TableColumnSampleOf(nodes, links, data_input, false);
    return sample && ColumnsOfOneKind(sample->columns) != ColumnsKind::Mixed;
}

void ApplyNewNodeGraphDefaults(gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                               const std::vector<gui::NodeLink>& links, int upstream_node_id) {
    if (node.type != gui::NodeType::Normalize) return;
    if (NewNormalizeReadsAudio(nodes, links, upstream_node_id)) {
        node.parameters["statistics"] = "per_bin";
    } else if (const gui::MLNode* table = NewNormalizeTableSource(nodes, links, upstream_node_id)) {
        // Columns that share one range (an image kept as a table) stay at
        // One value (ColumnsOfOneKind).
        if (!TableColumnsOfOneKind(nodes, links, *table)) node.parameters["per"] = "column";
    }
}

}  // namespace cyxwiz
