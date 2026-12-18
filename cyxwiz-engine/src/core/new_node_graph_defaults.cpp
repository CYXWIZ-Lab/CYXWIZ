#include "new_node_graph_defaults.h"

#include "graph_compiler.h"
#include "graph_topology_utils.h"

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

void ApplyNewNodeGraphDefaults(gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                               const std::vector<gui::NodeLink>& links, int upstream_node_id) {
    if (node.type == gui::NodeType::Normalize && NewNormalizeReadsAudio(nodes, links, upstream_node_id))
        node.parameters["statistics"] = "per_bin";
}

}  // namespace cyxwiz
