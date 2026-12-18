// A new Normalize's Statistics on the graph it joins (owner decision
// 2026-12-18, option A): Per bin when it reads audio, since Compile refuses
// From the training rows there; the registry's default everywhere else.

#include "core/graph_compiler.h"
#include "core/new_node_graph_defaults.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

gui::MLNode Node(int id, gui::NodeType type, const std::string& category = {}) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = "node " + std::to_string(id);
    if (!category.empty()) node.parameters["file_category"] = category;
    return node;
}

gui::NodeLink Link(int id, int from_node, int to_node) {
    gui::NodeLink link;
    link.id = id;
    link.from_node = from_node;
    link.to_node = to_node;
    link.type = gui::LinkType::TensorFlow;
    return link;
}

// A Normalize as the node registry makes it.
gui::MLNode FreshNormalize(int id) {
    gui::MLNode node = Node(id, gui::NodeType::Normalize);
    node.parameters["statistics"] = "training";
    return node;
}

std::string StatisticsOfNew(gui::MLNode node, const std::vector<gui::MLNode>& nodes,
                            const std::vector<gui::NodeLink>& links, int upstream = -1) {
    cyxwiz::ApplyNewNodeGraphDefaults(node, nodes, links, upstream);
    return node.parameters["statistics"];
}

// Data Input (category) -> [feature] -> Data Loader -> Dense -> loss.
struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
};

Graph Chain(int first_id, const std::string& category, bool feature_node) {
    Graph graph;
    int id = first_id;
    int link = first_id * 10;
    graph.nodes.push_back(Node(id, gui::NodeType::DataInput, category));
    int previous = id++;
    if (feature_node) {
        graph.nodes.push_back(Node(id, gui::NodeType::MelSpectrogram));
        graph.links.push_back(Link(link++, previous, id));
        previous = id++;
    }
    for (const auto type : {gui::NodeType::DataLoader, gui::NodeType::Dense, gui::NodeType::CrossEntropyLoss}) {
        graph.nodes.push_back(Node(id, type));
        graph.links.push_back(Link(link++, previous, id));
        previous = id++;
    }
    return graph;
}

void Append(Graph& to, const Graph& from) {
    to.nodes.insert(to.nodes.end(), from.nodes.begin(), from.nodes.end());
    to.links.insert(to.links.end(), from.links.begin(), from.links.end());
}

}  // namespace

int main() {
    // The graph decides when nothing feeds the new node (palette, Add menu).
    {
        const Graph audio = Chain(1, "audio", true);
        Check(StatisticsOfNew(FreshNormalize(99), audio.nodes, audio.links) == "per_bin",
              "a new Normalize on an audio graph starts at per_bin");
        const Graph speech = Chain(1, "paired_speech", true);
        Check(StatisticsOfNew(FreshNormalize(99), speech.nodes, speech.links) == "per_bin",
              "a paired speech graph is audio");
        const Graph raw = Chain(1, "audio", false);
        Check(StatisticsOfNew(FreshNormalize(99), raw.nodes, raw.links) == "per_bin",
              "an audio Data Input alone makes the graph audio");
        const Graph table = Chain(1, "tabular", false);
        Check(StatisticsOfNew(FreshNormalize(99), table.nodes, table.links) == "training",
              "a table graph keeps the registry's training");
        const Graph images = Chain(1, "image", false);
        Check(StatisticsOfNew(FreshNormalize(99), images.nodes, images.links) == "training",
              "an image graph keeps the registry's training");
        Check(StatisticsOfNew(FreshNormalize(99), {}, {}) == "training", "an empty graph keeps training");
    }

    // A Data Input not set up yet (no category): an audio feature node says.
    {
        Graph graph = Chain(1, "", true);
        Check(StatisticsOfNew(FreshNormalize(99), graph.nodes, graph.links) == "per_bin",
              "an unset Data Input before a Mel Spectrogram reads as audio");
        graph = Chain(1, "", false);
        Check(StatisticsOfNew(FreshNormalize(99), graph.nodes, graph.links) == "training",
              "an unset Data Input with no audio step keeps training");
        const std::vector<gui::MLNode> loose = {Node(5, gui::NodeType::MFCC)};
        Check(StatisticsOfNew(FreshNormalize(99), loose, {}) == "per_bin", "an MFCC with no Data Input reads as audio");
    }

    // Audio and a table in one graph: the Data Input the run trains on
    // decides, unless the node feeding the new one is known.
    {
        Graph graph = Chain(1, "audio", true);  // 1 audio -> 2 mel -> 3 loader -> 4 dense -> 5 loss
        gui::MLNode table = Node(20, gui::NodeType::DataInput, "tabular");
        gui::MLNode table_step = Node(21, gui::NodeType::DataLoader);
        graph.nodes.push_back(table);
        graph.nodes.push_back(table_step);
        graph.links.push_back(Link(900, 20, 21));  // reaches no loss
        Check(StatisticsOfNew(FreshNormalize(99), graph.nodes, graph.links) == "per_bin",
              "the training input (it reaches the loss) is audio");
        Check(StatisticsOfNew(FreshNormalize(99), graph.nodes, graph.links, 21) == "training",
              "after a node fed by a table, training");
        Check(StatisticsOfNew(FreshNormalize(99), graph.nodes, graph.links, 20) == "training",
              "after the table Data Input itself, training");
        Check(StatisticsOfNew(FreshNormalize(99), graph.nodes, graph.links, 2) == "per_bin",
              "after the Mel Spectrogram, per_bin");
        Check(StatisticsOfNew(FreshNormalize(99), graph.nodes, graph.links, 1) == "per_bin",
              "after the audio Data Input, per_bin");

        Graph flipped = Chain(1, "tabular", false);  // the table trains; an audio branch beside it
        Append(flipped, Graph{{Node(30, gui::NodeType::DataInput, "audio"), Node(31, gui::NodeType::MelSpectrogram)},
                              {Link(901, 30, 31)}});
        Check(StatisticsOfNew(FreshNormalize(99), flipped.nodes, flipped.links) == "training",
              "the training input is a table: training");
        Check(StatisticsOfNew(FreshNormalize(99), flipped.nodes, flipped.links, 31) == "per_bin",
              "after the audio branch's Mel Spectrogram, per_bin");
    }

    // Upstream that says nothing (a loose node, an unknown id): the graph decides.
    {
        Graph graph = Chain(1, "audio", true);
        graph.nodes.push_back(Node(40, gui::NodeType::Dense));
        Check(StatisticsOfNew(FreshNormalize(99), graph.nodes, graph.links, 40) == "per_bin",
              "after a loose node on an audio graph, per_bin");
        Check(StatisticsOfNew(FreshNormalize(99), graph.nodes, graph.links, 12345) == "per_bin",
              "an unknown upstream id falls back to the graph");
        Check(cyxwiz::NewNormalizeReadsAudio(graph.nodes, graph.links), "the predicate agrees with the default");
    }

    // Only Normalize changes; its other values and other nodes stay.
    {
        const Graph audio = Chain(1, "audio", true);
        gui::MLNode dense = Node(99, gui::NodeType::Dense);
        dense.parameters["units"] = "8";
        cyxwiz::ApplyNewNodeGraphDefaults(dense, audio.nodes, audio.links);
        Check(dense.parameters.size() == 1 && dense.parameters["units"] == "8", "a Dense is left as it is");
        gui::MLNode normalize = FreshNormalize(99);
        normalize.parameters["mean"] = "0.5";
        cyxwiz::ApplyNewNodeGraphDefaults(normalize, audio.nodes, audio.links);
        Check(normalize.parameters["statistics"] == "per_bin" && normalize.parameters["mean"] == "0.5",
              "only Statistics changes on a Normalize");
    }

    // The compiler's own training input is the one the default reads.
    {
        const Graph audio = Chain(7, "audio", true);
        const gui::MLNode* source = cyxwiz::FindTrainingDataInput(audio.nodes, audio.links);
        Check(source && source->id == 7, "FindTrainingDataInput finds the Data Input reaching the loss");
        Check(cyxwiz::DatasetModalityFromNode(*source) == cyxwiz::DatasetModality::Audio, "its modality is audio");
    }

    std::cout << "new node graph defaults: all checks passed\n";
    return 0;
}
