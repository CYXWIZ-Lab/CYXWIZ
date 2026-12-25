#include "../src/core/graph_topology_utils.h"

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

gui::MLNode Node(int id, gui::NodeType type, const std::string& name) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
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

} // namespace

int main() {
    std::vector<gui::MLNode> nodes = {
        Node(10, gui::NodeType::DataLoader, "stale loader"),
        Node(1, gui::NodeType::DataInput, "stale input"),
        Node(2, gui::NodeType::DataInput, "active input"),
        Node(3, gui::NodeType::DataSplit, "active split"),
        Node(4, gui::NodeType::DataLoader, "active loader"),
        Node(5, gui::NodeType::Dense, "model"),
        Node(6, gui::NodeType::CrossEntropyLoss, "loss"),
        Node(7, gui::NodeType::Normalize, "stale connected branch"),
    };

    std::vector<gui::NodeLink> links = {
        Link(100, 2, 3),
        Link(101, 3, 4),
        Link(102, 4, 5),
        Link(103, 5, 6),
        Link(104, 2, 7),
    };

    Check(!cyxwiz::HasOutgoingLink(1, links),
          "stale DataInput should not be connected");
    Check(cyxwiz::HasOutgoingLink(2, links),
          "active DataInput should be connected");

    auto reachable = cyxwiz::CollectReachableNodeIds(2, links);
    Check(reachable.count(2) == 1, "source should be reachable from itself");
    Check(reachable.count(3) == 1, "active DataSplit should be reachable");
    Check(reachable.count(4) == 1, "active DataLoader should be reachable");
    Check(reachable.count(10) == 0, "stale DataLoader should not be reachable");

    auto loss_ancestors = cyxwiz::CollectAncestorNodeIds(6, links);
    Check(loss_ancestors.count(2) == 1, "active source should reach loss");
    Check(loss_ancestors.count(5) == 1, "model should reach loss");
    Check(loss_ancestors.count(7) == 0,
          "stale connected branch should not reach loss");

    const auto incoming = cyxwiz::BuildIncomingNodeMap(links);
    Check(cyxwiz::CollectAncestorsOf({6, 7, 6}, incoming) == std::unordered_set<int>{2, 3, 4, 5, 6, 7},
          "overlapping paths to several sinks are combined once");
    Check(cyxwiz::CollectAncestorsOf({}, incoming).empty(), "no sinks means no ancestors");
    std::map<int, std::vector<int>> after{{1, {2}}, {2, {3}}, {3, {4, 5}}};
    const auto check_node = [](int id) { return id >= 2; };
    std::vector<int> checks;
    Check(cyxwiz::CollectRowCountChecks(1, after, check_node, checks) && checks == std::vector<int>{2, 3},
          "row checks follow a chain and stop at a fork");
    after[3] = {2};
    Check(!cyxwiz::CollectRowCountChecks(1, after, check_node, checks) && checks.empty(),
          "a cycle among checks cannot publish partial results");
    after[2] = {2};
    Check(!cyxwiz::CollectRowCountChecks(2, after, check_node, checks) && checks.empty(), "self check cycle");

    auto* split = cyxwiz::FindFirstReachableNodeOfType(
        nodes, reachable, gui::NodeType::DataSplit);
    auto* loader = cyxwiz::FindFirstReachableNodeOfType(
        nodes, reachable, gui::NodeType::DataLoader);

    Check(split != nullptr && split->id == 3,
          "should find active reachable DataSplit");
    Check(loader != nullptr && loader->id == 4,
          "should ignore stale first DataLoader and find active one");

    // Train loads the Data Inputs a reopened project has not loaded: the
    // one feeding the loader, not the stale one, not a loaded one.
    nodes[1].parameters = {{"source_type", "file"}, {"file_path", "stale.csv"}};
    nodes[2].parameters = {{"source_type", "file"}, {"file_path", "posts.csv"}};
    const auto none_loaded = [](const std::string&) { return false; };
    auto to_load = cyxwiz::CollectDataInputsToLoad(nodes, links, none_loaded);
    Check(to_load == std::vector<int>{2}, "only the Data Input feeding the loader loads");
    nodes[2].parameters["dataset_name"] = "posts";
    nodes[2].parameters["data_loaded"] = "true";  // persisted by the previous process
    to_load = cyxwiz::CollectDataInputsToLoad(
        nodes, links, [](const std::string& name) { return name == "posts"; });
    Check(to_load.empty(), "a loaded dataset is not loaded again");
    Check(cyxwiz::CollectDataInputsToLoad(nodes, links, none_loaded) == std::vector<int>{2},
          "a saved loaded flag cannot replace the missing dataset after restart");
    nodes[2].parameters = {{"source_type", "file"}, {"file_path", "cells.H5"}};
    Check(cyxwiz::CollectDataInputsToLoad(nodes, links, none_loaded) == std::vector<int>{2},
          "an HDF5 file loads like any table");
    nodes[2].parameters = {{"source_type", "file"}, {"folder_path", "images"}};
    Check(cyxwiz::CollectDataInputsToLoad(nodes, links, none_loaded) == std::vector<int>{2},
          "a folder source loads");
    nodes[2].parameters = {{"source_type", "database"}, {"file_path", "x.csv"}};
    Check(cyxwiz::CollectDataInputsToLoad(nodes, links, none_loaded).empty(), "only file sources");
    nodes[2].parameters.clear();
    Check(cyxwiz::CollectDataInputsToLoad(nodes, links, none_loaded).empty(), "an unset node is left to the compiler");
    // A graph that trains nothing (rows -> Cox Model -> Data Split) is
    // cross-validated from its Data Split's rows: its Data Input loads too.
    const std::vector<gui::MLNode> fitted = {Node(1, gui::NodeType::DataInput, "rows"), Node(2, gui::NodeType::CoxModel, "model"),
                                             Node(3, gui::NodeType::DataSplit, "split")};
    std::vector<gui::MLNode> fitted_nodes = fitted;
    fitted_nodes[0].parameters = {{"source_type", "file"}, {"file_path", "rows.csv"}};
    Check(cyxwiz::CollectDataInputsToLoad(fitted_nodes, {Link(1, 1, 2), Link(2, 2, 3)}, none_loaded) == std::vector<int>{1},
          "the Data Input feeding a Data Split with no Data Loader loads");

    std::cout << "Graph topology utils passed\n";
    return 0;
}
