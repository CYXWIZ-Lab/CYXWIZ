// A new Normalize's Statistics on the graph it joins (owner decision
// 2026-12-18, option A): Per bin when it reads audio, since Compile refuses
// From the training rows there; the registry's default everywhere else. On a
// table, Per starts at Each column (owner decision 2026-12-19, TOFIX270 gap
// 20), which Compile takes on a table and refuses on text.

#include "core/arrow_dataset.h"
#include "core/graph_compiler.h"
#include "core/graph_compiler_dataset_hooks.h"
#include "core/graph_node_factory.h"
#include "core/new_node_graph_defaults.h"
#include "core/held_training_input.h"
#include "core/normalize_from_training.h"
#include "core/parquet_backed_dataset.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <map>

#include <cstdlib>
#include <filesystem>
#include <functional>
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

// The new node's Per: "" when the defaults leave it as the registry made it.
std::string PerOfNew(gui::MLNode node, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                     int upstream = -1) {
    cyxwiz::ApplyNewNodeGraphDefaults(node, nodes, links, upstream);
    const auto it = node.parameters.find("per");
    return it == node.parameters.end() ? std::string() : it->second;
}

// A graph with pins for the compiler: Data Input (tabular) -> Split -> Loader
// -> [Text Tokenizer] -> Normalize (made as a new node is) -> Dense -> loss,
// the loader's labels to the loss, loss -> Adam.
struct PinnedGraph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int next_node = 1, next_pin = 1, next_link = 1;
    int normalize = -1;

    int Add(gui::NodeType type, const std::string& name, std::map<std::string, std::string> params = {}) {
        gui::MLNode node = gui::CreateGraphNode(type, name, next_node, next_pin);
        for (auto& [key, value] : params) node.parameters[key] = value;
        if (type == gui::NodeType::Normalize) cyxwiz::ApplyNewNodeGraphDefaults(node, nodes, links);
        nodes.push_back(node);
        return node.id;
    }
    const gui::MLNode& Find(int id) const {
        return *std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
    }
    void Connect(int from, int to, size_t out = 0, size_t in = 0) {
        gui::NodeLink link;
        link.id = next_link++;
        link.from_node = from;
        link.from_pin = Find(from).outputs.at(out).id;
        link.to_node = to;
        link.to_pin = Find(to).inputs.at(in).id;
        links.push_back(link);
    }
};

// `label` the Data Input's Label column ("" is "(none)"); `category`
// false leaves its file_category out. `filtered`: a Column Filter between the
// Data Input and the Split, a step the pipeline run makes the table with.
PinnedGraph TableGraph(bool tokenized, const std::string& column_roles = {}, const std::string& label = "y",
                       bool category = true, bool filtered = false) {
    PinnedGraph g;
    std::map<std::string, std::string> rows = {{"dataset_name", "normalize_default_rows"}, {"label_column", label}};
    if (category) rows["file_category"] = "tabular";
    if (!column_roles.empty()) rows["column_roles"] = column_roles;
    const int data = g.Add(gui::NodeType::DataInput, "Rows", rows);
    const int split = g.Add(gui::NodeType::DataSplit, "Split");
    const int loader = g.Add(gui::NodeType::DataLoader, "Loader", {{"batch_size", "4"}});
    if (filtered) {
        const int filter = g.Add(gui::NodeType::SelectColumns, "Filter", {{"columns", "p0"}});
        g.Connect(data, filter);
        g.Connect(filter, split);
    } else {
        g.Connect(data, split);
    }
    g.Connect(split, loader);
    int last = loader;
    if (tokenized) {
        const int tokenizer = g.Add(gui::NodeType::TextTokenizer, "Tokenizer");
        g.Connect(last, tokenizer);
        last = tokenizer;
    }
    g.normalize = g.Add(gui::NodeType::Normalize, "Normalize");
    const int dense = g.Add(gui::NodeType::Dense, "Head", {{"units", "2"}});
    const int loss = g.Add(gui::NodeType::CrossEntropyLoss, "Loss");
    const int adam = g.Add(gui::NodeType::Adam, "Adam");
    g.Connect(last, g.normalize);
    g.Connect(g.normalize, dense);
    g.Connect(dense, loss, 0, 0);
    g.Connect(loader, loss, 1, 1);
    g.Connect(loss, adam, 0, 0);
    return g;
}

// 60 rows for the table graph's Data Input ("y" the label): pixels kept as
// a table (20 columns of whole numbers 0..255: 4 border columns always 0, a
// faint one 1 in a single row, one 255 in a single row, the rest spread over
// 0..255), or columns in other units (a 0/1 flag beside counts in the
// thousands). `row_id`: a row number column too (1000 onwards), as a table
// keeps an id it was never told is one.
std::shared_ptr<cyxwiz::ArrowDataset> RowsTable(bool pixels, bool row_id = false) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    const auto add = [&](const std::string& name, const std::function<int64_t(int)>& value) {
        arrow::Int64Builder builder;
        for (int row = 0; row < 60; ++row) (void)builder.Append(value(row));
        std::shared_ptr<arrow::Array> array;
        (void)builder.Finish(&array);
        fields.push_back(arrow::field(name, arrow::int64()));
        arrays.push_back(array);
    };
    if (pixels) {
        for (int c = 0; c < 20; ++c) {
            add("p" + std::to_string(c), [c](int row) -> int64_t {
                if (c < 4) return 0;
                if (c == 4) return row == 7 ? 1 : 0;
                if (c == 5) return row == 11 ? 255 : 0;
                return (row * 37 + c * 11) % 256;
            });
        }
    } else {
        add("flag", [](int row) -> int64_t { return row % 3 == 0 ? 1 : 0; });
        add("count", [](int row) -> int64_t { return 1000 + 250 * row; });
    }
    if (row_id) add("row_id", [](int row) -> int64_t { return 1000 + row; });
    add("y", [](int row) -> int64_t { return row % 2; });
    return std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(arrow::schema(fields), arrays),
                                                  "normalize_default_rows");
}

// `rows` written to a Parquet file of row groups of 16 rows, opened on disk.
std::shared_ptr<cyxwiz::ParquetBackedDataset> OnDisk(const std::shared_ptr<cyxwiz::ArrowDataset>& rows,
                                                     const std::string& name) {
    const auto path = std::filesystem::temp_directory_path() / (name + ".parquet");
    auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
    if (!parquet::arrow::WriteTable(*rows->GetArrowTable(), arrow::default_memory_pool(), out, 16).ok() ||
        !out->Close().ok())
        return nullptr;
    return cyxwiz::ParquetBackedDataset::Open(path.string(), name);
}

std::vector<std::string> NormalizeWarnings(const cyxwiz::TrainingConfiguration& config, int normalize) {
    std::vector<std::string> warnings;
    for (const auto& issue : config.issues)
        if (issue.node_id == normalize && issue.level == cyxwiz::IssueLevel::Warning) warnings.push_back(issue.message);
    return warnings;
}

bool AnyHas(const std::vector<std::string>& texts, const std::string& part) {
    return std::any_of(texts.begin(), texts.end(),
                       [&](const std::string& t) { return t.find(part) != std::string::npos; });
}

std::vector<std::string> NormalizeErrors(const cyxwiz::TrainingConfiguration& config, int normalize) {
    std::vector<std::string> errors;
    for (const auto& issue : config.issues)
        if (issue.node_id == normalize && issue.level == cyxwiz::IssueLevel::Error) errors.push_back(issue.message);
    return errors;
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
        const Graph sounds = Chain(1, "tabular", true);
        Check(StatisticsOfNew(FreshNormalize(99), sounds.nodes, sounds.links) == "per_bin",
              "a table whose sounds a Mel Spectrogram reads is audio");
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

    // Per: Each column on a table, decided the same way; audio and images
    // keep the registry's Per.
    {
        const Graph table = Chain(1, "tabular", false);
        Check(PerOfNew(FreshNormalize(99), table.nodes, table.links) == "column" &&
                  StatisticsOfNew(FreshNormalize(99), table.nodes, table.links) == "training",
              "a new Normalize on a table graph starts at From the training rows, Each column");
        const Graph audio = Chain(1, "audio", true);
        Check(PerOfNew(FreshNormalize(99), audio.nodes, audio.links).empty(), "an audio graph leaves Per alone");
        const Graph images = Chain(1, "image", false);
        Check(PerOfNew(FreshNormalize(99), images.nodes, images.links).empty(), "an image graph leaves Per alone");
        const Graph unset = Chain(1, "", false);
        Check(PerOfNew(FreshNormalize(99), unset.nodes, unset.links).empty() &&
                  PerOfNew(FreshNormalize(99), {}, {}).empty(),
              "a Data Input not set up yet, or none, leaves Per alone");
        // A Text Tokenizer, by Compile's rule (anywhere on the training path):
        // off the path it reads nothing the model trains on.
        Graph loose = Chain(1, "tabular", false);
        loose.nodes.push_back(Node(50, gui::NodeType::TextTokenizer));
        Check(PerOfNew(FreshNormalize(99), loose.nodes, loose.links) == "column" &&
                  !cyxwiz::TextTokenizerOnTrainingPath(loose.nodes, loose.links),
              "a Text Tokenizer off the training path leaves the table's Each column");
        Graph tokens = Chain(1, "tabular", false);
        tokens.nodes.push_back(Node(50, gui::NodeType::TextTokenizer));
        tokens.links.erase(tokens.links.begin());  // Data Input -> Data Loader becomes
        tokens.links.push_back(Link(902, 1, 50));  // Data Input -> Text Tokenizer -> Data Loader
        tokens.links.push_back(Link(903, 50, 2));
        Check(cyxwiz::TextTokenizerOnTrainingPath(tokens.nodes, tokens.links) &&
                  PerOfNew(FreshNormalize(99), tokens.nodes, tokens.links).empty(),
              "a table read as tokens on the training path leaves Per alone");
        Check(PerOfNew(FreshNormalize(99), tokens.nodes, tokens.links, 1).empty(),
              "and after the Data Input itself, whose own upstream has no Text Tokenizer, as Compile reads it");

        Graph mixed = Chain(1, "audio", true);  // the audio trains; a table beside it
        mixed.nodes.push_back(Node(20, gui::NodeType::DataInput, "tabular"));
        mixed.nodes.push_back(Node(21, gui::NodeType::DataLoader));
        mixed.links.push_back(Link(900, 20, 21));
        Check(PerOfNew(FreshNormalize(99), mixed.nodes, mixed.links).empty(), "the training input is audio");
        Check(PerOfNew(FreshNormalize(99), mixed.nodes, mixed.links, 21) == "column",
              "after a node fed by a table, Each column");
        Check(PerOfNew(FreshNormalize(99), mixed.nodes, mixed.links, 2).empty(), "after the Mel Spectrogram, not");
        Graph flipped = Chain(1, "tabular", false);
        Append(flipped, Graph{{Node(30, gui::NodeType::DataInput, "image"), Node(31, gui::NodeType::Resize)},
                              {Link(901, 30, 31)}});
        Check(PerOfNew(FreshNormalize(99), flipped.nodes, flipped.links) == "column", "the training input is a table");
        Check(PerOfNew(FreshNormalize(99), flipped.nodes, flipped.links, 31).empty(),
              "after the image branch's Resize, not");
        Check(cyxwiz::NewNormalizeTableSource(table.nodes, table.links) &&
                  !cyxwiz::NewNormalizeTableSource(audio.nodes, audio.links),
              "the predicate agrees with the default");
    }

    // Compile takes Each column on a table and refuses it on text, in words;
    // an unknown Per is refused.
    {
        PinnedGraph table = TableGraph(false);
        const auto& normalize = table.Find(table.normalize);
        Check(normalize.parameters.at("per") == "column" && normalize.parameters.at("statistics") == "training",
              "the factory's new Normalize on the table graph: training, column");
        const auto config = cyxwiz::GraphCompiler{}.Compile(table.nodes, table.links, true);
        const auto errors = NormalizeErrors(config, table.normalize);
        Check(errors.empty() && config.preprocessing.norm_per_column && !config.preprocessing.norm_per_channel &&
                  config.preprocessing.NormalizeMeasuresAtRunStart(),
              "a table compiles with Each column, measured at the run's start" +
                  (errors.empty() ? std::string() : ": " + errors.front()));

        PinnedGraph tokens = TableGraph(true);
        for (auto& node : tokens.nodes)
            if (node.id == tokens.normalize) node.parameters["per"] = "column";
        const auto text = cyxwiz::GraphCompiler{}.Compile(tokens.nodes, tokens.links, true);
        const auto refused = NormalizeErrors(text, tokens.normalize);
        Check(std::find(refused.begin(), refused.end(), cyxwiz::NormalizeEachColumnNeedsTableWords("text", false)) !=
                  refused.end(),
              "text refuses Each column on the Normalize node, in words");

        for (auto& node : table.nodes)
            if (node.id == table.normalize) node.parameters["per"] = "row";
        const auto unknown =
            NormalizeErrors(cyxwiz::GraphCompiler{}.Compile(table.nodes, table.links, true), table.normalize);
        Check(std::find(unknown.begin(), unknown.end(), "per must be one, channel or column") != unknown.end(),
              "an unknown Per is refused");
    }

    // The first Normalize on pixels kept as a table, before any Compile: the
    // default takes the sample itself and stays at One value. A Data Input
    // not loaded yet: nothing is known, Each column as on any table.
    {
        const auto catalog = cyxwiz::GetGraphDatasetCatalog();
        for (const bool loaded : {true, false}) {
            const auto rows = RowsTable(true);
            auto installed = catalog;
            installed.arrow_dataset = [rows, loaded](const std::string& name) {
                return loaded && name == "normalize_default_rows" ? rows : std::shared_ptr<cyxwiz::ArrowDataset>();
            };
            cyxwiz::SetGraphDatasetCatalog(installed);
            const PinnedGraph first = TableGraph(false);
            const std::string per = first.Find(first.normalize).parameters.at("per");
            Check(loaded ? per == "one" : per == "column",
                  loaded ? "the first Normalize on pixels kept as a table stays at One value, before any Compile: " +
                               per
                         : "the first Normalize on a table not loaded yet starts at Each column: " + per);
        }
        cyxwiz::SetGraphDatasetCatalog(catalog);
    }

    // All or nothing: a row id beside the pixels, not marked, makes the table
    // mixed (Each column); given the id role, it is left out of the features
    // and the pixels stay at One value.
    {
        const auto catalog = cyxwiz::GetGraphDatasetCatalog();
        const auto rows = RowsTable(true, true);
        auto installed = catalog;
        installed.arrow_dataset = [rows](const std::string& name) {
            return name == "normalize_default_rows" ? rows : std::shared_ptr<cyxwiz::ArrowDataset>();
        };
        cyxwiz::SetGraphDatasetCatalog(installed);
        const PinnedGraph unmarked = TableGraph(false);
        const std::string per_unmarked = unmarked.Find(unmarked.normalize).parameters.at("per");
        Check(per_unmarked == "column", "pixels beside an unmarked row id are a mixed table: " + per_unmarked);
        const PinnedGraph marked = TableGraph(false, R"({"row_id": "id"})");
        const std::string per_marked = marked.Find(marked.normalize).parameters.at("per");
        Check(per_marked == "one", "the row id given the id role leaves the pixels at One value: " + per_marked);
        cyxwiz::SetGraphDatasetCatalog(catalog);
    }

    // A table on disk (Parquet): the same defaults and Compile notes, from a
    // bounded read of the file. A new Normalize reads no file (the GUI
    // thread), nor does a Compile on it (ReadTableFiles off): before the
    // canvas's background compile (ReadTableFiles on) has looked at the
    // table, a new Normalize starts at Each column and Compile notes nothing;
    // once it has, both follow the table.
    for (const bool pixels : {true, false}) {
        const auto catalog = cyxwiz::GetGraphDatasetCatalog();
        const auto file = OnDisk(RowsTable(pixels), pixels ? "normalize_default_pixels" : "normalize_default_mixed");
        Check(file != nullptr, "the table on disk opens");
        auto installed = catalog;
        installed.arrow_dataset = [](const std::string&) { return std::shared_ptr<cyxwiz::ArrowDataset>(); };
        installed.parquet_dataset = [file](const std::string& name) {
            return name == "normalize_default_rows" ? file : std::shared_ptr<cyxwiz::ParquetBackedDataset>();
        };
        cyxwiz::SetGraphDatasetCatalog(installed);
        const PinnedGraph unread = TableGraph(false);
        const std::string per_unread = unread.Find(unread.normalize).parameters.at("per");
        Check(per_unread == "column", "a table on disk not looked at yet is not read for a new Normalize: " +
                                          per_unread);
        PinnedGraph noted = unread;
        for (auto& node : noted.nodes)
            if (node.id == noted.normalize) node.parameters["per"] = pixels ? "column" : "one";
        const auto unread_notes =
            NormalizeWarnings(cyxwiz::GraphCompiler{}.Compile(noted.nodes, noted.links, true), noted.normalize);
        Check(!AnyHas(unread_notes, "whole numbers from 0 to 255") && !AnyHas(unread_notes, "spreads differ"),
              "a Compile on the GUI thread reads no table on disk: no note before the background compile looked");
        (void)cyxwiz::GraphCompiler{}.ReadTableFiles(true).Compile(unread.nodes, unread.links, true);
        PinnedGraph table = TableGraph(false);
        const std::string per = table.Find(table.normalize).parameters.at("per");
        Check(per == (pixels ? "one" : "column"),
              std::string("a new Normalize on ") + (pixels ? "pixels" : "columns in other units") +
                  " on disk, after Compile looked at it, starts at " + per);
        for (auto& node : table.nodes)
            if (node.id == table.normalize) node.parameters["per"] = pixels ? "column" : "one";
        const auto notes =
            NormalizeWarnings(cyxwiz::GraphCompiler{}.Compile(table.nodes, table.links, true), table.normalize);
        Check(pixels ? AnyHas(notes, "whole numbers from 0 to 255") : AnyHas(notes, "spreads differ"),
              std::string("Compile notes ") + (pixels ? "that One value fits pixels on disk"
                                                     : "the spreads of columns on disk under One value"));
        cyxwiz::SetGraphDatasetCatalog(catalog);
    }

    // A table the steps before the Split make: looked at only while a run of
    // those steps holds it and it is current. The Data Input's own table is
    // mixed (a row id without a role), the step's result pixels, so the
    // result is what was read. An edited step, a reloaded Data Input or a
    // result replaced since the run: stale, nothing is known.
    {
        const auto catalog = cyxwiz::GetGraphDatasetCatalog();
        auto tables = std::make_shared<std::map<std::string, std::shared_ptr<cyxwiz::ArrowDataset>>>();
        (*tables)["normalize_default_rows"] = RowsTable(true, true);
        auto installed = catalog;
        installed.arrow_dataset = [tables](const std::string& name) {
            const auto it = tables->find(name);
            return it == tables->end() ? std::shared_ptr<cyxwiz::ArrowDataset>() : it->second;
        };
        installed.parquet_dataset = [](const std::string&) { return std::shared_ptr<cyxwiz::ParquetBackedDataset>(); };
        cyxwiz::SetGraphDatasetCatalog(installed);
        const auto per_of = [](const PinnedGraph& g) { return g.Find(g.normalize).parameters.at("per"); };
        const auto each_column_notes = [](PinnedGraph g) {
            for (auto& node : g.nodes)
                if (node.id == g.normalize) node.parameters["per"] = "column";
            return NormalizeWarnings(cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true), g.normalize);
        };

        const std::string per_unrun = per_of(TableGraph(false, {}, "y", true, true));
        Check(per_unrun == "column", "a table no run of the steps made yet is not known: " + per_unrun);
        Check(!AnyHas(each_column_notes(TableGraph(false, {}, "y", true, true)), "whole numbers from 0 to 255"),
              "Compile says nothing about a table no run made yet");

        (*tables)["filter_result"] = RowsTable(true);
        PinnedGraph ran = TableGraph(false, {}, "y", true, true);
        cyxwiz::KeepTrainingInputTable(cyxwiz::TrainingInputRunStartOf(ran.nodes, ran.links), "filter_result");
        Check(cyxwiz::HeldTrainingInputTable(ran.nodes, ran.links) == "filter_result",
              "the table the run made is held for the graph");
        const uint64_t kept_generation = cyxwiz::ColumnCheckSourcesGeneration();
        cyxwiz::KeepTrainingInputTable(cyxwiz::TrainingInputRunStartOf(ran.nodes, ran.links), "filter_result");
        Check(cyxwiz::ColumnCheckSourcesGeneration() == kept_generation,
              "the same run's table kept again (the next preview or plot) is no change for the canvas's notes");
        const std::string per_ran = per_of(TableGraph(false, {}, "y", true, true));
        Check(per_ran == "one", "a new Normalize on pixels the steps made starts at One value: " + per_ran);
        Check(AnyHas(each_column_notes(ran), "whole numbers from 0 to 255"),
              "Compile notes that One value fits the pixels the steps made");

        PinnedGraph edited = ran;
        for (auto& node : edited.nodes)
            if (node.type == gui::NodeType::SelectColumns) node.parameters["columns"] = "p1";
        Check(cyxwiz::HeldTrainingInputTable(edited.nodes, edited.links).empty() &&
                  !AnyHas(each_column_notes(edited), "whole numbers from 0 to 255"),
              "a step edited since the run makes its table stale: not read");
        Check(cyxwiz::HeldTrainingInputTable(ran.nodes, ran.links) == "filter_result",
              "the run's own settings still find it");

        (*tables)["normalize_default_rows"] = RowsTable(true, true);
        Check(cyxwiz::HeldTrainingInputTable(ran.nodes, ran.links).empty() &&
                  !AnyHas(each_column_notes(ran), "whole numbers from 0 to 255"),
              "a Data Input reloaded since the run makes its table stale: not read");

        cyxwiz::KeepTrainingInputTable(cyxwiz::TrainingInputRunStartOf(ran.nodes, ran.links), "filter_result");
        const uint64_t held_generation = cyxwiz::ColumnCheckSourcesGeneration();
        (*tables)["filter_result"] = RowsTable(true);
        Check(cyxwiz::HeldTrainingInputTable(ran.nodes, ran.links).empty(),
              "a result replaced since the run is not the table it made");
        const uint64_t released_generation = cyxwiz::ColumnCheckSourcesGeneration();
        Check(released_generation != held_generation &&
                  cyxwiz::ColumnCheckSourcesGeneration() == released_generation,
              "the table a run made, no longer held anywhere, is dropped: a change for the canvas's notes, once");
        tables->erase("filter_result");
        Check(cyxwiz::HeldTrainingInputTable(ran.nodes, ran.links).empty(), "a released result is not read");

        // A Data Input applied again while the run went: the run read the
        // table it held when the run was asked for, so its result is stale.
        const auto run_start = cyxwiz::TrainingInputRunStartOf(ran.nodes, ran.links);
        (*tables)["normalize_default_rows"] = RowsTable(true, true);
        (*tables)["filter_result"] = RowsTable(true);
        cyxwiz::KeepTrainingInputTable(run_start, "filter_result");
        Check(cyxwiz::HeldTrainingInputTable(ran.nodes, ran.links).empty(),
              "a Data Input applied again during the run leaves its result stale");
        cyxwiz::KeepTrainingInputTable(cyxwiz::TrainingInputRunStartOf(ran.nodes, ran.links), "filter_result");
        Check(cyxwiz::HeldTrainingInputTable(ran.nodes, ran.links) == "filter_result",
              "a run asked for after the Data Input was applied is current");
        cyxwiz::SetGraphDatasetCatalog(catalog);
    }

    // No label ("(none)", as a reconstruction run will be): every numeric
    // column is a feature, as training reads it. The first Normalize on
    // pixels stays at One value, and Compile notes that One value fits when
    // Per is Each column (its note is said beside the graph's other issues;
    // a loss that needs a label is one today). With file_category left out,
    // Compile still reads a table, and still notes it.
    {
        const auto catalog = cyxwiz::GetGraphDatasetCatalog();
        const auto rows = RowsTable(true);
        auto installed = catalog;
        installed.arrow_dataset = [rows](const std::string& name) {
            return name == "normalize_default_rows" ? rows : std::shared_ptr<cyxwiz::ArrowDataset>();
        };
        cyxwiz::SetGraphDatasetCatalog(installed);
        for (const bool category : {true, false}) {
            PinnedGraph unlabelled = TableGraph(false, {}, "", category);
            const std::string per = unlabelled.Find(unlabelled.normalize).parameters.at("per");
            // With no file_category the new Normalize is not taken for a
            // table's (NewNormalizeTableSource): Per keeps its default.
            Check(per == "one", std::string("the first Normalize on an unlabelled pixel table") +
                                    (category ? " stays at One value: " : " with no file_category keeps One value: ") +
                                    per);
            for (auto& node : unlabelled.nodes)
                if (node.id == unlabelled.normalize) node.parameters["per"] = "column";
            const auto notes = NormalizeWarnings(
                cyxwiz::GraphCompiler{}.Compile(unlabelled.nodes, unlabelled.links, true), unlabelled.normalize);
            Check(AnyHas(notes, "whole numbers from 0 to 255") && AnyHas(notes, "Per: One value"),
                  std::string("Compile: Each column on an unlabelled pixel table") +
                      (category ? "" : " with no file_category") + " notes that One value fits");
        }
        // A label the table lacks: nothing is sampled, the default stays at
        // Each column.
        const PinnedGraph missing = TableGraph(false, {}, "no_such_column");
        Check(missing.Find(missing.normalize).parameters.at("per") == "column",
              "a label the table lacks: nothing is known, Each column");
        cyxwiz::SetGraphDatasetCatalog(catalog);
    }

    // A table in memory: Compile looks at its columns (a bounded sample) and
    // gives the run start's note; the next new Normalize reads what it found.
    {
        const auto catalog = cyxwiz::GetGraphDatasetCatalog();
        for (const bool pixels : {true, false}) {
            const auto rows = RowsTable(pixels);
            auto installed = catalog;
            installed.arrow_dataset = [rows, base = catalog.arrow_dataset](const std::string& name) {
                if (name == "normalize_default_rows") return rows;
                return base ? base(name) : std::shared_ptr<cyxwiz::ArrowDataset>();
            };
            cyxwiz::SetGraphDatasetCatalog(installed);
            PinnedGraph table = TableGraph(false);
            for (auto& node : table.nodes)
                if (node.id == table.normalize) node.parameters["per"] = "column";
            const auto each = cyxwiz::GraphCompiler{}.Compile(table.nodes, table.links, true);
            const auto each_notes = NormalizeWarnings(each, table.normalize);
            for (auto& node : table.nodes)
                if (node.id == table.normalize) node.parameters["per"] = "one";
            const auto one_notes =
                NormalizeWarnings(cyxwiz::GraphCompiler{}.Compile(table.nodes, table.links, true), table.normalize);
            const std::string per_new = PerOfNew(FreshNormalize(99), table.nodes, table.links);
            if (pixels) {
                Check(each.is_valid && AnyHas(each_notes, "whole numbers from 0 to 255") &&
                          AnyHas(each_notes, "Per: One value"),
                      "Compile: Each column on pixels kept as a table notes that One value fits them");
                Check(one_notes.empty(), "Compile: One value on pixels says nothing (their spreads are one kind's)");
                Check(per_new.empty(), "a new Normalize on pixels kept as a table stays at One value");
            } else {
                Check(each.is_valid && each_notes.empty(),
                      "Compile: Each column on columns in other units says nothing");
                Check(AnyHas(one_notes, "spreads differ by more than 100 times") && AnyHas(one_notes, "'flag'") &&
                          AnyHas(one_notes, "'count'"),
                      "Compile: One value on columns in other units notes their spreads, as the run start does");
                Check(per_new == "column", "a new Normalize on columns in other units starts at Each column");
            }
        }
        cyxwiz::SetGraphDatasetCatalog(catalog);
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
