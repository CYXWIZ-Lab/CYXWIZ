// The Embedding that reads a Text Tokenizer's ids against the vocabulary they
// come from (TOFIX242 2.7e, TXT-19). Behaviour reference: PyTorch's
// nn.Embedding raises "IndexError: index out of range in self" for an id past
// its rows (torch 2.10, run 2026-12-04); the Engine stopped at the first batch
// that held one, possibly late in an epoch.
//
//   - the tokenizer writes its vocabulary size and pad id into its table, and
//     they stay through the split's partition column;
//   - the run start refuses an Embedding with fewer rows than the vocabulary,
//     naming both numbers, before the first step;
//   - the compile refuses the same when the tokenized table is registered,
//     warns when the Embedding is below the tokenizer's Max vocabulary size,
//     and warns for a padding_idx that is not the pad id.

#include "../src/core/data_registry.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/node_executors/text_tokenizer_operator.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/training_batcher_setup.h"

#include <arrow/api.h>

#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

const char* kSizeKey = "cyxwiz.text_tokens.vocabulary_size";
const char* kPadKey = "cyxwiz.text_tokens.pad_id";

std::string MetadataValue(const std::shared_ptr<arrow::Schema>& schema, const char* key) {
    if (!schema || !schema->metadata()) return {};
    const int at = schema->metadata()->FindKey(key);
    return at < 0 ? std::string() : schema->metadata()->value(at);
}

// A tokenized table: tok_0 .. tok_3 holding ids up to `vocabulary` - 1, a
// label y, and the tokenizer's metadata.
std::shared_ptr<arrow::Table> TokenTable(size_t vocabulary, int pad_id = 0) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (int t = 0; t < 4; ++t) {
        arrow::FloatBuilder builder;
        for (int r = 0; r < 12; ++r)
            (void)builder.Append(static_cast<float>((r * 37 + t * 11) % static_cast<int>(vocabulary)));
        std::shared_ptr<arrow::Array> array;
        (void)builder.Finish(&array);
        arrays.push_back(array);
        fields.push_back(arrow::field("tok_" + std::to_string(t), arrow::float32()));
    }
    arrow::Int32Builder labels;
    for (int r = 0; r < 12; ++r) (void)labels.Append(r % 2);
    std::shared_ptr<arrow::Array> label_array;
    (void)labels.Finish(&label_array);
    arrays.push_back(label_array);
    fields.push_back(arrow::field("y", arrow::int32()));
    auto metadata = std::make_shared<arrow::KeyValueMetadata>();
    metadata->Append(kSizeKey, std::to_string(vocabulary));
    metadata->Append(kPadKey, std::to_string(pad_id));
    return arrow::Table::Make(arrow::schema(fields, metadata), arrays, 12);
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int next_node = 1, next_pin = 1, next_link = 1;
    int embedding = -1;
    int Add(gui::NodeType type, const std::string& name, std::map<std::string, std::string> params = {}) {
        gui::MLNode node = gui::CreateGraphNode(type, name, next_node, next_pin);
        for (auto& [key, value] : params) node.parameters[key] = value;
        nodes.push_back(node);
        return node.id;
    }
    const gui::MLNode& Node(int id) const {
        for (const auto& node : nodes)
            if (node.id == id) return node;
        throw std::runtime_error("no node");
    }
    void Connect(int from, int to, size_t out = 0, size_t in = 0) {
        gui::NodeLink link;
        link.id = next_link++;
        link.from_node = from;
        link.from_pin = Node(from).outputs.at(out).id;
        link.to_node = to;
        link.to_pin = Node(to).inputs.at(in).id;
        links.push_back(link);
    }
};

// Data Input [-> Text Tokenizer] -> Data Split -> Data Loader -> Embedding ->
// Flatten -> Dense 2 -> Cross Entropy -> Adam.
Graph MakeGraph(const std::string& dataset, const std::string& rows, const std::string& padding,
                const std::map<std::string, std::string>* tokenizer = nullptr) {
    Graph g;
    const int data = g.Add(gui::NodeType::DataInput, "Texts",
                           {{"dataset_name", dataset}, {"label_column", "y"}, {"file_category", "tabular"}});
    int before = data;
    if (tokenizer) {
        const int tok = g.Add(gui::NodeType::TextTokenizer, "Tokenizer", *tokenizer);
        g.Connect(data, tok);
        before = tok;
    }
    const int split = g.Add(gui::NodeType::DataSplit, "Split");
    const int loader = g.Add(gui::NodeType::DataLoader, "Loader", {{"batch_size", "4"}});
    g.embedding = g.Add(gui::NodeType::Embedding, "Tokens",
                        {{"num_embeddings", rows}, {"embedding_dim", "4"}, {"padding_idx", padding}});
    const int flatten = g.Add(gui::NodeType::Flatten, "Flatten");
    const int head = g.Add(gui::NodeType::Dense, "Head", {{"units", "2"}});
    const int loss = g.Add(gui::NodeType::CrossEntropyLoss, "Loss");
    const int adam = g.Add(gui::NodeType::Adam, "Adam");
    g.Connect(before, split);
    g.Connect(split, loader);
    g.Connect(loader, g.embedding);
    g.Connect(g.embedding, flatten);
    g.Connect(flatten, head);
    g.Connect(head, loss, 0, 0);
    g.Connect(loader, loss, 1, 1);
    g.Connect(loss, adam, 0, 0);
    return g;
}

std::string IssuesText(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        text += "\n    [" + issue.node_name + "] " + issue.message;
    return text;
}

bool HasIssue(const cyxwiz::TrainingConfiguration& config, cyxwiz::IssueLevel level, int node_id,
              const std::string& words) {
    for (const auto& issue : config.issues)
        if (issue.level == level && issue.node_id == node_id && issue.message.find(words) != std::string::npos)
            return true;
    return false;
}

void CheckTokenizerWritesItsVocabulary() {
    arrow::StringBuilder texts, labels;
    for (const char* t : {"the cat sat", "a dog ran far", "the bird sang"}) (void)texts.Append(t);
    for (const char* l : {"a", "b", "a"}) (void)labels.Append(l);
    std::shared_ptr<arrow::Array> text_array, label_array;
    (void)texts.Finish(&text_array);
    (void)labels.Finish(&label_array);
    const auto input = arrow::Table::Make(
        arrow::schema({arrow::field("text", arrow::utf8()), arrow::field("label", arrow::utf8())}),
        {text_array, label_array}, 3);
    cyxwiz::TextTokenizerOperator op;
    const std::map<std::string, std::string> params = {{"text_col", "text"},     {"label_col", "label"},
                                                       {"tokenizer_type", "1"},  {"max_length", "4"},
                                                       {"min_word_freq", "1"},   {"max_vocab_size", "100"},
                                                       {"pad_value", "0"}};
    std::string error;
    Check(op.Configure(params, error), error);
    const auto result = op.Apply(input);
    Check(result.ok(), result.status().ToString());
    if (!result.ok()) return;
    const auto table = result.ValueOrDie();
    const std::string size = MetadataValue(table->schema(), kSizeKey);
    Check(size == std::to_string(op.GetLastVocabSize()),
          "the tokenized table records its vocabulary size (" + size + ", the tokenizer's " +
              std::to_string(op.GetLastVocabSize()) + ")");
    Check(MetadataValue(table->schema(), kPadKey) == "0", "the tokenized table records its pad id 0");
    // The split's partition column keeps the table's metadata.
    cyxwiz::SplitPartitionOptions options;
    options.train_split = 0.67f;
    options.val_split = 0.33f;
    options.test_split = 0.0f;
    const auto partitioned = cyxwiz::AddSplitPartitionColumn(table, options);
    Check(partitioned.ok() && MetadataValue(partitioned.ValueOrDie()->schema(), kSizeKey) == size,
          "the split's partition column keeps the vocabulary size");
}

cyxwiz::TrainingConfiguration Compiled(const Graph& g) {
    return cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
}

void CheckRunStartRefuses() {
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(TokenTable(300), "token_vocabulary_300");
    const Graph g = MakeGraph("token_vocabulary_300", "200", "0");
    auto config = Compiled(g);
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    const auto dataset = std::make_shared<cyxwiz::ArrowDataset>(TokenTable(300), "token_vocabulary_run");
    std::string refusal;
    try {
        (void)cyxwiz::BuildArrowTrainingBatchers(config, dataset, "y", 4);
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    Check(refusal.find("200") != std::string::npos && refusal.find("300") != std::string::npos &&
              refusal.find("Tokens") != std::string::npos,
          "the run start refuses Embedding(200) on a 300-token vocabulary, naming the node and both (got '" +
              refusal + "')");
    // The same with the table registered: a compile Error on the Embedding.
    Check(HasIssue(config, cyxwiz::IssueLevel::Error, g.embedding, "300"),
          "the compile refuses Embedding(200) on the registered 300-token table" + IssuesText(config));
    // Enough rows: no refusal.
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(TokenTable(300), "token_vocabulary_ok");
    const auto fine = Compiled(MakeGraph("token_vocabulary_ok", "300", "0"));
    Check(fine.is_valid,
          "Embedding(300) on the 300-token table compiles" + IssuesText(fine));
}

void CheckPaddingWarned() {
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(TokenTable(50, 0), "token_vocabulary_pad");
    const Graph g = MakeGraph("token_vocabulary_pad", "50", "3");
    const auto config = Compiled(g);
    Check(HasIssue(config, cyxwiz::IssueLevel::Warning, g.embedding, "padding_idx"),
          "padding_idx 3 against the pad id 0 is warned" + IssuesText(config));
    Check(HasIssue(config, cyxwiz::IssueLevel::Warning, g.embedding, "Set padding_idx to 0."),
          "the warning advises the pad id 0 as padding_idx" + IssuesText(config));
    // A pad id past the Embedding's rows: padding_idx cannot name it (the
    // Embedding refuses a padding_idx outside its table), so the advice is
    // to widen the table first, never to set padding_idx to the pad id alone.
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(TokenTable(50, 50), "token_vocabulary_pad_past");
    const Graph past = MakeGraph("token_vocabulary_pad_past", "50", "3");
    const auto past_config = Compiled(past);
    Check(HasIssue(past_config, cyxwiz::IssueLevel::Warning, past.embedding, "padding_idx") &&
              !HasIssue(past_config, cyxwiz::IssueLevel::Warning, past.embedding, "Set padding_idx to 50.") &&
              HasIssue(past_config, cyxwiz::IssueLevel::Warning, past.embedding, "set num_embeddings to 51"),
          "a pad id past the Embedding's 50 rows: the advice widens the table, not padding_idx 50 alone" +
              IssuesText(past_config));
}

void CheckTokenizerCapWarned() {
    // No table registered: the tokenizer's Max vocabulary size is the cap.
    const std::map<std::string, std::string> tokenizer = {{"text_col", "text"}, {"label_col", "y"},
                                                          {"max_vocab_size", "5000"}, {"max_length", "4"}};
    const Graph g = MakeGraph("token_vocabulary_unloaded", "2000", "0", &tokenizer);
    const auto config = Compiled(g);
    Check(HasIssue(config, cyxwiz::IssueLevel::Warning, g.embedding, "5000"),
          "Embedding(2000) after a tokenizer of Max vocabulary size 5000 is warned" + IssuesText(config));
    const Graph enough = MakeGraph("token_vocabulary_unloaded", "5000", "0", &tokenizer);
    Check(!HasIssue(Compiled(enough), cyxwiz::IssueLevel::Warning, enough.embedding, "5000"),
          "Embedding(5000) after the same tokenizer is not warned");
}

}  // namespace

int main() {
    CheckTokenizerWritesItsVocabulary();
    CheckRunStartRefuses();
    CheckPaddingWarned();
    CheckTokenizerCapWarned();
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "test_text_token_vocabulary passed\n";
    return 0;
}
