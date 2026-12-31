#include "data_studio_presentation.h"

#include "audio_features.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace cyxwiz::studio {

using gui::NodeType;

const char* JobName(Job job) {
    switch (job) {
        case Job::BringIn: return "Bring in";
        case Job::Explore: return "Explore";
        case Job::Prepare: return "Prepare";
        case Job::Validate: return "Validate";
        case Job::Ready: return "ML readiness";
        case Job::Publish: return "Publish";
        case Job::Results: return "Results";
    }
    return "";
}

bool JobOf(NodeType type, Job& job) {
    switch (type) {
        // Data enters through a Data Input; older file nodes are sources too.
        case NodeType::DataInput: case NodeType::CSVFile: case NodeType::ParquetFile: case NodeType::JSONFile:
        case NodeType::ExcelFile: case NodeType::TSVFile: case NodeType::TXTFile:
        case NodeType::FeatherFile: case NodeType::ArrowIPCFile: case NodeType::NumPyFile: case NodeType::TimeSeriesCSV:
        case NodeType::TextCorpusDataset: case NodeType::DataConvert:
            job = Job::BringIn; return true;
        case NodeType::DataProfiler: case NodeType::Plot: case NodeType::Dashboard: case NodeType::DescribeStats:
        case NodeType::CorrelationMatrix: case NodeType::ValueCounts: case NodeType::VisualizeData:
        case NodeType::CrossTabulation: case NodeType::QualityAnalyzer:
        // Time series analysis kept as nodes (Explore > Series and Forecast, TOFIX129 D6).
        case NodeType::TimeSeriesDecomposition: case NodeType::ACFNode: case NodeType::PACFNode:
        case NodeType::StationarityTest: case NodeType::SeasonalityDetector: case NodeType::ARIMAForecaster:
        case NodeType::ExponentialSmoothing:
            job = Job::Explore; return true;
        case NodeType::Subgraph: case NodeType::SQLQuery: case NodeType::FilterRows: case NodeType::SelectColumns:
        case NodeType::JoinTables: case NodeType::GroupByAggregate: case NodeType::SortRows:
        case NodeType::FillMissingValues: case NodeType::RemoveDuplicateRows: case NodeType::PivotTable:
        case NodeType::UnionTables: case NodeType::RenameColumns: case NodeType::SampleRows:
        case NodeType::RowToColumnNames: case NodeType::TableSplitter: case NodeType::CellExtractor:
        case NodeType::CellUpdater: case NodeType::TableCropper: case NodeType::ColumnAppender:
        case NodeType::RowAppender: case NodeType::Unpivot: case NodeType::StringManipulation:
        case NodeType::MathFormula: case NodeType::RuleEngine: case NodeType::TextCleanNode:
        case NodeType::BinningNode: case NodeType::PolynomialFeaturesNode: case NodeType::CalculatorNode:
        case NodeType::UnitConverter: case NodeType::JSONPathExtractor: case NodeType::RegexTester:
        case NodeType::StandardScaler: case NodeType::MinMaxScaler: case NodeType::RobustScaler:
        case NodeType::MaxAbsScaler: case NodeType::QuantileTransform: case NodeType::PowerTransform:
        case NodeType::LogTransform:
        case NodeType::LabelEncoder: case NodeType::OrdinalEncoder: case NodeType::TargetEncoder:
        case NodeType::OutlierDetector:
        // Groups and projections added as steps (Explore > Groups / Projection, TOFIX129 D5).
        case NodeType::KMeansCluster: case NodeType::DBSCANCluster: case NodeType::HierarchicalCluster:
        case NodeType::GMMCluster: case NodeType::PCANode: case NodeType::TSNENode: case NodeType::UMAPNode:
        // Linear algebra steps (Tools > Linear Algebra, TOFIX129 D9).
        case NodeType::TruncatedSVD: case NodeType::Whitening: case NodeType::LinearProjection:
        // Text features and the signal columns training reads (Explore > Text / Signal, TOFIX129 D8).
        case NodeType::TFIDFVectorizer: case NodeType::CountVectorizer: case NodeType::TextTokenizer:
        case NodeType::SentimentAnalyzer: case NodeType::WordEmbeddings:
        case NodeType::FilterDesigner: case NodeType::Convolution1D: case NodeType::WaveletTransform:
            job = Job::Prepare; return true;
        case NodeType::RowCountCheck: case NodeType::DataValidator:
            job = Job::Validate; return true;
        case NodeType::DataSplit: case NodeType::DataLoader: case NodeType::TimeSeriesSplit:
            job = Job::Ready; return true;
        case NodeType::DataOutput: case NodeType::ExportCSV: case NodeType::ExportParquet: case NodeType::ExportJSON:
        case NodeType::ExportExcel: case NodeType::ExportSQL:
            job = Job::Publish; return true;
        case NodeType::ConfusionMatrixNode: case NodeType::ROCCurveNode: case NodeType::PRCurveNode:
        case NodeType::ClassificationMetricsNode: case NodeType::RegressionMetricsNode:
        case NodeType::HypothesisTest: case NodeType::TestEvaluationNode: case NodeType::PortfolioWeights:
        case NodeType::LearningCurvesNode: case NodeType::FeatureImportanceNode: case NodeType::CrossValidationNode:
            job = Job::Results; return true;
        default:
            return false;
    }
}

bool IsImageStepType(NodeType type) {
    switch (type) {
        case NodeType::Resize: case NodeType::CenterCrop: case NodeType::RandomCrop: case NodeType::HorizontalFlip:
        case NodeType::VerticalFlip: case NodeType::ImageRotate: case NodeType::ColorJitter:
        case NodeType::ImageGaussianBlur: case NodeType::Grayscale: case NodeType::MorphologyTransform:
        case NodeType::AdvancedAugment: case NodeType::AugmentationPreset: case NodeType::ImageContrast:
        case NodeType::ImageDenoise: case NodeType::ImageSharpen: case NodeType::ImageEdges:
        case NodeType::ImageSmooth: case NodeType::ImageWarp: case NodeType::ImagePyramid:
        case NodeType::ImageFilter: case NodeType::ImageGabor:
        case NodeType::RandomResizedCrop: case NodeType::RandomAffine: case NodeType::RandomPerspective:
        case NodeType::GaussianNoise: case NodeType::RandomGrayscale:
            return true;
        default:
            return false;
    }
}

bool IsSoundStepType(NodeType type) {
    return IsRecordingStepNode(type) || IsAudioFeatureNode(type) || type == NodeType::AudioAugmentation;
}

std::string Thousands(int64_t n) {
    std::string digits = std::to_string(n < 0 ? -n : n);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return n < 0 ? "-" + digits : digits;
}

namespace {

const char* TypeLabel(NodeType type) {
    switch (type) {
        case NodeType::DataInput: return "Data Input";
        case NodeType::DataConvert: return "Data Convert";
        case NodeType::DataProfiler: return "Data Profiler";
        case NodeType::Plot: return "Plot";
        case NodeType::Dashboard: return "Dashboard";
        case NodeType::Subgraph: return "Preparation Recipe";
        case NodeType::SQLQuery: return "SQL Query";
        case NodeType::RowCountCheck: return "Check";
        case NodeType::DataValidator: return "Data Validator";
        case NodeType::DataSplit: return "Data Split";
        case NodeType::DataLoader: return "Data Loader";
        case NodeType::TimeSeriesSplit: return "Time Series Split";
        case NodeType::DataOutput: return "Data Output";
        case NodeType::ExportCSV: return "Export CSV";
        case NodeType::ExportParquet: return "Export Parquet";
        case NodeType::ExportJSON: return "Export JSON";
        case NodeType::ExportExcel: return "Export Excel";
        case NodeType::ExportSQL: return "Export SQL";
        case NodeType::ConfusionMatrixNode: return "Confusion Matrix";
        case NodeType::ROCCurveNode: return "ROC Curve";
        case NodeType::PRCurveNode: return "PR Curve";
        case NodeType::ClassificationMetricsNode: return "Classification Metrics";
        case NodeType::TestEvaluationNode: return "Test Evaluation";
        case NodeType::RegressionMetricsNode: return "Regression Metrics";
        default: return nullptr;  // grouped by the caller
    }
}

bool IsDataInput(const GraphNode& n) { return n.type == NodeType::DataInput; }
bool IsCheck(const GraphNode& n) { return n.type == NodeType::RowCountCheck; }
bool IsExport(const GraphNode& n) {
    Job job;
    return JobOf(n.type, job) && job == Job::Publish;
}
bool CheckPassed(const GraphNode& n) { return n.ran && !n.stale && n.error.empty() && n.outcome.rfind("passed", 0) == 0; }

std::string Plural(size_t n, const char* one, const char* many) {
    return std::to_string(n) + " " + (n == 1 ? one : many);
}

std::string FileName(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string Seconds(double s) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), s < 10.0 ? "%.1f s" : "%.0f s", s);
    return buf;
}

// Borrows one immutable refresh. Repeated source, rail and split lookups
// must agree even when the catalog still holds a previous run's table.
struct ViewIndex {
    std::unordered_map<int, const GraphNode*> nodes;
    std::unordered_map<std::string_view, const Dataset*> names, labels;
    std::unordered_map<std::string_view, const GraphNode*> inputs;

    explicit ViewIndex(const Input& in) {
        nodes.reserve(in.nodes.size());
        names.reserve(in.datasets.size());
        bool need_labels = false;
        for (const auto& n : in.nodes) {
            nodes.emplace(n.id, &n);
            if (IsDataInput(n) && n.dataset_name.empty() && n.output_dataset.empty()) need_labels = true;
        }
        if (need_labels) {
            for (const auto& n : in.nodes) {
                if (!IsDataInput(n) || n.name.empty()) continue;
                auto [it, unique] = inputs.emplace(n.name, &n);
                if (!unique) it->second = nullptr;
            }
        }
        for (const auto& d : in.datasets) {
            if (d.name.empty()) continue;
            names.emplace(d.name, &d);
            if (need_labels && !d.label.empty()) {
                auto [it, unique] = labels.emplace(d.label, &d);
                if (!unique) it->second = nullptr;
            }
        }
    }

    const GraphNode* Node(int id) const {
        const auto it = nodes.find(id);
        return it == nodes.end() ? nullptr : it->second;
    }

    const Dataset* Named(std::string_view name) const {
        if (name.empty()) return nullptr;
        const auto it = names.find(name);
        return it == names.end() ? nullptr : it->second;
    }

    const Dataset* Source(const GraphNode& n) const {
        if (!n.error.empty()) return nullptr;
        if (const auto* d = Named(n.output_dataset)) return d;
        if (const auto* d = Named(n.dataset_name)) return d;
        if (const auto* d = Named("ds_datainput_" + std::to_string(n.id))) return d;
        // A label alone is evidence only when unique on both sides.
        // Never substitute a label for a registry entry that disappeared.
        if (!n.dataset_name.empty() || !n.output_dataset.empty()) return nullptr;
        const auto input = inputs.find(n.name);
        if (input == inputs.end() || input->second != &n) return nullptr;
        const auto label = labels.find(n.name);
        return label == labels.end() ? nullptr : label->second;
    }
};

// The node on a Data Split's first pin (Training Dataset), else on a Data
// Loader's first pin: the same rule as TrainingInputFeeder (the launcher's).
TrainingReader TrainingReaderOf(const Input& in, const ViewIndex& lookup) {
    TrainingReader reader;
    // The first node of `type` whose first pin is wired (as TrainingInputFeeder
    // walks the launcher's graph); an unwired one is skipped.
    const auto feeder_of = [&](NodeType type) -> const GraphNode* {
        for (const auto& n : in.nodes) {
            if (n.type != type || n.input_from.empty() || n.input_from[0] < 0) continue;
            if (const GraphNode* source = lookup.Node(n.input_from[0])) return source;
        }
        return nullptr;
    };
    const GraphNode* feeder = feeder_of(NodeType::DataSplit);
    reader.split = feeder != nullptr;
    if (!feeder) feeder = feeder_of(NodeType::DataLoader);
    // A Loader fed by an unwired Split: nothing reaches training yet.
    if (feeder && feeder->type == NodeType::DataSplit) feeder = nullptr;
    if (!feeder) return reader;
    reader.node_id = feeder->id;
    reader.name = feeder->name;
    reader.data_input = IsDataInput(*feeder);
    if (IsDataInput(*feeder)) {
        if (const Dataset* d = lookup.Source(*feeder)) reader.dataset = d->name;
    } else if (feeder->ran && !feeder->stale && feeder->error.empty() && lookup.Named(feeder->output_dataset)) {
        reader.dataset = feeder->output_dataset;
    }
    return reader;
}

// Where a Data Split input's rows come from, walking the flow back from the
// node linked to that input. A step's run result is what training reads
// (SQL, Text Clean, a recipe ...); a Quality Analyzer, and a Row Filter over
// pictures or recordings, only leave files of their source out (as the compiler
// treats them), so the walk goes through them to the Data Input; a Data Input
// gives its loaded dataset.
struct SplitSource {
    const Dataset* dataset = nullptr;
    std::string label;    // "Cats_Dogs Data, after Quality Analyzer"
    std::string problem;  // why there are no rows yet
};

bool LeavesFilesOut(const ViewIndex& lookup, const GraphNode& step) {
    if (step.type == NodeType::QualityAnalyzer) return true;
    if (step.type != NodeType::FilterRows) return false;
    const GraphNode* n = &step;
    for (size_t left = lookup.nodes.size(); n && left > 0; --left) {
        if (IsDataInput(*n)) {
            const Dataset* source = lookup.Source(*n);
            return source && !source->tabular;
        }
        if (n->type != NodeType::FilterRows && n->type != NodeType::QualityAnalyzer) return false;
        n = n->input_from.empty() || n->input_from[0] < 0 ? nullptr : lookup.Node(n->input_from[0]);
    }
    return false;
}

SplitSource TraceSplitSource(const ViewIndex& lookup, int from) {
    std::vector<std::string> filters;
    std::set<int> seen;
    const GraphNode* n = lookup.Node(from);
    while (n && seen.insert(n->id).second) {
        if (n->stale) return {nullptr, n->name, n->name + " needs a new run because an input changed"};
        if (!n->error.empty()) return {nullptr, n->name, "\"" + n->name + "\" failed in its last run"};
        if (IsDataInput(*n)) {
            SplitSource out;
            out.dataset = lookup.Source(*n);
            out.label = n->name;
            for (auto it = filters.rbegin(); it != filters.rend(); ++it)
                out.label += (it == filters.rbegin() ? ", after " : " and ") + *it;
            if (!out.dataset) out.problem = "\"" + n->name + "\" is not loaded";
            return out;
        }
        if (LeavesFilesOut(lookup, *n)) {
            filters.push_back(n->name);
            n = n->input_from.empty() || n->input_from[0] < 0 ? nullptr : lookup.Node(n->input_from[0]);
            continue;
        }
        SplitSource out;
        out.label = n->name;
        if (n->ran) out.dataset = lookup.Named(n->output_dataset);
        if (!out.dataset)
            out.problem = "\"" + n->name + "\" has not run yet: run the graph, and the split reads its result";
        return out;
    }
    return {nullptr, "", n ? "the inputs loop back on themselves" : "no data reaches it"};
}

void AddChips(JobView& view, const std::vector<const GraphNode*>& nodes) {
    // One chip per named type ("Check × 4"); Prepare's other step
    // nodes share one chip naming them.
    std::map<std::string, NodeChip> by_type;
    std::vector<std::string> order;
    NodeChip steps{"step nodes", "", {}};
    std::vector<std::string> step_names;
    std::vector<std::string> recipes;
    for (const GraphNode* n : nodes) {
        const char* label = TypeLabel(n->type);
        if (!label) {
            steps.ids.push_back(n->id);
            step_names.push_back(n->name);
            continue;
        }
        if (!by_type.count(label)) order.push_back(label);
        NodeChip& chip = by_type[label];
        chip.name = label;
        chip.ids.push_back(n->id);
        if (n->type == NodeType::Subgraph) recipes.push_back(n->name);
    }
    for (const auto& label : order) {
        NodeChip chip = by_type[label];
        if (label == "Preparation Recipe") {
            for (size_t i = 0; i < recipes.size(); ++i) chip.note += (i ? ", " : "") + recipes[i];
        } else if (chip.ids.size() > 1) {
            chip.note = "\xC3\x97 " + std::to_string(chip.ids.size());
        } else {
            for (const GraphNode* n : nodes)
                if (n->id == chip.ids.front() && n->name != label) chip.note = n->name;
        }
        view.chips.push_back(std::move(chip));
    }
    if (!steps.ids.empty()) {
        for (size_t i = 0; i < step_names.size() && i < 3; ++i) steps.note += (i ? ", " : "") + step_names[i];
        if (step_names.size() > 3) steps.note += ", \xE2\x80\xA6";
        view.chips.push_back(std::move(steps));
    }
}

}  // namespace

std::string PinTableName(const gui::MLNode& node, int pin) {
    if (pin >= 0 && static_cast<size_t>(pin) < node.outputs.size() && !node.outputs[static_cast<size_t>(pin)].name.empty())
        return node.outputs[static_cast<size_t>(pin)].name;
    return "output " + std::to_string(pin + 1);
}

StepRow StepRowOf(const GraphNode& n) {
    const char* kind = TypeLabel(n.type);
    StepRow r;
    r.id = n.id;
    r.name = n.name;
    r.kind = kind ? kind : "step node";
    r.sql = n.type == NodeType::SQLQuery;
    if (n.stale) {
        r.meta = "Rerun";
        r.tip = "An input changed. Run this step again to refresh its result.";
        r.tone = Tone::Warn;
    } else if (!n.error.empty()) {
        r.meta = "failed";
        r.tip = n.error;
        r.tone = Tone::Error;
    } else if (IsCheck(n) && n.ran) {
        r.meta = CheckPassed(n) ? "pass" : "fail";
        r.tip = n.outcome;
        r.tone = CheckPassed(n) ? Tone::Ok : Tone::Error;
    } else if (n.ran && n.rows >= 0) {
        r.meta = Thousands(n.rows) + " rows \xC2\xB7 " + Seconds(n.seconds);
    } else {
        r.meta = "not run";
    }
    return r;
}

std::vector<StepRow> StepRows(const std::vector<GraphNode>& steps) {
    std::vector<StepRow> rows;
    rows.reserve(steps.size());
    for (const auto& n : steps) rows.push_back(StepRowOf(n));
    return rows;
}

struct GraphSnapshot::Storage {
    explicit Storage(std::vector<GraphNode> rows) : nodes(std::move(rows)) {
        positions.reserve(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& node = nodes[i];
            positions.emplace(node.id, i);
            if (node.recipe)
                for (int step : node.recipe_steps) owners.emplace(step, node.id);
        }
    }

    std::vector<GraphNode> nodes;
    std::unordered_map<int, size_t> positions;
    std::unordered_map<int, int> owners;
};

GraphSnapshot::GraphSnapshot(std::vector<GraphNode> nodes)
    : storage_(std::make_shared<const Storage>(std::move(nodes))) {}

const std::vector<GraphNode>& GraphSnapshot::Nodes() const { return storage_->nodes; }

const GraphNode* GraphSnapshot::Find(int id) const {
    const auto it = storage_->positions.find(id);
    return it == storage_->positions.end() ? nullptr : &storage_->nodes[it->second];
}

int GraphSnapshot::RecipeOf(int id) const {
    const auto it = storage_->owners.find(id);
    return it == storage_->owners.end() ? -1 : it->second;
}

std::string SplitOfName(const std::string& name, std::string* stem) {
    static const std::pair<const char*, const char*> kSuffixes[] = {
        {"train", "train"},           {"training", "train"}, {"validation", "validation"}, {"valid", "validation"},
        {"val", "validation"},        {"dev", "validation"}, {"test", "test"},             {"testing", "test"}};
    std::string lower = name;
    for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    for (const auto& [suffix, split] : kSuffixes) {
        const size_t n = std::strlen(suffix);
        if (lower.size() < n + 2) continue;
        const size_t at = lower.size() - n;
        const char sep = lower[at - 1];
        if (lower.compare(at, n, suffix) != 0 || (sep != '_' && sep != '-' && sep != ' ' && sep != '.')) continue;
        if (stem) *stem = name.substr(0, at - 1);
        return split;
    }
    return "";
}

void ConnectInputs(std::vector<GraphNode>& rows, const std::vector<gui::MLNode>& nodes,
                   const std::vector<gui::NodeLink>& links) {
    // The presentation also contains collapsed recipe steps. Match by ID,
    // never by vector position. Pin IDs are local to their owning node.
    struct Slot {
        GraphNode* row;
        const gui::MLNode* node = nullptr;
    };
    std::unordered_map<int, Slot> slots;
    slots.reserve(rows.size());
    for (auto& row : rows) slots.emplace(row.id, Slot{&row});
    for (const auto& node : nodes) {
        const auto it = slots.find(node.id);
        if (it == slots.end() || it->second.node) continue;
        it->second.node = &node;
        it->second.row->input_from.assign(node.inputs.size(), -1);
    }
    for (const auto& link : links) {
        const auto to = slots.find(link.to_node);
        if (to == slots.end() || !to->second.node) continue;
        auto& row = *to->second.row;
        const auto& pins = to->second.node->inputs;
        for (size_t i = 0; i < pins.size(); ++i) {
            if (pins[i].id != link.to_pin) continue;
            // TrainingInputFeeder reads only output zero. A secondary
            // table cannot be presented as the producer's primary result.
            if (row.type == NodeType::DataSplit || row.type == NodeType::DataLoader) {
                const auto source = slots.find(link.from_node);
                if (source == slots.end() || !source->second.node) break;
                const auto& outputs = source->second.node->outputs;
                if (outputs.empty() || outputs.front().id != link.from_pin) break;
                const auto& producer = *source->second.row;
                if (producer.type == NodeType::Subgraph) {
                    // Visual groups have no executable result. Resolve each
                    // split pin independently, including validation and test.
                    if (producer.recipe && slots.count(producer.recipe_output) && row.input_from[i] < 0)
                        row.input_from[i] = producer.recipe_output;
                    break;
                }
            }
            if (row.input_from[i] < 0) row.input_from[i] = link.from_node;
            break;
        }
    }
}

View Build(const Input& in) {
    View v;
    const ViewIndex lookup(in);

    // Jobs and their nodes.
    std::array<std::vector<const GraphNode*>, kJobCount> per_job;
    for (const auto& n : in.nodes) {
        Job job;
        if (n.type == NodeType::FilterRows && LeavesFilesOut(lookup, n)) continue;  // a step of the recipe, below
        if (JobOf(n.type, job) && !(n.type == NodeType::Subgraph && !n.recipe)) per_job[static_cast<size_t>(job)].push_back(&n);
    }
    size_t recipes = 0, checks = 0, checks_ran = 0, checks_passed = 0, inputs = 0;
    std::string recipe_name;
    // What Prepare's recipe of pictures or recordings shows. A Resize is no step.
    std::vector<const GraphNode*> media_nodes;
    size_t media_steps = 0;
    bool pictures = false, recordings = false;
    for (const auto& n : in.nodes) {
        const bool picture = IsImageStepType(n.type), recording = IsSoundStepType(n.type);
        const bool filter = n.type == NodeType::FilterRows && LeavesFilesOut(lookup, n);
        pictures = pictures || picture;
        recordings = recordings || recording;
        if (picture || recording || filter) media_nodes.push_back(&n);
        if ((picture && n.type != NodeType::Resize) || recording || filter) ++media_steps;
        if (n.recipe) {
            ++recipes;
            recipe_name = n.name;
        }
        if (IsDataInput(n)) ++inputs;
        if (IsCheck(n)) {
            ++checks;
            if (n.ran && !n.stale) ++checks_ran;
            if (CheckPassed(n)) ++checks_passed;
        }
    }
    const std::string media_step = pictures ? "image step" : recordings ? "sound step" : "step";
    for (size_t j = 0; j < kJobCount; ++j) {
        JobView& jv = v.jobs[j];
        jv.job = static_cast<Job>(j);
        jv.name = JobName(jv.job);
        for (const GraphNode* n : per_job[j]) jv.node_ids.push_back(n->id);
        AddChips(jv, per_job[j]);
        const size_t count = per_job[j].size();
        // The Prepare of pictures or recordings is their steps: one chip naming them.
        if (jv.job == Job::Prepare && count == 0 && !media_nodes.empty()) {
            NodeChip chip{media_step + "s", "", {}};
            for (size_t i = 0; i < media_nodes.size(); ++i) {
                chip.ids.push_back(media_nodes[i]->id);
                if (i < 3) chip.note += (i ? ", " : "") + media_nodes[i]->name;
            }
            if (media_nodes.size() > 3) chip.note += ", \xE2\x80\xA6";
            jv.node_ids = chip.ids;
            jv.chips.push_back(std::move(chip));
        }
        switch (jv.job) {
            case Job::BringIn:
                jv.state = inputs ? Plural(inputs, "Data Input", "Data Inputs") : count ? Plural(count, "source", "sources") : "none yet";
                break;
            case Job::Explore: jv.state = "query, profile, missing, outliers, plot"; break;
            case Job::Prepare:
                jv.state = recipes ? Plural(recipes, "recipe", "recipes")
                           : count ? Plural(count, "step", "steps")
                           // Of pictures or recordings (Prepare shows their recipe).
                           : media_steps ? Plural(media_steps, media_step.c_str(), (media_step + "s").c_str())
                                         : "none yet";
                break;
            case Job::Validate:
                jv.state = !checks ? (count ? Plural(count, "validator", "validators") : "no checks")
                           : !checks_ran ? Plural(checks, "check", "checks") + ", not run"
                                         : std::to_string(checks_passed) + " of " + std::to_string(checks_ran) + " pass";
                break;
            case Job::Ready: break;  // after the split sets, below
            case Job::Publish: jv.state = count ? Plural(count, "output", "outputs") : "no output"; break;
            case Job::Results: {
                std::vector<std::string> parts;
                if (in.test_rows > 0) parts.push_back("test: " + Thousands(in.test_rows) + (in.test_rows == 1 ? " row" : " rows"));
                if (in.preview_runs) parts.push_back(Plural(in.preview_runs, "preview run", "preview runs"));
                for (const auto& e : in.evaluations)
                    if (!e.stage.empty()) parts.push_back(e.stage);
                if (count) parts.push_back(Plural(count, "evaluation node", "evaluation nodes"));
                for (size_t i = 0; i < parts.size(); ++i) jv.state += (i ? " \xC2\xB7 " : "") + parts[i];
                if (parts.empty()) jv.state = "nothing yet";
                break;
            }
        }
    }

    // The graph line.
    v.graph_label = in.graph_name.empty() ? "unsaved graph" : in.graph_name;
    if (recipes == 1) v.graph_label += " \xC2\xB7 recipe " + recipe_name;
    else if (recipes > 1) v.graph_label += " \xC2\xB7 " + Plural(recipes, "recipe", "recipes");

    // Bring in: the Data Input nodes.
    v.sources.reserve(inputs);
    for (const auto& n : in.nodes) {
        if (!IsDataInput(n)) continue;
        SourceRow row;
        row.node_id = n.id;
        row.name = n.name;
        row.file = n.file_path;
        if (row.file.empty() && !n.folder_path.empty()) {
            row.file = n.folder_path;
            if (!n.labels_csv.empty())
                row.source_note = "image folder, labels from " + FileName(n.labels_csv);
        }
        if (!n.error.empty()) {
            row.state = "failed";
            row.detail = n.error;
            row.tone = Tone::Error;
        } else if (const Dataset* d = lookup.Source(n)) {
            row.state = "loaded";
            row.size = d->images        ? Thousands(static_cast<int64_t>(d->rows)) + " images"
                       : !d->unit.empty() ? Thousands(static_cast<int64_t>(d->rows)) + " " + d->unit
                                         : Thousands(static_cast<int64_t>(d->rows)) + " \xC3\x97 " + std::to_string(d->columns);
            if (d->images && row.source_note.empty() && !n.folder_path.empty()) row.source_note = "image folder, class folders";
            // Audio is never shown as a table: a folder of clips, or a table
            // file of recordings with their text.
            if (d->unit == "clips" && row.source_note.empty()) row.source_note = "audio folder";
            if (d->unit == "recordings with text") row.source_note = "paired speech file";
            row.dataset = d->name;
            row.tone = Tone::Ok;
        } else {
            row.state = "not loaded";
            row.tone = Tone::Warn;
        }
        v.sources.push_back(std::move(row));
    }

    // The rail: Data Inputs, node results, published files, other datasets.
    v.training = TrainingReaderOf(in, lookup);
    // Borrow only names from the immutable input, never from a moved rail row.
    std::unordered_set<std::string_view> shown;
    shown.reserve(in.datasets.size());
    RailSection sources{"Data Inputs", {}};
    sources.items.reserve(inputs);
    for (const auto& n : in.nodes) {
        if (!IsDataInput(n)) continue;
        RailItem item;
        item.kind = RailItem::Kind::DataInput;
        item.label = n.name;
        item.node_id = n.id;
        item.training = n.id == v.training.node_id;
        item.tip = n.file_path;
        if (item.training) item.tip += (item.tip.empty() ? "" : "\n") + std::string("Training reads this table as it is loaded.");
        const Dataset* source = lookup.Source(n);
        if (!n.error.empty()) {
            item.meta = "failed";
            item.tone = Tone::Error;
            item.tip = n.error;
        } else if (const Dataset* d = source) {
            item.dataset = d->name;
            item.meta = Thousands(static_cast<int64_t>(d->rows));
            // Also the input's other copies (a pipeline run reads the file
            // again as ds_datainput_<id>): one row per Data Input, not a
            // second "Sentiment CSV" under Other datasets.
            shown.insert(d->name);
            if (!n.output_dataset.empty()) shown.insert(n.output_dataset);
            if (!n.dataset_name.empty()) shown.insert(n.dataset_name);
            if (const auto* copy = lookup.Named("ds_datainput_" + std::to_string(n.id))) shown.insert(copy->name);
        } else {
            item.meta = "not loaded";
            item.tone = Tone::Warn;
            item.tip += (item.tip.empty() ? "" : "\n") + std::string("Open its dialog and Apply, or run the graph, to load it.");
        }
        sources.items.push_back(std::move(item));
        if (!source || source->tabular) continue;
        // Its index table, one row per image or recording, so the table tools work on them.
        RailItem index;
        index.kind = RailItem::Kind::ImageIndex;
        index.label = source->name + "_index";
        index.tip = source->images ? "One row per image: path, label, size, bytes (and quality once measured)."
                                   : "One row per recording: path, label, length, sample rate, level, silence, and what was found.";
        if (const Dataset* table = lookup.Named(index.label)) {
            index.dataset = table->name;
            index.meta = Thousands(static_cast<int64_t>(table->rows)) + " \xC3\x97 " + std::to_string(table->columns);
            shown.insert(table->name);
        } else if (const auto p = in.image_index_progress.find(source->name); p != in.image_index_progress.end()) {
            index.meta = "indexing";
            index.tone = Tone::Warn;
            index.tip += "\nIndexing: " + p->second + " files read.";
        } else {
            continue;
        }
        sources.items.push_back(std::move(index));
    }
    RailSection results{"Node results", {}};
    for (const auto& n : in.nodes) {
        if (IsDataInput(n) || IsExport(n) || n.type == NodeType::Subgraph || (!n.ran && !n.stale)) continue;
        RailItem item;
        item.kind = RailItem::Kind::NodeResult;
        item.label = n.name;
        item.node_id = n.id;
        item.training = n.id == v.training.node_id;
        if (n.stale) {
            item.meta = "Rerun";
            item.tone = Tone::Warn;
            item.tip = "An input changed. Run this step again to refresh its result.";
            item.training = false;
            shown.insert(n.output_dataset);
            for (const auto& pin : n.pin_tables) shown.insert(pin.second);
            results.items.push_back(std::move(item));
            continue;
        }
        if (!n.error.empty()) {
            item.meta = "failed";
            item.tone = Tone::Error;
            item.tip = n.error;
        } else if (IsCheck(n)) {
            item.meta = CheckPassed(n) ? "pass" : "fail";
            item.tone = CheckPassed(n) ? Tone::Ok : Tone::Error;
            item.tip = n.outcome;
        } else if (n.rows >= 0) {
            item.meta = Thousands(n.rows);
            item.tip = n.outcome;  // a fitting node's summary (a Cox Model's C-index), "" for most
        } else {
            continue;  // ran, but made no table
        }
        if (n.error.empty() && lookup.Named(n.output_dataset)) {
            item.dataset = n.output_dataset;
            shown.insert(n.output_dataset);
        }
        if (item.training && !item.dataset.empty())
            item.tip += (item.tip.empty() ? "" : "\n") + std::string("Training reads this table: the steps before it have run on the data.");
        results.items.push_back(std::move(item));
        // Its other output tables (a Cox Model's Coefficients), under it.
        if (!n.error.empty()) continue;
        for (const auto& [pin, table] : n.pin_tables) {
            const Dataset* d = lookup.Named(table);
            if (!d) continue;
            RailItem extra;
            extra.kind = RailItem::Kind::NodeResult;
            extra.label = n.name + " \xC2\xB7 " + pin;
            extra.node_id = n.id;
            extra.meta = Thousands(static_cast<int64_t>(d->rows));
            extra.dataset = table;
            extra.tip = "The '" + pin + "' output of " + n.name;
            shown.insert(table);
            results.items.push_back(std::move(extra));
        }
    }
    RailSection published{"Published", {}};
    for (const auto& n : in.nodes) {
        if (!IsExport(n)) continue;
        RailItem item;
        item.kind = RailItem::Kind::Published;
        item.label = n.file_path.empty() ? n.name : FileName(n.file_path);
        item.node_id = n.id;
        item.tip = n.file_path.empty() ? n.name : n.file_path;
        if (n.stale) {
            item.meta = "Rerun";
            item.tone = Tone::Warn;
            item.tip += "\nAn input changed. Run the output again.";
        } else if (!n.error.empty()) {
            item.meta = "failed";
            item.tone = Tone::Error;
            item.tip += "\n" + n.error;
        } else if (n.ran && n.rows >= 0) {
            item.meta = Thousands(n.rows);
            item.tone = Tone::Ok;
        } else {
            item.meta = "not written";
        }
        if (!n.stale && n.error.empty() && lookup.Named(n.output_dataset)) item.dataset = n.output_dataset;
        published.items.push_back(std::move(item));
    }
    RailSection other{"Other datasets", {}};
    for (const auto& d : in.datasets) {
        if (shown.count(d.name) || !d.tabular) continue;
        // The pipeline run's partition-marked copy of a Data Input (<name>__split,
        // TOFIX178 S0-g2) is the run's own; listing it would look like a dataset.
        if (d.name.size() > 7 && d.name.compare(d.name.size() - 7, 7, "__split") == 0) continue;
        RailItem item;
        item.kind = RailItem::Kind::Other;
        item.label = d.label.empty() ? d.name : d.label;
        item.meta = Thousands(static_cast<int64_t>(d.rows));
        item.dataset = d.name;
        item.tip = d.name;
        other.items.push_back(std::move(item));
    }
    // initializer_list constructs const elements and copies their row vectors.
    v.rail.reserve(4);
    v.rail.push_back(std::move(sources));
    v.rail.push_back(std::move(results));
    v.rail.push_back(std::move(published));
    if (!other.items.empty()) v.rail.push_back(std::move(other));

    // ML readiness: each Data Split's inputs, then the catalog's <stem>_train / ... names.
    static const char* kSplits[] = {"train", "validation", "test"};
    std::unordered_set<std::string_view> in_sets;
    for (const auto& n : in.nodes) {
        if (n.type == NodeType::DataLoader && v.balance.empty()) v.balance = n.balance.empty() ? "none" : n.balance;
        if (n.type != NodeType::DataSplit) continue;
        SplitSet set;
        set.name = n.name;
        set.node_id = n.id;
        for (size_t pin = 0; pin < n.input_from.size() && pin < 3; ++pin) {
            const int from = n.input_from[pin];
            if (from < 0) continue;
            const SplitSource source = TraceSplitSource(lookup, from);
            if (!source.dataset) {
                set.note += std::string(set.note.empty() ? "" : "; ") + kSplits[pin] + ": " + source.problem;
                continue;
            }
            set.parts.push_back({kSplits[pin], source.dataset->name, source.label});
            in_sets.insert(source.dataset->name);
        }
        v.split_sets.push_back(std::move(set));
    }
    std::map<std::string, SplitSet> by_stem;
    for (const auto& d : in.datasets) {
        if (!d.tabular || in_sets.count(d.name)) continue;
        std::string stem;
        const std::string display = d.label.empty() ? d.name : d.label;
        std::string split = SplitOfName(display, &stem);
        if (split.empty()) split = SplitOfName(d.name, &stem);
        if (split.empty()) continue;
        SplitSet& set = by_stem[stem];
        set.name = stem;
        if (std::none_of(set.parts.begin(), set.parts.end(), [&](const SplitPart& p) { return p.split == split; }))
            set.parts.push_back({split, d.name, display});
    }
    for (auto& [stem, set] : by_stem) {
        const bool has_train = std::any_of(set.parts.begin(), set.parts.end(), [](const SplitPart& p) { return p.split == "train"; });
        if (!has_train || set.parts.size() < 2) continue;
        std::sort(set.parts.begin(), set.parts.end(), [](const SplitPart& a, const SplitPart& b) {
            const auto rank = [](const std::string& s) { return s == "train" ? 0 : s == "validation" ? 1 : 2; };
            return rank(a.split) < rank(b.split);
        });
        v.split_sets.push_back(std::move(set));
    }
    {
        JobView& ready = v.jobs[static_cast<size_t>(Job::Ready)];
        if (v.split_sets.size() == 1) ready.state = Plural(v.split_sets[0].parts.size(), "split", "splits");
        else if (!v.split_sets.empty()) ready.state = Plural(v.split_sets.size(), "split set", "split sets");
        else ready.state = ready.node_ids.empty() ? "no split" : Plural(ready.node_ids.size(), "node", "nodes");
    }

    // The last run: the latest node that finished with a table (checks count
    // separately, exports are in the rail), or the failure.
    const GraphNode* last = nullptr;
    for (const auto& n : in.nodes) {
        if (n.stale || !n.ran || n.finished_at.empty() || IsCheck(n) || (IsExport(n) && n.error.empty())) continue;
        if (n.error.empty() && n.rows < 0) continue;
        if (n.completion_id || (last && last->completion_id)) {
            // Cached results keep the original completion. A prior error
            // cannot eclipse a later run, even at midnight or in one second.
            if (!last || n.completion_id > last->completion_id) last = &n;
            continue;
        }
        if (!n.error.empty()) {
            if (!last || last->error.empty() || n.finished_at >= last->finished_at) last = &n;
            continue;
        }
        if (last && !last->error.empty()) continue;
        if (!last || n.finished_at > last->finished_at || (n.finished_at == last->finished_at && n.type == NodeType::SQLQuery))
            last = &n;
    }
    if (last && !last->error.empty()) {
        v.last_run = last->name + " failed: " + last->error;
        v.last_run_tone = Tone::Error;
    } else if (last) {
        v.last_run = last->name + " \xC2\xB7 " + Thousands(last->rows) + " rows";
        if (checks_ran) v.last_run += " \xC2\xB7 " + std::to_string(checks_passed) + "/" + std::to_string(checks_ran) + " checks";
        v.last_run += " \xC2\xB7 " + Seconds(last->seconds) + " \xC2\xB7 at " + last->finished_at;
        v.last_run_tone = checks_ran && checks_passed < checks_ran ? Tone::Warn : Tone::Ok;
    }
    // A cross-validation or learning curve that finished after the last node
    // run is the last run (Data Studio started it).
    const Input::FinishedEvaluation* evaluation = nullptr;
    for (const auto& e : in.evaluations)
        if (!evaluation || e.finished_unix_ms >= evaluation->finished_unix_ms) evaluation = &e;
    if (evaluation && (!last || evaluation->finished_unix_ms >= last->finished_unix_ms)) {
        v.last_run = evaluation->line + " \xC2\xB7 at " + evaluation->finished_at;
        v.last_run_tone = evaluation->failed ? Tone::Error : evaluation->cancelled ? Tone::Warn : Tone::Ok;
    }
    return v;
}

ReadsNote TrainingReads(const View& view, const std::string& dataset) {
    ReadsNote note;
    const TrainingReader& t = view.training;
    if (t.node_id < 0) {
        note.kind = ReadsNote::Kind::None;
        note.text = "Nothing feeds a Data Split or a Data Loader yet, so training reads no table. "
                    "Steps added here feed it once the graph trains on this data.";
        return note;
    }
    if (!dataset.empty() && dataset == t.dataset) {
        note.kind = ReadsNote::Kind::This;
        note.text = std::string("Training reads this table") + (t.split ? " through the Data Split." : " through the Data Loader.");
        return note;
    }
    if (t.dataset.empty()) {
        note.kind = ReadsNote::Kind::NotRun;
        note.text = "Training reads \"" + t.name + "\", which " +
                    (t.data_input ? "is not loaded yet (open its dialog and Apply)" : "has no table yet (run its steps in Prepare)") +
                    "; this is not it.";
        note.link = "Show the node";
        return note;
    }
    note.kind = ReadsNote::Kind::Other;
    note.text = "Training reads \"" + t.name + "\", not this table.";
    note.link = "Show what training reads";
    return note;
}

}  // namespace cyxwiz::studio
