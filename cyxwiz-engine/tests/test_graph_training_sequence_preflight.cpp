#include "../src/core/user_folders.h"
#include "../src/core/sequence_arrow_batcher.h"
#include "../src/core/node_executors/text_tokenizer_operator.h"
#include <arrow/util/key_value_metadata.h>
#include "../src/gui/graph_training_launcher.h"
#include "../src/gui/graph_training_inputs.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/graph_training_prep.h"
#include "../src/core/parquet_backed_dataset.h"
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>
#include "../src/core/async_task_manager.h"
#include "../src/core/data_registry.h"
#include "../src/core/user_folders.h"

#include <arrow/api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr const char* kDatasetName = "gui_sequence_preflight_runtime";
constexpr const char* kRoleTrainDataset = "gui_role_schema_train";
constexpr const char* kRoleMissingLabelDataset = "gui_role_schema_missing_label";
constexpr const char* kRoleMismatchedFeatureDataset = "gui_role_schema_mismatched_feature";
constexpr const char* kRoleOverlappingIdDataset = "gui_role_schema_overlapping_id";
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::shared_ptr<arrow::Array> FinishStringArray(
    const std::vector<std::string>& values) {
    arrow::StringBuilder builder;
    for (const auto& value : values) {
        auto status = builder.Append(value);
        Check(status.ok(), status.ToString());
    }

    std::shared_ptr<arrow::Array> array;
    auto status = builder.Finish(&array);
    Check(status.ok(), status.ToString());
    return array;
}

std::shared_ptr<arrow::Array> FinishDoubleArray(
    const std::vector<double>& values) {
    arrow::DoubleBuilder builder;
    for (double value : values) {
        auto status = builder.Append(value);
        Check(status.ok(), status.ToString());
    }

    std::shared_ptr<arrow::Array> array;
    auto status = builder.Finish(&array);
    Check(status.ok(), status.ToString());
    return array;
}

std::shared_ptr<arrow::Array> FinishInt64Array(
    const std::vector<int64_t>& values) {
    arrow::Int64Builder builder;
    for (int64_t value : values) {
        auto status = builder.Append(value);
        Check(status.ok(), status.ToString());
    }

    std::shared_ptr<arrow::Array> array;
    auto status = builder.Finish(&array);
    Check(status.ok(), status.ToString());
    return array;
}

std::shared_ptr<arrow::Table> MakeRoleTable(
    const std::string& label_name,
    bool mismatched_second_feature_type = false) {
    auto second_feature = mismatched_second_feature_type
        ? arrow::field("sensor_b", arrow::int64())
        : arrow::field("sensor_b", arrow::float64());
    auto schema = arrow::schema({
        arrow::field("sample_id", arrow::int64()),
        arrow::field("sensor_a", arrow::float64()),
        second_feature,
        arrow::field(label_name, arrow::int64()),
    });

    std::vector<std::shared_ptr<arrow::Array>> arrays = {
        FinishInt64Array({100, 200, 300}),
        FinishDoubleArray({1.0, 2.0, 3.0}),
        mismatched_second_feature_type
            ? FinishInt64Array({10, 20, 30})
            : FinishDoubleArray({10.0, 20.0, 30.0}),
        FinishInt64Array({0, 1, 0}),
    };
    return arrow::Table::Make(schema, arrays, 3);
}
std::shared_ptr<arrow::Table> MakeRoleTableWithSampleIds(
    const std::vector<int64_t>& sample_ids) {
    auto schema = arrow::schema({
        arrow::field("sample_id", arrow::int64()),
        arrow::field("sensor_a", arrow::float64()),
        arrow::field("sensor_b", arrow::float64()),
        arrow::field("label", arrow::int64()),
    });

    return arrow::Table::Make(
        schema,
        {FinishInt64Array(sample_ids),
         FinishDoubleArray({1.0, 2.0, 3.0}),
         FinishDoubleArray({10.0, 20.0, 30.0}),
         FinishInt64Array({0, 1, 0})},
        3);
}

std::shared_ptr<arrow::Table> MakeSequenceTable() {
    auto schema = arrow::schema({
        arrow::field("tokens", arrow::utf8()),
        arrow::field("pos_tags", arrow::utf8()),
        arrow::field("ner_tags", arrow::utf8()),
    });
    return arrow::Table::Make(schema,
                              {FinishStringArray({"London", "wins"}),
                               FinishStringArray({"NNP", "VBZ"}),
                               FinishStringArray({"B-geo", "O"})},
                              2);
}

gui::MLNode MakeDataInputNode() {
    gui::MLNode node;
    node.id = 1;
    node.type = gui::NodeType::DataInput;
    node.category = gui::NodeCategory::DataPipeline;
    node.name = "Sequence Data";
    node.parameters = {
        {"dataset_name", kDatasetName},
        {"data_loaded", "true"},
        {"file_category", "ner"},
    };
    return node;
}

gui::MLNode MakeRoleDataInputNode(
    int id,
    const std::string& name,
    const std::string& dataset_name,
    const std::string& role = {}) {
    gui::MLNode node;
    node.id = id;
    node.type = gui::NodeType::DataInput;
    node.category = gui::NodeCategory::DataPipeline;
    node.name = name;
    node.parameters = {
        {"dataset_name", dataset_name},
        {"data_loaded", "true"},
        {"file_category", "tabular"},
        {"label_column", "label"},
    };
    if (!role.empty()) {
        node.parameters["dataset_role"] = role;
    }
    return node;
}

cyxwiz::TrainingConfiguration MakeRoleConfig(
    const std::string& train_dataset,
    const std::string& test_dataset) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = train_dataset;
    config.data_source_node_id = 10;
    config.batch_size = 2;
    config.epochs = 1;
    config.dataset_roles.train.dataset_name = train_dataset;
    config.dataset_roles.train.source_node_id = 10;
    config.dataset_roles.test.dataset_name = test_dataset;
    config.dataset_roles.test.source_node_id = 11;
    config.dataset_roles.test.externally_supplied = true;
    return config;
}

void CheckLaunchInputs() {
    auto config = MakeRoleConfig("train", "test");
    config.dataset_roles.dev.source_node_id = 12;
    std::vector<gui::MLNode> nodes = {MakeRoleDataInputNode(10, "Train", "train"),
                                      MakeRoleDataInputNode(11, "Test", "test"),
                                      MakeRoleDataInputNode(12, "Dev", "dev")};
    for (int i = 0; i < 512; ++i) {
        auto& step = nodes.emplace_back();
        step.id = 100 + i;
        step.type = gui::NodeType::Dense;
        step.description.assign(4096, 'x');
        step.parameters["label_col"] = i < 508 ? "other" : i == 511 ? "target" : "price";
    }
    const auto sources = gui::detail::MissingValueSources(nodes, config);
    const auto inputs = gui::detail::CaptureTrainingSteps(nodes, "price", "target");
    config.dataset_roles.dev.source_node_id = 10;
    config.dataset_roles.test.source_node_id = 9999;
    Check(gui::detail::MissingValueSources(nodes, config).size() == 1, "skip duplicate and missing sources");
    Check(gui::detail::CaptureTrainingSteps(nodes, "price", "price").label_steps.size() == 1 &&
              gui::detail::CaptureTrainingSteps(nodes, "", "").label_steps.empty(),
          "identical or absent targets require at most one label step");
    nodes.clear();
    Check(sources.size() == 3 && sources[0].name == "Train" && sources[1].name == "Dev" &&
              sources[2].name == "Test", "report retains the original source names");
    Check(inputs.types.size() == 515 && inputs.types.front() == gui::NodeType::DataInput &&
              inputs.types.back() == gui::NodeType::Dense, "preserve node types including repeated steps");
    Check(inputs.label_steps.size() == 2 && inputs.label_steps[0].parameters.at("label_col") == "price" &&
              inputs.label_steps[1].parameters.at("label_col") == "target",
          "keep only the first step taking each requested label");
}

void CheckOverlapScans(cyxwiz::DataRegistry& registry) {
    using Status = cyxwiz::PartitionLeakageStatus;
    using Pair = cyxwiz::sample_trace::PairCheck;
    using cyxwiz::sample_trace::PairVerified;
    Check(!cyxwiz::sample_trace::PairAudit{}.Available() && !Pair{99}.Valid(), "no evidence or unknown scan code");
    const std::string train = "preflight_keys_train", test = "preflight_keys_test";
    const auto verify = [&](Status expected, const std::string& detail, Pair::Kind kind) {
        auto config = MakeRoleConfig(train, test);
        config.dataset_roles.train.label_column = "label";
        cyxwiz::LaunchBlock block;
        const bool allowed = cyxwiz::ValidateSuppliedRolePreflight(config.dataset_roles, config, block);
        const auto& manifest = config.dataset_roles.manifest;
        const auto& audit = config.dataset_roles.pair_audit;
        Check(audit.Available() && audit.test.kind == kind && PairVerified(audit.test) == (expected == Status::Passed),
              "record the outcome of the actual test scan: " + detail);
        Check(audit.validation.kind == Pair::Derived && !PairVerified(audit.validation),
              "a derived validation split never claims a source comparison");
        Check(allowed == (expected != Status::Failed) && manifest.test_leakage == expected &&
                  manifest.test_status_reason.find(detail) != std::string::npos,
              detail + " / " + manifest.test_status_reason + " / " + block.error_message);
    };
    const auto add = [&](const std::string& name, std::shared_ptr<arrow::Table> table) {
        registry.UnregisterTabularDataset(name);
        Check(registry.RegisterArrowTable(table, name) != nullptr, "register " + name);
    };
    // The label column spans one chunk while the feature crosses an empty chunk.
    const auto rows = [](bool null_label) {
        arrow::StringBuilder labels;
        Check(labels.Append("first").ok(), "append first label");
        Check((null_label ? labels.AppendNull() : labels.Append("<null>")).ok(), "append last label");
        auto label = labels.Finish();
        Check(label.ok(), "finish labels");
        auto feature = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{
            FinishDoubleArray({1}), FinishDoubleArray({}), FinishDoubleArray({2})});
        return arrow::Table::Make(
            arrow::schema({arrow::field("feature", arrow::float64()), arrow::field("label", arrow::utf8())}),
            {feature, std::make_shared<arrow::ChunkedArray>(*label)});
    };
    // A supplied table can omit the training-only ID. The comparison of
    // rows must still see duplicates in the actual inputs and label.
    auto with_id = rows(true)->AddColumn(0, arrow::field("ignored", arrow::float64()),
                                         std::make_shared<arrow::ChunkedArray>(FinishDoubleArray({11, 22})));
    Check(with_id.ok(), "add excluded numeric column");
    add(train, *with_id);
    const auto check_excluded = [&](bool duplicate) {
        add(test, rows(duplicate)->Slice(1, 1));
        auto config = MakeRoleConfig(train, test);
        config.dataset_roles.train.label_column = "label";
        config.excluded_feature_columns = {"ignored"};
        cyxwiz::LaunchBlock block;
        const bool allowed = cyxwiz::ValidateSuppliedRolePreflight(config.dataset_roles, config, block);
        Check(allowed == !duplicate && config.dataset_roles.pair_audit.test.kind ==
                  (duplicate ? Pair::ExactHit : Pair::ExactClear),
              "supplied roles and the overlap scan ignore non-features: " + block.error_message);
    };
    check_excluded(false);
    check_excluded(true);

    // Target y_1 can move within a schema. It is read by name after y.
    const auto numeric = [](double start) {
        return arrow::Table::Make(
            arrow::schema({arrow::field("feature", arrow::float64()), arrow::field("y", arrow::float64()),
                           arrow::field("y_1", arrow::float64())}),
            {FinishDoubleArray({start}), FinishDoubleArray({2}), FinishDoubleArray({3})});
    };
    add(train, numeric(1));
    add(test, numeric(4)->SelectColumns({2, 0, 1}).ValueOrDie());
    auto multiple = MakeRoleConfig(train, test);
    multiple.dataset_roles.train.label_column = "y";
    multiple.loss_type = gui::NodeType::MSELoss;
    multiple.output_size = 2;
    cyxwiz::LaunchBlock target_block;
    Check(cyxwiz::ValidateSuppliedRolePreflight(multiple.dataset_roles, multiple, target_block),
          "secondary targets are not positional features: " + target_block.error_message);
    add(test, numeric(4)->SelectColumns({0, 1}).ValueOrDie());
    Check(!cyxwiz::ValidateSuppliedRolePreflight(multiple.dataset_roles, multiple, target_block) &&
              target_block.error_message.find("y_1") != std::string::npos,
          "a missing secondary target is still refused");

    add(train, rows(true));
    add(test, rows(false)->Slice(1, 1));
    verify(Status::Passed, "no overlap", Pair::ExactClear);
    add(test, rows(true)->Slice(1, 1));
    verify(Status::Failed, "exact duplicate row", Pair::ExactHit);

    // The combined row limit is evaluated before reading any matching key.
    auto feature = FinishDoubleArray(std::vector<double>(20000, 2.0));
    auto label = FinishStringArray(std::vector<std::string>(20000, "first"));
    add(test, arrow::Table::Make(rows(true)->schema(), {feature, label}));
    verify(Status::Unavailable, "scan limit", Pair::ExactLimit);

    add(train, MakeRoleTableWithSampleIds({100, 200, 300}));
    auto ids = MakeRoleTableWithSampleIds({400, 500, 600});
    arrow::Int64Builder partial;
    Check(partial.AppendNull().ok() && partial.Append(500).ok() && partial.Append(600).ok(), "append partial IDs");
    auto values = partial.Finish();
    Check(values.ok(), "finish partial IDs");
    auto with_null = ids->SetColumn(0, ids->field(0), std::make_shared<arrow::ChunkedArray>(*values));
    Check(with_null.ok(), "replace sample IDs");
    add(test, *with_null);
    verify(Status::Unavailable, "null values", Pair::MissingId);
    add(train, MakeRoleTableWithSampleIds({100, 200, 600}));
    verify(Status::Failed, "identifier column", Pair::IdentifierHit);

    // Check the final row group as well as the no-overlap path.
    registry.UnregisterTabularDataset(test);
    const auto path = std::filesystem::temp_directory_path() /
        ("cyxwiz_preflight_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".parquet");
    {
        auto output = arrow::io::FileOutputStream::Open(path.string());
        Check(output.ok(), "open test parquet");
        Check(parquet::arrow::WriteTable(*ids, arrow::default_memory_pool(), *output, 1).ok(),
              "write one row per group");
        Check((*output)->Close().ok(), "finish test parquet");
    }
    {
        auto data = cyxwiz::ParquetBackedDataset::Open(path.string(), test);
        Check(data && data->GetNumRowGroups() == 3, "open three test row groups");
        registry.RegisterParquetBacked(test, data);
        verify(Status::Failed, "identifier column", Pair::IdentifierHit);
        add(train, MakeRoleTableWithSampleIds({100, 200, 300}));
        verify(Status::Passed, "no overlap", Pair::IdentifierClear);

        auto config = MakeRoleConfig(train, test);
        auto& roles = config.dataset_roles;
        roles.train.label_column = "label";
        roles.dev = roles.test;
        roles.test = {};
        cyxwiz::LaunchBlock block;
        Check(cyxwiz::ValidateSuppliedRolePreflight(roles, config, block) &&
                  roles.pair_audit.validation.kind == Pair::IdentifierClear && roles.pair_audit.test.kind == Pair::Derived,
              "the validation scan has its own result");
        roles.dev = {};
        config.sequence_batch.enabled = true;
        Check(cyxwiz::ValidateSuppliedRolePreflight(roles, config, block) && !roles.pair_audit.Available(),
              "a later sequence preflight does not inherit a tabular scan");
        registry.UnregisterTabularDataset(test);
    }
    registry.UnregisterTabularDataset(train);
    std::filesystem::remove(path);
}

bool WaitFor(const std::function<bool()>& predicate,
             std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
        cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        if (predicate()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (std::chrono::steady_clock::now() < deadline);

    cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
    return predicate();
}

bool HasActiveTaskNamed(const std::string& name) {
    const auto tasks = cyxwiz::AsyncTaskManager::Instance().GetActiveTasks();
    return std::any_of(
        tasks.begin(), tasks.end(), [&name](const cyxwiz::TaskInfo& task) {
            return task.name == name;
        });
}

std::string LatestFailedTaskError() {
    for (const auto& task :
         cyxwiz::AsyncTaskManager::Instance().GetFinishedTasks(10)) {
        if (task.state == cyxwiz::TaskState::Failed) {
            return task.error_message;
        }
    }
    return {};
}
cyxwiz::TrainingConfiguration MakeSequenceConfig() {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = kDatasetName;
    config.batch_size = 2;
    config.epochs = 1;
    config.sequence_batch.enabled = true;
    config.sequence_batch.token_column = "tokens";
    config.sequence_batch.pos_column = "pos_tags";
    config.sequence_batch.tag_column = "ner_tags";
    config.sequence_batch.max_sequence_length = 8;
    return config;
}


void CheckCausalExternalRoleLaunch(cyxwiz::DataRegistry& registry) {
    auto documents=arrow::Table::Make(arrow::schema({arrow::field("document_id",arrow::utf8()),
        arrow::field("text",arrow::utf8()),arrow::field("split",arrow::utf8())}),
        {FinishStringArray({"A","B","C"}),FinishStringArray({"ab","cd","xy"}),
         FinishStringArray({"train","train","train"})});
    cyxwiz::TextTokenizerOperator tokenizer;std::string error;
    Check(tokenizer.Configure({{"text_col","text"},{"document_id_col","document_id"},
        {"split_col","split"},{"output_mode","causal_windows"},{"tokenizer_type","3"},{"lowercase","false"},
        {"max_length","3"},{"max_vocab_size","260"}},error),error);
    auto tokenized=tokenizer.Apply(documents);Check(tokenized.ok(),tokenized.status().ToString());
    auto windows=*tokenized;Check(windows->num_rows()==3,"three document windows expected");
    const std::string train="causal_role_train",dev="causal_role_dev";
    Check(registry.RegisterArrowTable(windows->Slice(0,2),train)!=nullptr,"register token-window Train");
    Check(registry.RegisterArrowTable(windows->Slice(2,1),dev)!=nullptr,"register token-window Dev");
    auto config=MakeRoleConfig(train,"");config.dataset_roles.test={};
    config.dataset_roles.dev.dataset_name=dev;config.dataset_roles.dev.source_node_id=11;
    config.dataset_roles.dev.externally_supplied=true;
    config.has_data_split=true;config.train_ratio=1;config.val_ratio=0;config.test_ratio=0;
    config.sequence_batch.enabled=true;config.sequence_batch.create_causal_lm_targets=true;
    config.sequence_batch.token_column="token_ids";config.sequence_batch.sentence_id_column="document_id";
    config.sequence_batch.max_sequence_length=3;
    std::vector<gui::MLNode> nodes={MakeRoleDataInputNode(10,"Train",train),MakeRoleDataInputNode(11,"Dev",dev)};
    for(auto& node:nodes) node.parameters["label_column"]="";
    std::atomic<bool> prepared{false};
    auto dispatch=[&](cyxwiz::TrainingConfiguration actual,
        int,int batch,std::weak_ptr<cyxwiz::TrainingPlotPanel>,std::function<void(bool)>) {
        auto built=cyxwiz::BuildSequenceBatcherFromArrowDataset(registry.GetArrowDataset(actual.dataset_name),actual,batch,
            registry.GetArrowDataset(actual.dataset_roles.dev.dataset_name));
        if(!built.success()) throw std::runtime_error(built.error_message);
        Check(built.batcher->GetNumSamples()==2,"two training windows reach the batcher");
        built.batcher->SetPhase(cyxwiz::BatcherPhase::Val);built.batcher->Reset();
        Check(built.batcher->GetNumSamples()==1,"one supplied validation window is preserved");
        auto payload=built.batcher->GetNextBatch();
        const auto* target=static_cast<const cyxwiz::Tensor&>(payload.labels).Data<int64_t>();
        Check(target[0]==125 && target[1]==3 && target[2]==-100,"generated targets use the validation token IDs and EOS");
        prepared.store(true);return true;
    };
    auto result=gui::StartGraphTrainingFromCompiledConfig(nodes,{},config,registry,{},[](bool){},dispatch);
    Check(result.started,"label-free causal role should queue: "+result.error_message);
    Check(WaitFor([&]{return prepared.load();},std::chrono::seconds(10)),"causal role must pass BOTH launcher preflights and construct its batcher");
    Check(WaitFor([]{return !HasActiveTaskNamed("Prepare graph training");},std::chrono::seconds(5)),"causal preparation completes");
    // A sequence-specific preflight must still reject missing token columns.
    registry.UnregisterTabularDataset(dev);
    Check(registry.RegisterArrowTable(MakeRoleTable("label"),dev)!=nullptr,"register invalid Dev");
    prepared.store(false);
    result=gui::StartGraphTrainingFromCompiledConfig(nodes,{},config,registry,{},[](bool){},dispatch);
    Check(!result.started && !prepared.load(),"missing Dev tokens must block before dispatch");
    Check(result.error_message.find("token_ids")!=std::string::npos,"sequence error must name missing tokens");
    registry.UnregisterTabularDataset(train);registry.UnregisterTabularDataset(dev);
}

void CheckLaunchReadinessAtCompile(cyxwiz::DataRegistry& registry) {
    // Compile must report what Train would reject, before a run starts.
    auto documents=arrow::Table::Make(arrow::schema({arrow::field("document_id",arrow::utf8()),
        arrow::field("text",arrow::utf8()),arrow::field("split",arrow::utf8())}),
        {FinishStringArray({"A","B","C"}),FinishStringArray({"ab","cd","xy"}),
         FinishStringArray({"train","train","train"})});
    cyxwiz::TextTokenizerOperator tokenizer;std::string error;
    Check(tokenizer.Configure({{"text_col","text"},{"document_id_col","document_id"},
        {"split_col","split"},{"output_mode","causal_windows"},{"tokenizer_type","3"},{"lowercase","false"},
        {"max_length","3"},{"max_vocab_size","260"}},error),error);
    auto windows=*tokenizer.Apply(documents);
    const std::string train="readiness_train",dev="readiness_dev";
    Check(registry.RegisterArrowTable(windows->Slice(0,2),train)!=nullptr,"register readiness Train");
    Check(registry.RegisterArrowTable(windows->Slice(2,1),dev)!=nullptr,"register readiness Dev");
    auto config=MakeRoleConfig(train,"");config.dataset_roles.test={};
    config.dataset_roles.train.source_node_id=20;
    config.dataset_roles.dev.dataset_name=dev;config.dataset_roles.dev.source_node_id=21;
    config.has_data_split=true;
    config.sequence_batch.enabled=true;config.sequence_batch.create_causal_lm_targets=true;
    config.sequence_batch.token_column="token_ids";config.sequence_batch.sentence_id_column="document_id";
    config.layers.emplace_back();
    std::vector<gui::MLNode> nodes={MakeRoleDataInputNode(20,"Schedule",train),MakeRoleDataInputNode(21,"Validation",dev)};
    cyxwiz::RequestedRouteTrainingReadiness qualified;
    qualified.route_available=true;qualified.authorized=true;
    const auto count=[](const std::vector<cyxwiz::ValidationIssue>& issues,cyxwiz::IssueLevel level,const std::string& text){
        return std::count_if(issues.begin(),issues.end(),[&](const auto& i){
            return i.level==level && i.message.find(text)!=std::string::npos;});
    };

    auto issues=gui::CheckGraphLaunchReadiness(nodes,config,registry,&qualified);
    Check(issues.empty(),"matching columns, a qualified route and no row limit report nothing");

    // The Berean case: the training windows name their ID column differently.
    registry.UnregisterTabularDataset(train);
    auto renamed=*windows->Slice(0,2)->RenameColumns([&]{
        auto names=windows->ColumnNames();
        for(auto& name:names) if(name=="document_id") name="schedule_document_id";
        return names;}());
    Check(registry.RegisterArrowTable(renamed,train)!=nullptr,"register renamed Train");
    issues=gui::CheckGraphLaunchReadiness(nodes,config,registry,&qualified);
    Check(count(issues,cyxwiz::IssueLevel::Error,"sentence id column 'document_id'")==1 &&
          issues.front().node_id==20 && issues.front().message.rfind("Training data:",0)==0,
          "Compile names the training input missing the sentence id column");
    bool device_only = true;
    auto missing_evidence = qualified;
    missing_evidence.authorized = false;
    issues=gui::CheckGraphLaunchReadiness(nodes,config,registry,&missing_evidence,&device_only);
    Check(!device_only && count(issues,cyxwiz::IssueLevel::Error,"")==2,
          "a device check cannot retire a simultaneous column error");
    registry.UnregisterTabularDataset(train);
    Check(registry.RegisterArrowTable(windows->Slice(0,2),train)!=nullptr,"re-register Train");

    // Device route not qualified: error when fallback cannot help, warning otherwise.
    cyxwiz::RequestedRouteTrainingReadiness unqualified;
    unqualified.route_available=true;unqualified.authorized=false;unqualified.route_name="GTX 1050 Ti";
    unqualified.message="No isolated route qualification snapshot is installed";
    config.strict_execution=true;
    issues=gui::CheckGraphLaunchReadiness(nodes,config,registry,&unqualified,&device_only);
    Check(device_only,"only the selected device blocks a strict run");
    Check(count(issues,cyxwiz::IssueLevel::Error,"choose Verify for this device")==1 &&
          count(issues,cyxwiz::IssueLevel::Error,"No isolated route qualification")==1,
          "an unqualified device with fallback forbidden is a Compile error with the action");
    config.strict_execution=false;unqualified.cpu_recovery_qualified=true;
    issues=gui::CheckGraphLaunchReadiness(nodes,config,registry,&unqualified,&device_only);
    Check(!device_only,"a permitted recovery warning cannot be mistaken for a refusal");
    Check(count(issues,cyxwiz::IssueLevel::Warning,"fall back to ArrayFire CPU")==1 &&
          count(issues,cyxwiz::IssueLevel::Error,"")==0,"a qualified CPU fallback is a warning");
    // The saved device is gone: choosing it again is the fix, not Verify.
    cyxwiz::RequestedRouteTrainingReadiness unresolved=unqualified;
    unresolved.route_unresolved=true;unresolved.route_name.clear();
    unresolved.message="The device chosen in Preferences > Devices (arrayfire_opencl device 1) is not among this "
                       "machine's devices (unplugged, or its driver changed). Open Preferences > Devices and choose "
                       "the device again.";
    issues=gui::CheckGraphLaunchReadiness(nodes,config,registry,&unresolved);
    Check(issues.size()==1 && count(issues,cyxwiz::IssueLevel::Warning,"choose the device again")==1 &&
          count(issues,cyxwiz::IssueLevel::Warning,"falls back to ArrayFire CPU")==1 &&
          issues.front().message.find("choose Verify")==std::string::npos,
          "a saved device that is gone is a warning that says to choose it again");
    config.strict_execution=true;
    issues=gui::CheckGraphLaunchReadiness(nodes,config,registry,&unresolved);
    Check(count(issues,cyxwiz::IssueLevel::Error,"training cannot start")==1,
          "under Strict it is an error");
    config.strict_execution=false;
    // Qualified device, fallback allowed, CPU recovery unverified: an Info note.
    cyxwiz::RequestedRouteTrainingReadiness no_recovery=qualified;
    no_recovery.type=cyxwiz::DeviceType::OPENCL;no_recovery.route_name="Iris Xe";
    no_recovery.cpu_recovery_qualified=false;
    issues=gui::CheckGraphLaunchReadiness(nodes,config,registry,&no_recovery);
    Check(count(issues,cyxwiz::IssueLevel::Info,"CPU recovery is not verified")==1 &&
          count(issues,cyxwiz::IssueLevel::Info,"choose Verify for the CPU")==1 &&
          count(issues,cyxwiz::IssueLevel::Error,"")==0 && count(issues,cyxwiz::IssueLevel::Warning,"")==0,
          "an unverified CPU recovery route is reported as information, not an error");
    no_recovery.cpu_recovery_qualified=true;
    Check(gui::CheckGraphLaunchReadiness(nodes,config,registry,&no_recovery).empty(),
          "a verified CPU recovery route reports nothing");
    no_recovery.cpu_recovery_qualified=false;config.strict_execution=true;
    Check(gui::CheckGraphLaunchReadiness(nodes,config,registry,&no_recovery).empty(),
          "strict runs never fall back, so recovery is not mentioned");
    config.strict_execution=false;
    auto data_only=config;data_only.layers.clear();
    Check(gui::CheckGraphLaunchReadiness(nodes,data_only,registry,&unqualified).empty(),
          "graphs without a model are not judged on the training device");

    // A row limit the training path does not apply.
    nodes[0].parameters["max_rows"]="1";
    issues=gui::CheckGraphLaunchReadiness(nodes,config,registry,&qualified);
    Check(count(issues,cyxwiz::IssueLevel::Warning,"max_rows=1 is not applied by training")==1,
          "a max_rows limit smaller than the loaded data is reported");
    nodes[0].parameters["max_rows"]="5";
    Check(gui::CheckGraphLaunchReadiness(nodes,config,registry,&qualified).empty(),
          "a limit the loaded data already satisfies is not reported");
    registry.UnregisterTabularDataset(train);registry.UnregisterTabularDataset(dev);
    std::cout << "Launch readiness at Compile passed\n";
}

// Missing values training would refuse are counted by the launch task, off
// the UI thread: the call returns queued, the task hands the inputs to
// `on_missing_values` on the main thread, and nothing is prepared or
// dispatched (the canvas callback is not told the run ended).
void CheckMissingValuesFoundByTheLaunchTask(cyxwiz::DataRegistry& registry) {
    const std::string train = "gui_missing_values_train";
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto table = arrow::Table::Make(
        arrow::schema({arrow::field("sample_id", arrow::int64()), arrow::field("sensor_a", arrow::float64()),
                       arrow::field("sensor_b", arrow::float64()), arrow::field("label", arrow::int64())}),
        {FinishInt64Array({100, 200, 300}), FinishDoubleArray({1.0, nan, 3.0}), FinishDoubleArray({10.0, 20.0, 30.0}),
         FinishInt64Array({0, 1, 0})},
        3);
    registry.UnregisterTabularDataset(train);
    Check(registry.RegisterArrowTable(table, train) != nullptr, "register the table with a NaN");
    auto config = MakeRoleConfig(train, "");
    config.dataset_roles.test = {};
    const std::vector<gui::MLNode> nodes = {MakeRoleDataInputNode(10, "Patients", train)};

    std::atomic<bool> dispatched{false}, ended{false};
    bool reported = false;
    std::vector<gui::MissingValuesBlock> blocks;
    const auto main_thread = std::this_thread::get_id();
    bool on_main_thread = false;
    auto result = gui::StartGraphTrainingFromCompiledConfig(
        nodes, {}, std::move(config), registry, {}, [&](bool active) { if (!active) ended.store(true); },
        [&](cyxwiz::TrainingConfiguration, int, int,
            std::weak_ptr<cyxwiz::TrainingPlotPanel>, std::function<void(bool)>) {
            dispatched.store(true);
            return true;
        },
        std::nullopt, {}, {}, {},
        [&](std::vector<gui::MissingValuesBlock> found) {
            reported = true;
            on_main_thread = std::this_thread::get_id() == main_thread;
            blocks = std::move(found);
        });
    Check(result.started && result.status_title == "Training launch queued",
          "the call returns queued; the count is the launch task's: " + result.status_title + " " +
              result.error_message);
    Check(WaitFor([&] { return reported; }, std::chrono::seconds(5)), "the launch task reports the missing values");
    Check(on_main_thread, "the report is handed over on the main thread");
    Check(blocks.size() == 1 && blocks[0].role == "Train" && !blocks[0].supplied && blocks[0].source_node_id == 10 &&
              blocks[0].dataset_name == train && blocks[0].total_rows == 3,
          "one Train input, from its Data Input");
    Check(blocks[0].columns.size() == 1 && blocks[0].columns[0].name == "sensor_a" && blocks[0].columns[0].rows == 1 &&
              blocks[0].columns[0].nan_rows == 1 && !blocks[0].columns[0].label,
          "sensor_a has one NaN");
    Check(WaitFor([] { return !HasActiveTaskNamed("Prepare graph training"); }, std::chrono::seconds(2)),
          "the launch task ends");
    // Its completion callback, delivered on the main thread, would be the one
    // to tell the canvas: give it the time to arrive.
    WaitFor([&] { return ended.load(); }, std::chrono::milliseconds(500));
    Check(!dispatched.load() && !ended.load(), "nothing is dispatched, and the canvas is not told a run ended");
    const auto last_launch_state = [] {
        for (const auto& task : cyxwiz::AsyncTaskManager::Instance().GetFinishedTasks(10))
            if (task.name == "Prepare graph training") return task.state;
        return cyxwiz::TaskState::Pending;
    };
    Check(last_launch_state() == cyxwiz::TaskState::Completed,
          "the launch task completes (not failed): training did not start");

    // Without a receiver for the report the task fails, so its completion
    // releases the canvas (which it held for the check).
    std::atomic<bool> released{false};
    auto bare_config = MakeRoleConfig(train, "");
    bare_config.dataset_roles.test = {};
    auto bare = gui::StartGraphTrainingFromCompiledConfig(
        nodes, {}, std::move(bare_config), registry, {}, [&](bool active) { if (!active) released.store(true); },
        [&](cyxwiz::TrainingConfiguration, int, int,
            std::weak_ptr<cyxwiz::TrainingPlotPanel>, std::function<void(bool)>) {
            dispatched.store(true);
            return true;
        });
    Check(bare.started, "queued without a report receiver: " + bare.error_message);
    Check(WaitFor([&] { return released.load(); }, std::chrono::seconds(5)),
          "without a report receiver the canvas is released");
    Check(!dispatched.load() && last_launch_state() == cyxwiz::TaskState::Failed,
          "without a report receiver nothing is dispatched and the task fails");
    registry.UnregisterTabularDataset(train);
    std::cout << "Missing values found by the launch task passed\n";
}

} // namespace

int main() {
    const auto project_root =
        std::filesystem::temp_directory_path() / "cyxwiz_project_cache_root";
    const auto project_cache =
        gui::GraphMaterializationCacheConfig(project_root);
    Check(project_cache.cache_root == project_root.lexically_normal(),
          "graph materialization cache should use the active project root");
    Check(cyxwiz::MaterializationCacheEntryDirectory(project_cache, "key") ==
              project_root / "cache" / "materialized" / "key",
          "active-project cache entries should live under cache/materialized");
    // No project open: the user's no-project folder, never the working folder
    // (TOFIX237 moved it there; this check still expected .cyxwiz).
    const auto standalone_cache = gui::GraphMaterializationCacheConfig();
    Check(standalone_cache.cache_root == cyxwiz::NoProjectRunDir("prepared"),
          "with no project open the graph cache is the user's no-project prepared folder");

    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.UnregisterTabularDataset(kDatasetName);
    registry.UnregisterTabularDataset(kRoleTrainDataset);
    registry.UnregisterTabularDataset(kRoleMissingLabelDataset);
    registry.UnregisterTabularDataset(kRoleMismatchedFeatureDataset);
    registry.UnregisterTabularDataset(kRoleOverlappingIdDataset);
    Check(registry.RegisterArrowTable(MakeSequenceTable(), kDatasetName) !=
              nullptr,
          "sequence preflight dataset should register");
    Check(registry.RegisterArrowTable(MakeRoleTable("label"), kRoleTrainDataset) !=
              nullptr,
          "role schema training dataset should register");
    Check(registry.RegisterArrowTable(MakeRoleTable("target"),
                                      kRoleMissingLabelDataset) != nullptr,
          "missing-label role dataset should register");
    Check(registry.RegisterArrowTable(
              MakeRoleTable("label", true),
              kRoleMismatchedFeatureDataset) != nullptr,
          "mismatched-feature role dataset should register");
    Check(registry.RegisterArrowTable(
              MakeRoleTableWithSampleIds({400, 200, 500}),
              kRoleOverlappingIdDataset) != nullptr,
          "overlapping-id external role dataset should register");


    const std::vector<gui::MLNode> nodes = {MakeDataInputNode()};
    const std::vector<gui::NodeLink> links;

    std::atomic<bool> dispatch_called{false};
    auto valid_config = MakeSequenceConfig();
    auto valid_result = gui::StartGraphTrainingFromCompiledConfig(
        nodes,
        links,
        std::move(valid_config),
        registry,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
        [](bool) {},
        [&](cyxwiz::TrainingConfiguration,
            int,
            int,
            std::weak_ptr<cyxwiz::TrainingPlotPanel>,
            std::function<void(bool)>) {
            dispatch_called.store(true);
            return true;
        });
    Check(valid_result.started, valid_result.error_message);
    Check(WaitFor([&] { return dispatch_called.load(); },
                  std::chrono::seconds(5)),
          "valid sequence preflight should call dispatch");
    Check(WaitFor(
              [] { return !HasActiveTaskNamed("Prepare graph training"); },
              std::chrono::seconds(2)),
          "valid sequence preparation should reach a terminal state");

    {
        const std::vector<gui::MLNode> role_nodes = {
            MakeRoleDataInputNode(10, "Training Data", kRoleTrainDataset),
            MakeRoleDataInputNode(11, "External Test Data",
                                  kRoleMissingLabelDataset, "test"),
        };
        bool role_dispatch_called = false;
        auto role_result = gui::StartGraphTrainingFromCompiledConfig(
            role_nodes,
            links,
            MakeRoleConfig(kRoleTrainDataset, kRoleMissingLabelDataset),
            registry,
            std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
            [](bool) {},
            [&](cyxwiz::TrainingConfiguration,
                int,
                int,
                std::weak_ptr<cyxwiz::TrainingPlotPanel>,
                std::function<void(bool)>) {
                role_dispatch_called = true;
                return true;
            });
        Check(!role_result.started,
              "missing external role label should block synchronously");
        Check(!role_dispatch_called,
              "missing external role label should not call dispatch");
        Check(role_result.status_title == "Test dataset label unavailable",
              "missing external role label should name Test role: " +
                  role_result.status_title);
        Check(role_result.error_message.find(kRoleMissingLabelDataset) !=
                  std::string::npos,
              "missing external role label should name dataset: " +
                  role_result.error_message);
        Check(role_result.error_message.find("label") != std::string::npos,
              "missing external role label should name label column: " +
                  role_result.error_message);
    }

    {
        const std::vector<gui::MLNode> role_nodes = {
            MakeRoleDataInputNode(10, "Training Data", kRoleTrainDataset),
            MakeRoleDataInputNode(11, "External Test Data",
                                  kRoleMismatchedFeatureDataset, "test"),
        };
        bool role_dispatch_called = false;
        auto role_result = gui::StartGraphTrainingFromCompiledConfig(
            role_nodes,
            links,
            MakeRoleConfig(kRoleTrainDataset, kRoleMismatchedFeatureDataset),
            registry,
            std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
            [](bool) {},
            [&](cyxwiz::TrainingConfiguration,
                int,
                int,
                std::weak_ptr<cyxwiz::TrainingPlotPanel>,
                std::function<void(bool)>) {
                role_dispatch_called = true;
                return true;
            });
        Check(!role_result.started,
              "mismatched external role feature should block synchronously");
        Check(!role_dispatch_called,
              "mismatched external role feature should not call dispatch");
        Check(role_result.status_title == "Test dataset schema mismatch",
              "mismatched external role feature should name schema mismatch: " +
                  role_result.status_title);
        Check(role_result.error_message.find("sensor_b") != std::string::npos,
              "mismatched external role feature should name column: " +
                  role_result.error_message);
        Check(role_result.error_message.find(kRoleMismatchedFeatureDataset) !=
                  std::string::npos,
              "mismatched external role feature should name dataset: " +
                  role_result.error_message);
    }
    {
        const std::vector<gui::MLNode> role_nodes = {
            MakeRoleDataInputNode(10, "Training Data", kRoleTrainDataset),
            MakeRoleDataInputNode(11, "External Test Data",
                                  kRoleOverlappingIdDataset, "test"),
        };
        bool role_dispatch_called = false;
        auto role_result = gui::StartGraphTrainingFromCompiledConfig(
            role_nodes,
            links,
            MakeRoleConfig(kRoleTrainDataset, kRoleOverlappingIdDataset),
            registry,
            std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
            [](bool) {},
            [&](cyxwiz::TrainingConfiguration,
                int,
                int,
                std::weak_ptr<cyxwiz::TrainingPlotPanel>,
                std::function<void(bool)>) {
                role_dispatch_called = true;
                return true;
            });
        Check(!role_result.started,
              "overlapping external role id should block synchronously");
        Check(!role_dispatch_called,
              "overlapping external role id should not call dispatch");
        Check(role_result.status_title == "Test dataset leakage detected",
              "overlapping external role id should name leakage: " +
                  role_result.status_title);
        Check(role_result.error_message.find("sample_id") != std::string::npos,
              "overlapping external role id should name id column: " +
                  role_result.error_message);
        Check(role_result.error_message.find("200") != std::string::npos,
              "overlapping external role id should name overlapping value: " +
                  role_result.error_message);
        Check(role_result.error_message.find(kRoleOverlappingIdDataset) !=
                  std::string::npos,
              "overlapping external role id should name dataset: " +
                  role_result.error_message);
    }
    std::atomic<bool> missing_dispatch_called{false};
    std::atomic<bool> missing_preparation_failed{false};
    auto missing_config = MakeSequenceConfig();
    missing_config.sequence_batch.tag_column = "missing_ner_tags";
    auto missing_result = gui::StartGraphTrainingFromCompiledConfig(
        nodes,
        links,
        std::move(missing_config),
        registry,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
        [&](bool preparing) {
            if (!preparing) {
                missing_preparation_failed.store(true);
            }
        },
        [&](cyxwiz::TrainingConfiguration,
            int,
            int,
            std::weak_ptr<cyxwiz::TrainingPlotPanel>,
            std::function<void(bool)>) {
            missing_dispatch_called.store(true);
            return true;
        });
    Check(missing_result.started, missing_result.error_message);
    Check(WaitFor([&] { return missing_preparation_failed.load(); },
                  std::chrono::seconds(5)),
          "missing sequence column should fail async preparation");
    Check(!missing_dispatch_called.load(),
          "missing sequence column should not call dispatch");

    const std::string missing_error = LatestFailedTaskError();
    Check(missing_error.find("tag column 'missing_ner_tags'") !=
              std::string::npos,
          "missing sequence column error should name the missing tag column: " +
              missing_error);
    Check(missing_error.find(kDatasetName) != std::string::npos,
          "missing sequence column error should name the dataset: " +
              missing_error);
    Check(missing_result.status_title == "Training launch queued",
          "missing sequence column should initially expose queued status: " +
              missing_result.status_title);

    registry.UnregisterTabularDataset(kDatasetName);
    registry.UnregisterTabularDataset(kRoleTrainDataset);
    registry.UnregisterTabularDataset(kRoleMissingLabelDataset);
    registry.UnregisterTabularDataset(kRoleMismatchedFeatureDataset);
    registry.UnregisterTabularDataset(kRoleOverlappingIdDataset);
    CheckLaunchInputs();
    CheckOverlapScans(registry);
    CheckCausalExternalRoleLaunch(registry);
    CheckLaunchReadinessAtCompile(registry);
    CheckMissingValuesFoundByTheLaunchTask(registry);
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    std::cout << "Graph training sequence preflight test passed\n";
    return 0;
}
