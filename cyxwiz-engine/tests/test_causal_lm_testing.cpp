#include "core/test_manager.h"
#include <chrono>
#include <thread>
#include "core/test_executor.h"
#include "core/arrow_dataset.h"
#include "core/sequence_arrow_batcher.h"
#include "core/executable_model.h"
#include "core/training_checkpoint.h"
#include "core/node_executors/text_tokenizer_operator.h"
#include <filesystem>
#include <map>
#include "core/model_builder.h"
#include "core/execution_device_context.h"
#include "core/preference_step.h"
#include "core/test_results_presentation.h"
#include <arrow/api.h>
#include <nlohmann/json.hpp>
#include <fstream>
#include <cmath>
#include <limits>
#include <iostream>
#include <stdexcept>

void Check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
class FixedTokenLogits : public cyxwiz::Module {
public:
    explicit FixedTokenLogits(std::vector<float> row) : row_(std::move(row)) {}
    cyxwiz::Tensor Forward(const cyxwiz::Tensor& input) override {
        std::vector<float> data;
        for (size_t i=0;i<input.NumElements();++i) data.insert(data.end(),row_.begin(),row_.end());
        return cyxwiz::Tensor({input.Shape()[0],input.Shape()[1],row_.size()},data.data(),cyxwiz::DataType::Float32);
    }
    cyxwiz::Tensor Backward(const cyxwiz::Tensor&) override { throw std::runtime_error("Evaluation must not backpropagate"); }
    std::string GetName() const override { return "FixedTokenLogits"; }
private:
    std::vector<float> row_;
};

// Run Test on supervised windows (TOFIX143): only answer targets are scored.
// Byte BPE ids are byte + 4 and EOS is 3, so prompt "ab" + answer "cd" gives
// ids 101 102 | 103 104 3 and answer targets 103 104 3; "" + "x" gives target 3.
void CheckSupervisedRunTest() {
    arrow::StringBuilder fit_ids, fit_splits, fit_texts;
    Check(fit_ids.Append("fit").ok() && fit_splits.Append("train").ok() && fit_texts.Append("abcdx").ok(), "fit rows");
    std::shared_ptr<arrow::Array> a, b, c;
    Check(fit_ids.Finish(&a).ok() && fit_splits.Finish(&b).ok() && fit_texts.Finish(&c).ok(), "fit finish");
    const auto vocab = std::filesystem::temp_directory_path() / "cyxwiz_supervised_runtest_vocab.txt";
    std::filesystem::remove(vocab);
    std::map<std::string, std::string> params = {{"text_col", "text"}, {"document_id_col", "document_id"},
        {"split_col", "split"}, {"output_mode", "causal_windows"}, {"tokenizer_type", "3"}, {"lowercase", "false"},
        {"max_length", "8"}, {"min_word_freq", "1"}, {"max_vocab_size", "260"}, {"vocab_file", vocab.string()},
        {"vocab_build_if_missing", "true"}};
    std::string error;
    {
        cyxwiz::TextTokenizerOperator fit;
        Check(fit.Configure(params, error), "fit configure");
        Check(fit.Apply(arrow::Table::Make(arrow::schema({arrow::field("document_id", arrow::utf8()),
            arrow::field("split", arrow::utf8()), arrow::field("text", arrow::utf8())}), {a, b, c})).ok(), "fit vocabulary");
    }
    arrow::StringBuilder ids, splits, prompts, answers;
    for (auto v : {"S1", "S2"}) Check(ids.Append(v).ok(), "ids");
    for (int i = 0; i < 2; ++i) Check(splits.Append("train").ok(), "splits");
    Check(prompts.Append("ab").ok() && prompts.Append("").ok() && answers.Append("cd").ok() && answers.Append("x").ok(), "rows");
    std::shared_ptr<arrow::Array> i_ids, i_splits, i_prompts, i_answers;
    Check(ids.Finish(&i_ids).ok() && splits.Finish(&i_splits).ok() && prompts.Finish(&i_prompts).ok() &&
          answers.Finish(&i_answers).ok(), "finish rows");
    params["vocab_build_if_missing"] = "false"; params["text_col"] = "prompt"; params["target_text_col"] = "response";
    cyxwiz::TextTokenizerOperator op;
    Check(op.Configure(params, error), "supervised configure");
    auto windows = op.Apply(arrow::Table::Make(arrow::schema({arrow::field("document_id", arrow::utf8()),
        arrow::field("split", arrow::utf8()), arrow::field("prompt", arrow::utf8()), arrow::field("response", arrow::utf8())}),
        {i_ids, i_splits, i_prompts, i_answers}));
    Check(windows.ok(), "supervised windows");
    std::filesystem::remove(vocab);
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(*windows, "supervised_runtest");

    cyxwiz::TrainingConfiguration config;
    config.sequence_batch.enabled = true; config.sequence_batch.create_causal_lm_targets = true;
    config.sequence_batch.token_column = "token_ids";
    config.sequence_batch.max_sequence_length = 8; config.shuffle = false; config.drop_last = false; config.has_data_split = false;
    config.sequence_batch.sentence_id_column = "document_id";
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.loss_params["ignore_index"] = "-100"; config.loss_params["reduction"] = "mean";
    auto built = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, config, 2);
    Check(built.success(), "supervised batcher");
    cyxwiz::ApplySequenceBatcherBuildResultToTrainingConfig(built, config);
    std::vector<float> row(built.id_to_label.size());
    for (size_t i = 0; i < row.size(); ++i) row[i] = 0.25f * static_cast<float>(i % 9);
    double z = 0.0;
    for (float v : row) z += std::exp(static_cast<double>(v));
    double expected = 0.0;
    for (int target : {103, 104, 3, 3}) expected += std::log(z) - row[static_cast<size_t>(target)];
    expected /= 4.0;
    auto model = std::make_shared<cyxwiz::SequentialModel>();
    model->Add<FixedTokenLogits>(row);
    cyxwiz::TestExecutor run(config, dataset, "", cyxwiz::TestDatasetScope::EntireProvidedDataset);
    run.SetModel(model); run.Test(2);
    const auto m = run.GetMetrics();
    Check(m.is_complete && m.total_samples == 2, "supervised Run Test completes");
    Check(m.total_target_values == 4, "Run Test scores only the 4 answer targets (an unmasked window would score 5)");
    Check(std::abs(m.test_loss - expected) < 1e-4, "Run Test loss is the answer-only cross-entropy");
}

// Run Test on a Preference Loss (DPO) graph: the pair loss, margin and reward
// accuracy against the run's reference model, as the run's validation scores
// it, not cross-entropy on the chosen window. With the reference saved from
// the tested model every margin is 0: the loss is ln 2 and no pair is preferred.
void CheckPreferenceRunTest() {
    arrow::StringBuilder fit_ids, fit_splits, fit_texts;
    Check(fit_ids.Append("fit").ok() && fit_splits.Append("train").ok() && fit_texts.Append("abcdxyz").ok(), "fit rows");
    std::shared_ptr<arrow::Array> a, b, c;
    Check(fit_ids.Finish(&a).ok() && fit_splits.Finish(&b).ok() && fit_texts.Finish(&c).ok(), "fit finish");
    const auto vocab = std::filesystem::temp_directory_path() / "cyxwiz_preference_runtest_vocab.txt";
    std::filesystem::remove(vocab);
    std::map<std::string, std::string> params = {{"text_col", "text"}, {"document_id_col", "document_id"},
        {"split_col", "split"}, {"output_mode", "causal_windows"}, {"tokenizer_type", "3"}, {"lowercase", "false"},
        {"max_length", "8"}, {"min_word_freq", "1"}, {"max_vocab_size", "260"}, {"vocab_file", vocab.string()},
        {"vocab_build_if_missing", "true"}};
    std::string error;
    {
        cyxwiz::TextTokenizerOperator fit;
        Check(fit.Configure(params, error), "fit configure");
        Check(fit.Apply(arrow::Table::Make(arrow::schema({arrow::field("document_id", arrow::utf8()),
            arrow::field("split", arrow::utf8()), arrow::field("text", arrow::utf8())}), {a, b, c})).ok(), "fit vocabulary");
    }
    arrow::StringBuilder ids, splits, prompts, chosen, rejected;
    for (auto v : {"P1", "P2", "P3"}) Check(ids.Append(v).ok() && splits.Append("train").ok(), "ids");
    for (auto v : {"ab", "c", "x"}) Check(prompts.Append(v).ok(), "prompts");
    for (auto v : {"cd", "d", "y"}) Check(chosen.Append(v).ok(), "chosen");
    for (auto v : {"z", "xy", "a"}) Check(rejected.Append(v).ok(), "rejected");
    std::shared_ptr<arrow::Array> i_ids, i_splits, i_prompts, i_chosen, i_rejected;
    Check(ids.Finish(&i_ids).ok() && splits.Finish(&i_splits).ok() && prompts.Finish(&i_prompts).ok() &&
          chosen.Finish(&i_chosen).ok() && rejected.Finish(&i_rejected).ok(), "finish rows");
    params["vocab_build_if_missing"] = "false"; params["text_col"] = "prompt";
    params["target_text_col"] = "chosen"; params["rejected_text_col"] = "rejected";
    cyxwiz::TextTokenizerOperator op;
    Check(op.Configure(params, error), "pair configure");
    auto windows = op.Apply(arrow::Table::Make(arrow::schema({arrow::field("document_id", arrow::utf8()),
        arrow::field("split", arrow::utf8()), arrow::field("prompt", arrow::utf8()),
        arrow::field("chosen", arrow::utf8()), arrow::field("rejected", arrow::utf8())}),
        {i_ids, i_splits, i_prompts, i_chosen, i_rejected}));
    Check(windows.ok(), "pair windows");
    std::filesystem::remove(vocab);
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(*windows, "preference_runtest");

    cyxwiz::TrainingConfiguration config;
    config.sequence_batch.enabled = true; config.sequence_batch.create_causal_lm_targets = true;
    config.sequence_batch.token_column = "token_ids";
    config.sequence_batch.max_sequence_length = 8; config.shuffle = false; config.drop_last = false; config.has_data_split = false;
    config.sequence_batch.sentence_id_column = "document_id";
    config.loss_type = gui::NodeType::PreferencePairLoss;
    config.loss_params["ignore_index"] = "-100"; config.loss_params["reduction"] = "mean";
    config.loss_params["beta"] = "0.5";
    config.optimizer_type = gui::NodeType::SGD;
    auto built = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, config, 2);
    Check(built.success(), "pair batcher");
    cyxwiz::ApplySequenceBatcherBuildResultToTrainingConfig(built, config);
    config.input_size = 8; config.output_size = built.id_to_label.size();
    cyxwiz::CompiledLayer embedding;
    embedding.type = gui::NodeType::Embedding;
    embedding.parameters["num_embeddings"] = std::to_string(config.output_size);
    embedding.parameters["embedding_dim"] = "6";
    cyxwiz::CompiledLayer head;
    head.type = gui::NodeType::TimeDistributed;
    head.units = static_cast<int>(config.output_size);
    head.parameters["units"] = std::to_string(config.output_size);
    config.layers = {embedding, head};
    auto policy_built = cyxwiz::BuildExecutableFromConfig(config);
    Check(policy_built.ok() && policy_built.optimizer, "policy build");
    std::shared_ptr<cyxwiz::IExecutableModel> policy(std::move(policy_built.model));

    // No reference: refused with the run's message
    {
        cyxwiz::TestExecutor run(config, dataset, "", cyxwiz::TestDatasetScope::EntireProvidedDataset);
        run.SetModel(policy);
        std::string thrown;
        try { run.Test(2); } catch (const std::exception& e) { thrown = e.what(); }
        Check(thrown.find("Preference tuning needs a reference model") != std::string::npos && !run.IsTesting() &&
              !run.GetMetrics().is_complete, "a preference Run Test without a reference is refused");
    }

    const auto folder = std::filesystem::temp_directory_path() / "cyxwiz_preference_runtest_reference";
    std::filesystem::remove_all(folder);
    cyxwiz::TrainingCheckpointState state;
    state.identity.run_id = "preference-runtest";
    state.tokenizer = cyxwiz::CheckpointTokenizerFromConfig(config);  // the run's vocabulary, as a run keeps it
    Check(cyxwiz::SaveTrainingCheckpoint(folder, cyxwiz::CheckpointKind::Best, *policy, *policy_built.optimizer, state,
                                         error), ("save the reference: " + error).c_str());
    // Run Test can recover a reference from the completed run even when
    // the graph has no reference field. Reject edits to the objective.
    {
        auto trained = config;
        auto reference = cyxwiz::OpenCheckpoint(folder, error);
        Check(reference.has_value(), "open the frozen reference");
        const cyxwiz::PreferenceReferenceIdentity identity{folder.string(), reference->ModelPayloadDigest()};
        Check(!identity.digest.empty(), "the saved reference has a payload digest");
        identity.AttachForTesting(trained);
        auto current = config;
        current.loss_params["beta"] = "0.50";
        cyxwiz::TestExecutor run(current, dataset, "", cyxwiz::TestDatasetScope::EntireProvidedDataset);
        run.SetModel(policy);
        run.SetTrainedRun({trained, nullptr});
        run.Test(2);
        const auto m = run.GetMetrics();
        Check(m.is_complete && m.preference_pairs == 3 && std::abs(m.test_loss - std::log(2.0f)) < 1e-5,
              "Run Test restores the reference and accepts equivalent beta");
        const auto refuse = [&](const char* reason) {
            cyxwiz::TestExecutor edited(current, dataset, "", cyxwiz::TestDatasetScope::EntireProvidedDataset);
            edited.SetModel(policy);
            edited.SetTrainedRun({trained, nullptr});
            std::string message;
            try { edited.Test(2); } catch (const std::exception& e) { message = e.what(); }
            Check(message.find(reason) != std::string::npos && !edited.IsTesting() &&
                  !edited.GetMetrics().is_complete, reason);
        };
        current.loss_params["beta"] = "0.25";
        refuse("preference loss beta changed");
        current.loss_type = gui::NodeType::CrossEntropyLoss;
        refuse("loss changed");
        Check(!cyxwiz::TrainedGraphChange(current, trained).empty(), "single-response to DPO also refused");
    }
    // Each source of the reference: the loss's Reference checkpoint, and the
    // Data Loader's Initialize from checkpoint
    for (int source = 0; source < 2; ++source) {
        auto with_reference = config;
        if (source == 0) with_reference.loss_params["reference_checkpoint"] = folder.string();
        else with_reference.initialize_from_checkpoint = folder.string();
        cyxwiz::TestExecutor run(with_reference, dataset, "", cyxwiz::TestDatasetScope::EntireProvidedDataset);
        run.SetModel(policy);
        run.Test(2);
        const auto m = run.GetMetrics();
        Check(m.is_complete && m.causal_lm_mode && m.preference_mode, "preference Run Test completes");
        Check(m.total_samples == 3 && m.preference_pairs == 3, "every pair is tested");
        Check(std::abs(m.test_loss - std::log(2.0f)) < 1e-5, "the Run Test loss is the pair loss (ln 2 at margin 0)");
        Check(std::abs(m.test_margin) < 1e-5 && m.test_reward_accuracy == 0.0f, "margin 0, no pair preferred");
        const auto view = cyxwiz::test_report::BuildView(m, nullptr);
        Check(view.tiles.size() == 2 && view.tiles[0].label == "Margin" && view.tiles[1].label == "Reward accuracy" &&
              !view.tiles[0].help.empty() && view.chips.front().text.rfind("pair loss", 0) == 0,
              "the Results view shows the pair loss, Margin and Reward accuracy");
    }
    std::filesystem::remove_all(folder);
}

int main(int argc, char** argv) {
    try {
        if (argc == 3) {
            using Json = nlohmann::json;
            std::ifstream source(argv[1]);
            auto fixture = Json::parse(source);
            const auto activated=cyxwiz::Device(cyxwiz::DeviceType::CUDA,0).ActivateExact(true);
            Check(activated.success && activated.execution_validated,"CUDA activation");
            arrow::StringBuilder tokens, groups;
            for(const auto& row:fixture.at("rows")) {
                Check(tokens.Append(row.at("tokens").get<std::string>()).ok(),"tokens");
                Check(groups.Append(row.at("group").get<std::string>()).ok(),"group");
            }
            std::shared_ptr<arrow::Array> t,g;
            Check(tokens.Finish(&t).ok() && groups.Finish(&g).ok(),"finish");
            auto dataset=std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(
                arrow::schema({arrow::field("tokens",arrow::utf8()),arrow::field("group",arrow::utf8())}),{t,g}),"checkpoint_test");
            cyxwiz::TrainingConfiguration config;
            config.input_size=fixture.at("context"); config.input_shape={config.input_size};
            config.sequence_batch.enabled=true;
            config.sequence_batch.create_causal_lm_targets=true;
            config.sequence_batch.token_column="tokens"; config.sequence_batch.sentence_id_column="group";
            config.sequence_batch.max_sequence_length=static_cast<int>(config.input_size);
            config.sequence_batch.expected_token_vocabulary=fixture.at("vocabulary").get<std::vector<std::string>>();
            config.output_size=config.sequence_batch.expected_token_vocabulary.size();
            config.has_data_split=true; config.train_ratio=fixture.at("train_ratio");
            config.val_ratio=fixture.at("val_ratio"); config.test_ratio=fixture.at("test_ratio");
            config.shuffle=false; config.drop_last=false; config.strict_execution=true;
            config.dataset_roles.policy.shuffle=false;  // the split in file order (it once followed config.shuffle)
            config.loss_type=gui::NodeType::CrossEntropyLoss;
            config.loss_params["ignore_index"]="-100"; config.loss_params["reduction"]="mean";
            for(const auto& entry:fixture.at("layers")) {
                cyxwiz::CompiledLayer layer;
                layer.type=static_cast<gui::NodeType>(entry.at("type").get<int>());
                layer.parameters=entry.at("parameters").get<std::map<std::string,std::string>>();
                if(layer.parameters.count("units")) layer.units=std::stoi(layer.parameters.at("units"));
                config.layers.push_back(layer);
            }
            auto built=cyxwiz::BuildSequentialFromConfig(config);
            Check(built.ok(),"checkpoint model build");
            auto model=std::shared_ptr<cyxwiz::SequentialModel>(std::move(built.model));
            const std::filesystem::path checkpoint=fixture.at("checkpoint").get<std::string>();
            {
                std::string load_error;
                cyxwiz::SequentialExecutableModel loading(model);
                const auto view=cyxwiz::OpenCheckpoint(checkpoint,load_error);
                Check(view && view->LoadModel(loading,load_error),("checkpoint load: "+load_error).c_str());
            }
            Json results=Json::array();
            for(int batch_size:{2,7}) {
                cyxwiz::TestExecutor test(config,dataset,"target_ids",cyxwiz::TestDatasetScope::ConfiguredTestSplit);
                test.SetModel(model); test.Test(batch_size);
                const auto m=test.GetMetrics();
                Check(m.is_complete && m.total_samples==fixture.at("expected_windows").get<int>(),"window parity");
                Check(m.total_target_values==fixture.at("expected_tokens").get<size_t>(),"target parity");
                Check(std::abs(m.test_loss-fixture.at("expected_loss").get<float>())<1e-4,"automatic-test loss parity");
                Check(std::abs(m.test_accuracy-fixture.at("expected_accuracy").get<float>())<1e-5,"automatic-test accuracy parity");
                results.push_back({{"batch_size",batch_size},{"windows",m.total_samples},{"valid_tokens",m.total_target_values},
                    {"loss",m.test_loss},{"accuracy",m.test_accuracy},{"complete",m.is_complete}});
            }
            std::ofstream output(argv[2]); output<<results.dump(2)<<'\n';
            Check(bool(output),"report write");
            std::cout<<"PASS: saved-checkpoint Run Test agrees with automatic held-out results\n";
            return 0;
        }
        Check(argc==1,"Usage: test_causal_lm_testing [fixture.json new_report.json]");
        CheckSupervisedRunTest();
        CheckPreferenceRunTest();
        arrow::StringBuilder tokens, groups;
        for (auto text : {"x x y", "x y", "x y", "x y", "x y x", "x y"})
            Check(tokens.Append(text).ok(),"tokens");
        for (auto group : {"a","b","c","d","e","e"}) Check(groups.Append(group).ok(),"groups");
        std::shared_ptr<arrow::Array> t,g;
        Check(tokens.Finish(&t).ok() && groups.Finish(&g).ok(),"finish");
        auto dataset=std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(
            arrow::schema({arrow::field("tokens",arrow::utf8()),arrow::field("group",arrow::utf8())}),{t,g}),"causal_test");
        cyxwiz::TrainingConfiguration config;
        config.sequence_batch.enabled=true;
        config.sequence_batch.create_causal_lm_targets=true;
        config.sequence_batch.token_column="tokens";
        config.sequence_batch.sentence_id_column="group";
        config.sequence_batch.max_sequence_length=4;
        config.has_data_split=true;
        config.train_ratio=.6f; config.val_ratio=.2f; config.test_ratio=.2f;
        config.shuffle=false; config.drop_last=false;
        config.dataset_roles.policy.shuffle=false;  // the split in file order (it once followed config.shuffle)
        config.loss_type=gui::NodeType::CrossEntropyLoss;
        config.loss_params["ignore_index"]="-100";
        config.loss_params["reduction"]="mean";
        auto built=cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset,config,2);
        Check(built.success(),"sequence fixture build");
        cyxwiz::ApplySequenceBatcherBuildResultToTrainingConfig(built,config);
        Check(built.id_to_label.size()==4,"fixture vocabulary");
        std::vector<float> row;
        for (auto word : built.id_to_label) row.push_back(std::log(word=="x"?.6f:word=="y"?.2f:.1f));
        auto model=std::make_shared<cyxwiz::SequentialModel>();
        model->Add<FixedTokenLogits>(row);
        for (int batch_size : {1,2,3}) {
            cyxwiz::TestExecutor executor(config,dataset,"target_ids",cyxwiz::TestDatasetScope::ConfiguredTestSplit);
            executor.SetModel(model);
            executor.Test(batch_size);
            const auto m=executor.GetMetrics();
            Check(m.is_complete && !executor.IsTesting() && m.causal_lm_mode,"completed causal mode");
            Check(m.total_samples==2 && m.total_target_values==3,"group partition and padding counts");
            Check(std::abs(m.test_accuracy-1.0/3)<1e-6,"token accuracy");
            Check(std::abs(m.test_loss-(-std::log(.6)-2*std::log(.2))/3)<1e-5,"token-weighted mean loss");
            Check(m.confusion_matrix.matrix.empty() && m.per_class_metrics.empty(),"no class metrics");
        }
        auto sum_config=config;
        sum_config.loss_params["reduction"]="sum";
        cyxwiz::TestExecutor summed(sum_config,dataset,"",cyxwiz::TestDatasetScope::ConfiguredTestSplit);
        summed.SetModel(model); summed.Test(1);
        Check(std::abs(summed.GetMetrics().test_loss-(-std::log(.6)-2*std::log(.2)))<1e-5,"sum loss");
        // The loss node's Weight, as the training run's own figures take it.
        auto weighted_config=config;
        weighted_config.loss_params["loss_weight"]="2";
        cyxwiz::TestExecutor weighted(weighted_config,dataset,"",cyxwiz::TestDatasetScope::ConfiguredTestSplit);
        weighted.SetModel(model); weighted.Test(2);
        Check(std::abs(weighted.GetMetrics().test_loss-2*(-std::log(.6)-2*std::log(.2))/3)<2e-5,"weighted mean loss");
        // A non-finite test loss from finite outputs is reported (with a
        // warning in the log), not a failed run, as Run Test does for rows
        // (owner 2026-12-03): logits at the float limit, "y" at the other
        // end, overflow the log-softmax for every "y" target.
        {
            const float big=std::numeric_limits<float>::max();
            std::vector<float> extreme_row;
            for (auto word : built.id_to_label) extreme_row.push_back(word=="y"?-big:big);
            auto extreme_model=std::make_shared<cyxwiz::SequentialModel>();
            extreme_model->Add<FixedTokenLogits>(extreme_row);
            cyxwiz::TestExecutor diverged(config,dataset,"",cyxwiz::TestDatasetScope::ConfiguredTestSplit);
            diverged.SetModel(extreme_model);
            std::string thrown;
            try { diverged.Test(2); } catch(const std::exception& e) { thrown=e.what(); }
            const auto d=diverged.GetMetrics();
            if (!thrown.empty()) std::cerr<<"non-finite sequence test threw: "<<thrown<<'\n';
            Check(thrown.empty() && d.is_complete && !diverged.IsTesting(),"a non-finite sequence test loss completes the run");
            Check(!std::isfinite(d.test_loss),"the non-finite loss is shown as it is");
        }
        // NaN outputs are refused with the reason, as in Train and Run Test
        // on rows: no class can be read from them.
        {
            auto nan_row=row; nan_row[0]=std::nanf("");
            auto nan_model=std::make_shared<cyxwiz::SequentialModel>();
            nan_model->Add<FixedTokenLogits>(nan_row);
            cyxwiz::TestExecutor refused(config,dataset,"",cyxwiz::TestDatasetScope::ConfiguredTestSplit);
            refused.SetModel(nan_model);
            std::string thrown;
            try { refused.Test(2); } catch(const std::exception& e) { thrown=e.what(); }
            Check(thrown.find("NaN or infinite")!=std::string::npos && !refused.IsTesting() &&
                  !refused.GetMetrics().is_complete,"NaN outputs are refused with the reason");
        }
        auto changed=config;
        std::swap(changed.sequence_batch.expected_token_vocabulary[2],changed.sequence_batch.expected_token_vocabulary[3]);
        // Loading a checkpoint for testing: a compiled config has no frozen
        // vocabulary; it is prepared from the training dataset exactly as training does.
        {
            auto compiled=config; compiled.sequence_batch.expected_token_vocabulary.clear();
            std::string error;
            Check(cyxwiz::PrepareSequenceEvaluationVocabulary(compiled,dataset,error),"vocabulary prepared");
            Check(compiled.sequence_batch.expected_token_vocabulary==config.sequence_batch.expected_token_vocabulary,
                  "prepared vocabulary equals the training vocabulary");
            // It reads the vocabulary alone: what the Data Loader says of a run's rows does not matter.
            compiled.sequence_batch.expected_token_vocabulary.clear(); compiled.loader.rows_per_class=2; error.clear();
            const bool prepared=cyxwiz::PrepareSequenceEvaluationVocabulary(compiled,dataset,error);
            Check(prepared && compiled.loader.rows_per_class==2,
                  ("the vocabulary is prepared whatever the Data Loader asks of the rows: "+error).c_str());
            auto missing=config; missing.sequence_batch.expected_token_vocabulary.clear(); missing.dataset_name="absent";
            Check(!cyxwiz::PrepareSequenceEvaluationVocabulary(missing,nullptr,error) &&
                  error.find("Apply its Data Input")!=std::string::npos,"missing dataset explains the fix");
            auto ready=config; std::string unused;
            Check(cyxwiz::PrepareSequenceEvaluationVocabulary(ready,nullptr,unused) &&
                  ready.sequence_batch.expected_token_vocabulary==config.sequence_batch.expected_token_vocabulary,
                  "an existing vocabulary is kept");
        }
        // A supplied Test dataset is scored whole (every row), not re-split.
        {
            cyxwiz::TestExecutor whole(config,dataset,"",cyxwiz::TestDatasetScope::EntireProvidedDataset);
            whole.SetModel(model); whole.Test(2);
            const auto w=whole.GetMetrics();
            Check(w.is_complete && w.causal_lm_mode && !whole.IsTesting(),"supplied Test dataset completes");
            // All six rows, 8 next-token targets (x-targets: 2, y-targets: 6); the fixture
            // always predicts x, so accuracy 2/8 and loss (2*-ln .6 + 6*-ln .2)/8.
            Check(w.total_samples==6 && w.total_target_values==8 && w.correct_predictions==2,"supplied Test dataset scores every row");
            Check(std::abs(w.test_accuracy-0.25)<1e-6,"whole-dataset accuracy");
            Check(std::abs(w.test_loss-(-2*std::log(.6)-6*std::log(.2))/8)<1e-5,"whole-dataset token-weighted loss");
        }
        for(int failure=0;failure<4;++failure) {
            auto bad_config=failure==2?config:changed;
            if(failure==2) bad_config.sequence_batch.expected_token_vocabulary.clear();
            // 0: split, different vocabulary; 1 and 3: supplied dataset with a
            // different vocabulary; 2: no frozen vocabulary - all fail closed.
            cyxwiz::TestExecutor bad(bad_config,dataset,"",failure==1||failure==3?
                cyxwiz::TestDatasetScope::EntireProvidedDataset:cyxwiz::TestDatasetScope::ConfiguredTestSplit);
            bad.SetModel(model);
            bool rejected=false;
            try { bad.Test(failure==3?1:2); } catch(const std::runtime_error&) { rejected=true; }
            Check(rejected && !bad.IsTesting() && !bad.GetMetrics().is_complete,"fail closed and clean lifecycle");
        }
        cyxwiz::TestExecutor cancelled(config,dataset,"",cyxwiz::TestDatasetScope::ConfiguredTestSplit);
        cancelled.SetModel(model);
        cancelled.Test(1,[&](int,int,float){cancelled.Stop();});
        Check(!cancelled.GetMetrics().is_complete && !cancelled.IsTesting(),"cancel is not completion");

        // Exercise the actual manager worker and main-thread completion queue.
        auto& tasks=cyxwiz::AsyncTaskManager::Instance();tasks.Initialize(2);
        auto& manager=cyxwiz::TestManager::Instance();
        const auto ui=std::this_thread::get_id();int callbacks=0;
        manager.SetOnTestingEnd([&](bool ok,const cyxwiz::TestingMetrics& metrics) {
            Check(std::this_thread::get_id()==ui,"manager end callback must be on UI thread");
            Check(&metrics == manager.GetLastResultsSnapshot().get(), "end callback shares the published result");
            Check(ok&&metrics.causal_lm_mode,"manager causal result");++callbacks;
        });
        for(int run=0;run<12;++run) {
            const auto serial = manager.LastResultsSerial();
            auto previous = manager.GetLastResultsSnapshot();
            Check(manager.StartTesting(config,cyxwiz::ArrowTestRole(dataset,"target_ids",
                cyxwiz::TestDatasetScope::ConfiguredTestSplit),1,std::make_shared<cyxwiz::SequentialExecutableModel>(model),
                [&](const cyxwiz::TestingMetrics& metrics) {
                    Check(std::this_thread::get_id()==ui,"manager completion must be on UI thread");
                    Check(&metrics == &manager.GetLastResults(), "completion borrows the same result");
                    Check(std::abs(metrics.test_accuracy-1.0/3)<1e-6,"manager parity");
                    ++callbacks;
                }),"repeated test must start");
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
            while(manager.IsTestingActive()||callbacks<(run+1)*2) {
                Check(std::chrono::steady_clock::now()<deadline,"manager completion timeout/deadlock");
                tasks.ProcessCompletedCallbacks();std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            Check(manager.LastResultsSerial() == serial + 1, "each successful test publishes once");
            if (previous) {
                Check(previous.get() != &manager.GetLastResults() && previous->is_complete &&
                      std::abs(previous->test_accuracy - 1.0 / 3) < 1e-6, "older snapshot survives its reader");
                std::weak_ptr<const cyxwiz::TestingMetrics> old = previous;
                previous.reset();
                Check(old.expired(), "queued progress tracking does not retain an older full result");
            }
        }
        manager.SetOnTestingEnd(nullptr);manager.WaitForTestingStop();
        tasks.Shutdown();tasks.ProcessCompletedCallbacks();
        Check(manager.HasResults(),"last results published on UI");
        std::cout<<"PASS: 12 repeated manager runs, UI-only callbacks, unchanged causal metrics\n";
        std::cout<<"PASS: causal Run Test group splits, shifted targets, padding, mean/sum loss, vocabulary identity, scope and cancellation\n";
    } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
