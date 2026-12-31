// local_inference_server.cpp - Embedded HTTP inference server implementation
#include "local_inference_server.h"
#include "local_http.h"
#include "metric_learning_inference_input.h"
#include "numeric_inference_input.h"
#include "text_inference_input.h"
#include "../core/app_activity.h"
#include "../core/bert_encoder_contract.h"
#include "../core/language_model_generation.h"
#include "../core/model_importer.h"
#include "../core/path_text.h"
#include "../core/spatial_batch_layout.h"
#include "../core/formats/cyxmodel_format.h"
#include "../core/sequence_inference_response.h"
#include "../core/sequence_model_input.h"
#include "../core/sequence_tag_metrics.h"
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>
#include <cyxwiz/tokenizer.h>
#include <httplib.h>
#include "../core/execution_device_preferences.h"
#include <cyxwiz/neural_provider_dispatch.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <filesystem>
#include <chrono>
#include <cstddef>
#include <algorithm>
#include <limits>
#include <string>
#include <utility>

namespace cyxwiz {

using json = nlohmann::json;
using local_http::FloatJson;
namespace fs = std::filesystem;

namespace {

bool ReadInt64Value(const json& value, int64_t& out) {
    if (value.is_number_integer()) {
        out = value.get<int64_t>();
        return true;
    }
    if (value.is_number_unsigned()) {
        out = static_cast<int64_t>(value.get<uint64_t>());
        return true;
    }
    if (value.is_number_float()) {
        out = static_cast<int64_t>(value.get<double>());
        return true;
    }
    if (value.is_string()) {
        try {
            out = std::stoll(value.get<std::string>());
            return true;
        } catch (...) {
            return false;
        }
    }
    return false;
}

bool ParseIntIdRows(const json& input,
                    const char* field_name,
                    std::vector<int64_t>& data,
                    std::vector<size_t>& shape) {
    if (!input.is_array()) {
        throw std::runtime_error(std::string("`") + field_name +
                                 "` must be an array");
    }

    data.clear();
    shape.clear();

    if (input.empty()) {
        shape = {1, 0};
        return true;
    }

    const bool nested = input[0].is_array();
    if (nested) {
        const size_t rows = input.size();
        size_t cols = 0;
        for (const auto& row_json : input) {
            if (!row_json.is_array()) {
                throw std::runtime_error(std::string("`") + field_name +
                                         "` must be 2D int array or 1D int array");
            }
            if (cols == 0) {
                cols = row_json.size();
            } else if (row_json.size() != cols) {
                throw std::runtime_error(std::string("`") + field_name +
                                         "` rows must have matching lengths");
            }
            for (const auto& value : row_json) {
                int64_t parsed = 0;
                if (!ReadInt64Value(value, parsed)) {
                    throw std::runtime_error(std::string("`") + field_name +
                                             "` contains non-integer values");
                }
                data.push_back(parsed);
            }
        }
        shape = {rows, cols};
    } else {
        shape = {1, input.size()};
        for (const auto& value : input) {
            int64_t parsed = 0;
            if (!ReadInt64Value(value, parsed)) {
                throw std::runtime_error(std::string("`") + field_name +
                                         "` contains non-integer values");
            }
            data.push_back(parsed);
        }
    }

    return true;
}

bool ParseIntIdVector(const json& input,
                      const char* field_name,
                      std::vector<int64_t>& data) {
    if (!input.is_array()) {
        throw std::runtime_error(std::string("`") + field_name +
                                 "` must be an integer array");
    }

    data.clear();
    for (const auto& value : input) {
        int64_t parsed = 0;
        if (!ReadInt64Value(value, parsed)) {
            throw std::runtime_error(std::string("`") + field_name +
                                     "` contains non-integer values");
        }
        data.push_back(parsed);
    }
    return true;
}

// Populate the final response once. The wire format uses Float32 values
// even for double and integer model outputs.
FloatJson TensorValuesToJson(const Tensor& tensor) {
    const size_t size = tensor.NumElements();
    FloatJson output = FloatJson::array();
    auto& values = output.get_ref<FloatJson::array_t&>();
    values.reserve(size);
    const auto append = [&](const auto* data) {
        for (size_t i = 0; i < size; ++i)
            values.emplace_back(data ? static_cast<float>(data[i]) : 0.0f);
    };
    switch (tensor.GetDataType()) {
        case DataType::Float32: append(tensor.ReadData<float>()); break;
        case DataType::Float64: append(tensor.ReadData<double>()); break;
        case DataType::Int64: append(tensor.ReadData<int64_t>()); break;
        case DataType::Int32: append(tensor.ReadData<int32_t>()); break;
        default: throw std::runtime_error("Unsupported tensor type for inference response");
    }
    return output;
}

BertEncoderTask BertEncoderTaskFromContract(const std::string& task) {
    if (task == "sequence_classification") {
        return BertEncoderTask::SequenceClassification;
    }
    if (task == "token_classification") {
        return BertEncoderTask::TokenClassification;
    }
    return BertEncoderTask::None;
}


}  // namespace

LocalInferenceServer::LocalInferenceServer() = default;

LocalInferenceServer::~LocalInferenceServer() {
    Stop();
    UnloadModel();
}

bool LocalInferenceServer::PrepareModelChange() {
    if (IsRunning()) {
        last_error_ = "Stop the embedded server before changing the model.";
        spdlog::warn("{}", last_error_);
        return false;
    }
    // A listener that ended on its own can still own a joinable thread.
    // Join outside model_mutex_ so a finishing request can release the model.
    Stop();
    last_error_.clear();
    return true;
}

bool LocalInferenceServer::LoadModel(const std::string& model_path) {
    if (!PrepareModelChange()) return false;
    std::lock_guard<std::mutex> lock(model_mutex_);

    if (!fs::exists(PathFromText(model_path))) {
        last_error_ = "Model file not found: " + model_path;
        spdlog::error("{}", last_error_);
        return false;
    }

    try {
        const ScopedActiveExecutionDeviceContext active;
        if (const auto selected = Device::GetProcessDevice()) {
            const auto activation = Device(selected->type, selected->device_id).ActivateExact(false);
            if (!activation.success) {
                last_error_ = "Cannot activate the selected model device: " + activation.message;
                return false;
            }
        }
        const auto policy = GetSessionExecutionPolicy().value_or(ExecutionPolicy::Compatibility);
        auto context = std::make_unique<const ExecutionDeviceContext>(
            CaptureCurrentExecutionDeviceContext(policy));
        if (!context->valid || context->effective_backend == "arrayfire_unknown") {
            last_error_ = "Cannot identify the model's ArrayFire device: " + context->error;
            return false;
        }
        const ScopedExecutionDeviceContext binding(*context);
        ModelImporter importer;
        auto new_model = std::make_unique<SequentialModel>();

        ImportOptions options;
        // Default options will load weights during import

        formats::CyxModelServingAssets assets;
        auto result = importer.ImportCyxModel(model_path, *new_model, options, nullptr, &assets);

        if (!result.success) {
            last_error_ = "Failed to import model: " + result.error_message;
            spdlog::error("{}", last_error_);
            return false;
        }

        // Set model to evaluation mode (disable dropout, etc.)
        new_model->SetTraining(false);

        auto new_tokenizer = std::unique_ptr<Tokenizer>();
        bool new_has_text_vocabulary = false;
        bool new_has_sequence_model = false;
        bool new_has_sequence_token_vocabulary = false;
        bool new_has_sequence_pos_vocabulary = false;
        bool new_has_sequence_tag_vocabulary = false;
        bool new_sequence_batch_first = true;
        bool new_sequence_create_causal_lm_targets = false;
        size_t new_sequence_max_sequence_length = 0;
        int64_t new_sequence_word_pad_id = 0;
        int64_t new_sequence_pos_pad_id = 0;
        int64_t new_sequence_tag_ignore_index = -100;
        int64_t new_sequence_target_ignore_index = -100;
        std::optional<PairScoreDefaults> new_pair_score_defaults;
        std::optional<ModelDecision> new_decision;
        std::vector<std::string> new_sequence_token_vocabulary;
        std::vector<std::string> new_sequence_pos_vocabulary;
        std::vector<std::string> new_sequence_tag_vocabulary;

        TextTokenizerPackage new_tokenizer_package;
        bool new_has_tokenizer_package = false;
        if (!assets.tokenizer_config.empty() || !assets.tokenizer_vocab.empty() || !assets.tokenizer_model.empty()) {
            std::string tokenizer_error;
            if (!LoadTextTokenizerPackage(assets.tokenizer_config,
                                          assets.tokenizer_vocab,
                                          assets.tokenizer_model,
                                          new_tokenizer_package,
                                          tokenizer_error)) {
                last_error_ = "Failed to load tokenizer assets: " +
                              tokenizer_error;
                spdlog::error("{}", last_error_);
                return false;
            }
            new_has_tokenizer_package = new_tokenizer_package.tokenizer != nullptr;
            new_has_text_vocabulary = new_tokenizer_package.has_vocabulary ||
                                      new_tokenizer_package.has_model_artifact;
        }

        const auto& probe = assets.metadata;
        LanguageModelPackageContract new_language_model_contract =
            ValidateLanguageModelPackageContract(
                probe,
                new_has_tokenizer_package ? &new_tokenizer_package : nullptr,
                model_path);
        BertEncoderPackageContract new_bert_encoder_contract =
            ValidateBertEncoderPackageContract(
                probe,
                new_has_tokenizer_package ? &new_tokenizer_package : nullptr,
                model_path);
        new_tokenizer = std::move(new_tokenizer_package.tokenizer);
        if (new_language_model_contract.compatible) {
            // One token says whether the model gives scores for the tokens of its tokenizer
            std::string problem;
            try {
                const int64_t token = 0;
                const auto scores = ValidateLanguageModelRuntimeOutput(
                    new_model->Forward(Tensor({1, 1}, &token, DataType::Int64)), 1,
                    new_language_model_contract.tokenizer_vocabulary_size);
                problem = scores.error;
            } catch (const std::exception& e) {
                problem = e.what();
            }
            new_language_model_contract.compatible = problem.empty();
            new_language_model_contract.error = problem;
        }
        new_has_sequence_model = probe.has_sequence;
        new_sequence_batch_first = probe.sequence_batch_first;
        new_sequence_create_causal_lm_targets = probe.sequence_create_causal_lm_targets;
        new_sequence_max_sequence_length = probe.sequence_max_sequence_length;
        new_sequence_word_pad_id = probe.sequence_word_pad_id;
        new_sequence_pos_pad_id = probe.sequence_pos_pad_id;
        new_sequence_tag_ignore_index = probe.sequence_tag_ignore_index;
        new_sequence_target_ignore_index = probe.sequence_target_ignore_index;
        new_pair_score_defaults = PairScoreDefaultsFromMetadata(probe.custom_metadata);
        new_decision.reset();
        if (const auto found = probe.custom_metadata.find("decision"); found != probe.custom_metadata.end()) {
            ModelDecision decision;
            if (ModelDecisionFromJson(found->second, decision)) new_decision = decision;
            else spdlog::warn("Model package: its kept decision could not be read; serving raw outputs");
        }

        if (probe.has_sequence_token_vocabulary ||
            probe.has_sequence_pos_vocabulary ||
            probe.has_sequence_tag_vocabulary) {
            const auto& token_vocab_text = assets.token_vocab;
            const auto& pos_vocab_text = assets.pos_vocab;
            const auto& tag_vocab_text = assets.tag_vocab;
            if (!token_vocab_text.empty() || !pos_vocab_text.empty() || !tag_vocab_text.empty()) {
                if (!token_vocab_text.empty()) {
                    new_sequence_token_vocabulary = ParseVocabularyWords(token_vocab_text);
                    new_has_sequence_token_vocabulary =
                        !new_sequence_token_vocabulary.empty();
                }
                if (!pos_vocab_text.empty()) {
                    new_sequence_pos_vocabulary = ParseVocabularyWords(pos_vocab_text);
                    new_has_sequence_pos_vocabulary =
                        !new_sequence_pos_vocabulary.empty();
                }
                if (!tag_vocab_text.empty()) {
                    new_sequence_tag_vocabulary = ParseVocabularyWords(tag_vocab_text);
                    new_has_sequence_tag_vocabulary =
                        !new_sequence_tag_vocabulary.empty();
                }
            } else {
                last_error_ = "Failed to load sequence vocabulary assets: No sequence vocabulary assets found";
                spdlog::error("{}", last_error_);
                return false;
            }
        }
        try {
            RequireDeclaredSequenceTagVocabulary(
                probe.has_sequence_tag_vocabulary,
                new_sequence_tag_vocabulary);
        } catch (const std::exception& e) {
            last_error_ = e.what();
            spdlog::error("{}", last_error_);
            return false;
        }
        // The lengths contract pairs with the rebuilt model or the package is
        // refused, before the server holds any of it.
        ServedSequenceLengths new_served_lengths;
        size_t new_embedding_modules = 0;
        try {
            new_embedding_modules = EmbeddingModulesFromMetadata(probe.custom_metadata, new_model->Size());
            new_served_lengths =
                ServedSequenceLengthsOf(*new_model, probe.token_pad_id, probe.sequence_length_readers);
        } catch (const std::exception& e) {
            last_error_ = std::string("Model package refused: ") + e.what();
            spdlog::error("{}", last_error_);
            return false;
        }

        model_context_ = std::move(context);
        model_ = std::move(new_model);
        text_tokenizer_ = std::move(new_tokenizer);
        has_text_vocabulary_ = new_has_text_vocabulary;
        language_model_contract_ = std::move(new_language_model_contract);
        bert_encoder_contract_ = std::move(new_bert_encoder_contract);
        has_sequence_model_ = new_has_sequence_model;
        has_sequence_token_vocabulary_ = new_has_sequence_token_vocabulary;
        has_sequence_pos_vocabulary_ = new_has_sequence_pos_vocabulary;
        has_sequence_tag_vocabulary_ = new_has_sequence_tag_vocabulary;
        sequence_batch_first_ = new_sequence_batch_first;
        served_lengths_ = std::move(new_served_lengths);
        embedding_modules_ = new_embedding_modules;
        picture_shape_ = std::move(assets.picture_shape);
        cached_token_ids_.clear();
        if (served_lengths_.Active())
            spdlog::info("Loaded model reads each token row's length ({} layer(s), pad id {})",
                         served_lengths_.reader_modules.size(), *served_lengths_.pad_id);
        sequence_create_causal_lm_targets_ = new_sequence_create_causal_lm_targets;
        sequence_max_sequence_length_ = new_sequence_max_sequence_length;
        sequence_word_pad_id_ = new_sequence_word_pad_id;
        sequence_pos_pad_id_ = new_sequence_pos_pad_id;
        sequence_tag_ignore_index_ = new_sequence_tag_ignore_index;
        sequence_target_ignore_index_ = new_sequence_target_ignore_index;
        sequence_token_vocabulary_ = std::move(new_sequence_token_vocabulary);
        sequence_pos_vocabulary_ = std::move(new_sequence_pos_vocabulary);
        sequence_tag_vocabulary_ = std::move(new_sequence_tag_vocabulary);
        pair_score_defaults_ = new_pair_score_defaults;
        decision_ = new_decision;
        model_path_ = model_path;
        has_model_ = true;

        spdlog::info("Loaded model: {} ({} layers) on {}", GetModelName(), model_->Size(),
                     model_context_->route_identity);
        return true;

    } catch (const std::exception& e) {
        last_error_ = std::string("Exception loading model: ") + e.what();
        spdlog::error("{}", last_error_);
        return false;
    }
}

void LocalInferenceServer::UnloadModel() {
    if (!PrepareModelChange()) return;
    std::lock_guard<std::mutex> lock(model_mutex_);
    has_model_ = false;
    if (model_context_) {
        // ArrayFire frees an array with the device of the thread that lets go of it, and any thread may do this
        const auto target = NeuralTargetOfExecutionContext(*model_context_);
        (void)Device(target.platform, target.device_id).ActivateExact(false);
    }
    model_.reset();
    model_context_.reset();
    text_tokenizer_.reset();
    has_text_vocabulary_ = false;
    language_model_contract_ = {};
    bert_encoder_contract_ = {};
    has_sequence_model_ = false;
    has_sequence_token_vocabulary_ = false;
    has_sequence_pos_vocabulary_ = false;
    has_sequence_tag_vocabulary_ = false;
    sequence_batch_first_ = true;
    served_lengths_ = {};
    embedding_modules_ = 0;
    picture_shape_.clear();
    cached_token_ids_.clear();
    sequence_create_causal_lm_targets_ = false;
    sequence_max_sequence_length_ = 0;
    sequence_word_pad_id_ = 0;
    sequence_pos_pad_id_ = 0;
    sequence_tag_ignore_index_ = -100;
    sequence_target_ignore_index_ = -100;
    sequence_token_vocabulary_.clear();
    sequence_pos_vocabulary_.clear();
    sequence_tag_vocabulary_.clear();
    pair_score_defaults_.reset();
    decision_.reset();
    model_path_.clear();
}

std::string LocalInferenceServer::GetModelName() const {
    if (model_path_.empty()) return "";
    return PathText(PathFromText(model_path_).filename());
}

std::string LocalInferenceServer::GetEndpointUrl() const {
    if (!running_ || port_ == 0) return "";
    return "http://localhost:" + std::to_string(port_) + "/v1/predict";
}

bool LocalInferenceServer::Start(int port) {
    if (running_) {
        spdlog::warn("LocalInferenceServer already running on port {}", port_);
        return true;
    }

    CloseListeners();  // one that ended by itself
    if (port < 0 || port > 65535) {
        last_error_ = "Invalid server port";
        return false;
    }

    if (!HasModel()) {
        last_error_ = "No model loaded";
        spdlog::error("{}", last_error_);
        return false;
    }

    port_ = port;
    last_error_.clear();
    running_ = true;
    bool listening = false;
    try {
        listening = Listen("127.0.0.1") && (!local_http::HasIPv6() || Listen("::1"));
    } catch (const std::exception& error) {
        spdlog::error("Embedded inference listener failed: {}", error.what());
    }
    if (!listening) {
        CloseListeners();
        last_error_ = "The server cannot listen on port " + std::to_string(port_) + ". Does another program use it?";
        spdlog::error("{}", last_error_);
        return false;
    }
    spdlog::info("LocalInferenceServer started on port {}", port_);
    return true;
}

void LocalInferenceServer::Stop() {
    if (listeners_.empty()) return;

    spdlog::info("Stopping LocalInferenceServer...");
    CloseListeners();
    spdlog::info("LocalInferenceServer stopped");
}

void LocalInferenceServer::CloseListeners() {
    for (auto& listener : listeners_) {
        listener.server->stop();
        if (listener.thread.joinable()) listener.thread.join();
    }
    listeners_.clear();
    running_ = false;
}

bool LocalInferenceServer::Listen(const char* address) {
    auto server = std::make_unique<httplib::Server>();
    local_http::OwnThePort(*server);
    RegisterRoutes(*server);
    const int port = port_ == 0 ? server->bind_to_any_port(address)
                                : server->bind_to_port(address, port_) ? port_ : -1;
    if (port < 0) return false;
    port_ = port;
    auto* listens = server.get();
    listeners_.push_back({std::move(server), {}});
    listeners_.back().thread = std::thread([this, listens] {
        try {
            // Hold the runtime lease on the listener until its worker pool drains.
            const ScopedActiveExecutionDeviceContext active;
            // Its requests come from other programs, with this window covered
            AppActivity serving;
            serving.Begin(AppActivity::Kind::Serving, "The Engine is serving a model");
            if (!listens->listen_after_bind()) {
                spdlog::error("Embedded inference listener failed on port {}", port_);
            }
        } catch (const std::exception& error) {
            spdlog::error("Embedded inference listener failed: {}", error.what());
            listens->decommission();
        }
        running_ = false;
    });
    listens->wait_until_ready();
    return listens->is_running();
}

void LocalInferenceServer::RegisterRoutes(httplib::Server& server) {
    // Asked once a request is read: one that is turned away unread gets no answer on Windows
    server.set_pre_request_handler([](const httplib::Request& req, httplib::Response& res) {
        if (!local_http::FromAWebsite(req, true)) return httplib::Server::HandlerResponse::Unhandled;
        const json error = {{"error", {{"message", "The Engine answers programs, not websites."},
                                       {"type", "invalid_request_error"},
                                       {"code", "not_a_program"}}}};
        res.status = 403;
        res.set_content(error.dump(), "application/json");
        return httplib::Server::HandlerResponse::Handled;
    });

    // Health check
    server.Get("/health", [this](const httplib::Request& req, httplib::Response& res) {
        HandleHealth(req, res);
    });

    // Model info
    server.Get("/v1/model", [this](const httplib::Request& req, httplib::Response& res) {
        HandleModelInfo(req, res);
    });

    // ArrayFire state belongs to each HTTP worker. Bind before the handlers
    // parse inputs, since that step can already construct device tensors.
    const auto model_post = [this, &server](const char* path, auto handler) {
        server.Post(path, [this, handler](const httplib::Request& req, httplib::Response& res) {
            const auto target = NeuralTargetOfExecutionContext(*model_context_);
            const auto activation = Device(target.platform, target.device_id).ActivateExact(false);
            if (!activation.success) {
                const std::string message = "Cannot activate the model device " +
                    model_context_->route_identity + ": " + activation.message +
                    ". Stop the server and reload the model on an available device.";
                const json error = {{"error", {{"message", message}, {"type", "server_error"},
                                               {"code", "model_device_unavailable"}}}};
                res.status = 503;
                res.set_content(error.dump(), "application/json");
                return;
            }
            const ScopedExecutionDeviceContext binding(*model_context_);
            const ScopedNeuralProviderFailurePolicy failure_policy(
                IsStrictExecutionPolicy(model_context_->execution_policy)
                    ? NeuralProviderFailurePolicy::Fail : NeuralProviderFailurePolicy::FallBack);
            (this->*handler)(req, res);
        });
    };
    model_post("/v1/predict", &LocalInferenceServer::HandlePredict);
    model_post("/v1/embeddings", &LocalInferenceServer::HandleEmbeddings);
    model_post("/v1/pair-score", &LocalInferenceServer::HandlePairScore);
    model_post("/v1/generate", &LocalInferenceServer::HandleGenerate);

    spdlog::info("Registered routes: /health, /v1/model, /v1/predict, /v1/embeddings, /v1/pair-score, /v1/generate");
}

void LocalInferenceServer::HandleHealth(const httplib::Request&, httplib::Response& res) {
    json response = {
        {"status", "healthy"},
        {"server_type", "cyxwiz-engine-embedded"},
        {"model_loaded", HasModel()},
        {"request_count", request_count_.load()}
    };

    if (HasModel()) {
        response["model_name"] = GetModelName();
    }

    res.set_content(response.dump(), "application/json");
}

void LocalInferenceServer::HandleModelInfo(const httplib::Request&, httplib::Response& res) {
    // Without model_mutex_, which a request holds while the model works: what is read here stays as it is until Stop
    if (!HasModel()) {
        json error = {{"error", "No model loaded"}};
        res.status = 404;
        res.set_content(error.dump(), "application/json");
        return;
    }

    json response = {
        {"model_name", GetModelName()},
        {"model_path", model_path_},
        {"num_layers", model_->Size()},
        {"has_text_tokenizer", text_tokenizer_ != nullptr},
        {"has_text_vocabulary", has_text_vocabulary_},
        {"has_sequence_model", has_sequence_model_},
        {"has_sequence_token_vocabulary", has_sequence_token_vocabulary_},
        {"has_sequence_pos_vocabulary", has_sequence_pos_vocabulary_},
        {"has_sequence_tag_vocabulary", has_sequence_tag_vocabulary_},
        {"sequence_batch_first", sequence_batch_first_},
        {"reads_token_lengths", served_lengths_.Active()},
        {"token_pad_id", served_lengths_.pad_id ? json(*served_lengths_.pad_id) : json(nullptr)},
        {"sequence_create_causal_lm_targets", sequence_create_causal_lm_targets_},
        {"sequence_max_sequence_length", sequence_max_sequence_length_},
        {"sequence_word_pad_id", sequence_word_pad_id_},
        {"sequence_pos_pad_id", sequence_pos_pad_id_},
        {"sequence_tag_ignore_index", sequence_tag_ignore_index_},
        {"sequence_target_ignore_index", sequence_target_ignore_index_},
        {"supports_sequence_decoding", has_sequence_tag_vocabulary_},
        {"model_family", language_model_contract_.model_family},
        {"supports_generation", language_model_contract_.supports_generation},
        {"generation_output_contract", language_model_contract_.generation_output_contract},
        {"supports_greedy_generation", language_model_contract_.compatible},
        {"supports_bert_encoder", bert_encoder_contract_.supports_bert_encoder},
        {"bert_encoder_task", bert_encoder_contract_.task},
        {"bert_encoder_input_kind", bert_encoder_contract_.input_kind},
        {"bert_encoder_output_contract", bert_encoder_contract_.output_contract},
        {"supports_bert_text_inference", bert_encoder_contract_.compatible},
        {"bert_encoder_contract", {
            {"compatible", bert_encoder_contract_.compatible},
            {"error", bert_encoder_contract_.error},
            {"package_path", bert_encoder_contract_.package_path},
            {"model_family", bert_encoder_contract_.model_family},
            {"supports_bert_encoder", bert_encoder_contract_.supports_bert_encoder},
            {"task", bert_encoder_contract_.task},
            {"input_kind", bert_encoder_contract_.input_kind},
            {"output_contract", bert_encoder_contract_.output_contract},
            {"has_attention_mask", bert_encoder_contract_.has_attention_mask},
            {"requires_token_type_ids", bert_encoder_contract_.requires_token_type_ids},
            {"has_tokenizer", bert_encoder_contract_.has_tokenizer},
            {"has_vocabulary", bert_encoder_contract_.has_vocabulary},
            {"tokenizer_vocabulary_size", bert_encoder_contract_.tokenizer_vocabulary_size},
            {"max_sequence_length", bert_encoder_contract_.max_sequence_length}
        }},
        {"language_model_contract", {
            {"compatible", language_model_contract_.compatible},
            {"error", language_model_contract_.error},
            {"package_path", language_model_contract_.package_path},
            {"model_family", language_model_contract_.model_family},
            {"supports_generation", language_model_contract_.supports_generation},
            {"generation_output_contract", language_model_contract_.generation_output_contract},
            {"has_tokenizer", language_model_contract_.has_tokenizer},
            {"has_vocabulary", language_model_contract_.has_vocabulary},
            {"tokenizer_vocabulary_size", language_model_contract_.tokenizer_vocabulary_size},
            {"max_sequence_length", language_model_contract_.max_sequence_length},
            {"eos_token_id", language_model_contract_.eos_token_id}
        }},
        {"layers", json::array()}
    };
    if (decision_) response["decision"] = json::parse(ModelDecisionToJson(*decision_));
    if (pair_score_defaults_) {
        response["pair_score_defaults"] = {
            {"score_mode", PairScoreModeName(pair_score_defaults_->mode)},
            {"threshold", pair_score_defaults_->threshold},
        };
    }

    // Add layer info
    for (size_t i = 0; i < model_->Size(); ++i) {
        const auto* module = model_->GetModule(i);
        response["layers"].push_back({
            {"index", i},
            {"name", module->GetName()},
            {"has_parameters", module->HasParameters()}
        });
    }

    res.set_content(response.dump(), "application/json");
}

void LocalInferenceServer::HandlePredict(const httplib::Request& req, httplib::Response& res) {
    auto start_time = std::chrono::high_resolution_clock::now();

    // Check model loaded
    if (!HasModel()) {
        json error = {
            {"error", {
                {"message", "No model loaded"},
                {"type", "server_error"},
                {"code", "no_model"}
            }}
        };
        res.status = 503;
        res.set_content(error.dump(), "application/json");
        return;
    }

    // Parse request
    json request_body;
    try {
        request_body = json::parse(req.body);
    } catch (const json::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Invalid JSON: ") + e.what()},
                {"type", "invalid_request_error"},
                {"code", "parse_error"}
            }}
        };
        res.status = 400;
        res.set_content(error.dump(), "application/json");
        return;
    }

    // Validate input field
    if (!request_body.contains("input")) {
        json error = {
            {"error", {
                {"message", "Missing required field: input"},
                {"type", "invalid_request_error"},
                {"code", "missing_field"}
            }}
        };
        res.status = 400;
        res.set_content(error.dump(), "application/json");
        return;
    }

    // Parse input tensor
    Tensor input_tensor;
    // A sequence request's ids [batch, seq], row-major: the words, the POS
    // ids and the client's attention mask when given (0: a padded position).
    std::vector<int64_t> sequence_word_ids;
    std::vector<int64_t> sequence_pos_ids;
    std::vector<int64_t> sequence_attention_mask;
    bool is_sequence_input = false;
    std::vector<int64_t> sequence_lengths;
    size_t sequence_input_batch_size = 0;
    size_t sequence_input_length = 0;
    try {
        const auto& input_json = request_body["input"];

        std::vector<float> input_data;
        std::vector<size_t> shape;
        std::vector<size_t> word_shape;
        std::vector<size_t> pos_shape;
        std::vector<int64_t> word_data;
        std::vector<int64_t> pos_data;
        std::vector<int64_t> optional_data;

        if (input_json.is_object() && input_json.contains("word_ids")) {
            is_sequence_input = true;
            ParseIntIdRows(input_json["word_ids"], "input.word_ids",
                           word_data, word_shape);
            if (word_shape.size() != 2) {
                throw std::runtime_error("input.word_ids must be 2D [batch, seq]");
            }
            if (word_shape[0] == 0 || word_shape[1] == 0) {
                throw std::runtime_error("input.word_ids must not be empty");
            }

            if (input_json.contains("pos_ids")) {
                ParseIntIdRows(input_json["pos_ids"], "input.pos_ids",
                               pos_data, pos_shape);
                if (pos_shape != word_shape) {
                    throw std::runtime_error(
                        "input.pos_ids shape must match input.word_ids");
                }
                sequence_pos_ids = std::move(pos_data);
            }
            if (input_json.contains("attention_mask")) {
                ParseIntIdRows(input_json["attention_mask"],
                               "input.attention_mask",
                               optional_data, shape);
                if (shape != word_shape) {
                    throw std::runtime_error(
                        "input.attention_mask shape must match input.word_ids");
                }
                sequence_attention_mask = std::move(optional_data);
            }
            if (input_json.contains("sequence_lengths")) {
                ParseIntIdVector(input_json["sequence_lengths"],
                                 "input.sequence_lengths",
                                 sequence_lengths);
                // Clients send one length per input row regardless of output layout.
                if (sequence_lengths.size() != word_shape[0]) {
                    throw std::runtime_error(
                        "input.sequence_lengths length does not match batch dimension");
                }
            }
            sequence_word_ids = std::move(word_data);
            sequence_input_batch_size = word_shape[0];
            sequence_input_length = word_shape[1];
            {
                std::lock_guard<std::mutex> lock(model_mutex_);
                if (served_lengths_.Active()) {
                    // The model reads each row up to its length: the padding
                    // comes after the row's tokens, as in training.
                    const std::string row = FirstRowPaddedInside(
                        sequence_word_ids, sequence_input_length,
                        [pad = *served_lengths_.pad_id](int64_t id) { return id == pad; }, sequence_attention_mask);
                    if (!row.empty())
                        throw std::runtime_error(
                            "input " + row + " has a token after its padding; the model reads each row up to its "
                            "length, so pad each row at the end (attention_mask: the 1s first, then the 0s)");
                }
            }
        } else if (input_json.is_string()) {
            std::lock_guard<std::mutex> lock(model_mutex_);
            if (!text_tokenizer_) {
                throw std::runtime_error(
                    "raw text input requires packaged tokenizer metadata");
            }
            if (!has_text_vocabulary_) {
                throw std::runtime_error(
                    "raw text input requires packaged vocabulary or tokenizer model");
            }

            if (bert_encoder_contract_.supports_bert_encoder) {
                word_data = EncodeTextTokenIdsForBertEncoder(
                    *text_tokenizer_, input_json.get<std::string>());
                const auto text_contract = ValidateBertEncoderTextInputIds(
                    word_data,
                    bert_encoder_contract_.max_sequence_length,
                    bert_encoder_contract_.has_attention_mask);
                if (!text_contract.compatible) {
                    throw std::runtime_error(text_contract.error);
                }

                word_shape = {1, word_data.size()};
                is_sequence_input = true;
                sequence_input_batch_size = 1;
                sequence_input_length = word_data.size();

                if (bert_encoder_contract_.has_attention_mask) {
                    optional_data = BuildBertEncoderAttentionMask(
                        word_data,
                        static_cast<int64_t>(
                            text_tokenizer_->GetPadId()));
                    sequence_lengths.push_back(static_cast<int64_t>(std::count(
                        optional_data.begin(), optional_data.end(), int64_t{1})));
                    sequence_attention_mask = std::move(optional_data);
                } else {
                    sequence_lengths.push_back(
                        static_cast<int64_t>(word_data.size()));
                }
                sequence_word_ids = std::move(word_data);
            } else {
                input_data = EncodeTextForInference(
                    *text_tokenizer_, input_json.get<std::string>());
                shape = {1, input_data.size()};
            }
        } else {
            const auto given = request_body.find("shape");
            auto parsed = ParseNumericInferenceInput(input_json, "input", given == request_body.end() ? nullptr : &*given);
            input_data = std::move(parsed.data);
            shape = std::move(parsed.shape);
        }

        if (!is_sequence_input) {
            std::lock_guard<std::mutex> lock(model_mutex_);
            if (served_lengths_.Active() && shape.size() == 2) {
                const std::string row = FirstRowPaddedInside(
                    input_data, shape[1],
                    [pad = static_cast<float>(*served_lengths_.pad_id)](float id) { return id == pad; });
                if (!row.empty())
                    throw std::runtime_error("input " + row + " has a token after the pad id " +
                                             std::to_string(*served_lengths_.pad_id) +
                                             "; the model reads each row up to its length, so pad each row at "
                                             "the end");
            }
            input_tensor = AsTrained(Tensor(shape, input_data.data()));
        }

    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Failed to parse input: ") + e.what()},
                {"type", "invalid_request_error"},
                {"code", "invalid_input"}
            }}
        };
        res.status = 400;
        res.set_content(error.dump(), "application/json");
        return;
    }

    // Run inference
    Tensor output_tensor;
    try {
        std::lock_guard<std::mutex> lock(model_mutex_);
        if (!model_) {
            throw std::runtime_error("Model unloaded during request");
        }
        if (is_sequence_input) {
            const auto word_pad = served_lengths_.Active() ? *served_lengths_.pad_id : sequence_word_pad_id_;
            input_tensor = SequenceRequestInput(std::move(sequence_word_ids), std::move(sequence_pos_ids),
                                                sequence_attention_mask, sequence_input_batch_size,
                                                sequence_input_length, word_pad, sequence_pos_pad_id_,
                                                ModelUsesSequenceFeatureFusion(*model_));
        }
        served_lengths_.Give(*model_, input_tensor);
        output_tensor = model_->Forward(input_tensor);
        if (bert_encoder_contract_.supports_bert_encoder) {
            const auto output_contract = ValidateBertEncoderRuntimeOutput(
                output_tensor,
                BertEncoderTaskFromContract(bert_encoder_contract_.task),
                sequence_input_batch_size,
                sequence_input_length);
            if (!output_contract.compatible) {
                throw std::runtime_error(output_contract.error);
            }
        }
        // The device may do the work only now, for this request and with the model to itself
        (void)output_tensor.ReadData();
        request_count_++;

    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Inference failed: ") + e.what()},
                {"type", "server_error"},
                {"code", "inference_error"}
            }}
        };
        res.status = 500;
        res.set_content(error.dump(), "application/json");
        return;
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double latency_ms = std::chrono::duration<double, std::milli>(
        end_time - start_time).count();

    // Format response
    const auto& output_shape = output_tensor.Shape();
    FloatJson response;
    try {
        response["output"] = TensorValuesToJson(output_tensor);
    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Failed to format output: ") + e.what()},
                {"type", "server_error"},
                {"code", "output_format_error"}
            }}
        };
        res.status = 500;
        res.set_content(error.dump(), "application/json");
        return;
    }

    response["shape"] = output_shape;
    response["latency_ms"] = latency_ms;
    // A classifier package with a kept decision: each row's probabilities
    // (calibrated) and its predicted class (by the kept threshold).
    if (decision_ && output_shape.size() == 2 && output_tensor.GetDataType() == DataType::Float32) {
        const float* raw = output_tensor.ReadData<float>();
        const size_t rows = static_cast<size_t>(output_shape[0]), width = static_cast<size_t>(output_shape[1]);
        FloatJson probabilities = FloatJson::array(), predicted = FloatJson::array();
        for (size_t r = 0; r < rows; ++r) {
            std::vector<float> p = DecisionProbabilities(*decision_, raw + r * width, width);
            predicted.push_back(ApplyModelDecision(*decision_, p));
            probabilities.push_back(p);
        }
        response["probabilities"] = std::move(probabilities);
        response["predicted"] = std::move(predicted);
    }

    if (!sequence_lengths.empty()) {
        response["sequence_lengths"] = sequence_lengths;
    }

    if (is_sequence_input && has_sequence_tag_vocabulary_ &&
        !sequence_tag_vocabulary_.empty() &&
        output_tensor.GetDataType() == DataType::Float32 &&
        output_shape.size() == 3) {
        try {
            const bool batch_first = SequenceLogitsBatchFirst(
                output_shape, sequence_input_batch_size, sequence_batch_first_);
            // Argmax reduces the last axis in either layout. Only the small
            // ID array needs layout-aware indexing on the host.
            const Tensor predicted_ids = ArgmaxSequenceTagLogits(output_tensor);
            const auto decoded = DecodeSequenceTagIdsForInference(
                predicted_ids, sequence_tag_vocabulary_, sequence_lengths, batch_first);
            auto& sequence = response["sequence"];
            sequence["tag_ids"] = decoded.tag_ids;
            sequence["tag_labels"] = decoded.tag_labels;
            sequence["effective_lengths"] = decoded.effective_lengths;
            sequence["tag_vocab"] = sequence_tag_vocabulary_;
            sequence["batch_first"] = batch_first;
            sequence["ignore_index"] = sequence_tag_ignore_index_;
        } catch (const std::exception& e) {
            json error = {
                {"error", {
                    {"message", std::string("Failed to decode sequence tags: ") +
                                    e.what()},
                    {"type", "server_error"},
                    {"code", "sequence_decode_error"}
                }}
            };
            res.status = 500;
            res.set_content(error.dump(), "application/json");
            return;
        }
    }

    res.set_content(response.dump(), "application/json");
}

void LocalInferenceServer::HandleEmbeddings(const httplib::Request& req,
                                            httplib::Response& res) {
    auto start_time = std::chrono::high_resolution_clock::now();

    if (!HasModel()) {
        json error = {
            {"error", {
                {"message", "No model loaded"},
                {"type", "server_error"},
                {"code", "no_model"}
            }}
        };
        res.status = 503;
        res.set_content(error.dump(), "application/json");
        return;
    }

    json request_body;
    try {
        request_body = json::parse(req.body);
    } catch (const json::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Invalid JSON: ") + e.what()},
                {"type", "invalid_request_error"},
                {"code", "parse_error"}
            }}
        };
        res.status = 400;
        res.set_content(error.dump(), "application/json");
        return;
    }

    MetricEmbeddingInferenceInput input;
    try {
        input = ParseMetricEmbeddingInferenceInput(request_body);
        std::lock_guard<std::mutex> lock(model_mutex_);
        input.input = AsTrained(std::move(input.input));
    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Failed to parse embedding input: ") +
                                e.what()},
                {"type", "invalid_request_error"},
                {"code", "invalid_input"}
            }}
        };
        res.status = 400;
        res.set_content(error.dump(), "application/json");
        return;
    }

    Tensor embeddings;
    try {
        std::lock_guard<std::mutex> lock(model_mutex_);
        if (!model_) {
            throw std::runtime_error("Model unloaded during request");
        }
        embeddings = ForwardEmbeddings(input.input);
        request_count_++;
    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Embedding inference failed: ") +
                                e.what()},
                {"type", "server_error"},
                {"code", "inference_error"}
            }}
        };
        res.status = 500;
        res.set_content(error.dump(), "application/json");
        return;
    }

    try {
        const auto output = BuildEmbeddingOutputResponse(
            embeddings, input.sample_ids, input.class_ids);
        auto response = EmbeddingOutputResponseToJson<FloatJson>(output);
        auto end_time = std::chrono::high_resolution_clock::now();
        response["latency_ms"] = std::chrono::duration<double, std::milli>(
            end_time - start_time).count();
        res.set_content(response.dump(), "application/json");
    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Failed to format embeddings: ") +
                                e.what()},
                {"type", "server_error"},
                {"code", "output_format_error"}
            }}
        };
        res.status = 500;
        res.set_content(error.dump(), "application/json");
    }
}

Tensor LocalInferenceServer::ForwardEmbeddings(const Tensor& input) {
    served_lengths_.Give(*model_, input);
    Tensor embeddings = embedding_modules_ > 0 ? model_->ForwardModules(input, 0, embedding_modules_) : model_->Forward(input);
    (void)embeddings.ReadData();  // the device may do the work only now, with the model to itself
    return embeddings;
}

Tensor LocalInferenceServer::AsTrained(Tensor rows) const {
    if (picture_shape_.empty()) return rows;
    try {
        return SpatialBatchFromRows(rows, picture_shape_);
    } catch (const std::invalid_argument&) {
        const auto size = [this](size_t dimension) { return std::to_string(picture_shape_.at(dimension)); };
        throw std::invalid_argument("the model takes [N, " + size(0) + ", " + size(1) + ", " + size(2) +
                                    "] (height, width, channels), or N rows of the same numbers in that order");
    }
}

void LocalInferenceServer::HandlePairScore(const httplib::Request& req,
                                           httplib::Response& res) {
    auto start_time = std::chrono::high_resolution_clock::now();

    if (!HasModel()) {
        json error = {
            {"error", {
                {"message", "No model loaded"},
                {"type", "server_error"},
                {"code", "no_model"}
            }}
        };
        res.status = 503;
        res.set_content(error.dump(), "application/json");
        return;
    }

    json request_body;
    try {
        request_body = json::parse(req.body);
    } catch (const json::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Invalid JSON: ") + e.what()},
                {"type", "invalid_request_error"},
                {"code", "parse_error"}
            }}
        };
        res.status = 400;
        res.set_content(error.dump(), "application/json");
        return;
    }

    MetricPairScoreInferenceInput input;
    try {
        input = ParseMetricPairScoreInferenceInput(request_body);
        std::lock_guard<std::mutex> lock(model_mutex_);
        input.input_a = AsTrained(std::move(input.input_a));
        input.input_b = AsTrained(std::move(input.input_b));
    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Failed to parse pair-score input: ") +
                                e.what()},
                {"type", "invalid_request_error"},
                {"code", "invalid_input"}
            }}
        };
        res.status = 400;
        res.set_content(error.dump(), "application/json");
        return;
    }

    Tensor embedding_a;
    Tensor embedding_b;
    try {
        std::lock_guard<std::mutex> lock(model_mutex_);
        if (!model_) {
            throw std::runtime_error("Model unloaded during request");
        }
        embedding_a = ForwardEmbeddings(input.input_a);
        embedding_b = ForwardEmbeddings(input.input_b);
        request_count_++;
    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Pair-score inference failed: ") +
                                e.what()},
                {"type", "server_error"},
                {"code", "inference_error"}
            }}
        };
        res.status = 500;
        res.set_content(error.dump(), "application/json");
        return;
    }

    // The model's Pair Score Output settings: its mode when the request names
    // none, and same / different when the request's mode is the model's.
    if (pair_score_defaults_ && !input.has_score_mode) {
        input.score_mode = pair_score_defaults_->mode;
    }
    try {
        auto output = BuildPairScoreOutputResponse(
            embedding_a,
            embedding_b,
            input.score_mode,
            input.sample_id_a,
            input.sample_id_b,
            input.class_id_a,
            input.class_id_b);
        if (pair_score_defaults_ && input.score_mode == pair_score_defaults_->mode) {
            ApplyPairScoreThreshold(output, pair_score_defaults_->threshold);
        }
        json response = PairScoreOutputResponseToJson(output);
        auto end_time = std::chrono::high_resolution_clock::now();
        response["latency_ms"] = std::chrono::duration<double, std::milli>(
            end_time - start_time).count();
        res.set_content(response.dump(), "application/json");
    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Failed to format pair scores: ") +
                                e.what()},
                {"type", "server_error"},
                {"code", "output_format_error"}
            }}
        };
        res.status = 500;
        res.set_content(error.dump(), "application/json");
    }
}

void LocalInferenceServer::HandleGenerate(const httplib::Request& req, httplib::Response& res) {
    auto start_time = std::chrono::high_resolution_clock::now();

    if (!HasModel()) {
        json error = {
            {"error", {
                {"message", "No model loaded"},
                {"type", "server_error"},
                {"code", "no_model"}
            }}
        };
        res.status = 503;
        res.set_content(error.dump(), "application/json");
        return;
    }

    json request_body;
    try {
        request_body = json::parse(req.body);
    } catch (const json::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Invalid JSON: ") + e.what()},
                {"type", "invalid_request_error"},
                {"code", "parse_error"}
            }}
        };
        res.status = 400;
        res.set_content(error.dump(), "application/json");
        return;
    }

    if (!request_body.contains("input") || !request_body["input"].is_string()) {
        json error = {
            {"error", {
                {"message", "Missing required string field: input"},
                {"type", "invalid_request_error"},
                {"code", "missing_field"}
            }}
        };
        res.status = 400;
        res.set_content(error.dump(), "application/json");
        return;
    }

    size_t max_new_tokens = 16;
    if (request_body.contains("max_new_tokens")) {
        if (!request_body["max_new_tokens"].is_number_unsigned()) {
            json error = {
                {"error", {
                    {"message", "max_new_tokens must be an unsigned integer"},
                    {"type", "invalid_request_error"},
                    {"code", "invalid_parameter"}
                }}
            };
            res.status = 400;
            res.set_content(error.dump(), "application/json");
            return;
        }
        max_new_tokens = request_body["max_new_tokens"].get<size_t>();
        if (max_new_tokens == 0) {
            json error = {
                {"error", {
                    {"message", "max_new_tokens must be greater than 0"},
                    {"type", "invalid_request_error"},
                    {"code", "invalid_parameter"}
                }}
            };
            res.status = 400;
            res.set_content(error.dump(), "application/json");
            return;
        }
        if (max_new_tokens > 256) {
            max_new_tokens = 256;
        }
    }

    try {
        std::lock_guard<std::mutex> lock(model_mutex_);
        if (!model_) {
            throw std::runtime_error("Model unloaded during request");
        }
        if (!language_model_contract_.compatible) {
            json error = {
                {"error", {
                    {"message", std::string("Text generation unavailable: ") +
                                    language_model_contract_.error},
                    {"type", "invalid_request_error"},
                    {"code", "generation_contract_error"}
                }}
            };
            res.status = 400;
            res.set_content(error.dump(), "application/json");
            return;
        }
        if (!text_tokenizer_) {
            throw std::runtime_error(
                "text generation requires packaged tokenizer metadata");
        }

        const std::vector<int64_t> prompt_ids =
            EncodeTextTokenIdsForGeneration(
                *text_tokenizer_,
                request_body["input"].get<std::string>());
        const auto prompt_contract = ValidateLanguageModelPromptIds(
            prompt_ids,
            language_model_contract_.max_sequence_length);
        if (!prompt_contract.compatible) {
            json error = {
                {"error", {
                    {"message", std::string("Invalid prompt: ") +
                                    prompt_contract.error},
                    {"type", "invalid_request_error"},
                    {"code", "invalid_prompt"}
                }}
            };
            res.status = 400;
            res.set_content(error.dump(), "application/json");
            return;
        }

        int64_t eos_token_id = language_model_contract_.eos_token_id;
        if (request_body.contains("eos_token_id")) {
            if (!request_body["eos_token_id"].is_number_integer()) {
                json error = {
                    {"error", {
                        {"message", "eos_token_id must be an integer"},
                        {"type", "invalid_request_error"},
                        {"code", "invalid_parameter"}
                    }}
                };
                res.status = 400;
                res.set_content(error.dump(), "application/json");
                return;
            }
            eos_token_id = request_body["eos_token_id"].get<int64_t>();
        }
        if (eos_token_id < -1) {
            json error = {
                {"error", {
                    {"message", "eos_token_id must be -1 or greater"},
                    {"type", "invalid_request_error"},
                    {"code", "invalid_parameter"}
                }}
            };
            res.status = 400;
            res.set_content(error.dump(), "application/json");
            return;
        }

        LanguageModelGenerationConfig generation_config;
        generation_config.max_new_tokens = max_new_tokens;
        generation_config.max_context_tokens = language_model_contract_.max_sequence_length;
        generation_config.keep_steps = false;
        generation_config.reuse_cache = &cached_token_ids_;
        generation_config.should_cancel = req.is_connection_closed;
        generation_config.eos_token_id = eos_token_id;
        // The padding token is never written unless the request lists what to
        // block itself (an empty list blocks nothing).
        generation_config.blocked_token_ids =
            BlockedGenerationTokenIds(static_cast<int64_t>(text_tokenizer_->GetPadId()), eos_token_id);
        generation_config.include_prompt = true;

        // Decoding options: the same knobs the training previews have. Greedy
        // stays the default. A tool-calling model that ends its turn under
        // sampling can loop under greedy ("pattern: fn fn fn ..."), so a client
        // must be able to ask for sampling, a repetition penalty and stop texts.
        std::string decoding = "greedy";
        std::vector<std::string> stop_texts;
        uint32_t seed = 5489u;
        {
            std::string problem;
            const auto number = [&](const char* key, float& out, float low, float high) {
                if (!request_body.contains(key) || !problem.empty()) return;
                if (!request_body[key].is_number()) { problem = std::string(key) + " must be a number"; return; }
                const float value = request_body[key].get<float>();
                if (value < low || value > high) {
                    problem = std::string(key) + " must be between " + std::to_string(low) + " and " + std::to_string(high);
                    return;
                }
                out = value;
            };
            const auto count = [&](const char* key, size_t& out) {
                if (!request_body.contains(key) || !problem.empty()) return;
                if (!request_body[key].is_number_unsigned()) { problem = std::string(key) + " must be an unsigned integer"; return; }
                out = request_body[key].get<size_t>();
            };
            if (request_body.contains("decoding")) {
                if (!request_body["decoding"].is_string()) problem = "decoding must be \"greedy\" or \"sampling\"";
                else decoding = request_body["decoding"].get<std::string>();
                if (decoding != "greedy" && decoding != "sampling") problem = "decoding must be \"greedy\" or \"sampling\"";
            }
            number("temperature", generation_config.temperature, 0.01f, 10.0f);
            number("top_p", generation_config.top_p, 0.01f, 1.0f);
            number("min_p", generation_config.min_p, 0.0f, 1.0f);
            number("repetition_penalty", generation_config.repetition_penalty, 1.0f, 5.0f);
            number("frequency_penalty", generation_config.frequency_penalty, 0.0f, 2.0f);
            number("presence_penalty", generation_config.presence_penalty, 0.0f, 2.0f);
            count("top_k", generation_config.top_k);
            count("no_repeat_ngram_size", generation_config.no_repeat_ngram_size);
            if (request_body.contains("seed") && problem.empty()) {
                if (!request_body["seed"].is_number_unsigned()) problem = "seed must be an unsigned integer";
                else seed = static_cast<uint32_t>(request_body["seed"].get<uint64_t>());
            }
            if (request_body.contains("blocked_token_ids") && problem.empty()) {
                const auto& ids = request_body["blocked_token_ids"];
                if (!ids.is_array() || ids.size() > 64) {
                    problem = "blocked_token_ids must be an array of at most 64 token IDs";
                } else {
                    generation_config.blocked_token_ids.clear();
                    for (const auto& id : ids) {
                        if (!id.is_number_unsigned()) { problem = "blocked_token_ids must hold unsigned integers"; break; }
                        generation_config.blocked_token_ids.push_back(static_cast<int64_t>(id.get<uint64_t>()));
                    }
                }
            }
            if (request_body.contains("stop") && problem.empty()) {
                if (!request_body["stop"].is_array() || request_body["stop"].size() > 8) {
                    problem = "stop must be an array of at most 8 strings";
                } else {
                    for (const auto& item : request_body["stop"]) {
                        if (!item.is_string() || item.get<std::string>().empty()) { problem = "stop must hold non-empty strings"; break; }
                        stop_texts.push_back(item.get<std::string>());
                    }
                }
            }
            if (problem.empty()) {
                generation_config.sampling_mode = decoding == "sampling"
                    ? LanguageModelSamplingMode::Multinomial
                    : LanguageModelSamplingMode::Greedy;
                const auto config_problems = ValidateLanguageModelGenerationConfig(generation_config);
                for (const auto& message : config_problems) problem += (problem.empty() ? "" : "; ") + message;
            }
            if (!problem.empty()) {
                json error = {
                    {"error", {
                        {"message", problem},
                        {"type", "invalid_request_error"},
                        {"code", "invalid_parameter"}
                    }}
                };
                res.status = 400;
                res.set_content(error.dump(), "application/json");
                return;
            }
        }
        if (!stop_texts.empty()) {
            // Checked on the new tokens after each step: the decoded text
            // holds a stop text. The reply keeps the text up to and including
            // it; the client trims.
            const auto* tokenizer = text_tokenizer_.get();
            generation_config.stop_check = [tokenizer, stop_texts](const std::vector<int64_t>& new_tokens) {
                const std::string text = DecodeGeneratedTokenIds(*tokenizer, new_tokens);
                for (const auto& stop : stop_texts)
                    if (text.find(stop) != std::string::npos) return true;
                return false;
            };
        }

        const LanguageModelGenerationResult generation =
            GenerateTokenIdsWithReport(*model_, prompt_ids, generation_config, seed);
        if (generation.stop_reason == LanguageModelGenerationStopReason::UserCancelled) return;  // nobody reads an answer
        const std::vector<int64_t>& generated_ids = generation.token_ids;
        const std::vector<int64_t>& new_token_ids = generation.new_token_ids;

        request_count_++;

        auto end_time = std::chrono::high_resolution_clock::now();
        double latency_ms = std::chrono::duration<double, std::milli>(
            end_time - start_time).count();

        json response = {
            {"text", DecodeGeneratedTokenIds(*text_tokenizer_, generated_ids)},
            {"new_text", DecodeGeneratedTokenIds(*text_tokenizer_, new_token_ids)},
            {"prompt_token_ids", prompt_ids},
            {"generated_token_ids", generated_ids},
            {"new_token_ids", new_token_ids},
            {"eos_token_id", eos_token_id},
            {"blocked_token_ids", generation_config.blocked_token_ids},
            {"max_new_tokens", max_new_tokens},
            {"decoding", decoding},
            {"stop_reason", LanguageModelGenerationStopReasonName(generation.stop_reason)},
            {"latency_ms", latency_ms}
        };

        // A generated byte token can be part of a character only, which JSON
        // text cannot hold: it becomes U+FFFD (the token IDs keep it).
        res.set_content(response.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& e) {
        json error = {
            {"error", {
                {"message", std::string("Generation failed: ") + e.what()},
                {"type", "server_error"},
                {"code", "generation_error"}
            }}
        };
        res.status = 500;
        res.set_content(error.dump(), "application/json");
        return;
    }
}

} // namespace cyxwiz
