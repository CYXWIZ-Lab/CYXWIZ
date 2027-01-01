// local_inference_server.h - Embedded HTTP inference server for the Engine
#pragma once

#include <optional>
#include "core/metric_learning_inference_outputs.h"
#include "core/model_decision.h"
#include "core/sequence_model_input.h"
#include "bert_encoder_inference_contract.h"
#include "language_model_inference_contract.h"

#include <string>
#include <memory>
#include <thread>
#include <atomic>
#include <vector>
#include <mutex>

// Forward declare httplib to avoid including in header
namespace httplib {
class Server;
struct Request;
struct Response;
}

namespace cyxwiz {

// Forward declare
class SequentialModel;
class Tokenizer;
struct ExecutionDeviceContext;
struct TableInputContract;

/**
 * LocalInferenceServer - Embedded HTTP server for model inference
 *
 * Provides REST API endpoints for running inference on loaded models
 * directly within the Engine process, without requiring a Server Node.
 * It answers the programs of this computer only: not the network, no website.
 *
 * Endpoints:
 *   GET  /health       - Health check
 *   GET  /v1/model     - Model info (architecture, layers)
 *   POST /v1/predict   - Run inference
 *   POST /v1/embeddings - Run embedding extraction inference
 *   POST /v1/pair-score - Score pairs through the loaded embedding model
 *   POST /v1/generate  - Text generation for packaged text models (greedy or sampling, stop texts)
 */
class LocalInferenceServer {
public:
    LocalInferenceServer();
    ~LocalInferenceServer();

    // Non-copyable
    LocalInferenceServer(const LocalInferenceServer&) = delete;
    LocalInferenceServer& operator=(const LocalInferenceServer&) = delete;

    /**
     * Load a model from file for inference. Call LoadModel, UnloadModel,
     * Start and Stop on the owning thread. Stop before changing the model.
     * @param model_path Path to .cyxmodel file
     * @return true if loaded successfully
     */
    bool LoadModel(const std::string& model_path);

    /**
     * Unload the current model. While serving, the model stays loaded and
     * GetLastError explains why the operation was refused.
     */
    void UnloadModel();

    /**
     * Check if a model is loaded
     */
    bool HasModel() const { return has_model_; }

    /**
     * Start serving on the specified port of this computer (127.0.0.1 and ::1);
     * waits until both listen.
     * Call Start/Stop from the owning thread.
     * @param port Port number (e.g., 8080), or 0 for an available port
     * @return true if started successfully
     */
    bool Start(int port);

    /**
     * Stop the server
     */
    void Stop();

    /**
     * Check if server is running
     */
    bool IsRunning() const { return running_.load(); }

    /**
     * Get the current port
     */
    int GetPort() const { return port_; }

    /**
     * Get the loaded model path
     */
    const std::string& GetModelPath() const { return model_path_; }

    /**
     * Get the model name (filename without path)
     */
    std::string GetModelName() const;

    /**
     * Get total request count
     */
    uint64_t GetRequestCount() const { return request_count_.load(); }

    /**
     * Get last error message
     */
    const std::string& GetLastError() const { return last_error_; }

    /**
     * Get endpoint URL
     */
    std::string GetEndpointUrl() const;

private:
    friend struct LocalInferenceServerTestAccess;
    bool PrepareModelChange();

    // HTTP handlers
    void HandleHealth(const httplib::Request& req, httplib::Response& res);
    void HandleModelInfo(const httplib::Request& req, httplib::Response& res);
    void HandlePredict(const httplib::Request& req, httplib::Response& res);
    void HandleEmbeddings(const httplib::Request& req, httplib::Response& res);
    void HandlePairScore(const httplib::Request& req, httplib::Response& res);
    void HandleGenerate(const httplib::Request& req, httplib::Response& res);

    struct Listener {
        std::unique_ptr<httplib::Server> server;
        std::thread thread;
    };
    bool Listen(const char* address);  // false: another program has the port there
    void CloseListeners();
    void RegisterRoutes(httplib::Server& server);

private:
    std::vector<Listener> listeners_;
    // Published with the model before Start, immutable until Stop joins.
    std::unique_ptr<const ExecutionDeviceContext> model_context_;
    std::unique_ptr<SequentialModel> model_;
    std::unique_ptr<Tokenizer> text_tokenizer_;
    bool has_text_vocabulary_ = false;
    LanguageModelPackageContract language_model_contract_;
    BertEncoderPackageContract bert_encoder_contract_;
    bool has_sequence_model_ = false;
    bool has_sequence_token_vocabulary_ = false;
    bool has_sequence_pos_vocabulary_ = false;
    bool has_sequence_tag_vocabulary_ = false;
    bool sequence_batch_first_ = true;
    // The model's lengths contract (TOFIX242 2.5i): every forward of token
    // ids gives the reading modules each row's length.
    ServedSequenceLengths served_lengths_;
    // The modules up to the layer that gives the embedding; 0: all of them.
    size_t embedding_modules_ = 0;
    // One forward for embeddings, up to that layer; model_mutex_ held.
    Tensor ForwardEmbeddings(const Tensor& input);
    // Height, width and channels of one sample, for a model that takes it like that; else empty.
    std::vector<size_t> picture_shape_;
    // Parsed once, published alongside the loaded model until Stop joins.
    std::unique_ptr<const TableInputContract> table_input_;
    std::string table_input_problem_;
    // A request's rows as the first layer had them in training. Throws when they are no such samples.
    Tensor AsTrained(Tensor rows) const;
    // The tokens of the last text that the model's key/value cache still holds: a chat sends all
    // of itself again with each message, and only its end is read. model_mutex_ held.
    std::vector<int64_t> cached_token_ids_;
    bool sequence_create_causal_lm_targets_ = false;
    size_t sequence_max_sequence_length_ = 0;
    int64_t sequence_word_pad_id_ = 0;
    int64_t sequence_pos_pad_id_ = 0;
    int64_t sequence_tag_ignore_index_ = -100;
    int64_t sequence_target_ignore_index_ = -100;
    std::vector<std::string> sequence_token_vocabulary_;
    std::vector<std::string> sequence_pos_vocabulary_;
    std::vector<std::string> sequence_tag_vocabulary_;
    // Pair Score Output settings saved with the model (TOFIX140 A5).
    std::optional<PairScoreDefaults> pair_score_defaults_;
    // The package's kept threshold / calibration (TOFIX129 D11): /v1/predict
    // adds probabilities and the predicted class with it.
    std::optional<ModelDecision> decision_;

    std::string model_path_;
    std::atomic<bool> has_model_{false};  // for whoever asks while the model works
    int port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> request_count_{0};
    std::string last_error_;
    mutable std::mutex model_mutex_;
};

} // namespace cyxwiz
