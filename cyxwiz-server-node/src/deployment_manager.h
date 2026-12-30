// deployment_manager.h - the models that this node serves to its owner's own programs
#pragma once

#include "core/node_memory.h"
#include "model_loader.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cyxwiz::servernode {

enum class ModelState { Loading, Answers, Failed };

// A served model, as it is at this moment
struct ServedModelInfo {
    core::ServedModel model;
    ModelState state = ModelState::Loading;
    std::string problem;       // why it failed, for its owner
    std::string runs_on;       // the device's name; empty: not known yet
    ModelPlace place;
    std::uint64_t memory = 0;  // in bytes: it, and what a request needs besides; 0: it has none
    std::int64_t since = 0;    // it answers since then (Unix time)
    std::uint64_t requests = 0;
    std::int64_t last_request = 0;
    double mean_ms = 0;        // of the requests it answered
    std::size_t rows_at_once = 0;
    std::vector<TensorSpec> inputs;
    std::vector<TensorSpec> outputs;
};

using Tensors = std::unordered_map<std::string, cyxwiz::Tensor>;

struct ModelAnswer {
    enum class Kind { Given, NoSuchModel, NotReady, WrongRequest, Failed };
    Kind kind = Kind::Failed;
    std::string problem;
    std::string id{};  // of the model that was asked
    std::string name{};
    Tensors outputs{};
    std::string first_output{};  // the first that the model lists
    double ms = 0;     // the model's own time
    bool Given() const { return kind == Kind::Given; }
};

class DeploymentManager {
public:
    explicit DeploymentManager(core::NodeMemoryFile& memory) : memory_(memory) {}
    ~DeploymentManager() { SetServing(false); }

    // Called after what models take has changed, on any thread
    void SetOnChange(std::function<void()> on_change);

    // Off: every model leaves the memory, and is remembered. On: those come back.
    // The node starts with it off, and `anew` forgets them.
    void SetServing(bool on, bool anew = false);
    bool Serving() const;

    struct Taken {
        std::string id;       // empty: refused
        std::string problem;  // why
    };
    // Loads a model on a thread of its own and serves it. Its id and a free name are given to it.
    Taken Serve(core::ServedModel model);
    // For one that failed: again, with its file as it is now. Returns why not; empty: it loads.
    std::string TryAgain(const std::string& id_or_name);
    struct Stopped {
        bool found = false;
        std::string name;
        std::uint64_t memory = 0;  // that is free again
    };
    // Takes a model off the list and out of the memory. Requests that wait for it are told.
    Stopped Stop(const std::string& id_or_name);

    std::vector<ServedModelInfo> List() const;
    std::size_t Answering() const;  // so many of them

    // Asks a model and waits for its answer. `gone`, when given, is asked now and then whether the
    // caller still waits: a text that nobody reads is not written to its end.
    ModelAnswer Run(const std::string& id_or_name, Tensors inputs, const std::function<bool()>& gone = {});

private:
    struct Request {
        Tensors inputs;
        std::promise<ModelAnswer> answer;
        std::shared_ptr<std::atomic<bool>> left = std::make_shared<std::atomic<bool>>(false);  // its caller has
    };
    struct Served {
        ServedModelInfo info;
        bool as_remembered = false;  // its file has to be the one from before the restart
        std::atomic<bool> leaves{false};
        std::deque<Request> waiting;
        std::condition_variable news;
        std::unique_ptr<ModelLoader> loader;  // its thread's; for others only to Leave(), under the lock
        std::thread thread;
    };

    std::shared_ptr<Served> Find(const std::string& id_or_name) const;  // with the lock
    void Start(const std::shared_ptr<Served>& served);                  // with the lock
    void End(const std::shared_ptr<Served>& served);                    // without
    void Work(const std::shared_ptr<Served>& served);
    bool IsItsTurn(const Served& served) const;  // with the lock
    void NextTurn() const;                       // with the lock
    // Returns why it cannot be served; empty: it can
    std::string Load(Served& served);
    void Answer(Served& served, Request request);
    void Remember();  // with the lock
    void Changed() const;

    core::NodeMemoryFile& memory_;
    mutable std::mutex mutex_;  // over everything below, and every Served
    std::vector<std::shared_ptr<Served>> models_;  // in the order they came
    bool serving_ = false;
    std::function<void()> on_change_;
};

}  // namespace cyxwiz::servernode
