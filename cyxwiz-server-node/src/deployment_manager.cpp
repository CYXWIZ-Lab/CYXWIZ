#include "deployment_manager.h"

#include "core/lent_devices.h"
#include "core/lent_memory.h"
#include "core/path_text.h"
#include "node_job_route.h"

#include <cyxwiz/device.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <random>

namespace cyxwiz::servernode {

namespace {

namespace fs = std::filesystem;

std::int64_t Now() { return static_cast<std::int64_t>(std::time(nullptr)); }

std::string NewId() {
    static thread_local std::mt19937_64 numbers{std::random_device{}()};
    return fmt::format("dep_{:016x}", numbers());
}

// What tells a file from the one that was there before
void Look(core::ServedModel& model) {
    std::error_code ec;
    const auto path = cyxwiz::PathFromText(model.path);
    const auto bytes = fs::file_size(path, ec);
    model.file_bytes = ec ? 0 : bytes;
    const auto time = fs::last_write_time(path, ec);
    model.file_time = ec ? 0 : time.time_since_epoch().count();
}

// CyxWiz models run where jobs do. The others go to a card when it is an NVIDIA
// one and their runtime was built for it, and else to the processor.
ModelPlace PlaceFor(const core::ServedModel& model) {
    const auto route = NodeJobRoute();
    if (!route) return {};
    const ModelPlace jobs{route->type, route->device_id};
    const bool card = jobs.type == cyxwiz::DeviceType::CUDA;
    if (model.format == "cyxmodel" || (model.format == "onnx" && card && ONNXLoader::HasCuda()) ||
        (model.format == "gguf" && card && model.gpu_layers > 0 && GGUFLoader::HasGraphics())) {
        return jobs;
    }
    return {};
}

std::string DeviceName(ModelPlace place) {
    const auto name = cyxwiz::DeviceDisplayName(core::NodeDeviceName(place.type, place.device_id));
    return !name.empty() ? name : place.type == cyxwiz::DeviceType::CPU ? "Processor" : "Graphics card";
}

core::ModelClaim ClaimOf(const ServedModelInfo& info, std::uint64_t bytes) {
    return {info.model.id, info.place.type, info.place.device_id, bytes};
}

}  // namespace

void DeploymentManager::SetOnChange(std::function<void()> on_change) {
    std::lock_guard<std::mutex> lock(mutex_);
    on_change_ = std::move(on_change);
}

void DeploymentManager::Changed() const {
    std::function<void()> on_change;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        on_change = on_change_;
    }
    if (on_change) on_change();
}

void DeploymentManager::Remember() {
    if (!serving_) return;  // they left the list to come back: one that still loaded then has nothing to add
    std::vector<core::ServedModel> models;
    for (const auto& served : models_) models.push_back(served->info.model);
    memory_.Change([&](core::NodeMemory& memory) { memory.models = std::move(models); });
}

std::shared_ptr<DeploymentManager::Served> DeploymentManager::Find(const std::string& id_or_name) const {
    for (const auto& served : models_) {
        if (served->info.model.id == id_or_name) return served;
    }
    for (const auto& served : models_) {
        if (served->info.model.name == id_or_name) return served;
    }
    return nullptr;
}

bool DeploymentManager::Serving() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return serving_;
}

void DeploymentManager::SetServing(bool on, bool anew) {
    std::vector<std::shared_ptr<Served>> gone;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (serving_ == on) return;
        serving_ = on;
        if (anew) Remember();
        if (on) {
            for (const auto& model : memory_.Get().models) {
                auto served = std::make_shared<Served>();
                served->info.model = model;
                served->as_remembered = true;
                // It has its memory before a job can come and before the node says what is free
                if (model.memory > 0) {
                    served->info.place = PlaceFor(model);
                    core::TakeForModelAgain(ClaimOf(served->info, model.memory));
                }
                models_.push_back(served);
                Start(served);
            }
        } else {
            gone.swap(models_);
            for (const auto& served : gone) served->leaves = true;  // all at once: none begins to load now
        }
    }
    for (const auto& served : gone) End(served);
    Changed();
}

// Those that come back load one after another: loading can take more memory than having the model
bool DeploymentManager::IsItsTurn(const Served& served) const {
    if (!served.as_remembered) return true;
    for (const auto& other : models_) {
        if (other.get() == &served) return true;
        if (other->as_remembered && other->info.state == ModelState::Loading) return false;
    }
    return true;
}

void DeploymentManager::NextTurn() const {
    for (const auto& served : models_) served->news.notify_all();
}

DeploymentManager::Taken DeploymentManager::Serve(core::ServedModel model) {
    const auto refuse = [&](std::string problem) {
        spdlog::warn("Model {} is not served: {}", model.path, problem);
        return Taken{{}, std::move(problem)};
    };
    auto path = cyxwiz::PathFromText(model.path);
    std::error_code ec;
    if (model.path.empty() || !fs::exists(path, ec)) return refuse("There is no file " + model.path + " on this computer.");
    path = fs::absolute(path, ec);
    model.path = cyxwiz::PathText(path);

    auto extension = cyxwiz::PathText(path.extension());
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    model.format = extension.empty() ? "" : extension.substr(1);
    if (!ModelLoaderFactory::IsFormatSupported(model.format)) {
        return refuse("The node serves .cyxmodel, .onnx and .gguf files.");
    }
    Look(model);
    if (model.name.empty() && model.format == "cyxmodel") model.name = CyxWizLoader::NameIn(model.path);
    if (model.name.empty()) model.name = cyxwiz::PathText(path.stem());

    std::shared_ptr<Served> failed;
    std::string id;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!serving_) return refuse("Serving models is switched off in this node's settings.");
        // The next try with a file that failed takes its place
        const auto earlier = std::find_if(models_.begin(), models_.end(), [&](const auto& served) {
            return served->info.state == ModelState::Failed && served->info.model.path == model.path;
        });
        if (earlier != models_.end()) {
            failed = *earlier;
            models_.erase(earlier);
        }
        const auto wanted = model.name;
        for (int number = 2; Find(model.name); ++number) model.name = wanted + " " + std::to_string(number);
        model.id = id = NewId();
        model.memory = 0;
        auto served = std::make_shared<Served>();
        served->info.model = std::move(model);
        models_.push_back(served);
        Remember();
        Start(served);
    }
    if (failed) End(failed);
    return {id, {}};
}

std::string DeploymentManager::TryAgain(const std::string& id_or_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto served = Find(id_or_name);
    if (!served) return "No model \"" + id_or_name + "\" is served here.";
    if (served->info.state != ModelState::Failed) return {};
    served->thread.join();  // it has ended, or is about to
    Look(served->info.model);
    served->as_remembered = false;
    served->info.state = ModelState::Loading;
    served->info.problem.clear();
    Remember();
    Start(served);
    return {};
}

DeploymentManager::Stopped DeploymentManager::Stop(const std::string& id_or_name) {
    Stopped stopped;
    std::shared_ptr<Served> served;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        served = Find(id_or_name);
        if (!served) return stopped;
        stopped = {true, served->info.model.name, served->info.memory};
        std::erase(models_, served);
        Remember();
    }
    End(served);
    spdlog::info("Model \"{}\" is not served any more", stopped.name);
    Changed();
    return stopped;
}

void DeploymentManager::Start(const std::shared_ptr<Served>& served) {
    served->thread = std::thread([this, served] { Work(served); });
}

void DeploymentManager::End(const std::shared_ptr<Served>& served) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        served->leaves = true;
        if (served->loader) served->loader->Leave();
    }
    served->news.notify_all();
    if (served->thread.joinable()) served->thread.join();
    core::GiveBackOfModel(served->info.model.id);
    std::lock_guard<std::mutex> lock(mutex_);
    NextTurn();
}

std::vector<ServedModelInfo> DeploymentManager::List() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<ServedModelInfo> list;
    for (const auto& served : models_) list.push_back(served->info);
    return list;
}

std::size_t DeploymentManager::Answering() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<std::size_t>(
        std::count_if(models_.begin(), models_.end(), [](const auto& served) { return served->info.state == ModelState::Answers; }));
}

ModelAnswer DeploymentManager::Run(const std::string& id_or_name, Tensors inputs, const std::function<bool()>& gone) {
    std::future<ModelAnswer> answer;
    std::shared_ptr<std::atomic<bool>> left;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto served = Find(id_or_name);
        if (!served) return {ModelAnswer::Kind::NoSuchModel, "No model \"" + id_or_name + "\" is served here."};
        const auto& info = served->info;
        if (info.state != ModelState::Answers) {
            return {ModelAnswer::Kind::NotReady,
                    info.state == ModelState::Loading ? "This model still loads." : "This model could not be loaded: " + info.problem,
                    info.model.id, info.model.name};
        }
        auto& request = served->waiting.emplace_back();
        request.inputs = std::move(inputs);
        answer = request.answer.get_future();
        left = request.left;
        served->news.notify_one();
    }
    while (gone && answer.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready) {
        if (!gone()) continue;
        *left = true;
        return {ModelAnswer::Kind::Failed, "The program that asked does not wait any more."};
    }
    return answer.get();
}

std::string DeploymentManager::Load(Served& served) {
    // Its own from here on: only this thread writes `model`, `place` and the loader
    core::ServedModel model;
    bool as_remembered = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        model = served.info.model;
        as_remembered = served.as_remembered;
    }
    std::error_code ec;
    if (!fs::exists(cyxwiz::PathFromText(model.path), ec)) return "Its file is gone: " + model.path;
    if (as_remembered) {
        auto now = model;
        Look(now);
        if (now.file_bytes != model.file_bytes || now.file_time != model.file_time) {
            return "Its file has changed since it was loaded here. Try again takes it as it is now: " + model.path;
        }
    }

    const auto load = [&](ModelPlace place, bool has_memory) -> std::string {
        auto created = ModelLoaderFactory::Create(model.format);
        if (auto* text = dynamic_cast<GGUFLoader*>(created.get())) {
            if (model.gpu_layers > 0) text->SetGPULayers(model.gpu_layers);
            if (model.context_size > 0) text->SetContextSize(model.context_size);
        }
        auto* loader = created.get();
        ServedModelInfo info;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            served.info.place = place;
            served.info.runs_on = DeviceName(place);
            served.loader = std::move(created);
            if (served.leaves) loader->Leave();
            info = served.info;
        }
        // ArrayFire's device is per thread, as for a job's
        const auto device = cyxwiz::Device(place.type, place.device_id).ActivateExact(false);
        if (!device.success) return "Its device cannot be used: " + device.message;

        const auto take = [&](std::uint64_t bytes) {
            return has_memory ? core::KeepForModel(ClaimOf(info, bytes)) : core::TakeForModel(ClaimOf(info, bytes), Now());
        };
        // One that comes back loads in what it had. More than that is needed only for a moment, and the
        // others that come back wait for their turn.
        const auto to_load = loader->MemoryToLoad(model.path);
        if (to_load == 0) return loader->Problem();
        const auto before = has_memory ? model.memory : to_load;
        if (auto problem = take(before); !problem.empty()) return problem;
        Changed();
        if (!loader->Load(model.path, place)) return loader->Problem();
        const auto memory = loader->GetMemoryUsage();
        if (auto problem = take(memory); !problem.empty()) return problem;
        if (memory != before) Changed();

        std::lock_guard<std::mutex> lock(mutex_);
        served.info.memory = served.info.model.memory = memory;
        served.info.rows_at_once = loader->RowsAtOnce();
        served.info.inputs = loader->GetInputSpecs();
        served.info.outputs = loader->GetOutputSpecs();
        return {};
    };

    const auto place = PlaceFor(model);
    auto problem = load(place, as_remembered && model.memory > 0);
    if (!problem.empty() && model.format == "onnx" && place != ModelPlace{} && !served.leaves) {
        // Older cards load a model and then cannot run it
        spdlog::warn("Model \"{}\" does not run on {} ({}). It goes to the processor.", model.name, DeviceName(place), problem);
        problem = load({}, as_remembered && model.memory > 0);
    }
    return problem;
}

void DeploymentManager::Work(const std::shared_ptr<Served>& served) {
    std::unique_lock<std::mutex> lock(mutex_);
    served->news.wait(lock, [&] { return served->leaves || IsItsTurn(*served); });
    if (served->leaves) return;
    lock.unlock();

    std::string problem;
    try {
        problem = Load(*served);
    } catch (const std::exception& e) {
        problem = e.what();
    }

    lock.lock();
    auto& info = served->info;
    if (problem.empty()) {
        info.state = ModelState::Answers;
        info.since = Now();
        Remember();
        NextTurn();
        spdlog::info("Model \"{}\" answers on {}, with about {} MB", info.model.name, info.runs_on, info.memory / core::kMegabyte);
        while (true) {
            served->news.wait(lock, [&] { return served->leaves || !served->waiting.empty(); });
            if (served->leaves) break;
            auto request = std::move(served->waiting.front());
            served->waiting.pop_front();
            if (*request.left) continue;
            lock.unlock();
            Answer(*served, std::move(request));
            lock.lock();
        }
        for (auto& request : served->waiting) {
            request.answer.set_value({ModelAnswer::Kind::NotReady, "This model was stopped.", info.model.id, info.model.name});
        }
        served->waiting.clear();
    }

    // What it has goes back here, on the thread of its device
    auto loader = std::move(served->loader);
    lock.unlock();
    if (loader) loader->Unload();
    loader.reset();
    if (problem.empty()) return;

    core::GiveBackOfModel(info.model.id);
    Changed();
    // The last it does: whoever sees it failed can wait for this thread with the lock
    lock.lock();
    if (served->leaves) return;
    spdlog::error("Model \"{}\" could not be loaded: {}", info.model.name, problem);
    info.memory = info.model.memory = 0;
    info.problem = std::move(problem);
    info.state = ModelState::Failed;
    Remember();
    NextTurn();
}

void DeploymentManager::Answer(Served& served, Request request) {
    ModelAnswer answer;
    const auto start = std::chrono::steady_clock::now();
    served.loader->AskedBy(request.left);
    if (served.loader->Infer(request.inputs, answer.outputs)) {
        answer.kind = ModelAnswer::Kind::Given;
    } else {
        answer.kind = served.loader->WrongRequest() ? ModelAnswer::Kind::WrongRequest : ModelAnswer::Kind::Failed;
        answer.problem = served.loader->Problem();
        answer.outputs.clear();
    }
    answer.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& info = served.info;
        answer.id = info.model.id;
        answer.name = info.model.name;
        if (!info.outputs.empty()) answer.first_output = info.outputs.front().name;
        if (answer.Given() && !*request.left) {
            ++info.requests;
            info.last_request = Now();
            info.mean_ms += (answer.ms - info.mean_ms) / static_cast<double>(info.requests);
        }
        if (answer.kind == ModelAnswer::Kind::Failed) {
            spdlog::warn("Model \"{}\" could not answer a request: {}", info.model.name, answer.problem);
        }
    }
    request.answer.set_value(std::move(answer));
}

}  // namespace cyxwiz::servernode
