#include "mj_env_batch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <type_traits>

namespace cyxwiz::plugin::mujoco {

namespace {

std::string FormatSetting(double value, bool integer) {
    if (integer) return std::to_string(static_cast<long long>(value));
    std::string text = std::to_string(value);
    while (text.size() > 1 && text.back() == '0') text.pop_back();
    if (!text.empty() && text.back() == '.') text.pop_back();
    return text;
}

PluginEnvironmentSetting TaskSetting(const MjTaskSetting& setting) {
    PluginEnvironmentSetting s;
    s.key = setting.key;
    s.label = setting.label;
    s.default_value = FormatSetting(setting.default_value, setting.integer);
    s.description = setting.description;
    return s;
}

bool SameDraw(const MjEpisodeDraw& a, const MjEpisodeDraw& b) {
    return a.friction == b.friction && a.mass == b.mass && a.motor == b.motor;
}

constexpr size_t kFallsKept = 100;

// ---- the saved copies

// What a model step continues from: MuJoCo's integration state, less the Cartesian forces, which here only
// the Stress panel's hand sets (ApplyPushes)
constexpr int kSavedPhysics = mjSTATE_INTEGRATION & ~mjSTATE_XFRC_APPLIED;
// They start with "CXMJ" and the number of their layout, and end with the sum of their bytes
constexpr uint32_t kSavedMagic = 0x4A4D5843u;
constexpr uint32_t kSavedLayout = 1;

class SavedWriter {
public:
    explicit SavedWriter(std::vector<uint8_t>& out) : out_(out) {}
    template <class T> void Put(T value) {
        static_assert(std::is_arithmetic_v<T>);
        const auto* from = reinterpret_cast<const uint8_t*>(&value);
        out_.insert(out_.end(), from, from + sizeof(T));
    }
    template <class T> void Put(const T* values, size_t count) {
        static_assert(std::is_arithmetic_v<T>);
        const auto* from = reinterpret_cast<const uint8_t*>(values);
        out_.insert(out_.end(), from, from + count * sizeof(T));
    }

private:
    std::vector<uint8_t>& out_;
};

class SavedReader {
public:
    SavedReader(const uint8_t* from, size_t size) : at_(from), end_(from + size) {}
    template <class T> bool Take(T& value) {
        static_assert(std::is_arithmetic_v<T>);
        if (static_cast<size_t>(end_ - at_) < sizeof(T)) return false;
        std::memcpy(&value, at_, sizeof(T));
        at_ += sizeof(T);
        return true;
    }
    template <class T> bool Take(std::vector<T>& values, size_t count) {
        static_assert(std::is_arithmetic_v<T>);
        if (static_cast<size_t>(end_ - at_) / sizeof(T) < count) return false;
        values.resize(count);
        if (count > 0) std::memcpy(values.data(), at_, count * sizeof(T));
        at_ += count * sizeof(T);
        return true;
    }
    bool AtEnd() const { return at_ == end_; }

private:
    const uint8_t* at_;
    const uint8_t* end_;
};

// FNV-1a: bytes damaged on a disk are refused, not simulated
uint64_t SavedSum(const uint8_t* bytes, size_t size) {
    uint64_t sum = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < size; ++i) sum = (sum ^ bytes[i]) * 0x100000001B3ull;
    return sum;
}

// The settings that shape the copies' episodes, as one number. Not the threads: any number of them steps to
// the same numbers.
uint64_t SettingsSum(const MjRobustness& robust, const MjTaskValues& values) {
    std::vector<uint8_t> bytes;
    SavedWriter out(bytes);
    out.Put(static_cast<uint32_t>(robust.grounds.size()));
    for (const MjGroundKind kind : robust.grounds) out.Put(static_cast<int32_t>(kind));
    for (const double value :
         {robust.difficulty_from, robust.difficulty_to, robust.curriculum_mark, robust.push_every, robust.push_speed,
          robust.friction_percent, robust.mass_percent, robust.motor_percent, robust.throw_every, robust.throw_size_from,
          robust.throw_size_to, robust.throw_mass_from, robust.throw_mass_to, robust.throw_speed_from,
          robust.throw_speed_to})
        out.Put(value);
    out.Put(static_cast<uint8_t>(robust.look_ahead ? 1 : 0));
    out.Put(static_cast<int32_t>(robust.throw_shape ? static_cast<int32_t>(*robust.throw_shape) : -1));
    for (const auto& [key, value] : values) {
        if (key == "threads") continue;
        out.Put(key.data(), key.size());
        out.Put(static_cast<uint8_t>(0));
        out.Put(value);
    }
    return SavedSum(bytes.data(), bytes.size());
}

void PutGround(SavedWriter& out, const MjGround& ground) {
    out.Put(static_cast<int32_t>(ground.kind));
    out.Put(ground.difficulty);
    out.Put(ground.seed);
}

bool TakeGround(SavedReader& in, MjGround& ground) {
    int32_t kind = 0;
    if (!in.Take(kind) || !in.Take(ground.difficulty) || !in.Take(ground.seed)) return false;
    if (kind < 0 || kind > static_cast<int32_t>(MjGroundKind::Obstacles) || !std::isfinite(ground.difficulty)) return false;
    ground.kind = static_cast<MjGroundKind>(kind);
    return true;
}

void PutObjects(SavedWriter& out, const std::vector<MjThrownObject>& objects) {
    out.Put(static_cast<uint32_t>(objects.size()));
    for (const MjThrownObject& object : objects) {
        out.Put(static_cast<int32_t>(object.shape));
        for (const double size : object.size) out.Put(size);
        out.Put(object.mass);
    }
}

bool TakeObjects(SavedReader& in, std::vector<MjThrownObject>& objects) {
    uint32_t count = 0;
    if (!in.Take(count) || count > static_cast<uint32_t>(kMaxThrownObjects)) return false;
    objects.assign(count, MjThrownObject{});
    for (MjThrownObject& object : objects) {
        int32_t shape = 0;
        if (!in.Take(shape) || shape < 0 || shape >= kShapeCount) return false;
        object.shape = static_cast<MjShape>(shape);
        for (double& size : object.size)
            if (!in.Take(size) || !std::isfinite(size)) return false;
        for (int k = 0; k < ShapeSizes(object.shape); ++k)
            if (!(object.size[static_cast<size_t>(k)] > 0.0)) return false;
        if (!in.Take(object.mass) || !std::isfinite(object.mass) || !(object.mass > 0.0)) return false;
    }
    return true;
}

// One copy as it is saved
struct SavedCopy {
    MjRandom::Position random;
    int32_t steps = 0;
    int32_t next_slot = 0;
    double episode_return = 0.0;
    double next_push = 0.0;
    double next_throw = 0.0;
    MjEpisodeDraw draw;
    MjScene scene;
    std::vector<mjtNum> physics;
};

void PutCopy(SavedWriter& out, const SavedCopy& copy) {
    out.Put(copy.random.state);
    out.Put(static_cast<uint8_t>(copy.random.has_spare ? 1 : 0));
    out.Put(copy.random.spare);
    out.Put(copy.steps);
    out.Put(copy.next_slot);
    out.Put(copy.episode_return);
    out.Put(copy.next_push);
    out.Put(copy.next_throw);
    PutGround(out, copy.draw.ground);
    out.Put(copy.draw.friction);
    out.Put(copy.draw.mass);
    out.Put(copy.draw.motor);
    PutObjects(out, copy.draw.objects);
    PutGround(out, copy.scene.ground);
    PutObjects(out, copy.scene.objects);
    out.Put(static_cast<uint32_t>(copy.physics.size()));
    out.Put(copy.physics.data(), copy.physics.size());
}

// False for bytes that end early or hold what a copy never has. max_steps: the batch's episode limit (0: none)
bool TakeCopy(SavedReader& in, int max_steps, SavedCopy& copy) {
    uint8_t has_spare = 0;
    uint32_t numbers = 0;
    const auto factor = [](double value) { return std::isfinite(value) && value > 0.0; };
    if (!in.Take(copy.random.state) || !in.Take(has_spare) || has_spare > 1 || !in.Take(copy.random.spare) ||
        !in.Take(copy.steps) || !in.Take(copy.next_slot) || !in.Take(copy.episode_return) || !in.Take(copy.next_push) ||
        !in.Take(copy.next_throw) || !TakeGround(in, copy.draw.ground) || !in.Take(copy.draw.friction) ||
        !in.Take(copy.draw.mass) || !in.Take(copy.draw.motor) || !TakeObjects(in, copy.draw.objects) ||
        !TakeGround(in, copy.scene.ground) || !TakeObjects(in, copy.scene.objects) || !in.Take(numbers) ||
        !in.Take(copy.physics, numbers))
        return false;
    copy.random.has_spare = has_spare != 0;
    return std::isfinite(copy.random.spare) && copy.steps >= 0 && (max_steps <= 0 || copy.steps < max_steps) &&
           copy.next_slot >= 0 && copy.next_slot < kMaxThrownObjects && std::isfinite(copy.episode_return) &&
           std::isfinite(copy.next_push) && std::isfinite(copy.next_throw) && factor(copy.draw.friction) &&
           factor(copy.draw.mass) && factor(copy.draw.motor) &&
           // MuJoCo would take them and, at the next step, put the copy back at its start without a word
           std::all_of(copy.physics.begin(), copy.physics.end(), [](mjtNum number) { return std::isfinite(number); });
}

}  // namespace

MjEnvBatch* MjEnvBatch::Create(const MjTaskSpec& spec, const std::string& model_path,
                               const std::map<std::string, std::string>& settings, int count,
                               std::shared_ptr<MjViewSlot> view, std::string& error) {
    if (count < 1) {
        error = "Ask for at least one copy.";
        return nullptr;
    }
    std::unique_ptr<MjEnvBatch> batch(new MjEnvBatch());
    if (!ReadMjRobustness(settings, batch->robust_, error)) return nullptr;
    MjTaskValues values;
    if (!ReadMjTaskValues(spec, WithoutRobustness(settings), values, error)) return nullptr;

    // Through the scene builder: with no scene it is the model file as it is
    if (!batch->builder_.Load(model_path, error)) return nullptr;
    batch->base_.reset(batch->builder_.Build(MjScene{}, error), mj_deleteModel);
    if (!batch->base_) return nullptr;
    const MjRobotSize& robot = batch->builder_.Robot();
    batch->stress_.robot = robot;
    batch->task_ = spec.create(values);
    batch->task_->SetRobot(robot.nq, robot.nv);
    batch->count_ = count;
    batch->view_ = std::move(view);
    batch->model_path_ = model_path;
    batch->title_ = spec.name;
    batch->root_ = RobotRootBody(batch->base_.get(), robot);
    batch->task_observation_size_ = batch->task_->ObservationSize(batch->base_.get());
    batch->observation_size_ = batch->task_observation_size_ + (batch->robust_.look_ahead ? kLookAheadCount : 0);
    batch->action_size_ = static_cast<int>(batch->base_->nu);
    const int limit = static_cast<int>(values.at("max_episode_steps"));
    batch->max_episode_steps_ = limit > 0 ? limit : spec.max_episode_steps;
    batch->settings_sum_ = SettingsSum(batch->robust_, values);
    batch->models_.assign(count, batch->base_);
    batch->scenes_.assign(count, MjScene{});
    batch->draws_.assign(count, MjEpisodeDraw{});
    batch->profiles_.assign(count, GroundProfile(MjGround{}, batch->builder_.StartX()));
    for (int i = 0; i < count; ++i) {
        mjData* data = mj_makeData(batch->base_.get());
        if (!data) {
            error = "MuJoCo could not make the state of copy " + std::to_string(i) + " (out of memory?).";
            return nullptr;
        }
        batch->data_.push_back(data);
    }
    batch->random_.resize(count);
    batch->steps_.assign(count, 0);
    batch->returns_.assign(count, 0.0);
    batch->next_push_.assign(count, 0.0);
    batch->next_throw_.assign(count, 0.0);
    batch->next_slot_.assign(count, 0);
    batch->ended_return_.assign(count, 0.0);
    batch->fell_.assign(count, 0);
    batch->curriculum_.Start(batch->robust_, count);
    int threads = static_cast<int>(values.at("threads"));
    if (threads <= 0) threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    threads = std::min(threads, count);
    if (threads > 1) batch->pool_ = std::make_unique<MjWorkerPool>(threads);
    return batch.release();
}

MjEnvBatch::~MjEnvBatch() {
    ShowCopy(-1);
    ShowCopyAsGhost(-1, {});
    pool_.reset();  // no worker touches the data below any more
    for (size_t i = 0; i < data_.size(); ++i) mj_deleteData(data_[i]);
}

double MjEnvBatch::StepSeconds() const { return base_->opt.timestep * task_->FrameSkip(); }

bool MjEnvBatch::ShowCopy(int copy) {
    if (!view_) return false;
    std::lock_guard<std::mutex> lock(view_->mutex);
    if (copy < 0 || copy >= count_) {
        if (view_->owner == this) view_->owner = nullptr;
        shown_copy_ = -1;
        return copy < 0;
    }
    if (view_->owner != this && view_->ghost.owner) {  // a ghost belongs to the copy it was shown beside
        view_->ghost.owner = nullptr;
        ++view_->ghost.version;
    }
    view_->owner = this;
    view_->model_path = model_path_;
    view_->title = title_;
    view_->copy = copy;
    view_->state.clear();
    view_->episode = 1;
    view_->step = 0;
    view_->max_steps = max_episode_steps_;
    view_->step_seconds = StepSeconds();
    view_->episode_return = 0.0;
    view_->has_last_return = false;
    view_->action.clear();
    view_->last_ended_by_task = false;
    view_->requests.clear();
    view_->scene = scenes_[static_cast<size_t>(copy)];
    view_->stress_message.clear();
    view_->label = {};  // the view's own words until the Engine labels the copy
    ++view_->version;
    view_->published = 0;
    shown_copy_ = copy;
    stress_.scene = scenes_[static_cast<size_t>(copy)];
    return true;
}

void MjEnvBatch::LabelShownCopy(const PluginShownCopyLabel& label) {
    if (!view_) return;
    std::lock_guard<std::mutex> lock(view_->mutex);
    if (view_->owner != this) return;
    view_->label = label;
    if (label.watch_only) view_->requests.clear();  // none reach a training's own copy
}

bool MjEnvBatch::ShowCopyAsGhost(int copy, const std::string& name) {
    if (!view_) return false;
    std::lock_guard<std::mutex> lock(view_->mutex);
    MjGhostView& ghost = view_->ghost;
    if (copy < 0 || copy >= count_) {
        if (ghost.owner == this) {
            ghost.owner = nullptr;
            ++ghost.version;
        }
        ghost_copy_ = -1;
        return copy < 0;
    }
    const size_t c = static_cast<size_t>(copy);
    ghost.owner = this;
    ghost.model_path = model_path_;
    ghost.scene = scenes_[c];
    ghost.name = name;
    ghost.state.clear();
    ghost.episode = 1;
    ghost.step = 0;
    ghost.episode_return = 0.0;
    ghost.has_last_return = false;
    ghost.last_return = 0.0;
    ++ghost.version;
    ghost.published = 0;
    ghost_copy_ = copy;
    return true;
}

std::vector<PluginEnvironmentStat> MjEnvBatch::Stats() const {
    std::vector<PluginEnvironmentStat> stats;
    char value[32], note[96];
    if (!robust_.grounds.empty()) {
        std::snprintf(value, sizeof(value), "%.2f", curriculum_.Level());
        if (robust_.curriculum_mark > 0.0)
            std::snprintf(note, sizeof(note), "%s", curriculum_.Rising() ? "curriculum, rising" : "curriculum at its top");
        else
            std::snprintf(note, sizeof(note), "drawn from %.2f to %.2f", robust_.difficulty_from, robust_.difficulty_to);
        stats.push_back({"Difficulty", value, note});
    }
    if (!falls_.empty()) {
        const double fell = static_cast<double>(std::count(falls_.begin(), falls_.end(), true));
        std::snprintf(value, sizeof(value), "%.0f %%", 100.0 * fell / static_cast<double>(falls_.size()));
        std::snprintf(note, sizeof(note), "episodes that ended early or upside down (last %zu)", falls_.size());
        stats.push_back({"Falls", value, note});
    }
    return stats;
}

void MjEnvBatch::Publish(const SteppedCopy* step) {
    if (shown_copy_ < 0) return;
    std::lock_guard<std::mutex> lock(view_->mutex);
    if (view_->owner != this) {  // another batch took the view
        shown_copy_ = -1;
        return;
    }
    const size_t c = static_cast<size_t>(shown_copy_);
    const mjModel* m = models_[c].get();
    view_->state.resize(static_cast<size_t>(mj_stateSize(m, mjSTATE_FULLPHYSICS)));
    mj_getState(m, data_[c], view_->state.data(), mjSTATE_FULLPHYSICS);
    if (!step) {  // a new start, or copies taken back in the middle of their episodes
        view_->episode = 1;
        view_->episode_return = returns_[c];
        view_->has_last_return = false;
        view_->action.clear();
    } else {
        view_->action.assign(step->action, step->action + action_size_);
        view_->episode_return += step->reward;
        if (step->episode_ended) {  // the copy started its next episode in Step
            view_->last_ended_by_task = step->terminated;
            view_->last_return = view_->episode_return;
            view_->has_last_return = true;
            view_->episode_return = 0.0;
            ++view_->episode;
        }
    }
    view_->step = steps_[c];
    view_->max_steps = max_episode_steps_;
    view_->scene = scenes_[c];
    if (!stress_.message.empty()) {
        view_->stress_message = std::move(stress_.message);
        stress_.message.clear();
    }
    ++view_->version;
    ++view_->published;
}

void MjEnvBatch::PublishGhost(const SteppedCopy* step) {
    if (ghost_copy_ < 0) return;
    std::lock_guard<std::mutex> lock(view_->mutex);
    MjGhostView& ghost = view_->ghost;
    if (ghost.owner != this) {  // another batch took it
        ghost_copy_ = -1;
        return;
    }
    const size_t c = static_cast<size_t>(ghost_copy_);
    const mjModel* m = models_[c].get();
    ghost.state.resize(static_cast<size_t>(mj_stateSize(m, mjSTATE_FULLPHYSICS)));
    mj_getState(m, data_[c], ghost.state.data(), mjSTATE_FULLPHYSICS);
    if (!step) {  // a new start, or copies taken back in the middle of their episodes
        ghost.episode = 1;
        ghost.episode_return = returns_[c];
        ghost.has_last_return = false;
    } else {
        ghost.episode_return += step->reward;
        if (step->episode_ended) {
            ghost.last_return = ghost.episode_return;
            ghost.has_last_return = true;
            ghost.episode_return = 0.0;
            ++ghost.episode;
        }
    }
    ghost.step = steps_[c];
    ghost.scene = scenes_[c];
    ++ghost.version;
    // A start comes right after the played copy's, whatever each played before: they pair again from here
    if (step) ++ghost.published;
    else ghost.published = view_->published;
}

MjStressHost MjEnvBatch::StressHost() {
    return {[this] { return static_cast<const mjModel*>(models_[static_cast<size_t>(shown_copy_)].get()); },
            [this] { return data_[static_cast<size_t>(shown_copy_)]; },
            [this](const MjScene& scene, std::string& error) { return BuildCopy(shown_copy_, scene, error); },
            StepSeconds()};
}

void MjEnvBatch::ApplyStress() {
    if (shown_copy_ < 0) return;
    std::vector<MjStressRequest> requests;
    {
        std::lock_guard<std::mutex> lock(view_->mutex);
        if (view_->owner != this) return;
        requests.swap(view_->requests);
    }
    const size_t c = static_cast<size_t>(shown_copy_);
    stress_.scene = scenes_[c];
    if (!requests.empty()) ApplyStressRequests(requests, stress_, StressHost());
    ApplyPushes(stress_, models_[c].get(), data_[c]);
}

bool MjEnvBatch::BuildCopy(int copy, const MjScene& scene, std::string& error) {
    std::shared_ptr<mjModel> model = BuildModel(scene, draws_[static_cast<size_t>(copy)], copy, error);
    return model && PutOnModel(copy, std::move(model), scene, error);
}

std::shared_ptr<mjModel> MjEnvBatch::BuildModel(const MjScene& scene, const MjEpisodeDraw& draw, int copy,
                                                std::string& error) const {
    if (scene.Empty() && SameDraw(draw, MjEpisodeDraw{})) return base_;
    std::shared_ptr<mjModel> model(builder_.Build(scene, error), mj_deleteModel);
    if (!model) return nullptr;
    if (!SameDraw(draw, MjEpisodeDraw{})) {
        ApplyFactors(draw, builder_.Robot(), model.get());
        // The derived masses and inertias follow; the view and the solver's scale stay the robot's
        if (draw.mass != 1.0 && !RefreshConstants(model.get(), base_->stat)) {
            error = "MuJoCo could not make a state for copy " + std::to_string(copy) + " (out of memory?).";
            return nullptr;
        }
    }
    return model;
}

bool MjEnvBatch::PutOnModel(int copy, std::shared_ptr<mjModel> model, const MjScene& scene, std::string& error) {
    const size_t c = static_cast<size_t>(copy);
    if (model != models_[c]) {
        mjData* d = mj_makeData(model.get());
        if (!d) {
            error = "MuJoCo could not make the state of copy " + std::to_string(copy) + " (out of memory?).";
            return false;
        }
        CopySceneState(models_[c].get(), data_[c], model.get(), d, builder_.Robot());
        mj_deleteData(data_[c]);
        data_[c] = d;
        models_[c] = std::move(model);
    }
    if (scene.ground != scenes_[c].ground) profiles_[c] = GroundProfile(scene.ground, builder_.StartX());
    scenes_[c] = scene;
    if (copy == shown_copy_) stress_.scene = scene;
    return true;
}

bool MjEnvBatch::NewEpisode(int copy) {
    const size_t c = static_cast<size_t>(copy);
    const bool stress_ground = copy == shown_copy_ && stress_.next_ground.has_value();
    if (!robust_.PerCopyModels() && !stress_ground) return false;
    MjScene scene = scenes_[c];
    const MjEpisodeDraw before = draws_[c];
    if (robust_.PerCopyModels()) {
        draws_[c] = DrawEpisode(robust_, curriculum_.Level(), random_[c]);
        if (!robust_.grounds.empty()) scene.ground = draws_[c].ground;
        if (robust_.throw_every > 0.0) scene.objects = draws_[c].objects;  // the episode's objects in its slots
    }
    std::string error;
    if (stress_ground) {  // the Stress panel's ground wins for the shown copy
        MjScene stressed = scene;
        stressed.ground = *stress_.next_ground;
        stress_.next_ground.reset();
        if (BuildCopy(copy, stressed, error)) return true;
        stress_.message = error;  // the panel says why; the episode goes on without that ground
        if (!robust_.PerCopyModels()) return false;
    }
    if (BuildCopy(copy, scene, error)) return true;
    draws_[c] = before;  // the copy keeps the model and the factors it has
    error_ = error;
    return false;
}

void MjEnvBatch::StartCopy(int copy, float* observation) {
    const size_t c = static_cast<size_t>(copy);
    mjData* d = data_[c];
    const mjModel* m = models_[c].get();
    mj_resetData(m, d);
    task_->ResetState(m, d, random_[c]);
    steps_[c] = 0;
    returns_[c] = 0.0;
    if (robust_.push_every > 0.0) next_push_[c] = robust_.push_every * random_[c].Uniform(0.5, 1.5);
    if (robust_.throw_every > 0.0) next_throw_[c] = robust_.throw_every * random_[c].Uniform(0.5, 1.5);
    next_slot_[c] = 0;
    ObserveCopy(copy, observation);
}

void MjEnvBatch::ObserveCopy(int copy, float* observation) const {
    const size_t c = static_cast<size_t>(copy);
    const mjData* d = data_[c];
    task_->Observe(models_[c].get(), d, observation);
    if (!robust_.look_ahead) return;
    // The ground's height above the floor ahead of the robot's root
    const double x = root_ >= 0 ? d->xpos[3 * root_] : 0.0;
    for (int k = 0; k < kLookAheadCount; ++k)
        observation[task_observation_size_ + k] =
            static_cast<float>(profiles_[c].At(x + kLookAheadSpacing * static_cast<double>(k + 1)));
}

bool MjEnvBatch::Reset(uint64_t seed, float* observations) {
    if (shown_copy_ >= 0) EndTimedPush(stress_);
    curriculum_.Start(robust_, count_);  // a seed gives the same grounds however long the copies have run
    for (int i = 0; i < count_; ++i) random_[i] = MjRandom(MjRandom::CopySeed(seed, i));
    const auto start = [this, observations](int i) {
        StartCopy(i, observations + static_cast<size_t>(i) * observation_size_);
    };
    if (pool_) pool_->Run(count_, start);
    else for (int i = 0; i < count_; ++i) start(i);
    // Each copy's first episode: its ground and factors (one copy at a time)
    error_.clear();
    for (int i = 0; i < count_; ++i) {
        if (NewEpisode(i)) ObserveCopy(i, observations + static_cast<size_t>(i) * observation_size_);
        else if (!error_.empty()) return false;
    }
    started_ = true;
    Publish(nullptr);
    PublishGhost(nullptr);
    return true;
}

bool MjEnvBatch::Step(const float* actions, const PluginEnvironmentStepBuffers& out) {
    if (!started_) {
        error_ = "Reset the environments before stepping them.";
        return false;
    }
    const size_t action_values = static_cast<size_t>(count_) * action_size_;
    for (size_t i = 0; i < action_values; ++i) {
        if (!std::isfinite(actions[i])) {
            error_ = "Copy " + std::to_string(i / action_size_) + " was given an action that is not a number.";
            return false;
        }
    }
    ApplyStress();
    const MjRobotSize& robot = builder_.Robot();
    const auto step = [this, actions, &out, &robot](int i) {
        const size_t c = static_cast<size_t>(i);
        mjData* d = data_[c];
        const mjModel* m = models_[c].get();
        // A training push: a random velocity change at the copy's own times
        if (robust_.push_every > 0.0 && d->time >= next_push_[c]) {
            MjRandom& random = random_[c];
            const std::array<double, 3> way = Direction(random.Uniform(0.0, 360.0), random.Uniform(0.0, 45.0));
            const double speed = robust_.push_speed * random.Uniform(0.5, 1.0);
            KickRobot(m, d, robot, {way[0] * speed, way[1] * speed, way[2] * speed});
            next_push_[c] = d->time + robust_.push_every * random.Uniform(0.5, 1.5);
        }
        // A training throw: the copy's objects in turn, at its own times
        const int slots = static_cast<int>(scenes_[c].objects.size());
        if (robust_.throw_every > 0.0 && slots > 0 && d->time >= next_throw_[c]) {
            MjRandom& random = random_[c];
            ThrowObject(m, d, robot, next_slot_[c] % slots, DrawThrow(robust_, random));
            next_slot_[c] = (next_slot_[c] + 1) % slots;
            next_throw_[c] = d->time + robust_.throw_every * random.Uniform(0.5, 1.5);
        }
        const float* action = actions + c * action_size_;
        for (int a = 0; a < action_size_; ++a) d->ctrl[a] = action[a];
        const MjTaskStep result = task_->Step(m, d, action);
        ++steps_[c];
        returns_[c] += result.reward;
        const bool truncated = !result.terminated && max_episode_steps_ > 0 && steps_[c] >= max_episode_steps_;
        float* observation = out.observations + c * observation_size_;
        out.rewards[c] = static_cast<float>(result.reward);
        out.terminated[c] = result.terminated ? 1 : 0;
        out.truncated[c] = truncated ? 1 : 0;
        ObserveCopy(i, observation);
        if (result.terminated || truncated) {
            ended_return_[c] = returns_[c];
            fell_[c] = result.terminated || RobotFlipped(m, d, robot) ? 1 : 0;
            std::copy(observation, observation + observation_size_, out.final_observations + c * observation_size_);
            StartCopy(i, observation);
        }
    };
    if (pool_) pool_->Run(count_, step);
    else for (int i = 0; i < count_; ++i) step(i);
    error_.clear();

    bool shown_ended = false;
    if (shown_copy_ >= 0) {
        const size_t c = static_cast<size_t>(shown_copy_);
        shown_ended = out.terminated[c] != 0 || out.truncated[c] != 0;
        if (stress_.cut_episode) {  // the user asked for a new episode on another ground: cut this one
            stress_.cut_episode = false;
            if (!shown_ended) {
                float* observation = out.observations + c * observation_size_;
                std::copy(observation, observation + observation_size_, out.final_observations + c * observation_size_);
                out.truncated[c] = 1;
                StartCopy(shown_copy_, observation);
                shown_ended = true;
                fell_[c] = 2;  // cut by the user: neither a fall nor a finished episode
            }
        }
    }
    // The episodes that ended: the curriculum and the falls, then each copy's next ground (one at a time)
    for (int i = 0; i < count_; ++i) {
        const size_t c = static_cast<size_t>(i);
        if (!out.terminated[c] && !out.truncated[c]) continue;
        if (fell_[c] != 2) {
            curriculum_.Finished(ended_return_[c]);
            falls_.push_back(fell_[c] == 1);
            if (falls_.size() > kFallsKept) falls_.pop_front();
        }
        fell_[c] = 0;
        if (i == shown_copy_) EndTimedPush(stress_);  // the new episode starts without it
        if (NewEpisode(i)) ObserveCopy(i, out.observations + c * observation_size_);
        else if (!error_.empty()) return false;
    }
    if (shown_copy_ >= 0) {
        const size_t c = static_cast<size_t>(shown_copy_);
        const SteppedCopy stepped{actions + c * action_size_, out.rewards[c], shown_ended, out.terminated[c] != 0};
        Publish(&stepped);
    }
    if (ghost_copy_ >= 0) {
        const size_t c = static_cast<size_t>(ghost_copy_);
        const bool ended = out.terminated[c] != 0 || out.truncated[c] != 0;
        const SteppedCopy stepped{actions + c * action_size_, out.rewards[c], ended, out.terminated[c] != 0};
        PublishGhost(&stepped);
    }
    return true;
}

bool MjEnvBatch::CanSaveState() const {
    // Sleeping bodies and the IPC contact mode keep their bookkeeping in the data, outside what mj_getState
    // gives, and a MuJoCo plugin may keep its own (the copies' models are the file's with a scene added)
    return (base_->opt.enableflags & (mjENBL_SLEEP | mjENBL_IPC)) == 0 && base_->nplugin == 0;
}

bool MjEnvBatch::SaveState(std::vector<uint8_t>& state) {
    state.clear();
    if (!started_) {
        error_ = "Reset the environments before their copies are saved.";
        return false;
    }
    const size_t each = 256 + sizeof(mjtNum) * static_cast<size_t>(mj_stateSize(base_.get(), kSavedPhysics));
    state.reserve(256 + sizeof(double) * curriculum_.Recent().size() + each * static_cast<size_t>(count_));
    SavedWriter out(state);
    out.Put(kSavedMagic);
    out.Put(kSavedLayout);
    out.Put(static_cast<int32_t>(mj_version()));
    out.Put(static_cast<uint32_t>(sizeof(mjtNum)));
    out.Put(static_cast<int32_t>(count_));
    out.Put(static_cast<int32_t>(observation_size_));
    out.Put(static_cast<int32_t>(action_size_));
    out.Put(settings_sum_);
    out.Put(curriculum_.Level());
    out.Put(static_cast<uint32_t>(curriculum_.Recent().size()));
    out.Put(curriculum_.Recent().data(), curriculum_.Recent().size());
    out.Put(static_cast<uint32_t>(falls_.size()));
    for (const bool fell : falls_) out.Put(static_cast<uint8_t>(fell ? 1 : 0));
    SavedCopy copy;
    for (int i = 0; i < count_; ++i) {
        const size_t c = static_cast<size_t>(i);
        const mjModel* m = models_[c].get();
        copy.random = random_[c].At();
        copy.steps = steps_[c];
        copy.next_slot = next_slot_[c];
        copy.episode_return = returns_[c];
        copy.next_push = next_push_[c];
        copy.next_throw = next_throw_[c];
        copy.draw = draws_[c];
        copy.scene = scenes_[c];
        copy.physics.resize(static_cast<size_t>(mj_stateSize(m, kSavedPhysics)));
        mj_getState(m, data_[c], copy.physics.data(), kSavedPhysics);
        PutCopy(out, copy);
    }
    out.Put(SavedSum(state.data(), state.size()));
    error_.clear();
    return true;
}

bool MjEnvBatch::RestoreState(const uint8_t* state, size_t size) {
    const auto refuse = [this](std::string why) {
        error_ = std::move(why);
        return false;
    };
    // All of it is read and checked before a copy changes
    uint32_t magic = 0, layout = 0, number_size = 0, recent_count = 0, fall_count = 0;
    int32_t version = 0, count = 0, observation = 0, action = 0;
    uint64_t sum = 0, settings = 0;
    if (!state || size < 2 * sizeof(uint32_t) + sizeof(sum)) return refuse("These are not the saved copies of a MuJoCo task.");
    SavedReader in(state, size - sizeof(sum));
    in.Take(magic);
    in.Take(layout);
    if (magic != kSavedMagic) return refuse("These are not the saved copies of a MuJoCo task.");
    if (layout != kSavedLayout) return refuse("The copies were saved by another version of the MuJoCo plugin.");
    std::memcpy(&sum, state + size - sizeof(sum), sizeof(sum));
    if (sum != SavedSum(state, size - sizeof(sum))) return refuse("The saved copies are damaged.");
    if (!in.Take(version) || !in.Take(number_size) || !in.Take(count) || !in.Take(observation) || !in.Take(action))
        return refuse("The saved copies are damaged.");
    if (version != mj_version() || number_size != sizeof(mjtNum))
        return refuse("The copies were saved with MuJoCo " + std::to_string(version) + " and this is MuJoCo " +
                      std::to_string(mj_version()) + ": another version does not step to the same numbers.");
    if (count != count_ || observation != observation_size_ || action != action_size_)
        return refuse("The saved copies are " + std::to_string(count) + " with " + std::to_string(observation) +
                      " observations and " + std::to_string(action) + " actions; these are " + std::to_string(count_) +
                      " with " + std::to_string(observation_size_) + " and " + std::to_string(action_size_) + ".");
    if (!in.Take(settings)) return refuse("The saved copies are damaged.");
    if (settings != settings_sum_) return refuse("The copies were saved with other settings of the environment.");
    double level = 0.0;
    std::vector<double> recent;
    std::deque<bool> falls;
    bool whole = in.Take(level) && in.Take(recent_count) && in.Take(recent, recent_count) && in.Take(fall_count) &&
                 fall_count <= kFallsKept;
    for (uint32_t i = 0; whole && i < fall_count; ++i) {
        uint8_t fell = 0;
        whole = in.Take(fell) && fell <= 1;
        falls.push_back(fell != 0);
    }
    std::vector<SavedCopy> copies(whole ? static_cast<size_t>(count_) : 0);
    for (size_t c = 0; whole && c < copies.size(); ++c) whole = TakeCopy(in, max_episode_steps_, copies[c]);
    if (!whole || !in.AtEnd()) return refuse("The saved copies are damaged.");
    MjCurriculum curriculum;
    curriculum.Start(robust_, count_);
    if (!curriculum.ContinueFrom(level, std::move(recent))) return refuse("The saved copies are damaged.");

    // Each copy's model, built from its scene and factors as its episode's start built it
    std::vector<std::shared_ptr<mjModel>> models(copies.size());
    std::string why;
    for (int i = 0; i < count_; ++i) {
        const size_t c = static_cast<size_t>(i);
        models[c] = BuildModel(copies[c].scene, copies[c].draw, i, why);
        if (!models[c]) return refuse(why);
        if (copies[c].physics.size() != static_cast<size_t>(mj_stateSize(models[c].get(), kSavedPhysics)))
            return refuse("Copy " + std::to_string(i) + " was saved in a model of another size: the model file changed.");
    }

    // From here the copies change; only MuJoCo out of memory stops it part-way, and they then wait for a Reset
    started_ = false;
    for (int i = 0; i < count_; ++i) {
        const size_t c = static_cast<size_t>(i);
        const SavedCopy& saved = copies[c];
        if (!PutOnModel(i, std::move(models[c]), saved.scene, why)) return refuse(why);
        draws_[c] = saved.draw;
        const mjModel* m = models_[c].get();
        mjData* d = data_[c];
        mj_setState(m, d, saved.physics.data(), kSavedPhysics);
        mju_zero(d->xfrc_applied, 6 * static_cast<int>(m->nbody));
        // What MuJoCo derives from the state, for the view and for whoever reads it before the next step. It
        // changes nothing of the state itself, the solver's warm start included (a step writes that one):
        // copies saved again at once are the bytes taken, which the plugin's test holds every case to
        mj_forward(m, d);
        random_[c].ContinueFrom(saved.random);
        steps_[c] = saved.steps;
        returns_[c] = saved.episode_return;
        next_push_[c] = saved.next_push;
        next_throw_[c] = saved.next_throw;
        next_slot_[c] = saved.next_slot;
        ended_return_[c] = 0.0;
        fell_[c] = 0;
    }
    curriculum_ = std::move(curriculum);
    falls_ = std::move(falls);
    if (shown_copy_ >= 0) EndTimedPush(stress_);  // as at a Reset: a kick in progress is not part of them
    error_.clear();
    started_ = true;
    Publish(nullptr);
    PublishGhost(nullptr);
    return true;
}

bool DescribeMjTask(const MjTaskSpec& spec, const std::string& model_path, PluginEnvironmentInfo& info,
                    std::string& error) {
    char load_error[1000] = "";
    mjModel* model = mj_loadXML(model_path.c_str(), nullptr, load_error, sizeof(load_error));
    if (!model) {
        error = "The model " + model_path + " did not load: " + load_error;
        return false;
    }
    MjTaskValues defaults;
    if (!ReadMjTaskValues(spec, {}, defaults, error)) {
        mj_deleteModel(model);
        return false;
    }
    const auto task = spec.create(defaults);
    info = PluginEnvironmentInfo{};
    info.id = spec.id;
    info.name = spec.name;
    info.description = spec.description;
    info.category = spec.category;
    info.observation = {{"State", task->ObservationSize(model)}};
    for (int i = 0; i < model->nu; ++i) {
        PluginEnvironmentAction action;
        if (const char* name = mj_id2name(model, mjOBJ_ACTUATOR, i)) action.name = name;
        if (model->actuator_ctrllimited[i] != 0) {
            action.low = static_cast<float>(model->actuator_ctrlrange[2 * i]);
            action.high = static_cast<float>(model->actuator_ctrlrange[2 * i + 1]);
        }
        info.actions.push_back(std::move(action));
    }
    info.max_episode_steps = spec.max_episode_steps;
    info.step_seconds = model->opt.timestep * task->FrameSkip();
    info.view_panel_id = "mujoco_viewport";  // ShowCopy's view
    for (const auto& setting : spec.settings) info.settings.push_back(TaskSetting(setting));
    for (const auto& setting : MjBatchSettings()) info.settings.push_back(TaskSetting(setting));
    for (const auto& setting : RobustnessSettings()) info.settings.push_back(setting);
    mj_deleteModel(model);
    return true;
}

bool DescribeMjTaskWith(const MjTaskSpec& spec, const PluginEnvironmentInfo& listed,
                        const std::map<std::string, std::string>& settings, PluginEnvironmentInfo& info,
                        std::string& error) {
    MjRobustness robust;
    if (!ReadMjRobustness(settings, robust, error)) return false;
    MjTaskValues values;
    if (!ReadMjTaskValues(spec, WithoutRobustness(settings), values, error)) return false;
    info = listed;
    if (robust.look_ahead) info.observation.push_back({"Ground ahead", kLookAheadCount, "m"});
    return true;
}

}  // namespace cyxwiz::plugin::mujoco
