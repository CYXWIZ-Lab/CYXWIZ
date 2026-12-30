// The MuJoCo plugin's environments for reinforcement learning (src/env):
// what they describe, how settings are read, same-step autoreset, the same
// runs for one seed on any number of threads, steps a second, and showing one
// copy in the viewport (ShowCopy publishes its physics state), and the
// Viewport's Stress panel: its scenes and its requests to the shown copy.
//
//   test_mujoco_environments [--trajectory <file.json>]
//
// With --trajectory it also writes, for each task, a start state, actions
// and what the task gave back, for tests/mujoco_gymnasium_parity.py to
// replay in Gymnasium.

#include "env/mj_env_batch.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

using namespace cyxwiz::plugin;
using namespace cyxwiz::plugin::mujoco;

std::string ModelPath(const MjTaskSpec& spec) { return std::string(CYXWIZ_MUJOCO_ASSETS_DIR) + "/" + spec.model_file; }

// The model file with the scene added, and its own sizes (null with the reason)
mjModel* CompileMjScene(const std::string& model_path, const MjScene& scene, MjRobotSize& robot, std::string& error) {
    MjSceneBuilder builder;
    if (!builder.Load(model_path, error)) return nullptr;
    robot = builder.Robot();
    return builder.Build(scene, error);
}

struct Rollout {
    std::vector<float> obs, rewards, final_obs;
    std::vector<uint8_t> terminated, truncated;
};

// Actions in the middle half of each range, from a fixed stream.
std::vector<float> Actions(const PluginEnvironmentInfo& info, int count, MjRandom& random) {
    std::vector<float> actions(static_cast<size_t>(count) * info.ActionSize());
    for (size_t i = 0; i < actions.size(); ++i) {
        const size_t a = i % info.ActionSize();
        actions[i] = static_cast<float>(0.5 * random.Uniform(info.actions[a].low, info.actions[a].high));
    }
    return actions;
}

// Every value a batch gives over `steps` steps.
Rollout Run(const MjTaskSpec& spec, const PluginEnvironmentInfo& info, std::map<std::string, std::string> settings,
            int count, uint64_t seed, int steps) {
    Rollout all;
    std::string error;
    IEnvironmentBatch* batch = MjEnvBatch::Create(spec, ModelPath(spec), settings, count, nullptr, error);
    Check(batch != nullptr, spec.id + " batch: " + error);
    if (!batch) return all;
    const size_t obs_values = static_cast<size_t>(count) * info.ObservationSize();
    std::vector<float> obs(obs_values), final_obs(obs_values), rewards(count);
    std::vector<uint8_t> terminated(count), truncated(count);
    batch->Reset(seed, obs.data());
    all.obs.insert(all.obs.end(), obs.begin(), obs.end());
    MjRandom random(99);
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                           final_obs.data()};
    for (int s = 0; s < steps; ++s) {
        const auto actions = Actions(info, count, random);
        std::fill(final_obs.begin(), final_obs.end(), 0.0f);
        Check(batch->Step(actions.data(), out), spec.id + " step: " + batch->LastError());
        all.obs.insert(all.obs.end(), obs.begin(), obs.end());
        all.final_obs.insert(all.final_obs.end(), final_obs.begin(), final_obs.end());
        all.rewards.insert(all.rewards.end(), rewards.begin(), rewards.end());
        all.terminated.insert(all.terminated.end(), terminated.begin(), terminated.end());
        all.truncated.insert(all.truncated.end(), truncated.begin(), truncated.end());
    }
    batch->Release();
    return all;
}

bool Same(const Rollout& a, const Rollout& b) {
    return a.obs == b.obs && a.rewards == b.rewards && a.final_obs == b.final_obs && a.terminated == b.terminated &&
           a.truncated == b.truncated;
}

PluginEnvironmentInfo Describe(const MjTaskSpec& spec) {
    PluginEnvironmentInfo info;
    std::string error;
    Check(DescribeMjTask(spec, ModelPath(spec), info, error), spec.id + " describes itself: " + error);
    return info;
}

void CheckDescriptions() {
    const auto pendulum = Describe(*FindMjTask("InvertedPendulum-v5"));
    Check(pendulum.ObservationSize() == 4 && pendulum.ActionSize() == 1 && !pendulum.OneChoice(),
          "InvertedPendulum-v5 observes 4 values and takes 1 action");
    Check(pendulum.ActionLow() == std::vector<float>{-3.0f} && pendulum.ActionHigh() == std::vector<float>{3.0f},
          "the pendulum's force is in [-3, 3]");
    Check(std::abs(pendulum.step_seconds - 0.04) < 1e-9 && pendulum.max_episode_steps == 1000,
          "a pendulum step is 0.04 s (2 x 0.02 s), 1000 steps an episode");
    const auto cheetah = Describe(*FindMjTask("HalfCheetah-v5"));
    Check(cheetah.ObservationSize() == 17 && cheetah.ActionSize() == 6, "HalfCheetah-v5 observes 17 and takes 6");
    Check(std::abs(cheetah.step_seconds - 0.05) < 1e-9, "a cheetah step is 0.05 s (5 x 0.01 s)");
    bool has_threads = false;
    for (const auto& setting : cheetah.settings) has_threads = has_threads || setting.key == "threads";
    Check(cheetah.settings.size() == 6 + RobustnessSettings().size() && has_threads,
          "the cheetah's four settings, the two of every batch and the robustness section");
}

void CheckSettings() {
    const auto& spec = *FindMjTask("InvertedPendulum-v5");
    std::string error;
    const auto refused = [&](std::map<std::string, std::string> settings, const std::string& expected) {
        error.clear();
        IEnvironmentBatch* batch = MjEnvBatch::Create(spec, ModelPath(spec), settings, 1, nullptr, error);
        if (batch) batch->Release();
        return !batch && error == expected;
    };
    Check(refused({{"speed", "2"}}, "Inverted Pendulum has no setting 'speed'."), "an unknown setting is refused");
    Check(refused({{"frame_skip", "fast"}}, "Frame skip must be a number (got 'fast')."), "a word is not a number");
    Check(refused({{"frame_skip", "0"}}, "Frame skip must be at least 1."), "below the minimum");
    Check(refused({{"frame_skip", "1.5"}}, "Frame skip must be a whole number (got '1.5')."), "not whole");
    Check(refused({}, "") == false, "the defaults are fine");
    error.clear();
    Check(!MjEnvBatch::Create(spec, "missing.xml", {}, 1, nullptr, error) && error.find("did not load") != std::string::npos,
          "a model that does not load is an error");
}

void CheckAutoreset() {
    const auto& spec = *FindMjTask("InvertedPendulum-v5");
    const auto info = Describe(spec);
    std::string error;
    IEnvironmentBatch* batch = MjEnvBatch::Create(spec, ModelPath(spec), {{"max_episode_steps", "5"}}, 2, nullptr, error);
    Check(batch != nullptr, "pendulum batch: " + error);
    if (!batch) return;
    std::vector<float> obs(8), final_obs(8, 0.0f), rewards(2);
    std::vector<uint8_t> terminated(2), truncated(2);
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                           final_obs.data()};
    Check(!batch->Step(obs.data(), out) && batch->LastError() == "Reset the environments before stepping them.",
          "a step before a reset is an error");
    batch->Reset(3, obs.data());
    Check(std::abs(obs[1]) <= 0.01f && std::abs(obs[5]) <= 0.01f, "each copy starts near upright");
    // Copy 0 is pushed hard until its pole falls; copy 1 is left alone
    bool fell = false;
    int cut = 0;
    for (int s = 0; s < 5; ++s) {
        const float actions[2] = {fell ? 0.0f : 3.0f, 0.0f};
        Check(batch->Step(actions, out), "step: " + batch->LastError());
        if (terminated[0] && !fell) {
            fell = true;
            Check(std::abs(final_obs[1]) > 0.2f && rewards[0] == 0.0f,
                  "the fallen pole's last angle is past 0.2 rad, no reward");
            Check(std::abs(obs[1]) <= 0.01f, "the fallen copy starts again in the same step");
        }
        cut += truncated[1];
        Check(terminated[1] == 0 && (s == 4) == (truncated[1] == 1), "copy 1 runs until the step limit");
    }
    Check(fell, "a hard push topples the pole within five steps");
    Check(cut == 1, "the copy left alone is cut once, at the five-step limit");
    const float bad[2] = {0.0f, std::nanf("")};
    Check(!batch->Step(bad, out) && batch->LastError() == "Copy 1 was given an action that is not a number.",
          "an action that is not a number is refused");
    batch->Release();
    (void)info;
}

void CheckDeterminism() {
    for (const char* id : {"InvertedPendulum-v5", "HalfCheetah-v5"}) {
        const auto& spec = *FindMjTask(id);
        const auto info = Describe(spec);
        const auto one = Run(spec, info, {{"threads", "1"}}, 8, 42, 300);
        const auto four = Run(spec, info, {{"threads", "4"}}, 8, 42, 300);
        Check(Same(one, four), std::string(id) + ": seed 42 gives the same runs on one thread and on four");
        const auto again = Run(spec, info, {{"threads", "3"}}, 8, 42, 300);
        Check(Same(one, again), std::string(id) + ": and on three, run again");
        const auto other = Run(spec, info, {{"threads", "1"}}, 8, 43, 1);
        Check(std::vector<float>(other.obs.begin(), other.obs.begin() + info.ObservationSize()) !=
                  std::vector<float>(one.obs.begin(), one.obs.begin() + info.ObservationSize()),
              std::string(id) + ": another seed starts elsewhere");
        Check(std::vector<float>(one.obs.begin(), one.obs.begin() + info.ObservationSize()) !=
                  std::vector<float>(one.obs.begin() + info.ObservationSize(),
                                     one.obs.begin() + 2 * info.ObservationSize()),
              std::string(id) + ": two copies of one seed start apart");
    }
}

void ReportSpeed() {
    for (const char* id : {"InvertedPendulum-v5", "HalfCheetah-v5"}) {
        const auto& spec = *FindMjTask(id);
        const auto info = Describe(spec);
        for (const int count : {1, 8, 64}) {
            std::string error;
            IEnvironmentBatch* batch = MjEnvBatch::Create(spec, ModelPath(spec), {}, count, nullptr, error);
            if (!batch) continue;
            const size_t obs_values = static_cast<size_t>(count) * info.ObservationSize();
            std::vector<float> obs(obs_values), final_obs(obs_values), rewards(count);
            std::vector<uint8_t> terminated(count), truncated(count);
            const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                                   final_obs.data()};
            batch->Reset(1, obs.data());
            MjRandom random(5);
            const auto actions = Actions(info, count, random);
            const int steps = count == 1 ? 4000 : (count == 8 ? 1000 : 200);
            const auto start = std::chrono::steady_clock::now();
            for (int s = 0; s < steps; ++s) batch->Step(actions.data(), out);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::printf("speed %-20s copies %3d threads %2d: %9.0f env steps/s\n", id, count,
                        static_cast<MjEnvBatch*>(batch)->Threads(), steps * count / seconds);
            batch->Release();
        }
    }
}

// A start state, the actions and what came back, for each task (one copy,
// no autoreset inside the window).
void WriteTrajectories(const std::string& path) {
    std::ofstream file(path);
    file.precision(17);
    file << "{\n";
    bool first_task = true;
    for (const char* id : {"InvertedPendulum-v5", "HalfCheetah-v5"}) {
        const auto& spec = *FindMjTask(id);
        const auto info = Describe(spec);
        std::string error;
        mjModel* m = mj_loadXML(ModelPath(spec).c_str(), nullptr, nullptr, 0);
        mjData* d = mj_makeData(m);
        MjTaskValues values;
        ReadMjTaskValues(spec, {}, values, error);
        const auto task = spec.create(values);
        MjRandom start(11);
        mj_resetData(m, d);
        task->ResetState(m, d, start);
        file << (first_task ? "" : ",\n") << "  \"" << id << "\": {\n    \"qpos\": [";
        first_task = false;
        for (int i = 0; i < m->nq; ++i) file << (i ? ", " : "") << d->qpos[i];
        file << "],\n    \"qvel\": [";
        for (int i = 0; i < m->nv; ++i) file << (i ? ", " : "") << d->qvel[i];
        file << "],\n    \"steps\": [";
        MjRandom random(17);
        std::vector<float> obs(info.ObservationSize());
        const int steps = std::string(id) == "InvertedPendulum-v5" ? 20 : 200;
        for (int s = 0; s < steps; ++s) {
            const auto action = Actions(info, 1, random);
            for (int a = 0; a < m->nu; ++a) d->ctrl[a] = action[a];
            const MjTaskStep step = task->Step(m, d, action.data());
            task->Observe(m, d, obs.data());
            file << (s ? ",\n      " : "\n      ") << "{\"action\": [";
            for (size_t a = 0; a < action.size(); ++a) file << (a ? ", " : "") << action[a];
            file << "], \"obs\": [";
            for (size_t o = 0; o < obs.size(); ++o) file << (o ? ", " : "") << obs[o];
            file << "], \"reward\": " << step.reward << ", \"terminated\": " << (step.terminated ? "true" : "false")
                 << "}";
            if (step.terminated) break;
        }
        file << "]\n  }";
        mj_deleteData(d);
        mj_deleteModel(m);
    }
    file << "\n}\n";
}

// The Stress panel's scene (env/mj_scene.h): an empty scene is the model file
// as it is; a scene's objects come after the robot, which keeps its masses.
void CheckScenes() {
    for (const auto& spec : MjTasks()) {
        const std::string path = ModelPath(spec);
        char load_error[1000] = "";
        mjModel* file = mj_loadXML(path.c_str(), nullptr, load_error, sizeof(load_error));
        MjRobotSize robot;
        std::string error;
        mjModel* built = CompileMjScene(path, MjScene{}, robot, error);
        Check(file && built, spec.id + ": the model loads both ways: " + error);
        if (!file || !built) continue;
        Check(robot.nq == file->nq && robot.nv == file->nv && robot.nbody == file->nbody,
              spec.id + ": with no scene the robot is the whole file");
        Check(built->nq == file->nq && built->nv == file->nv && built->ngeom == file->ngeom &&
                  built->nbody == file->nbody,
              spec.id + ": an empty scene adds nothing");
        mjData* a = mj_makeData(file);
        mjData* b = mj_makeData(built);
        MjRandom random(5);
        bool same = true;
        for (int s = 0; s < 200; ++s) {
            for (int u = 0; u < file->nu; ++u) a->ctrl[u] = b->ctrl[u] = random.Uniform(-1.0, 1.0);
            mj_step(file, a);
            mj_step(built, b);
            for (int i = 0; i < file->nq; ++i) same = same && a->qpos[i] == b->qpos[i];
        }
        Check(same, spec.id + ": an empty scene steps exactly as the model file, value for value");
        mj_deleteData(a);
        mj_deleteData(b);
        mj_deleteModel(file);
        mj_deleteModel(built);
    }

    const MjTaskSpec& spec = *FindMjTask("HalfCheetah-v5");
    const std::string path = ModelPath(spec);
    char load_error[1000] = "";
    mjModel* plain = mj_loadXML(path.c_str(), nullptr, load_error, sizeof(load_error));
    MjScene scene;
    scene.ground = MjGround{MjGroundKind::Rough, 0.5, 3};
    scene.objects = {MjThrownObject{MjShape::Ball, {0.2, 0.0, 0.0}, 2.0},
                     MjThrownObject{MjShape::Box, {0.3, 0.3, 0.3}, 5.0}};
    MjRobotSize robot;
    std::string error;
    mjModel* m = CompileMjScene(path, scene, robot, error);
    Check(plain && m, "HalfCheetah with Rough ground and two objects builds: " + error);
    if (plain && m) {
        Check(robot.nq == plain->nq && robot.nv == plain->nv && robot.nbody == plain->nbody,
              "the robot's slice is the model file's");
        Check(m->nq == plain->nq + 14 && m->nv == plain->nv + 12 && m->nbody == plain->nbody + 2,
              "two free objects come after the robot");
        bool masses = true;
        for (int body = 1; body < plain->nbody; ++body)
            masses = masses && std::abs(m->body_mass[body] - plain->body_mass[body]) < 1e-12;
        Check(masses, "the robot keeps the masses of its file (the file rescales to 14 kg)");
        Check(std::abs(m->body_mass[plain->nbody] - 2.0) < 1e-12 && std::abs(m->body_mass[plain->nbody + 1] - 5.0) < 1e-12,
              "each object has the mass asked for");
        Check(m->nhfield == 1 && mj_name2id(m, mjOBJ_GEOM, "cyx_stress_ground") >= 0, "Rough is one heightfield");
        Check(m->stat.extent == plain->stat.extent && m->stat.meaninertia == plain->stat.meaninertia &&
                  m->stat.center[0] == plain->stat.center[0],
              "the statistics stay the robot's (the view's near plane, the solver's scale)");
        mj_deleteModel(m);
    }
    // Every shape, its geom and its mass and inertia
    MjScene shapes;
    shapes.objects = {MjThrownObject{MjShape::Box, {0.6, 0.15, 0.1}, 3.0},
                      MjThrownObject{MjShape::Capsule, {0.5, 0.1, 0.0}, 1.0},
                      MjThrownObject{MjShape::Cylinder, {0.4, 0.2, 0.0}, 4.0}};
    mjModel* sm = CompileMjScene(path, shapes, robot, error);
    Check(sm != nullptr, "a box, a capsule and a cylinder build: " + error);
    if (sm && plain) {
        const int box = static_cast<int>(plain->nbody), capsule = box + 1, cylinder = box + 2;
        const auto geom = [&](int body) { return sm->body_geomadr[body]; };
        Check(sm->geom_type[geom(box)] == mjGEOM_BOX && std::abs(sm->geom_size[3 * geom(box)] - 0.3) < 1e-12 &&
                  std::abs(sm->geom_size[3 * geom(box) + 1] - 0.075) < 1e-12 &&
                  std::abs(sm->geom_size[3 * geom(box) + 2] - 0.05) < 1e-12,
              "a box 0.60 x 0.15 x 0.10 m: half sizes 0.3, 0.075, 0.05");
        Check(sm->geom_type[geom(capsule)] == mjGEOM_CAPSULE && std::abs(sm->geom_size[3 * geom(capsule)] - 0.05) < 1e-12 &&
                  std::abs(sm->geom_size[3 * geom(capsule) + 1] - 0.2) < 1e-12,
              "a capsule 0.5 m end to end, 0.1 m across: radius 0.05, a 0.4 m middle");
        Check(sm->geom_type[geom(cylinder)] == mjGEOM_CYLINDER &&
                  std::abs(sm->geom_size[3 * geom(cylinder)] - 0.1) < 1e-12 &&
                  std::abs(sm->geom_size[3 * geom(cylinder) + 1] - 0.2) < 1e-12,
              "a cylinder 0.4 m long, 0.2 m across");
        const double* inertia = sm->body_inertia + 3 * box;
        Check(std::abs(sm->body_mass[box] - 3.0) < 1e-12 &&
                  std::abs(inertia[0] - 3.0 * (0.15 * 0.15 + 0.1 * 0.1) / 12.0) < 1e-12 &&
                  std::abs(inertia[2] - 3.0 * (0.6 * 0.6 + 0.15 * 0.15) / 12.0) < 1e-12,
              "the box's mass and inertia are exact");
        Check(std::abs(sm->body_inertia[3 * cylinder + 2] - 0.5 * 4.0 * 0.1 * 0.1) < 1e-12,
              "the cylinder's inertia about its axis is m r^2 / 2");
        mj_deleteModel(sm);
    }
    MjScene stubby;  // as long as it is wide: random throws make these from the default 0.2 x 0.2
    stubby.objects = {MjThrownObject{MjShape::Capsule, {0.2, 0.2, 0.0}, 1.0}};
    mjModel* stub = CompileMjScene(path, stubby, robot, error);
    Check(stub != nullptr, "a capsule no longer than it is wide still builds: " + error);
    if (stub) mj_deleteModel(stub);
    MjScene stairs;
    stairs.ground = MjGround{MjGroundKind::Steps, 1.0, 5};
    mjModel* s = CompileMjScene(path, stairs, robot, error);
    Check(s && plain && s->ngeom == plain->ngeom + static_cast<int>(GroundBoxes(stairs.ground).size()) && s->nq == plain->nq,
          "Steps: one box a step, no state added");
    if (s) mj_deleteModel(s);
    if (plain) mj_deleteModel(plain);
}

// A HalfCheetah playback batch of one copy, shown, reset and stepped once
struct StressedCheetah {
    std::shared_ptr<MjViewSlot> view = std::make_shared<MjViewSlot>();
    IEnvironmentBatch* batch = nullptr;
    std::vector<float> obs = std::vector<float>(17), final_obs = std::vector<float>(17);
    float reward = 0.0f;
    uint8_t terminated = 0, truncated = 0;

    explicit StressedCheetah(std::map<std::string, std::string> settings = {}) {
        std::string error;
        batch = MjEnvBatch::Create(*FindMjTask("HalfCheetah-v5"), ModelPath(*FindMjTask("HalfCheetah-v5")), settings, 1,
                                   view, error);
        Check(batch != nullptr, "a HalfCheetah batch: " + error);
        if (!batch) return;
        batch->ShowCopy(0);
        batch->Reset(11, obs.data());
        Step();
    }
    ~StressedCheetah() {
        if (batch) batch->Release();
    }
    void Ask(const MjStressRequest& request) {
        std::lock_guard<std::mutex> lock(view->mutex);
        view->requests.push_back(request);
    }
    void Step() {
        const std::vector<float> still(6, 0.0f);
        const PluginEnvironmentStepBuffers out{obs.data(), &reward, &terminated, &truncated, final_obs.data()};
        Check(batch->Step(still.data(), out), "step: " + batch->LastError());
    }
    // The shown copy's state in a model built from the view's scene
    double BodyX(int body_from_robot_end) { return BodyPos(body_from_robot_end)[0]; }
    std::array<double, 3> BodyPos(int body_from_robot_end, double* spin = nullptr) {
        MjRobotSize robot;
        std::string error;
        mjModel* m = CompileMjScene(view->model_path, view->scene, robot, error);
        if (!m) return {0.0, 0.0, 0.0};
        mjData* d = mj_makeData(m);
        std::array<double, 3> pos{0.0, 0.0, 0.0};
        if (static_cast<size_t>(mj_stateSize(m, mjSTATE_FULLPHYSICS)) == view->state.size()) {
            mj_setState(m, d, view->state.data(), mjSTATE_FULLPHYSICS);
            mj_forward(m, d);
            const int body = body_from_robot_end < 0 ? 1 : robot.nbody + body_from_robot_end;
            for (int i = 0; i < 3; ++i) pos[i] = d->xpos[3 * body + i];
            if (spin && body_from_robot_end >= 0) {
                const int dof = m->jnt_dofadr[m->body_jntadr[body]];
                *spin = std::sqrt(d->qvel[dof + 3] * d->qvel[dof + 3] + d->qvel[dof + 4] * d->qvel[dof + 4] +
                                  d->qvel[dof + 5] * d->qvel[dof + 5]);
            }
        }
        mj_deleteData(d);
        mj_deleteModel(m);
        return pos;
    }
};

// The Stress panel's requests reach the copy a playback shows
void CheckStressRequests() {
    constexpr int kRootxSpeed = 8;  // HalfCheetah observes qpos[1:] (8 values), then qvel: rootx first
    {
        StressedCheetah left, kicked;
        kicked.Ask(MjStressRequest::MakeKick({2.0, 0.0, 0.0}, 0.0));
        left.Step();
        kicked.Step();
        Check(kicked.obs[kRootxSpeed] - left.obs[kRootxSpeed] > 1.5, "a forward kick of 2 m/s speeds the root up");
        StressedCheetah up;
        up.Ask(MjStressRequest::MakeKick({0.0, 0.0, 2.0}, 0.0));
        up.Step();
        Check(up.obs[kRootxSpeed + 1] - left.obs[kRootxSpeed + 1] > 1.0, "an up kick lifts it");
        // The same 2 m/s as a push held 0.2 s (4 steps of 0.05 s): slower to build, then about the same
        StressedCheetah timed, still;
        timed.Ask(MjStressRequest::MakeKick({2.0, 0.0, 0.0}, 0.2));
        timed.Step();
        still.Step();
        const double after_one = timed.obs[kRootxSpeed] - still.obs[kRootxSpeed];
        for (int i = 0; i < 3; ++i) {
            timed.Step();
            still.Step();
        }
        const double after_four = timed.obs[kRootxSpeed] - still.obs[kRootxSpeed];
        Check(after_one > 0.2 && after_one < 1.2 && after_four > 1.2,
              "a push over 0.2 s builds the speed over its four steps");
        timed.Step();
        still.Step();
        Check(std::abs((timed.obs[kRootxSpeed] - still.obs[kRootxSpeed]) - after_four) < 1.0,
              "and stops pushing when its time is up");
    }
    {
        StressedCheetah pushed, left;
        const mjtNum force[6] = {300.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        pushed.Ask(MjStressRequest::MakePush(1, force));
        for (int i = 0; i < 3; ++i) {
            pushed.Step();
            left.Step();
        }
        Check(pushed.obs[kRootxSpeed] - left.obs[kRootxSpeed] > 0.5, "a held push keeps pulling the torso");
        pushed.Ask(MjStressRequest::MakeEndPush());
        pushed.Step();
        Check(std::isfinite(pushed.obs[kRootxSpeed]), "letting go");
    }
    {
        StressedCheetah c;
        c.Ask(MjStressRequest::MakeThrow(MjThrownObject{MjShape::Ball, {0.2, 0.0, 0.0}, 2.0}, MjThrow{}));
        c.Step();
        Check(c.view->scene.objects.size() == 1, "a throw adds an object slot to the scene the view is told of");
        const double start_gap = c.BodyX(0) - c.BodyX(-1);
        Check(start_gap > 2.0 && start_gap < 3.5, "the ball starts about 3 m ahead of the torso");
        bool obs_finite = true;
        for (float v : c.obs) obs_finite = obs_finite && std::isfinite(v);
        Check(obs_finite, "the robot still observes 17 numbers, all finite");
        double closest = start_gap;
        for (int i = 0; i < 15; ++i) {
            c.Step();
            closest = std::min(closest, std::abs(c.BodyX(0) - c.BodyX(-1)));
        }
        Check(closest < 0.8, "the ball reaches the cheetah");
        MjThrow above;
        above.up = 90.0;
        c.Ask(MjStressRequest::MakeThrow(MjThrownObject{MjShape::Ball, {0.2, 0.0, 0.0}, 2.0}, above));
        c.Step();
        Check(c.view->scene.objects.size() == 2, "a second throw while the first is out takes a new slot");
    }
    {
        // From the left (around 90) and turned and spinning: it starts beside the robot, spinning
        StressedCheetah c;
        MjThrow left;
        left.around = 90.0;
        left.distance = 2.0;
        left.quat = {0.7071067811865476, 0.0, 0.7071067811865476, 0.0};
        left.spin = {0.0, 0.0, 5.0};
        c.Ask(MjStressRequest::MakeThrow(MjThrownObject{MjShape::Capsule, {0.5, 0.1, 0.0}, 1.0}, left));
        c.Step();
        double spin = 0.0;
        const std::array<double, 3> object = c.BodyPos(0, &spin);
        const std::array<double, 3> torso = c.BodyPos(-1);
        Check(object[1] - torso[1] > 1.0 && std::abs(object[0] - torso[0]) < 1.0,
              "a throw from the left starts beside the robot, not ahead of it");
        Check(spin > 3.0, "a tumbling object leaves spinning");
    }
    {
        StressedCheetah c({{"max_episode_steps", "5"}});
        const MjGround rough{MjGroundKind::Rough, 0.5, 3};
        c.Ask(MjStressRequest::MakeGround(rough, false));
        c.Step();
        Check(c.view->scene.ground.kind == MjGroundKind::Flat, "a ground for the next episode waits");
        for (int i = 0; i < 3; ++i) c.Step();
        Check(c.truncated == 1 && c.view->scene.ground == rough && c.view->episode == 2,
              "it comes in when the episode ends at its step limit");
        const MjGround steps{MjGroundKind::Steps, 0.3, 2};
        c.Ask(MjStressRequest::MakeGround(steps, true));
        c.Step();
        Check(c.truncated == 1 && c.terminated == 0 && c.view->scene.ground == steps && c.view->episode == 3 &&
                  !c.view->last_ended_by_task,
              "a ground now: the episode is cut (truncated) and the next starts on it");
        Check(c.view->step == 0, "the new episode starts at step 0");
    }
}

// Training for robustness (board 5): settings, a ground per copy and episode,
// factors, pushes, the curriculum, Look ahead and the stats
MjEnvBatch* CheetahBatch(const std::map<std::string, std::string>& settings, int count, std::string& error) {
    const MjTaskSpec& spec = *FindMjTask("HalfCheetah-v5");
    return MjEnvBatch::Create(spec, ModelPath(spec), settings, count, nullptr, error);
}

void CheckRobustnessSettings() {
    MjRobustness r;
    std::string error;
    Check(ReadMjRobustness({}, r, error) && !r.Any(), "nothing set: no robustness (the plain task)");
    Check(ReadMjRobustness({{"grounds", "rough,steps"}, {"difficulty_from", "0.2"}, {"difficulty_to", "0.6"},
                            {"curriculum", "3000"}, {"push_every", "2"}, {"push_speed", "1"}, {"friction_percent", "20"},
                            {"mass_percent", "10"}, {"motor_percent", "5"}, {"look_ahead", "1"}},
                           r, error) &&
              r.grounds.size() == 2 && r.difficulty_from == 0.2 && r.difficulty_to == 0.6 && r.curriculum_mark == 3000.0 &&
              r.push_every == 2.0 && r.friction_percent == 20.0 && r.look_ahead && r.PerCopyModels(),
          "every robustness setting reads: " + error);
    Check(!ReadMjRobustness({{"grounds", "lava"}}, r, error) && error.find("lava") != std::string::npos,
          "an unknown ground is refused");
    Check(!ReadMjRobustness({{"difficulty_from", "0.8"}, {"difficulty_to", "0.2"}}, r, error), "from above to is refused");
    Check(!ReadMjRobustness({{"mass_percent", "95"}}, r, error), "a factor beyond 90 % is refused");
    Check(!ReadMjRobustness({{"look_ahead", "yes"}}, r, error), "a flag is 1 or 0");
    // Throws (TOFIX216 T1)
    Check(ReadMjRobustness({{"throw_every", "2"}, {"throw_object", "capsule"}, {"throw_size_from", "0.2"},
                            {"throw_size_to", "0.4"}, {"throw_mass_from", "1"}, {"throw_mass_to", "2"},
                            {"throw_speed_from", "4"}, {"throw_speed_to", "6"}},
                           r, error) &&
              r.throw_every == 2.0 && r.throw_shape == MjShape::Capsule && r.throw_size_from == 0.2 &&
              r.throw_size_to == 0.4 && r.throw_mass_from == 1.0 && r.throw_mass_to == 2.0 &&
              r.throw_speed_from == 4.0 && r.throw_speed_to == 6.0 && r.PerCopyModels(),
          "the throw settings read, and throws give each copy its own model: " + error);
    Check(ReadMjRobustness({{"throw_object", "any"}}, r, error) && !r.throw_shape && !r.Any(),
          "Any is no one shape; throws off by default");
    Check(!ReadMjRobustness({{"throw_object", "rock"}}, r, error) && error.find("rock") != std::string::npos,
          "an unknown object is refused");
    Check(!ReadMjRobustness({{"throw_mass_from", "4"}, {"throw_mass_to", "2"}}, r, error),
          "a throw's from above its to is refused");

    const MjTaskSpec& spec = *FindMjTask("HalfCheetah-v5");
    PluginEnvironmentInfo listed, described;
    Check(DescribeMjTask(spec, ModelPath(spec), listed, error), "HalfCheetah describes itself");
    bool has_section = false;
    for (const auto& s : listed.settings) has_section = has_section || s.section == "Robustness (training)";
    Check(has_section, "the robustness settings are listed under their section");
    Check(DescribeMjTaskWith(spec, listed, {{"look_ahead", "1"}}, described, error) &&
              described.ObservationSize() == listed.ObservationSize() + kLookAheadCount,
          "Look ahead adds its 10 heights to the observation");
    Check(DescribeMjTaskWith(spec, listed, {}, described, error) && described.ObservationSize() == listed.ObservationSize(),
          "without it the observation is the task's");
    Check(!DescribeMjTaskWith(spec, listed, {{"grounds", "lava"}}, described, error), "bad settings are refused");
}

void CheckRobustBatches() {
    std::string error;
    {
        std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> plain(CheetahBatch({}, 3, error),
                                                                [](MjEnvBatch* b) { b->Release(); });
        std::vector<float> obs(3 * 17);
        Check(plain && plain->Reset(1, obs.data()), "a plain batch: " + error);
        if (plain)
            Check(plain->ModelOf(0) == plain->ModelOf(1) && plain->ModelOf(1) == plain->ModelOf(2) &&
                      plain->Stats().empty(),
                  "without robustness all copies share one model, and no Difficulty or Falls before an episode ends");
    }
    const std::map<std::string, std::string> grounds{{"grounds", "rough,steps"}, {"difficulty_from", "0.3"},
                                                     {"difficulty_to", "0.7"}, {"max_episode_steps", "5"}};
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> a(CheetahBatch(grounds, 4, error), [](MjEnvBatch* b) { b->Release(); });
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> b(CheetahBatch(grounds, 4, error), [](MjEnvBatch* b) { b->Release(); });
    Check(a && b, "batches with grounds: " + error);
    if (!a || !b) return;
    std::vector<float> obs(4 * 17), final_obs(4 * 17), rewards(4);
    std::vector<uint8_t> terminated(4), truncated(4);
    a->Reset(9, obs.data());
    b->Reset(9, obs.data());
    bool kinds = true, same = true, differ = false;
    for (int i = 0; i < 4; ++i) {
        const MjGround& g = a->SceneOf(i).ground;
        kinds = kinds && (g.kind == MjGroundKind::Rough || g.kind == MjGroundKind::Steps) && g.difficulty >= 0.3 &&
                g.difficulty <= 0.7;
        same = same && g == b->SceneOf(i).ground;
        if (i) differ = differ || g != a->SceneOf(0).ground;
    }
    Check(kinds, "each copy plays a chosen ground with a difficulty from 0.3 to 0.7");
    Check(same, "the same seed gives each copy the same ground");
    Check(differ && a->ModelOf(0) != a->ModelOf(1), "copies get grounds of their own");
    const MjGround first = a->SceneOf(0).ground;
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                           final_obs.data()};
    const std::vector<float> still(4 * 6, 0.0f);
    for (int s = 0; s < 5; ++s) a->Step(still.data(), out);
    Check(truncated[0] == 1 && a->SceneOf(0).ground != first, "the next episode draws a new ground");
    bool reported = false;
    for (const auto& stat : a->Stats()) reported = reported || (stat.label == "Difficulty" || stat.label == "Falls");
    Check(reported, "the batch reports its difficulty and falls");

    // Factors: each episode's model scaled within the ranges
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> f(
        CheetahBatch({{"friction_percent", "50"}, {"mass_percent", "30"}, {"motor_percent", "20"}}, 3, error),
        [](MjEnvBatch* b) { b->Release(); });
    Check(f != nullptr, "a batch with factors: " + error);
    if (f) {
        std::vector<float> fobs(3 * 17);
        f->Reset(4, fobs.data());
        bool in_range = true, varied = false;
        for (int i = 0; i < 3; ++i) {
            // bthigh: gear 120 and gain 1 in the file; the gear stays, the gain scales
            const mjModel* fm = f->ModelOf(i);
            const double gain = fm->actuator_gainprm[0];
            in_range = in_range && gain >= 0.8 - 1e-9 && gain <= 1.2 + 1e-9 && fm->actuator_gear[0] == 120.0;
            varied = varied || std::abs(gain - 1.0) > 1e-6;
        }
        Check(in_range && varied, "motor strength varies within +/- 20 %");
    }

    // Pushes: the same seed with and without them parts the root's speed
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> pushed(
        CheetahBatch({{"push_every", "0.1"}, {"push_speed", "3"}}, 1, error), [](MjEnvBatch* b) { b->Release(); });
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> left(CheetahBatch({}, 1, error), [](MjEnvBatch* b) { b->Release(); });
    Check(pushed && left, "batches for pushes: " + error);
    if (pushed && left) {
        std::vector<float> po(17), lo(17), pf(17), lf(17), pr(1), lr(1);
        std::vector<uint8_t> pt(1), ptr(1), lt(1), ltr(1);
        pushed->Reset(2, po.data());
        left->Reset(2, lo.data());
        const PluginEnvironmentStepBuffers pout{po.data(), pr.data(), pt.data(), ptr.data(), pf.data()};
        const PluginEnvironmentStepBuffers lout{lo.data(), lr.data(), lt.data(), ltr.data(), lf.data()};
        const std::vector<float> zero(6, 0.0f);
        double apart = 0.0;
        for (int s = 0; s < 20; ++s) {
            pushed->Step(zero.data(), pout);
            left->Step(zero.data(), lout);
            for (int k = 8; k < 11; ++k) apart = std::max(apart, static_cast<double>(std::abs(po[k] - lo[k])));
        }
        Check(apart > 0.3, "pushes change the robot's motion");
    }

    // Throws (TOFIX216 T2): each copy's episode objects in its slots, thrown at its own times
    const std::map<std::string, std::string> throws{{"throw_every", "0.3"}, {"throw_object", "box"},
                                                    {"throw_size_from", "0.1"}, {"throw_size_to", "0.3"},
                                                    {"throw_mass_from", "1"}, {"throw_mass_to", "3"},
                                                    {"throw_speed_from", "5"}, {"throw_speed_to", "8"}};
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> t1(CheetahBatch(throws, 2, error), [](MjEnvBatch* b) { b->Release(); });
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> t2(CheetahBatch(throws, 2, error), [](MjEnvBatch* b) { b->Release(); });
    Check(t1 && t2 && t1->ObservationSize() == 17, "batches with throws observe what the task does: " + error);
    if (t1 && t2) {
        std::vector<float> o1(2 * 17), o2(2 * 17), f1(2 * 17), r1(2);
        std::vector<uint8_t> e1(2), c1(2);
        t1->Reset(5, o1.data());
        t2->Reset(5, o2.data());
        bool drawn = true, alike = true;
        for (int i = 0; i < 2; ++i) {
            const auto& objects = t1->SceneOf(i).objects;
            drawn = drawn && objects.size() == static_cast<size_t>(kTrainingThrowSlots);
            for (const auto& o : objects) {
                drawn = drawn && o.shape == MjShape::Box && o.mass >= 1.0 && o.mass <= 3.0;
                for (int k = 0; k < 3; ++k) drawn = drawn && o.size[k] >= 0.1 && o.size[k] <= 0.3;
            }
            alike = alike && objects == t2->SceneOf(i).objects;
        }
        Check(drawn, "each copy draws 4 boxes of 0.1 to 0.3 m and 1 to 3 kg for its episode");
        Check(alike && t1->SceneOf(0).objects != t1->SceneOf(1).objects, "the same seed draws the same objects, copies their own");
        // Something flies: an object's velocity after the first throw (at 0.15 to 0.45 s)
        const PluginEnvironmentStepBuffers thrown_out{o1.data(), r1.data(), e1.data(), c1.data(), f1.data()};
        const std::vector<float> zero(2 * 6, 0.0f);
        const int robot_nv = t1->Robot().nv;
        double fastest = 0.0;
        for (int s = 0; s < 20; ++s) {
            t1->Step(zero.data(), thrown_out);
            const mjData* d = t1->DataOf(0);
            for (int v = robot_nv; v < t1->ModelOf(0)->nv; ++v) fastest = std::max(fastest, std::abs(d->qvel[v]));
        }
        Check(fastest > 3.0, "a thrown object flies (" + std::to_string(fastest) + " m/s)");
    }
    {
        const auto& spec = *FindMjTask("HalfCheetah-v5");
        const auto info = Describe(spec);
        auto threaded = throws;
        threaded["threads"] = "1";
        const auto one = Run(spec, info, threaded, 4, 42, 120);
        threaded["threads"] = "4";
        const auto four = Run(spec, info, threaded, 4, 42, 120);
        auto plain_settings = throws;
        plain_settings["throw_every"] = "0";
        const auto plain = Run(spec, info, plain_settings, 4, 42, 120);
        Check(Same(one, four), "throws: seed 42 gives the same runs on one thread and on four");
        Check(!Same(one, plain), "throws change the runs");
    }

    // Look ahead: 10 more values, the ground's height ahead of the root
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> look(
        CheetahBatch({{"look_ahead", "1"}, {"grounds", "steps"}, {"difficulty_from", "1"}, {"difficulty_to", "1"}}, 2,
                     error),
        [](MjEnvBatch* b) { b->Release(); });
    Check(look && look->ObservationSize() == 17 + kLookAheadCount, "Look ahead observes 27 values: " + error);
    if (look) {
        std::vector<float> lobs(2 * 27);
        look->Reset(6, lobs.data());
        bool match = true;
        for (int i = 0; i < 2; ++i)
            for (int k = 0; k < kLookAheadCount; ++k)
                match = match && std::abs(lobs[static_cast<size_t>(i) * 27 + 17 + k] -
                                          static_cast<float>(look->ProfileOf(i).At(look->RootX(i) + 0.2 * (k + 1)))) < 1e-6f;
        Check(match, "the heights are the copy's ground ahead of its root");
        Check(look->ProfileOf(0).At(look->ProfileOf(0).x0 + look->ProfileOf(0).boxes.front().x0 + 0.01) ==
                  look->ProfileOf(0).boxes.front().height,
              "the profile reads a step's height on the step");
    }

    // The curriculum: the level rises by 0.1 when the mean of recent returns passes the mark
    MjRobustness r;
    r.grounds = {MjGroundKind::Rough};
    r.difficulty_from = 0.0;
    r.difficulty_to = 0.25;
    r.curriculum_mark = 100.0;
    MjCurriculum curriculum;
    curriculum.Start(r, 1);  // judged on 20 episodes
    for (int e = 0; e < 19; ++e) curriculum.Finished(150.0);
    Check(curriculum.Level() == 0.0 && curriculum.Rising(), "19 good episodes are not yet enough");
    Check(curriculum.Finished(150.0) && std::abs(curriculum.Level() - 0.1) < 1e-12, "the 20th raises it by 0.1");
    for (int e = 0; e < 20; ++e) curriculum.Finished(50.0);
    Check(std::abs(curriculum.Level() - 0.1) < 1e-12, "poor episodes do not raise it");
    for (int e = 0; e < 40; ++e) curriculum.Finished(500.0);
    Check(std::abs(curriculum.Level() - 0.25) < 1e-12 && !curriculum.Rising(), "it stops at 'to'");
}

// A reset starts the curriculum over: the same seed gives the same episodes on a batch that has run
// ---------------------------------------------------------------- copies saved and taken back

using Batch = std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)>;

Batch MakeBatch(const MjTaskSpec& spec, const std::map<std::string, std::string>& settings, int count, std::string& error) {
    return Batch(MjEnvBatch::Create(spec, ModelPath(spec), settings, count, nullptr, error), [](MjEnvBatch* b) { b->Release(); });
}

// Steps `batch` `steps` times with actions from `random` and adds what it gives to `all`
bool StepOn(MjEnvBatch& batch, const PluginEnvironmentInfo& info, MjRandom& random, int steps, Rollout& all) {
    const int count = batch.Count();
    const size_t copies = static_cast<size_t>(count), obs_values = copies * static_cast<size_t>(batch.ObservationSize());
    std::vector<float> obs(obs_values), final_obs(obs_values), rewards(copies);
    std::vector<uint8_t> terminated(copies), truncated(copies);
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(), final_obs.data()};
    for (int s = 0; s < steps; ++s) {
        const auto actions = Actions(info, count, random);
        std::fill(final_obs.begin(), final_obs.end(), 0.0f);
        if (!batch.Step(actions.data(), out)) return false;
        all.obs.insert(all.obs.end(), obs.begin(), obs.end());
        all.final_obs.insert(all.final_obs.end(), final_obs.begin(), final_obs.end());
        all.rewards.insert(all.rewards.end(), rewards.begin(), rewards.end());
        all.terminated.insert(all.terminated.end(), terminated.begin(), terminated.end());
        all.truncated.insert(all.truncated.end(), truncated.begin(), truncated.end());
    }
    return true;
}

int Ended(const Rollout& r) {
    int ended = 0;
    for (size_t i = 0; i < r.terminated.size(); ++i) ended += r.terminated[i] || r.truncated[i] ? 1 : 0;
    return ended;
}

std::string StatsText(const MjEnvBatch& batch) {
    std::string text;
    for (const auto& stat : batch.Stats()) text += stat.label + " " + stat.value + " (" + stat.note + "); ";
    return text;
}

// The saved copies end with the sum of the bytes before it (FNV-1a): `state` with that sum made right again,
// for bytes that are wrong in one known place only
void Seal(std::vector<uint8_t>& state) {
    if (state.size() < sizeof(uint64_t)) return;
    uint64_t sum = 0xCBF29CE484222325ull;
    for (size_t i = 0; i + sizeof(sum) < state.size(); ++i) sum = (sum ^ state[i]) * 0x100000001B3ull;
    std::memcpy(state.data() + state.size() - sizeof(sum), &sum, sizeof(sum));
}

struct SavedCase {
    std::string name;
    const char* task = "HalfCheetah-v5";
    std::map<std::string, std::string> settings;
    int count = 3;
    int before = 90, after = 90;
};

// Copies saved in the middle of their episodes and taken back by a new batch, by one that was running
// other episodes and by the batch itself later: each goes on to the numbers the batch that was never
// stopped gives, bit for bit, and ends in the same saved bytes
void CheckSavedCase(const SavedCase& c) {
    const MjTaskSpec& spec = *FindMjTask(c.task);
    const PluginEnvironmentInfo info = Describe(spec);
    std::string error;
    Batch a = MakeBatch(spec, c.settings, c.count, error), fresh = MakeBatch(spec, c.settings, c.count, error),
          running = MakeBatch(spec, c.settings, c.count, error);
    Check(a && fresh && running, c.name + ": its batches: " + error);
    if (!a || !fresh || !running) return;
    std::vector<float> obs(static_cast<size_t>(c.count) * static_cast<size_t>(a->ObservationSize()));
    Rollout before, on_a, on_fresh, on_running, back, other;
    std::vector<uint8_t> state, end_a, end_fresh, end_running, end_back, at_once, at_once_running;
    MjRandom random(5);
    const bool saved = a->CanSaveState() && a->Reset(11, obs.data()) && StepOn(*a, info, random, c.before, before) &&
                       a->SaveState(state) && !state.empty();
    Check(saved, c.name + ": copies in the middle of their episodes are saved: " + a->LastError());
    if (!saved) return;
    MjRandom for_a = random, for_fresh = random, for_running = random, for_back = random, elsewhere(123);
    const bool went_on = StepOn(*a, info, for_a, c.after, on_a) && a->SaveState(end_a);
    const std::string stats = StatsText(*a);
    const bool taken = fresh->RestoreState(state.data(), state.size()) && fresh->SaveState(at_once) &&
                       StepOn(*fresh, info, for_fresh, c.after, on_fresh) && fresh->SaveState(end_fresh);
    Check(went_on && taken && Same(on_a, on_fresh) && end_a == end_fresh && StatsText(*fresh) == stats,
          c.name + ": a new batch that takes them back goes on to the same numbers, bit for bit " + fresh->LastError());
    // What a batch holds after taking them is what was saved, whole: the solver's warm start, each episode's
    // return so far, the factors each copy's model was built with
    Check(taken && at_once == state, c.name + ": saved again at once, they are the bytes it took");
    const bool retaken = running->Reset(77, obs.data()) && StepOn(*running, info, elsewhere, 41, other) &&
                         running->RestoreState(state.data(), state.size()) && running->SaveState(at_once_running) &&
                         StepOn(*running, info, for_running, c.after, on_running) && running->SaveState(end_running);
    Check(retaken && Same(on_a, on_running) && end_a == end_running && StatsText(*running) == stats,
          c.name + ": as does a batch that was running other episodes " + running->LastError());
    Check(retaken && at_once_running == state, c.name + ": and it holds the bytes it took, none of its own episodes'");
    const bool again = a->RestoreState(state.data(), state.size()) && StepOn(*a, info, for_back, c.after, back) &&
                       a->SaveState(end_back);
    Check(again && Same(on_a, back) && end_a == end_back,
          c.name + ": and the batch itself, taken back to where it was " + a->LastError());
    Check(Ended(before) > 0 && Ended(on_a) > 0,
          c.name + ": episodes ended before and after its copies were saved (" + std::to_string(Ended(before)) + ", " +
              std::to_string(Ended(on_a)) + ")");
}

void CheckSavedCopies() {
    const std::map<std::string, std::string> pushes{{"push_every", "0.2"}, {"push_speed", "2"}, {"max_episode_steps", "12"}};
    const std::map<std::string, std::string> throws{{"throw_every", "0.15"}, {"throw_speed_from", "4"}, {"max_episode_steps", "12"}};
    const std::map<std::string, std::string> grounds{{"grounds", "flat,rough,slopes,steps,obstacles"}, {"difficulty_from", "0.2"},
                                                     {"difficulty_to", "0.9"}, {"max_episode_steps", "9"}};
    const std::map<std::string, std::string> factors{{"friction_percent", "50"}, {"mass_percent", "30"}, {"motor_percent", "20"},
                                                     {"max_episode_steps", "9"}};
    std::map<std::string, std::string> all = grounds;
    for (const auto* part : {&pushes, &throws, &factors})
        for (const auto& [key, value] : *part) all[key] = value;
    all["look_ahead"] = "1";
    all["max_episode_steps"] = "10";
    std::map<std::string, std::string> threads = all;
    threads["threads"] = "3";
    for (const auto& task : MjTasks()) {
        // The pendulum falls by itself; a task that never ends by itself is cut short
        SavedCase plain{task.id + " saved", task.id.c_str(), {}, 3};
        if (task.id != "InvertedPendulum-v5") plain.settings["max_episode_steps"] = "25";
        CheckSavedCase(plain);
    }
    CheckSavedCase({"a cheetah that is pushed", "HalfCheetah-v5", pushes});
    CheckSavedCase({"a cheetah things are thrown at", "HalfCheetah-v5", throws});
    CheckSavedCase({"a cheetah on grounds", "HalfCheetah-v5", grounds, 4});
    CheckSavedCase({"a cheetah of other masses, frictions and motors", "HalfCheetah-v5", factors});
    CheckSavedCase({"a cheetah on grounds it sees ahead", "HalfCheetah-v5",
                    {{"grounds", "steps,obstacles"}, {"look_ahead", "1"}, {"max_episode_steps", "9"}}});
    // The pendulum's episodes pay: the curriculum's level rises on the way, and is saved with what it has seen
    CheckSavedCase({"a pendulum with a curriculum", "InvertedPendulum-v5",
                    {{"grounds", "rough"}, {"curriculum", "0.5"}, {"max_episode_steps", "3"}}, 2, 60, 60});
    CheckSavedCase({"a cheetah with all of it", "HalfCheetah-v5", all, 4});
    CheckSavedCase({"the same on three threads", "HalfCheetah-v5", threads, 5});

    // The threads are not part of the copies: saved on three, they go on on one
    {
        const MjTaskSpec& spec = *FindMjTask("HalfCheetah-v5");
        const PluginEnvironmentInfo info = Describe(spec);
        std::string error;
        std::map<std::string, std::string> one = all;
        one["threads"] = "1";
        Batch a = MakeBatch(spec, threads, 5, error), b = MakeBatch(spec, one, 5, error);
        Check(a && b && a->Threads() == 3 && b->Threads() == 1, "batches on three threads and on one: " + error);
        if (a && b) {
            std::vector<float> obs(static_cast<size_t>(5) * static_cast<size_t>(a->ObservationSize()));
            std::vector<uint8_t> state;
            Rollout before, on_a, on_b;
            MjRandom random(5);
            const bool saved = a->Reset(3, obs.data()) && StepOn(*a, info, random, 40, before) && a->SaveState(state);
            MjRandom for_a = random, for_b = random;
            Check(saved && b->RestoreState(state.data(), state.size()) && StepOn(*a, info, for_a, 40, on_a) &&
                      StepOn(*b, info, for_b, 40, on_b) && Same(on_a, on_b),
                  "copies saved on three threads go on the same on one: " + b->LastError());
        }
    }

    // What is refused, and that the batch is then as it was
    const MjTaskSpec& cheetah = *FindMjTask("HalfCheetah-v5");
    const PluginEnvironmentInfo info = Describe(cheetah);
    std::string error;
    Batch from = MakeBatch(cheetah, all, 3, error), into = MakeBatch(cheetah, all, 3, error), twin = MakeBatch(cheetah, all, 3, error);
    Check(from && into && twin, "batches to refuse copies: " + error);
    if (!from || !into || !twin) return;
    std::vector<float> obs(static_cast<size_t>(3) * static_cast<size_t>(from->ObservationSize()));
    std::vector<uint8_t> state, none{1, 2, 3};
    Check(!from->SaveState(none) && none.empty() && from->LastError() == "Reset the environments before their copies are saved.",
          "copies are saved after a Reset: " + from->LastError());
    Rollout unused, on_into, on_twin;
    MjRandom random(8), for_into(21), for_twin(21);
    const bool ready = from->Reset(4, obs.data()) && StepOn(*from, info, random, 30, unused) && from->SaveState(state) &&
                       into->Reset(6, obs.data()) && twin->Reset(6, obs.data()) && StepOn(*into, info, for_into, 25, on_into) &&
                       StepOn(*twin, info, for_twin, 25, on_twin);
    Check(ready && state.size() > 64, "copies to refuse: " + from->LastError() + into->LastError());
    if (!ready || state.size() <= 64) return;
    const auto refused = [&](MjEnvBatch& batch, const std::vector<uint8_t>& bytes, const std::string& words, const std::string& what) {
        const bool ok = !batch.RestoreState(bytes.data(), bytes.size()) && batch.LastError() == words;
        Check(ok, what + ": " + batch.LastError());
    };
    // Where the fields are: "CXMJ", the layout, MuJoCo's version, the size of its numbers, the count, the
    // observation and action sizes (four bytes each), then the settings' sum (eight)
    const auto with = [&state](size_t at, uint8_t add, bool sealed) {
        std::vector<uint8_t> bytes = state;
        bytes[at] = static_cast<uint8_t>(bytes[at] + add);
        if (sealed) Seal(bytes);
        return bytes;
    };
    refused(*into, {}, "These are not the saved copies of a MuJoCo task.", "no bytes are no copies");
    refused(*into, std::vector<uint8_t>(state.begin(), state.begin() + 12), "These are not the saved copies of a MuJoCo task.",
            "nor are a few");
    refused(*into, with(0, 1, true), "These are not the saved copies of a MuJoCo task.", "nor another program's");
    refused(*into, with(4, 1, true), "The copies were saved by another version of the MuJoCo plugin.",
            "copies of another layout are refused");
    refused(*into, with(state.size() / 2, 1, false), "The saved copies are damaged.", "a byte that changed on the disk is found");
    refused(*into, with(state.size() - 1, 1, false), "The saved copies are damaged.", "also in the sum itself");
    refused(*into, std::vector<uint8_t>(state.begin(), state.end() - 1), "The saved copies are damaged.", "copies cut short are refused");
    {
        std::vector<uint8_t> longer = state;
        longer.insert(longer.end() - 8, 4, uint8_t{0});
        Seal(longer);
        refused(*into, longer, "The saved copies are damaged.", "as are copies with more behind them");
    }
    {
        const std::string version = std::to_string(mj_version());
        std::vector<uint8_t> other = with(8, 1, true);
        refused(*into, other,
                "The copies were saved with MuJoCo " + std::to_string(mj_version() + 1) + " and this is MuJoCo " + version +
                    ": another version does not step to the same numbers.",
                "copies of another MuJoCo are refused");
    }
    refused(*into, with(28, 1, true), "The copies were saved with other settings of the environment.",
            "copies of other settings are refused");
    {
        // The last number of the last copy's physics, with the sum made right: one MuJoCo's state never holds
        std::vector<uint8_t> unsound = state;
        const mjtNum not_a_number = std::nan("");
        std::memcpy(unsound.data() + unsound.size() - sizeof(uint64_t) - sizeof(mjtNum), &not_a_number, sizeof(mjtNum));
        Seal(unsound);
        refused(*into, unsound, "The saved copies are damaged.", "copies with a number that is not finite are refused");
    }
    {
        // Copies of a batch of two, of the pendulum, and of the cheetah with other settings
        Batch two = MakeBatch(cheetah, all, 2, error);
        const MjTaskSpec& pendulum = *FindMjTask("InvertedPendulum-v5");
        Batch other_task = MakeBatch(pendulum, {}, 3, error);
        std::map<std::string, std::string> harder = all;
        harder["push_speed"] = "3";
        Batch other_settings = MakeBatch(cheetah, harder, 3, error);
        Check(two && other_task && other_settings, "other batches: " + error);
        if (two && other_task && other_settings) {
            std::vector<float> o(static_cast<size_t>(3) * static_cast<size_t>(from->ObservationSize()));
            std::vector<uint8_t> of_two, of_pendulum, of_harder;
            Check(two->Reset(1, o.data()) && two->SaveState(of_two) && other_task->Reset(1, o.data()) &&
                      other_task->SaveState(of_pendulum) && other_settings->Reset(1, o.data()) &&
                      other_settings->SaveState(of_harder),
                  "they save their copies");
            refused(*into, of_two, "The saved copies are 2 with 27 observations and 6 actions; these are 3 with 27 and 6.",
                    "copies of another count are refused");
            refused(*into, of_pendulum, "The saved copies are 3 with 4 observations and 1 actions; these are 3 with 27 and 6.",
                    "as are another task's");
            refused(*into, of_harder, "The copies were saved with other settings of the environment.",
                    "and those of other robustness settings");
        }
    }
    // After all of that the batch is as it was: it goes on as its twin does, which was asked nothing
    std::vector<uint8_t> end_into, end_twin;
    Check(StepOn(*into, info, for_into, 40, on_into) && StepOn(*twin, info, for_twin, 40, on_twin) && Same(on_into, on_twin) &&
              into->SaveState(end_into) && twin->SaveState(end_twin) && end_into == end_twin,
          "a batch that refused copies is as it was: " + into->LastError());
}

void CheckResetRestartsCurriculum() {
    // A balanced pendulum earns a positive return without a learned controller.
    const auto* task = FindMjTask("InvertedPendulum-v5");
    Check(task != nullptr, "the curriculum test task is registered");
    if (!task) return;
    std::string error;
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> batch(
        MjEnvBatch::Create(*task, ModelPath(*task),
                           {{"grounds", "rough"}, {"curriculum", "0.5"}, {"max_episode_steps", "3"}}, 2, nullptr, error),
        [](MjEnvBatch* b) { b->Release(); });
    Check(batch != nullptr, "a batch with a curriculum: " + error);
    if (!batch) return;
    const auto difficulty = [&batch] {
        for (const auto& stat : batch->Stats())
            if (stat.label == "Difficulty") return stat.value;
        return std::string();
    };
    const size_t copies = 2, width = static_cast<size_t>(batch->ObservationSize());
    std::vector<float> obs(copies * width), final_obs(copies * width);
    std::vector<float> rewards(copies), actions(copies * static_cast<size_t>(batch->ActionSize()), 0.0f);
    std::vector<uint8_t> terminated(copies), truncated(copies);
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(), final_obs.data()};
    Check(batch->Reset(7, obs.data()) && difficulty() == "0.00", "it starts at 'from': " + difficulty());
    const auto ground = batch->ProfileOf(0).heights;
    bool stepped = true;
    for (int s = 0; s < 60; ++s) stepped = stepped && batch->Step(actions.data(), out);
    Check(stepped && difficulty() > "0.00" && batch->ProfileOf(0).heights != ground,
          "good episodes raise it, and the ground with it: " + difficulty());
    Check(batch->Reset(7, obs.data()) && difficulty() == "0.00", "a reset starts it over: " + difficulty());
    Check(!ground.empty() && batch->ProfileOf(0).heights == ground, "and the seed gives the same ground");
}

// A kick spread over time on the shown copy is not part of copies its batch takes back: neither the force it
// left on the root nor the rest of its time goes on, and the copies step as in a batch nobody kicked
void CheckSavedCopiesEndAKick() {
    const MjTaskSpec& spec = *FindMjTask("HalfCheetah-v5");
    const PluginEnvironmentInfo info = Describe(spec);
    std::string error;
    auto view = std::make_shared<MjViewSlot>();
    Batch plain = MakeBatch(spec, {}, 1, error);
    Batch kicked(MjEnvBatch::Create(spec, ModelPath(spec), {}, 1, view, error), [](MjEnvBatch* b) { b->Release(); });
    Check(plain && kicked, "a batch and one that is shown: " + error);
    if (!plain || !kicked) return;
    std::vector<float> obs(static_cast<size_t>(plain->ObservationSize()));
    std::vector<uint8_t> state;
    Rollout before, on_plain, on_kicked, with_kick, without_kick;
    MjRandom random(9);
    const bool saved = plain->Reset(11, obs.data()) && StepOn(*plain, info, random, 5, before) && plain->SaveState(state);
    MjRandom for_plain = random, for_kicked = random, elsewhere(31), same_elsewhere(31);
    // 3 m/s over two seconds: forty steps of force on the root, of which one has passed when the copies come
    bool kicking = kicked->ShowCopy(0) && kicked->Reset(77, obs.data());
    {
        std::lock_guard<std::mutex> lock(view->mutex);
        view->requests.push_back(MjStressRequest::MakeKick({3.0, 0.0, 0.0}, 2.0));
    }
    kicking = kicking && StepOn(*kicked, info, elsewhere, 1, with_kick);
    Batch unkicked = MakeBatch(spec, {}, 1, error);
    const bool pushed = unkicked && unkicked->Reset(77, obs.data()) && StepOn(*unkicked, info, same_elsewhere, 1, without_kick) &&
                        !Same(with_kick, without_kick);
    Check(kicking && pushed, "the kick is pushing its copy: " + kicked->LastError());
    Check(saved && kicking && kicked->RestoreState(state.data(), state.size()) && StepOn(*plain, info, for_plain, 30, on_plain) &&
              StepOn(*kicked, info, for_kicked, 30, on_kicked) && Same(on_plain, on_kicked),
          "a kick in progress ends when its batch takes saved copies back: " + kicked->LastError());
}

// A folder of the test's own for the model files it writes, removed at its end
struct OwnFolder {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
                                 ("cyxwiz_test_mujoco_environments_" + std::to_string(std::random_device{}()));
    OwnFolder() { std::filesystem::create_directories(path); }
    ~OwnFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

// A model whose bodies fall asleep keeps bookkeeping outside the state MuJoCo gives: its batches train, and do
// not offer to save their copies
void CheckSleepingModelDoesNotSave(const std::filesystem::path& folder) {
    const MjTaskSpec& spec = *FindMjTask("HalfCheetah-v5");
    std::ifstream in(ModelPath(spec));
    std::string xml((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string option = "<option gravity=\"0 0 -9.81\" timestep=\"0.01\"/>";
    const size_t at = xml.find(option);
    Check(at != std::string::npos, "the cheetah's option line is as the test knows it");
    if (at == std::string::npos) return;
    xml.replace(at, option.size(), "<option gravity=\"0 0 -9.81\" timestep=\"0.01\"><flag sleep=\"enable\"/></option>");
    const std::filesystem::path path = folder / "sleeping_cheetah.xml";
    std::ofstream(path) << xml;
    std::string error;
    Batch awake = MakeBatch(spec, {}, 2, error);
    Batch asleep(MjEnvBatch::Create(spec, path.string(), {}, 2, nullptr, error), [](MjEnvBatch* b) { b->Release(); });
    Check(awake && asleep, "a cheetah, and one whose bodies fall asleep: " + error);
    if (!awake || !asleep) return;
    std::vector<float> obs(static_cast<size_t>(2) * static_cast<size_t>(asleep->ObservationSize()));
    Check(awake->CanSaveState() && !asleep->CanSaveState() && asleep->Reset(1, obs.data()),
          "a model whose bodies fall asleep is trained on, and its copies are not saved: " + asleep->LastError());
}

// A kick and a throw read where the robot is from the state, not from the places the data holds: after a step
// those are one model step old, and in a copy taken back from saved bytes they are fresh
void CheckKickAndThrowReadTheState(const std::filesystem::path& folder) {
    // A root that turns, then slides: the slide's axis turns with it
    const std::filesystem::path path = folder / "turning_slide.xml";
    std::ofstream(path) << R"(<mujoco>
  <worldbody>
    <body name="arm">
      <joint name="turn" type="hinge" axis="0 0 1"/>
      <joint name="reach" type="slide" axis="1 0 0"/>
      <geom type="box" size="0.1 0.05 0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
)";
    char why[512] = "";
    mjModel* arm = mj_loadXML(path.string().c_str(), nullptr, why, sizeof(why));
    Check(arm != nullptr, std::string("a root that turns, then slides: ") + why);
    if (arm) {
        mjData* d = mj_makeData(arm);
        const MjRobotSize robot{static_cast<int>(arm->nq), static_cast<int>(arm->nv), static_cast<int>(arm->nbody)};
        mj_forward(arm, d);       // the slide points along x
        d->qpos[0] = mjPI / 2.0;  // a quarter turn on it points along y; the data still has x
        KickRobot(arm, d, robot, {0.0, 1.0, 0.0});
        Check(d->qvel[0] == 0.0 && std::abs(d->qvel[1] - 1.0) < 1e-9,
              "a kick goes along the slide as the state has it: " + std::to_string(d->qvel[1]));
        mj_deleteData(d);
        mj_deleteModel(arm);
    }

    const MjTaskSpec& spec = *FindMjTask("HalfCheetah-v5");
    MjScene scene;
    scene.objects = {MjThrownObject{}};
    MjRobotSize robot;
    std::string error;
    mjModel* m = CompileMjScene(ModelPath(spec), scene, robot, error);
    Check(m != nullptr, "a cheetah with an object to throw: " + error);
    if (!m) return;
    mjData* old = mj_makeData(m);
    mjData* fresh = mj_makeData(m);
    mj_forward(m, old);    // its places are those of the start
    old->qpos[0] = 5.0;    // the root slid 5 m on, as a step moves the state on
    fresh->qpos[0] = 5.0;
    mj_forward(m, fresh);
    const bool thrown = ThrowObject(m, old, robot, 0, MjThrow{}) && ThrowObject(m, fresh, robot, 0, MjThrow{});
    Check(thrown && std::equal(old->qpos, old->qpos + m->nq, fresh->qpos) &&
              std::equal(old->qvel, old->qvel + m->nv, fresh->qvel),
          "a throw starts and aims from where the robot is in the state");
    mj_deleteData(old);
    mj_deleteData(fresh);
    mj_deleteModel(m);
}

}  // namespace

// ShowCopy: the shown copy's physics state reaches the view slot after Reset
// and every Step; out-of-range copies are refused; another batch can take the
// view; hiding or releasing frees it; a batch without a view has no picture.
void CheckShowCopy() {
    const MjTaskSpec& spec = *FindMjTask("InvertedPendulum-v5");
    std::string error;
    auto view = std::make_shared<MjViewSlot>();
    IEnvironmentBatch* batch = MjEnvBatch::Create(spec, ModelPath(spec), {}, 2, view, error);
    Check(batch != nullptr, "a batch with a view: " + error);
    if (!batch) return;
    Check(!batch->ShowCopy(2), "copy 2 of 2 copies is refused");
    Check(batch->ShowCopy(1), "copy 1 is shown");
    Check(view->owner == batch && view->copy == 1 && view->model_path == ModelPath(spec) && !view->title.empty(),
          "the view names the batch, the copy, the model file and the task");
    std::vector<float> obs(2 * 4), final_obs(2 * 4), rewards(2), actions(2, 0.5f);
    std::vector<uint8_t> terminated(2), truncated(2);
    batch->Reset(3, obs.data());
    mjModel* model = mj_loadXML(ModelPath(spec).c_str(), nullptr, nullptr, 0);
    const size_t size = static_cast<size_t>(mj_stateSize(model, mjSTATE_FULLPHYSICS));
    mj_deleteModel(model);
    Check(view->state.size() == size, "Reset publishes the copy's full physics state");
    const uint64_t after_reset = view->version;
    const auto before = view->state;
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                           final_obs.data()};
    for (int s = 0; s < 5; ++s) batch->Step(actions.data(), out);
    Check(view->version == after_reset + 5 && view->state != before, "every Step publishes the moved state");

    // The Engine's label for the shown copy (a training preview)
    PluginShownCopyLabel label{"Preview of update 12", "Training preview", {{"Networks of", "update 12"}}};
    batch->LabelShownCopy(label);
    Check(view->label.subtitle == "Preview of update 12" && view->label.status == "Training preview" &&
              view->label.rows.size() == 1 && view->label.rows[0].first == "Networks of",
          "the label reaches the view");
    Check(batch->ShowCopy(1) && view->label.subtitle.empty() && view->label.rows.empty(),
          "showing a copy again starts with the view's own words");
    // A training's own copy is watch only: a waiting disturbance is dropped
    view->requests.push_back(MjStressRequest{});
    PluginShownCopyLabel training{"Training copy 1", "Training", {}, true};
    batch->LabelShownCopy(training);
    Check(view->label.watch_only && view->requests.empty(), "a watch-only copy takes no disturbance");
    batch->ShowCopy(1);
    batch->LabelShownCopy(label);

    IEnvironmentBatch* other = MjEnvBatch::Create(spec, ModelPath(spec), {}, 1, view, error);
    Check(other && other->ShowCopy(0) && view->owner == other, "another batch takes the view");
    batch->LabelShownCopy(label);
    Check(view->label.subtitle.empty(), "a batch that does not show the copy cannot label it");
    const uint64_t taken = view->version;
    batch->Step(actions.data(), out);
    Check(view->version == taken && view->owner == other, "the first batch no longer publishes");
    if (other) other->Release();
    Check(view->owner == nullptr, "releasing the shown batch frees the view");
    Check(batch->ShowCopy(0) && batch->ShowCopy(-1) && view->owner == nullptr, "ShowCopy(-1) hides it");
    batch->Release();

    IEnvironmentBatch* plain = MjEnvBatch::Create(spec, ModelPath(spec), {}, 1, nullptr, error);
    Check(plain && !plain->ShowCopy(0), "a batch without a view has no picture");
    if (plain) plain->Release();
}

// ShowCopyAsGhost: a second batch publishes its copy into the view slot's
// ghost part beside the shown copy, with its own episode numbers; Release or
// ShowCopyAsGhost(-1) frees it; no view, no ghost.
void CheckGhostCopy() {
    const MjTaskSpec& spec = *FindMjTask("InvertedPendulum-v5");
    std::string error;
    auto view = std::make_shared<MjViewSlot>();
    IEnvironmentBatch* played = MjEnvBatch::Create(spec, ModelPath(spec), {}, 1, view, error);
    IEnvironmentBatch* ghost = MjEnvBatch::Create(spec, ModelPath(spec), {}, 1, view, error);
    Check(played && ghost, "two batches with one view: " + error);
    if (!played || !ghost) return;
    Check(played->ShowCopy(0) && !ghost->ShowCopyAsGhost(1, "b") && ghost->ShowCopyAsGhost(0, "robust"),
          "copy 1 of 1 is refused; copy 0 is the ghost");
    Check(view->owner == played && view->ghost.owner == ghost && view->ghost.name == "robust" &&
              view->ghost.model_path == ModelPath(spec),
          "the view shows one batch's copy and the other's as the ghost, named");
    std::vector<float> obs(4), ghost_obs(4), final_obs(4), rewards(1), ghost_rewards(1);
    std::vector<uint8_t> terminated(1), truncated(1);
    played->Reset(5, obs.data());
    ghost->Reset(5, ghost_obs.data());
    Check(!view->ghost.state.empty() && view->ghost.state == view->state,
          "on the same seed the ghost starts where the played copy starts");
    Check(view->published == 1 && view->ghost.published == 1, "each Reset is one published state");
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                           final_obs.data()};
    const PluginEnvironmentStepBuffers ghost_out{ghost_obs.data(), ghost_rewards.data(), terminated.data(),
                                                 truncated.data(), final_obs.data()};
    const std::vector<float> push(1, 0.8f), still(1, 0.0f);
    const uint64_t shown_version = view->version;
    for (int s = 0; s < 4; ++s) {
        played->Step(push.data(), out);
        Check(view->published == view->ghost.published + 1,
              "between the two steps the ghost is one state behind (the Viewport waits)");
        ghost->Step(still.data(), ghost_out);
    }
    Check(view->published == view->ghost.published && view->published == 5, "after both, the counts match");
    Check(view->ghost.step == 4 && view->step == 4 && view->version == shown_version + 4,
          "both publish every step, each into its own part");
    Check(view->ghost.state != view->state, "other actions, another state");
    Check(view->ghost.episode_return > 3.0, "the ghost counts its own return: " +
                                                std::to_string(view->ghost.episode_return));
    Check(ghost->ShowCopyAsGhost(-1, {}) && view->ghost.owner == nullptr && view->owner == played,
          "ShowCopyAsGhost(-1) removes the ghost, the shown copy stays");
    // One that played on alone pairs with the ghost again from their next start
    ghost->ShowCopyAsGhost(0, "robust");
    played->Step(push.data(), out);
    played->Step(push.data(), out);
    played->Reset(6, obs.data());
    ghost->Reset(6, ghost_obs.data());
    Check(view->ghost.published == view->published, "a start of both pairs them again");
    ghost->Step(still.data(), ghost_out);
    played->Reset(7, obs.data());
    ghost->Reset(7, ghost_obs.data());
    played->Step(push.data(), out);
    const bool waits = view->published == view->ghost.published + 1;
    ghost->Step(still.data(), ghost_out);
    Check(waits && view->published == view->ghost.published, "also when it was the ghost that played on");
    IEnvironmentBatch* other = MjEnvBatch::Create(spec, ModelPath(spec), {}, 1, view, error);
    Check(other && other->ShowCopy(0) && view->owner == other && view->ghost.owner == nullptr,
          "a batch that takes the view takes it without the other copy's ghost");
    if (other) other->Release();
    ghost->Release();
    Check(view->ghost.owner == nullptr, "releasing the ghost's batch frees it");
    played->Release();
    IEnvironmentBatch* plain = MjEnvBatch::Create(spec, ModelPath(spec), {}, 1, nullptr, error);
    Check(plain && !plain->ShowCopyAsGhost(0, "x"), "a batch without a view draws no ghost");
    if (plain) plain->Release();
}

// The shown copy's live numbers (the Viewport's overlay during playback):
// episode, step, the episode's return so far, the last action, and the
// return of the episode before once one ends.
void CheckLiveNumbers() {
    const MjTaskSpec& spec = *FindMjTask("InvertedPendulum-v5");
    std::string error;
    auto view = std::make_shared<MjViewSlot>();
    IEnvironmentBatch* batch = MjEnvBatch::Create(spec, ModelPath(spec), {{"max_episode_steps", "5"}}, 2, view, error);
    Check(batch != nullptr, "a batch with a view: " + error);
    if (!batch) return;
    Check(batch->ShowCopy(1), "copy 1 is shown");
    Check(std::abs(view->step_seconds - 0.04) < 1e-9, "the view knows a step is 0.04 s (2 x 0.02 s)");
    std::vector<float> obs(2 * 4), final_obs(2 * 4), rewards(2);
    std::vector<uint8_t> terminated(2), truncated(2);
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                           final_obs.data()};
    batch->Reset(3, obs.data());
    Check(view->episode == 1 && view->step == 0 && view->max_steps == 5 && view->action.empty() &&
              view->episode_return == 0.0 && !view->has_last_return,
          "after Reset: episode 1, step 0 of 5, no action yet");
    double sum = 0.0;
    for (int s = 0; s < 4; ++s) {
        const float actions[2] = {0.0f, 0.1f * static_cast<float>(s + 1)};
        batch->Step(actions, out);
        sum += rewards[1];
    }
    Check(view->episode == 1 && view->step == 4 && std::abs(view->episode_return - sum) < 1e-9,
          "four steps in: step 4 and the four rewards of copy 1 summed");
    Check(view->action.size() == 1 && std::abs(view->action[0] - 0.4f) < 1e-6f, "the last action of copy 1");
    const float last[2] = {0.0f, 0.0f};
    batch->Step(last, out);  // the fifth step ends the episode (the step limit)
    sum += rewards[1];
    Check(truncated[1] == 1, "the fifth step is cut at the limit");
    Check(view->episode == 2 && view->step == 0 && view->episode_return == 0.0 && view->has_last_return &&
              std::abs(view->last_return - sum) < 1e-9,
          "the next episode starts at step 0; the ended one's return is kept");
    batch->Release();
}

// Copies taken back in the middle of their episodes: the shown copy's return, and the ghost's, are their own
// so far, as the batch that saved them showed them
void CheckLiveNumbersOfCopiesTakenBack() {
    const MjTaskSpec& spec = *FindMjTask("InvertedPendulum-v5");
    std::string error;
    const std::map<std::string, std::string> settings{{"max_episode_steps", "9"}};
    auto view = std::make_shared<MjViewSlot>(), view_back = std::make_shared<MjViewSlot>();
    const auto release = [](MjEnvBatch* batch) {
        if (batch) batch->Release();
    };
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> from(MjEnvBatch::Create(spec, ModelPath(spec), settings, 2, view, error),
                                                             release);
    std::unique_ptr<MjEnvBatch, void (*)(MjEnvBatch*)> back(
        MjEnvBatch::Create(spec, ModelPath(spec), settings, 2, view_back, error), release);
    Check(from && back, "two batches with a view each: " + error);
    if (!from || !back) return;
    std::vector<float> obs(2 * 4), final_obs(2 * 4), rewards(2);
    std::vector<uint8_t> terminated(2), truncated(2), state;
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                           final_obs.data()};
    bool stepped = from->ShowCopy(1) && from->ShowCopyAsGhost(0, "before") && back->ShowCopy(1) &&
                   back->ShowCopyAsGhost(0, "before") && from->Reset(3, obs.data());
    double sum = 0.0, ghost_sum = 0.0;
    for (int s = 0; stepped && s < 3; ++s) {
        const float actions[2] = {0.0f, 0.1f * static_cast<float>(s + 1)};
        stepped = from->Step(actions, out) && terminated[0] == 0 && terminated[1] == 0;
        ghost_sum += rewards[0];
        sum += rewards[1];
    }
    Check(stepped && sum != 0.0 && std::abs(view->episode_return - sum) < 1e-9 && from->SaveState(state) &&
              back->RestoreState(state.data(), state.size()),
          "copies three steps into their episodes are taken back: " + from->LastError() + back->LastError());
    Check(view_back->episode == 1 && view_back->step == 3 && !view_back->has_last_return && view_back->action.empty() &&
              std::abs(view_back->episode_return - sum) < 1e-9,
          "the shown copy's return is its own so far, not 0: " + std::to_string(view_back->episode_return) + " of " +
              std::to_string(sum));
    Check(view_back->ghost.step == 3 && std::abs(view_back->ghost.episode_return - ghost_sum) < 1e-9,
          "as is the ghost's: " + std::to_string(view_back->ghost.episode_return) + " of " + std::to_string(ghost_sum));
}

int main(int argc, char** argv) {
    std::string trajectory;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--trajectory") trajectory = argv[i + 1];
    }
    CheckDescriptions();
    CheckSettings();
    CheckAutoreset();
    CheckDeterminism();
    CheckShowCopy();
    CheckGhostCopy();
    CheckLiveNumbers();
    CheckLiveNumbersOfCopiesTakenBack();
    CheckScenes();
    CheckStressRequests();
    CheckRobustnessSettings();
    CheckRobustBatches();
    CheckSavedCopies();
    CheckSavedCopiesEndAKick();
    {
        const OwnFolder own;
        CheckSleepingModelDoesNotSave(own.path);
        CheckKickAndThrowReadTheState(own.path);
    }
    CheckResetRestartsCurriculum();
    ReportSpeed();
    if (!trajectory.empty()) WriteTrajectories(trajectory);
    if (failures == 0) std::printf("test_mujoco_environments: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
