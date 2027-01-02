#include "project_manager.h"
#include "core/python_package_list.h"
#include "async_task_manager.h"
#include "core/engine_config.h"
#include "core/project_python_command.h"
#include "core/python_detector.h"
#include "core/settings_folder_move.h"
#include "core/user_folders.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <algorithm>
#include <cctype>
#include <system_error>
#include <thread>
#ifdef _WIN32
#include <winerror.h>
#endif
#include <vector>
#include <spdlog/spdlog.h>

namespace fs = std::filesystem;

namespace {

std::string GetVenvInterpreterPath(const fs::path& venv_dir) {
#ifdef _WIN32
    return (venv_dir / "Scripts" / "python.exe").string();
#else
    return (venv_dir / "bin" / "python").string();
#endif
}

std::vector<std::string> BuildVenvCommand(const std::string& python_exe, const fs::path& venv_dir, bool with_pip) {
    // Don't use -I flag - it causes venv to miss standard library modules
    std::vector<std::string> args = {python_exe, "-m", "venv", venv_dir.string()};
    if (!with_pip) {
        args.push_back("--without-pip");
    }
    return args;
}

// For the log: the arguments joined by spaces.
std::string CommandText(const std::vector<std::string>& args) {
    std::string text;
    for (const auto& arg : args) text += (text.empty() ? "" : " ") + arg;
    return text;
}

fs::path NormalizePath(const fs::path& path) {
    try {
        return fs::absolute(path).lexically_normal();
    } catch (...) {
        return path.lexically_normal();
    }
}

bool IsPathUnderRoot(const fs::path& path, const fs::path& root) {
    if (root.empty()) {
        return false;
    }
    auto norm_path = NormalizePath(path);
    auto norm_root = NormalizePath(root);

#ifdef _WIN32
    std::string path_str = norm_path.string();
    std::string root_str = norm_root.string();
    std::transform(path_str.begin(), path_str.end(), path_str.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::transform(root_str.begin(), root_str.end(), root_str.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (!root_str.empty() && root_str.back() != '\\' && root_str.back() != '/') {
        root_str += "\\";
    }
    return path_str.rfind(root_str, 0) == 0;
#else
    auto pit = norm_path.begin();
    auto rit = norm_root.begin();
    for (; rit != norm_root.end(); ++rit, ++pit) {
        if (pit == norm_path.end() || *pit != *rit) {
            return false;
        }
    }
    return true;
#endif
}

std::optional<fs::path> ReadPythonEnvInterpreterPath(const fs::path& project_dir) {
    fs::path env_file = project_dir / "python_env.json";
    if (!fs::exists(env_file)) {
        return std::nullopt;
    }

    try {
        std::ifstream file(env_file.string());
        if (!file.is_open()) {
            return std::nullopt;
        }
        nlohmann::json j;
        file >> j;

        if (!j.contains("python") || !j["python"].is_object()) {
            return std::nullopt;
        }
        const auto& python = j["python"];
        if (!python.contains("interpreter_path") || !python["interpreter_path"].is_string()) {
            return std::nullopt;
        }
        std::string interp = python["interpreter_path"].get<std::string>();
        if (interp.empty()) {
            return std::nullopt;
        }
        fs::path interp_path(interp);
        if (interp_path.is_relative()) {
            interp_path = project_dir / interp_path;
        }
        return fs::absolute(interp_path);
    } catch (...) {
        return std::nullopt;
    }
}

bool WritePythonEnvFile(const fs::path& project_dir, const std::string& interpreter_path) {
    if (interpreter_path.empty()) {
        return false;
    }

    std::string stored_path = interpreter_path;
    try {
        fs::path interp_path(interpreter_path);
        fs::path abs_interp = fs::absolute(interp_path);
        if (IsPathUnderRoot(abs_interp, project_dir)) {
            std::error_code ec;
            fs::path rel = fs::relative(abs_interp, project_dir, ec);
            if (!ec && !rel.empty()) {
                stored_path = rel.string();
            }
        }
    } catch (...) {
        // Keep the original path if normalization fails
    }

    nlohmann::json j;
    j["python"] = {
        {"interpreter_path", stored_path}
    };

    fs::path env_file = project_dir / "python_env.json";
    std::ofstream file(env_file.string());
    if (!file.is_open()) {
        spdlog::error("Failed to write python_env.json: {}", env_file.string());
        return false;
    }
    file << j.dump(2);
    return true;
}

void MaybeUpdateProjectPythonEnv(const fs::path& project_dir) {
    fs::path venv_dir = project_dir / "python";
    fs::path venv_interpreter = GetVenvInterpreterPath(venv_dir);
    if (!fs::exists(venv_interpreter)) {
        return;
    }

    auto existing = ReadPythonEnvInterpreterPath(project_dir);
    if (existing.has_value() && !IsPathUnderRoot(*existing, project_dir)) {
        // Preserve custom interpreter outside the project root
        return;
    }

    WritePythonEnvFile(project_dir, venv_interpreter.string());
}

void UpdatePythonEnvAfterSaveAs(const fs::path& old_root, const fs::path& new_root) {
    fs::path venv_dir = new_root / "python";
    fs::path venv_interpreter = GetVenvInterpreterPath(venv_dir);
    if (!fs::exists(venv_interpreter)) {
        return;
    }

    auto existing = ReadPythonEnvInterpreterPath(new_root);
    if (!existing.has_value()) {
        WritePythonEnvFile(new_root, venv_interpreter.string());
        return;
    }

    if (IsPathUnderRoot(*existing, old_root) || IsPathUnderRoot(*existing, new_root)) {
        WritePythonEnvFile(new_root, venv_interpreter.string());
    }
}

bool CreateProjectVenv(const fs::path& project_dir, std::string* error_out,
                       const std::function<bool()>& cancelled) {
    if (cancelled()) return false;
    fs::path venv_dir = project_dir / "python";
    auto& config = cyxwiz::core::EngineConfig::Instance();

    // Use system Python from EngineConfig
    std::string system_python = config.GetSystemPythonPath();
    if (system_python.empty()) {
        if (error_out) {
            *error_out = "No system Python configured. Please configure Python in settings.";
        }
        return false;
    }

    // Verify system Python exists
    if (!fs::exists(system_python)) {
        if (error_out) {
            *error_out = "System Python not found: " + system_python;
        }
        return false;
    }

    const auto python = cyxwiz::core::PythonDetector::ValidatePythonInstallation(system_python);
    if (!python) {
        if (error_out) {
            *error_out = "System Python could not be validated: " + system_python;
        }
        return false;
    }
    if (!cyxwiz::core::PythonDetector::MeetsRequirements(*python)) {
        if (error_out) {
            *error_out = cyxwiz::core::PythonDetector::GetRequirementError(*python);
        }
        return false;
    }

    // Create venv using system Python
    spdlog::info("Creating project venv using system Python: {}", system_python);
    const auto command_with_pip = BuildVenvCommand(system_python, venv_dir, true);
    const auto command_without_pip = BuildVenvCommand(system_python, venv_dir, false);

    // Only clean up a directory claimed by this attempt. Never retry in or
    // remove an existing project folder if setup raced another creator.
    if (cancelled()) return false;
    if (!fs::create_directory(venv_dir)) {
        if (error_out) *error_out = "The project Python directory already exists";
        return false;
    }
    spdlog::info("Venv command: {}", CommandText(command_with_pip));
    auto result = cyxwiz::core::RunProjectPythonCommand(command_with_pip, cancelled);
    if (result && *result != 0 && !cancelled()) {
        spdlog::warn("Venv creation command failed, exit_code={}", *result);
        spdlog::info("Retrying venv creation without pip");
        spdlog::info("Venv command (no pip): {}", CommandText(command_without_pip));
        result = cyxwiz::core::RunProjectPythonCommand(command_without_pip, cancelled);
    }
    if (!result || cancelled()) {
        // A partial folder prevents automatic creation on the next open.
        std::error_code ec;
        fs::remove_all(venv_dir, ec);
#ifdef _WIN32
        // The job leader has stopped, but ensurepip's descendants may
        // briefly hold files open. Retry only transient sharing failures.
        for (int retry = 0; retry < 10 &&
             (ec.value() == ERROR_SHARING_VIOLATION || ec.value() == ERROR_ACCESS_DENIED ||
              ec.value() == ERROR_DIR_NOT_EMPTY); ++retry) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            fs::remove_all(venv_dir, ec);
        }
#endif
        if (ec) spdlog::warn("Could not clean up cancelled venv: {}", ec.message());
        return false;
    }

    if (*result == 0) {
        std::string venv_interpreter = GetVenvInterpreterPath(venv_dir);
        if (!fs::exists(venv_interpreter)) {
            spdlog::warn("Venv created but interpreter not found: {}", venv_interpreter);
            std::error_code ec;
            fs::remove_all(venv_dir, ec);
            if (error_out) {
                *error_out = "Venv created but interpreter not found";
            }
            return false;
        }
        return WritePythonEnvFile(project_dir, venv_interpreter);
    }

    // Venv creation failed
    spdlog::error("Venv creation failed, exit_code={}", *result);
    if (fs::exists(venv_dir)) {
        std::error_code ec;
        fs::remove_all(venv_dir, ec);
    }
    if (error_out) {
        *error_out = "Failed to create venv using system Python: " + system_python +
            ". Ensure Python has venv module installed.";
    }
    return false;
}

void QueueProjectVenvCreation(const fs::path& project_dir, const std::string& project_name,
                              std::weak_ptr<const void> session) {
    std::string project_root = project_dir.string();
    std::string task_name = "Create Python venv";
    if (!project_name.empty()) {
        task_name += " (" + project_name + ")";
    }

    using SetupState = cyxwiz::ProjectManager::PythonEnvSetupState;
    cyxwiz::ProjectManager::Instance().SetPythonEnvSetupStatus(
        SetupState::Pending, project_root,
        "Setting up the project's Python environment...");

    cyxwiz::AsyncTaskManager::Instance().RunAsync(
        task_name,
        [project_root](cyxwiz::LambdaTask& task) {
            task.ReportProgress(0.05f, "Preparing virtual environment...");
            std::string error;
            const auto cancelled = [&task] { return task.IsCancelRequested(); };
            if (!CreateProjectVenv(fs::path(project_root), &error, cancelled)) {
                if (cancelled()) return;
                throw std::runtime_error(error.empty() ? "Failed to create project venv" : error);
            }
            // Preferences > Python > Packages to install; Python starts after them
            const auto packages = cyxwiz::core::EngineConfig::Instance().GetDefaultVenvPackages();
            if (!packages.empty()) {
                const std::string names = cyxwiz::core::JoinPackageList(packages);
                task.ReportProgress(0.5f, "Installing " + names + "...");
                const std::string python = GetVenvInterpreterPath(fs::path(project_root) / "python");
                const auto code = cyxwiz::core::RunProjectPythonCommand(
                    cyxwiz::core::PipInstallCommand(python, packages), cancelled);
                if (!code) return;
                if (*code == 0) {
                    spdlog::info("Installed {} in the new environment", names);
                } else {
                    spdlog::warn("Could not install {} in the new environment (pip exit code {}); install them "
                                 "with pip in the Python console",
                                 names, *code);
                }
            }
            task.ReportProgress(1.0f, "Virtual environment ready");
        },
        nullptr,
        [project_root](bool success, const std::string& error) {
            auto& manager = cyxwiz::ProjectManager::Instance();
            if (success) {
                spdlog::info("Project venv created: {}", project_root);
                manager.SetPythonEnvSetupStatus(SetupState::Ready, project_root,
                                                "Python environment ready");
                manager.NotifyProjectVenvReady(project_root);
            } else {
                spdlog::error("Project venv creation failed for {}: {}", project_root, error);
                manager.SetPythonEnvSetupStatus(
                    SetupState::Failed, project_root,
                    error.empty() ? "Python environment setup failed" : error);
            }
        },
        std::move(session));
}

std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

bool HasProjectExtension(const fs::path& path) {
    return ToLower(path.extension().string()) == ".cyxwiz";
}

} // namespace

namespace cyxwiz {

// Static default filters
static const std::map<std::string, std::vector<std::string>> s_default_filters = {
    {"Graphs", {".cyxgraph"}},
    {"Scripts", {".py", ".cyx"}},
    {"Models", {".h5", ".onnx", ".pt", ".safetensors", ".bin"}},
    {"Datasets", {".csv", ".json", ".parquet", ".h5", ".arrow", ".txt"}},
    {"Checkpoints", {".ckpt", ".pt", ".checkpoint"}},
    {"Exports", {".onnx", ".gguf", ".lora", ".safetensors"}},
    {"Plugins", {".dll", ".so", ".dylib"}}
};

ProjectConfig ProjectConfig::FromJson(const nlohmann::json& j) {
    ProjectConfig config;
    config.name = j.value("name", "");
    config.version = j.value("version", "0.1.0");
    config.created = j.value("created", std::time(nullptr));
    config.description = j.value("description", "");

    if (j.contains("filters") && j["filters"].is_object()) {
        for (auto& [key, value] : j["filters"].items()) {
            std::vector<std::string> extensions;
            for (const auto& ext : value) {
                extensions.push_back(ext.get<std::string>());
            }
            config.filters[key] = extensions;
        }
    }

    // Load open scripts
    if (j.contains("open_scripts") && j["open_scripts"].is_array()) {
        for (const auto& script : j["open_scripts"]) {
            config.open_scripts.push_back(script.get<std::string>());
        }
    }
    config.active_script_index = j.value("active_script_index", 0);
    config.open_graph = j.value("open_graph", std::string());

    return config;
}

nlohmann::json ProjectConfig::ToJson() const {
    nlohmann::json j;
    j["name"] = name;
    j["version"] = version;
    j["created"] = created;
    j["description"] = description;
    j["filters"] = filters;
    j["open_scripts"] = open_scripts;
    j["active_script_index"] = active_script_index;
    if (!open_graph.empty()) j["open_graph"] = open_graph;
    return j;
}

ProjectManager::ProjectManager() {
    LoadRecentProjects();
}

ProjectManager& ProjectManager::Instance() {
    static ProjectManager instance;
    return instance;
}

void ProjectManager::BeginProjectSession() {
    EndProjectSession();  // switching projects closes the previous session
    session_token_ = std::make_shared<int>(0);
}

std::string ProjectManager::CopyProjectRoot() const {
    const std::lock_guard<std::mutex> lock(root_mutex_);
    return project_root_;
}

void ProjectManager::SetProjectRoot(std::string root) {
    const std::lock_guard<std::mutex> lock(root_mutex_);
    project_root_ = std::move(root);
}

void ProjectManager::EndProjectSession() {
    if (!session_token_) {
        return;
    }
    const size_t cancelled =
        cyxwiz::AsyncTaskManager::Instance().CancelOwnedBy(session_token_);
    if (cancelled > 0) {
        spdlog::info("Project session ended: cancelled {} background task(s)", cancelled);
    }
    session_token_.reset();
}

void ProjectManager::NotifyProjectVenvReady(const std::string& project_root) {
    if (on_venv_ready_) {
        on_venv_ready_(project_root);
    }
}

const std::map<std::string, std::vector<std::string>>& ProjectManager::GetDefaultFilters() {
    return s_default_filters;
}

std::optional<std::string> ProjectManager::ResolveProjectFilePath(const std::string& path) {
    if (path.empty()) {
        return std::nullopt;
    }

    std::error_code ec;
    fs::path selected(path);
    if (!fs::exists(selected, ec) || ec) {
        return std::nullopt;
    }

    if (fs::is_regular_file(selected, ec) && HasProjectExtension(selected)) {
        return NormalizePath(fs::absolute(selected, ec)).string();
    }

    if (!fs::is_directory(selected, ec) || ec) {
        return std::nullopt;
    }

    fs::path named = selected / (selected.filename().string() + ".cyxwiz");
    if (fs::is_regular_file(named, ec) && !ec) {
        return NormalizePath(fs::absolute(named, ec)).string();
    }

    fs::path first_match;
    for (const auto& entry : fs::directory_iterator(selected, ec)) {
        if (ec) {
            spdlog::warn("Could not scan project directory {}: {}", selected.string(), ec.message());
            return std::nullopt;
        }
        if (!entry.is_regular_file()) {
            continue;
        }
        if (!HasProjectExtension(entry.path())) {
            continue;
        }
        if (!first_match.empty()) {
            spdlog::warn("Multiple .cyxwiz files found in {}; using {}", selected.string(), first_match.string());
            return NormalizePath(fs::absolute(first_match, ec)).string();
        }
        first_match = entry.path();
    }

    if (!first_match.empty()) {
        return NormalizePath(fs::absolute(first_match, ec)).string();
    }

    return std::nullopt;
}

bool ProjectManager::CreateProject(const std::string& name, const std::string& location) {
    try {
        // Close any existing project
        if (HasActiveProject()) {
            if (!MayCloseProject("create another project")) return false;
            CloseProject();
        }

        // Create project directory
        fs::path project_dir = fs::path(location) / name;
        if (fs::exists(project_dir)) {
            spdlog::error("Project directory already exists: {}", project_dir.string());
            return false;
        }

        // Create directory structure
        if (!CreateDirectoryStructure(project_dir.string())) {
            return false;
        }

        // Set up project state
        BeginProjectSession();
        SetProjectRoot(project_dir.string());
        project_name_ = name;
        project_file_path_ = (project_dir / (name + ".cyxwiz")).string();

        // Initialize config
        config_.name = name;
        config_.version = "0.1.0";
        config_.created = std::time(nullptr);
        config_.description = "CyxWiz Machine Learning Project";
        InitializeDefaultFilters();

        // Write project file
        if (!WriteProjectFile(project_file_path_)) {
            SetProjectRoot({});
            project_name_.clear();
            project_file_path_.clear();
            return false;
        }

        spdlog::info("Project created: {} at {}", name, project_root_);

        // Preferences > Python: without an environment the project runs in
        // the Engine's interpreter
        if (cyxwiz::core::EngineConfig::Instance().GetAutoCreateVenv()) {
            QueueProjectVenvCreation(project_dir, name, GetSessionToken());
        } else {
            spdlog::info("No virtual environment for the new project (Preferences > Python)");
        }

        // Add to recent projects
        AddToRecentProjects(name, project_file_path_);

        // Fire callback
        if (on_opened_) {
            on_opened_(project_root_);
        }

        return true;

    } catch (const std::exception& e) {
        spdlog::error("Failed to create project: {}", e.what());
        return false;
    }
}

bool ProjectManager::OpenProject(const std::string& cyxwiz_file_path) {
    try {
        // Verify file exists
        fs::path file_path(cyxwiz_file_path);
        if (!fs::exists(file_path)) {
            spdlog::error("Project file not found: {}", cyxwiz_file_path);
            return false;
        }

        // The Start Page may select/open a project before the main window is
        // constructed. Application startup then asks to open that same path
        // after the project callbacks are installed. Reopening used to close
        // the active project and restart its asynchronous asset scan, leaving
        // the first scan racing the close/reopen cycle. Make same-project open
        // idempotent and preserve the already initialized project state.
        if (HasActiveProject()) {
            std::error_code equivalent_error;
            const bool already_active = fs::equivalent(
                fs::path(project_file_path_), file_path, equivalent_error);
            if (!equivalent_error && already_active) {
                spdlog::debug(
                    "Project already active; skipping duplicate open: {}",
                    project_file_path_);
                return true;
            }
            if (!MayCloseProject("open another project")) return false;
            CloseProject();
        }

        // Read project file
        if (!ReadProjectFile(cyxwiz_file_path)) {
            return false;
        }

        // Set up project state
        BeginProjectSession();
        project_file_path_ = fs::absolute(file_path).string();
        SetProjectRoot(file_path.parent_path().string());
        project_name_ = config_.name;

        // Ensure the canonical graph directory exists for legacy projects.
        // This is additive: older user-created folders are never moved or
        // deleted during project open.
        std::error_code graph_dir_error;
        fs::create_directories(
            fs::path(project_root_) / "cyxgraph", graph_dir_error);
        if (graph_dir_error) {
            spdlog::warn(
                "Could not create canonical cyxgraph directory in '{}': {}",
                project_root_, graph_dir_error.message());
        }

        // Ensure default filters if not present. Merge newly introduced
        // canonical filters into older projects without discarding custom
        // filters stored in the project file.
        if (config_.filters.empty()) {
            InitializeDefaultFilters();
        } else {
            for (const auto& [name, extensions] : s_default_filters) {
                config_.filters.try_emplace(name, extensions);
            }
        }

        spdlog::info("Project opened: {} from {}", project_name_, project_root_);

        // Add to recent projects
        AddToRecentProjects(project_name_, project_file_path_);

        // Fire callback
        if (on_opened_) {
            on_opened_(project_root_);
        }

        // Check if project has python_env.json (legacy project check)
        fs::path python_env_file = fs::path(project_root_) / "python_env.json";
        fs::path python_dir = fs::path(project_root_) / "python";

        // Only create venv if both python_env.json AND python folder are missing
        // (if python folder exists, venv creation is likely already in progress)
        if (!fs::exists(python_env_file) && !fs::exists(python_dir)) {
            // As for a new project: Python waits for the environment (setup
            // pending), then starts in it.
            auto& config = cyxwiz::core::EngineConfig::Instance();
            if (!config.GetAutoCreateVenv()) {
                spdlog::info("The project has no virtual environment and Preferences > Python makes none: it "
                             "runs in the Engine's interpreter");
            } else if (config.HasSystemPython()) {
                spdlog::info("The project has no virtual environment: making one");
                QueueProjectVenvCreation(fs::path(project_root_), project_name_, GetSessionToken());
            } else {
                spdlog::error("The project has no virtual environment and no Python is set to make one "
                              "(Preferences > Python)");
            }
        } else if (!fs::exists(python_env_file) && fs::exists(python_dir)) {
            spdlog::info("Virtual environment creation already in progress for project: {}", project_name_);
        }

        return true;

    } catch (const std::exception& e) {
        spdlog::error("Failed to open project: {}", e.what());
        return false;
    }
}

void ProjectManager::CloseProject() {
    if (!HasActiveProject()) {
        return;
    }

    std::string old_root = project_root_;

    // Work owned by this project stops here and never reports into the next
    // one (TOFIX101 section 7: project close cancels owned work).
    EndProjectSession();

    // Clear state
    SetProjectRoot({});
    project_name_.clear();
    project_file_path_.clear();
    config_ = ProjectConfig();

    spdlog::info("Project closed");

    // Fire callback
    if (on_closed_) {
        on_closed_(old_root);
    }
}

bool ProjectManager::SaveProject() {
    if (!HasActiveProject()) {
        spdlog::warn("No active project to save");
        return false;
    }

    // Saving the workspace during exit can see python.exe while venv is
    // still installing pip. Only the setup worker may publish that interpreter.
    if (!IsPythonEnvSetupPending(project_root_)) {
        MaybeUpdateProjectPythonEnv(fs::path(project_root_));
    }

    return WriteProjectFile(project_file_path_);
}

bool ProjectManager::SaveProjectAs(const std::string& new_name, const std::string& new_location) {
    if (!HasActiveProject()) {
        spdlog::warn("No active project to save");
        return false;
    }

    try {
        std::string old_root = project_root_;
        // Create new project directory
        fs::path new_project_dir = fs::path(new_location) / new_name;
        if (fs::exists(new_project_dir)) {
            spdlog::error("Project directory already exists: {}", new_project_dir.string());
            return false;
        }

        // Copy the entire project directory to the new location
        fs::copy(project_root_, new_project_dir, fs::copy_options::recursive);

        // Delete the old .cyxwiz file in the new location (it has the old name)
        fs::path old_cyxwiz_in_new = new_project_dir / (project_name_ + ".cyxwiz");
        if (fs::exists(old_cyxwiz_in_new)) {
            fs::remove(old_cyxwiz_in_new);
        }

        // Update project state to point to new location
        SetProjectRoot(new_project_dir.string());
        project_name_ = new_name;
        project_file_path_ = (new_project_dir / (new_name + ".cyxwiz")).string();

        // Update config with new name
        config_.name = new_name;

        UpdatePythonEnvAfterSaveAs(fs::path(old_root), fs::path(project_root_));

        // Write new project file
        if (!WriteProjectFile(project_file_path_)) {
            spdlog::error("Failed to write project file at new location");
            return false;
        }

        spdlog::info("Project saved as: {} at {}", new_name, project_root_);

        // Add to recent projects
        AddToRecentProjects(new_name, project_file_path_);

        // Fire callback
        if (on_opened_) {
            on_opened_(project_root_);
        }

        return true;

    } catch (const std::exception& e) {
        spdlog::error("Failed to save project as: {}", e.what());
        return false;
    }
}

std::string ProjectManager::GetScriptsPath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "scripts").string();
}

std::string ProjectManager::GetCyxGraphsPath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "cyxgraph").string();
}

std::string ProjectManager::GetModelsPath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "models").string();
}

std::string ProjectManager::GetDatasetsPath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "datasets").string();
}

std::string ProjectManager::GetIngestionCachePath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "cache" / "ingestion").string();
}

std::string ProjectManager::GetArtifactsPath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "artifacts").string();
}

std::string ProjectManager::GetCheckpointsPath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "checkpoints").string();
}

std::string ProjectManager::GetExportsPath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "exports").string();
}

std::string ProjectManager::GetPluginsPath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "plugins").string();
}

std::string ProjectManager::GetLayoutFilePath() const {
    if (!HasActiveProject()) return "";
    return (fs::path(project_root_) / "layout.ini").string();
}

std::string ProjectManager::ResolveAssetPath(const std::string& relative_path) const {
    if (!HasActiveProject()) return relative_path;
    return (fs::path(project_root_) / relative_path).string();
}

std::string ProjectManager::MakeRelativePath(const std::string& absolute_path) const {
    if (!HasActiveProject()) return absolute_path;

    try {
        fs::path abs_path(absolute_path);
        fs::path root_path(project_root_);
        return fs::relative(abs_path, root_path).string();
    } catch (...) {
        return absolute_path;
    }
}

bool ProjectManager::CreateDirectoryStructure(const std::string& project_dir) {
    try {
        fs::create_directories(project_dir);
        fs::create_directories(fs::path(project_dir) / "cyxgraph");
        fs::create_directories(fs::path(project_dir) / "scripts");
        fs::create_directories(fs::path(project_dir) / "models");
        fs::create_directories(fs::path(project_dir) / "datasets");
        fs::create_directories(fs::path(project_dir) / "cache" / "ingestion");
        fs::create_directories(fs::path(project_dir) / "artifacts");
        fs::create_directories(fs::path(project_dir) / "checkpoints");
        fs::create_directories(fs::path(project_dir) / "exports");
        fs::create_directories(fs::path(project_dir) / "plugins");

        spdlog::info("Created project directory structure at: {}", project_dir);
        return true;

    } catch (const std::exception& e) {
        spdlog::error("Failed to create directory structure: {}", e.what());
        return false;
    }
}

bool ProjectManager::WriteProjectFile(const std::string& file_path) {
    try {
        std::ofstream file(file_path);
        if (!file.is_open()) {
            spdlog::error("Failed to open project file for writing: {}", file_path);
            return false;
        }

        nlohmann::json j = config_.ToJson();
        file << j.dump(2);
        file.close();

        spdlog::info("Saved project file: {}", file_path);
        return true;

    } catch (const std::exception& e) {
        spdlog::error("Failed to write project file: {}", e.what());
        return false;
    }
}

bool ProjectManager::ReadProjectFile(const std::string& file_path) {
    try {
        std::ifstream file(file_path);
        if (!file.is_open()) {
            spdlog::error("Failed to open project file: {}", file_path);
            return false;
        }

        nlohmann::json j;
        file >> j;
        file.close();

        config_ = ProjectConfig::FromJson(j);
        return true;

    } catch (const std::exception& e) {
        spdlog::error("Failed to read project file: {}", e.what());
        return false;
    }
}

void ProjectManager::InitializeDefaultFilters() {
    config_.filters = s_default_filters;
}

// Recent projects implementation
void ProjectManager::AddToRecentProjects(const std::string& name, const std::string& path) {
    // Remove if already exists
    recent_projects_.erase(
        std::remove_if(recent_projects_.begin(), recent_projects_.end(),
            [&path](const RecentProject& p) { return p.path == path; }),
        recent_projects_.end()
    );

    // Add at the front
    RecentProject rp;
    rp.name = name;
    rp.path = path;
    rp.last_opened = std::time(nullptr);
    recent_projects_.insert(recent_projects_.begin(), rp);

    // Trim to max size
    if (recent_projects_.size() > recent_limit_) {
        recent_projects_.resize(recent_limit_);
    }

    // Save to disk
    SaveRecentProjects();
}

void ProjectManager::RemoveRecentProject(const std::string& path) {
    recent_projects_.erase(std::remove_if(recent_projects_.begin(), recent_projects_.end(),
                                          [&path](const RecentProject& p) { return p.path == path; }),
                           recent_projects_.end());
    SaveRecentProjects();
}

void ProjectManager::ClearRecentProjects() {
    recent_projects_.clear();
    SaveRecentProjects();
}

std::string ProjectManager::GetRecentProjectsFilePath() const {
    // The user's settings folder (~/.cyxwiz on Linux and macOS since the one-time
    // move, core/settings_folder_move.h); empty (nothing kept) when none is known.
    const fs::path file = core::RecentProjectsFile(CurrentUserFolders());
    if (file.empty()) return {};
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    return file.string();
}

void ProjectManager::SetRecentProjectsLimit(size_t limit) {
    recent_limit_ = std::clamp<size_t>(limit, 1, 50);
    if (recent_projects_.size() > recent_limit_) {
        recent_projects_.resize(recent_limit_);
        SaveRecentProjects();
    }
}

void ProjectManager::LoadRecentProjects() {
    try {
        std::string file_path = GetRecentProjectsFilePath();
        if (!fs::exists(file_path)) {
            return;
        }

        std::ifstream file(file_path);
        if (!file.is_open()) {
            return;
        }

        nlohmann::json j;
        file >> j;
        file.close();

        recent_projects_.clear();
        if (j.contains("recent_projects") && j["recent_projects"].is_array()) {
            for (const auto& item : j["recent_projects"]) {
                RecentProject rp;
                rp.name = item.value("name", "");
                rp.path = item.value("path", "");
                rp.last_opened = item.value("last_opened", std::time_t(0));

                // Only add if the file still exists
                if (!rp.path.empty() && fs::exists(rp.path)) {
                    recent_projects_.push_back(rp);
                }
            }
        }

        spdlog::debug("Loaded {} recent projects", recent_projects_.size());

    } catch (const std::exception& e) {
        spdlog::warn("Failed to load recent projects: {}", e.what());
    }
}

void ProjectManager::SaveRecentProjects() {
    try {
        std::string file_path = GetRecentProjectsFilePath();

        nlohmann::json j;
        j["recent_projects"] = nlohmann::json::array();

        for (const auto& rp : recent_projects_) {
            nlohmann::json item;
            item["name"] = rp.name;
            item["path"] = rp.path;
            item["last_opened"] = rp.last_opened;
            j["recent_projects"].push_back(item);
        }

        std::ofstream file(file_path);
        if (file.is_open()) {
            file << j.dump(2);
            file.close();
        }

    } catch (const std::exception& e) {
        spdlog::warn("Failed to save recent projects: {}", e.what());
    }
}

void ProjectManager::SetPythonEnvSetupStatus(PythonEnvSetupState state,
                                             const std::string& project_root,
                                             const std::string& message) {
    std::lock_guard<std::mutex> lock(python_env_mutex_);
    python_env_status_.state = state;
    python_env_status_.project_root = project_root;
    python_env_status_.message = message;
    python_env_status_.changed = std::chrono::steady_clock::now();
}

ProjectManager::PythonEnvSetupStatus ProjectManager::GetPythonEnvSetupStatus() const {
    std::lock_guard<std::mutex> lock(python_env_mutex_);
    return python_env_status_;
}

bool ProjectManager::IsPythonEnvSetupPending(const std::string& project_root) const {
    std::lock_guard<std::mutex> lock(python_env_mutex_);
    return python_env_status_.state == PythonEnvSetupState::Pending &&
           python_env_status_.project_root == project_root;
}

bool RepairProjectVenvBase(const std::string& venv_interpreter, std::string* message) {
    const fs::path venv_dir = fs::path(venv_interpreter).parent_path().parent_path();
    std::ifstream config_file(venv_dir / "pyvenv.cfg");
    if (!config_file) {
        return true;  // Not a venv: nothing to repair.
    }
    std::string home;
    std::string version;
    std::string line;
    const auto trim = [](std::string value) {
        const auto first = value.find_first_not_of(" \t\r");
        const auto last = value.find_last_not_of(" \t\r");
        return first == std::string::npos ? std::string{} : value.substr(first, last - first + 1);
    };
    while (std::getline(config_file, line)) {
        const auto equals = line.find('=');
        if (equals == std::string::npos) continue;
        const std::string key = trim(line.substr(0, equals));
        const std::string value = trim(line.substr(equals + 1));
        if (key == "home") home = value;
        else if (key == "version" || key == "version_info") version = value;
    }
    std::error_code ec;
    if (home.empty() || fs::exists(home, ec)) {
        return true;
    }

    const auto fail = [&](const std::string& reason) {
        if (message) *message = reason;
        return false;
    };
    const std::string base = cyxwiz::core::EngineConfig::Instance().GetSystemPythonPath();
    if (base.empty()) {
        return fail("Project environment's base Python is missing (" + home +
                    ") and no replacement interpreter is available");
    }
    const auto python = cyxwiz::core::PythonDetector::ValidatePythonInstallation(base);
    if (!python || !cyxwiz::core::PythonDetector::MeetsRequirements(*python)) {
        return fail("Replacement interpreter is not usable: " + base);
    }
    // Installed packages are built for one Python minor version.
    const std::string minor_prefix =
        std::to_string(python->major) + "." + std::to_string(python->minor) + ".";
    if (!version.empty() && version.rfind(minor_prefix, 0) != 0 &&
        version != minor_prefix.substr(0, minor_prefix.size() - 1)) {
        return fail("Project environment was created with Python " + version +
                    " but the available interpreter is " + python->version +
                    "; recreate the environment");
    }

    spdlog::warn("Project environment's base Python is missing ({}); re-pointing it at {}",
                 home, base);
    const int result = cyxwiz::core::RunHidden({base, "-m", "venv", "--upgrade", venv_dir.string()});
    if (result != 0 || !fs::exists(GetVenvInterpreterPath(venv_dir), ec)) {
        return fail("Could not repair the project environment (exit code " +
                    std::to_string(result) + ")");
    }
    spdlog::info("Project environment repaired: {}", venv_dir.string());
    return true;
}

} // namespace cyxwiz
