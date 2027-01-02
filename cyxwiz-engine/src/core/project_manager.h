#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <map>
#include <functional>
#include <ctime>
#include <optional>
#include <nlohmann/json.hpp>

namespace cyxwiz {

/**
 * Project configuration stored in .cyxwiz files
 */
struct ProjectConfig {
    std::string name;
    std::string version;
    std::time_t created;
    std::string description;
    // Filter definitions (custom filters can be added)
    std::map<std::string, std::vector<std::string>> filters; // filter_name -> extensions


    // Open files in Script Editor (to restore on project load)
    std::vector<std::string> open_scripts;
    int active_script_index = 0;
    // The graph open on the canvas when the project was last saved or closed
    // (core/project_session StoredGraph: relative inside the project)
    std::string open_graph;

    // JSON serialization
    static ProjectConfig FromJson(const nlohmann::json& j);
    nlohmann::json ToJson() const;
};

/**
 * ProjectManager - Singleton for global project state management
 *
 * Manages the active project, working directory, and provides path utilities.
 * All components should use this to resolve asset paths.
 */
class ProjectManager {
public:
    // Singleton access
    static ProjectManager& Instance();

    // Delete copy/move constructors
    ProjectManager(const ProjectManager&) = delete;
    ProjectManager& operator=(const ProjectManager&) = delete;
    ProjectManager(ProjectManager&&) = delete;
    ProjectManager& operator=(ProjectManager&&) = delete;

    // Project lifecycle
    bool CreateProject(const std::string& name, const std::string& location);
    bool OpenProject(const std::string& cyxwiz_file_path);
    void CloseProject();
    bool SaveProject();
    bool SaveProjectAs(const std::string& new_name, const std::string& new_location);

    // Accessors
    bool HasActiveProject() const { return !project_root_.empty(); }
    const std::string& GetProjectRoot() const { return project_root_; }
    std::string CopyProjectRoot() const;  // from any thread
    const std::string& GetProjectName() const { return project_name_; }
    const std::string& GetProjectFilePath() const { return project_file_path_; }
    const ProjectConfig& GetConfig() const { return config_; }
    ProjectConfig& GetConfig() { return config_; }

    // Path utilities (all return absolute paths)
    std::string GetScriptsPath() const;
    std::string GetCyxGraphsPath() const;
    std::string GetModelsPath() const;
    std::string GetDatasetsPath() const;
    std::string GetIngestionCachePath() const;
    std::string GetArtifactsPath() const;
    std::string GetCheckpointsPath() const;
    std::string GetExportsPath() const;
    std::string GetPluginsPath() const;
    std::string GetLayoutFilePath() const;  // Path to project-specific imgui.ini

    // Resolve relative path to absolute
    std::string ResolveAssetPath(const std::string& relative_path) const;

    // Convert absolute path to relative (for display)
    std::string MakeRelativePath(const std::string& absolute_path) const;

    // Callbacks for state changes
    using ProjectCallback = std::function<void(const std::string& project_root)>;
    void SetOnProjectOpened(ProjectCallback callback) { on_opened_ = std::move(callback); }
    void SetOnProjectClosed(ProjectCallback callback) { on_closed_ = std::move(callback); }
    void SetOnProjectVenvReady(ProjectCallback callback) { on_venv_ready_ = std::move(callback); }
    // Asked before the open project closes (Close, Open or Create another):
    // returns false to keep it, after telling the user why (`operation` is
    // what was asked, for example "open another project"). Closing it under
    // a training run cancelled the run and dropped its data.
    using CloseGuard = std::function<bool(const std::string& operation)>;
    void SetCloseGuard(CloseGuard guard) { close_guard_ = std::move(guard); }
    // True when no project is open or the guard lets it close.
    bool MayCloseProject(const std::string& operation) const {
        return !HasActiveProject() || !close_guard_ || close_guard_(operation);
    }
    void NotifyProjectVenvReady(const std::string& project_root);

    // Creating a project's Python environment takes a few seconds; the UI
    // shows this state and Python waits for it instead of starting from the
    // base interpreter (which would need a restart to switch).
    enum class PythonEnvSetupState { None, Pending, Ready, Failed };
    struct PythonEnvSetupStatus {
        PythonEnvSetupState state = PythonEnvSetupState::None;
        std::string project_root;
        std::string message;
        std::chrono::steady_clock::time_point changed{};
    };
    void SetPythonEnvSetupStatus(PythonEnvSetupState state,
                                 const std::string& project_root,
                                 const std::string& message);
    PythonEnvSetupStatus GetPythonEnvSetupStatus() const;
    bool IsPythonEnvSetupPending(const std::string& project_root) const;

    // Lifetime token of the open project. Background work that belongs to
    // the project binds to it (AsyncTaskManager RunAsync/BindOwner);
    // CloseProject, or opening another project, cancels that work and
    // discards its pending UI delivery. Empty when no project is open.
    std::weak_ptr<const void> GetSessionToken() const { return session_token_; }

    // Default filter extensions
    static const std::map<std::string, std::vector<std::string>>& GetDefaultFilters();
    static std::optional<std::string> ResolveProjectFilePath(const std::string& path);

    // Recent projects management
    struct RecentProject {
        std::string name;
        std::string path;  // Full path to .cyxwiz file
        std::time_t last_opened;
    };
    const std::vector<RecentProject>& GetRecentProjects() const { return recent_projects_; }
    void ClearRecentProjects();
    // Start page > Actions > Remove from this list. The project itself is untouched.
    void RemoveRecentProject(const std::string& path);
    // How many recent projects are kept (Preferences > General); a smaller
    // limit trims the list at once
    void SetRecentProjectsLimit(size_t limit);

private:
    ProjectManager();
    ~ProjectManager() = default;

    // Internal helpers
    bool CreateDirectoryStructure(const std::string& project_dir);
    bool WriteProjectFile(const std::string& file_path);
    bool ReadProjectFile(const std::string& file_path);
    void InitializeDefaultFilters();

    // Recent projects helpers
    void AddToRecentProjects(const std::string& name, const std::string& path);
    void LoadRecentProjects();
    void SaveRecentProjects();
    std::string GetRecentProjectsFilePath() const;

    void BeginProjectSession();
    void EndProjectSession();
    void SetProjectRoot(std::string root);

    // State
    mutable std::mutex root_mutex_;  // project_root_ is written here, and read by workers
    std::shared_ptr<const void> session_token_;
    std::string project_root_;      // Absolute path to project directory
    std::string project_name_;      // Project name
    std::string project_file_path_; // Full path to .cyxwiz file
    ProjectConfig config_;

    // Recent projects
    std::vector<RecentProject> recent_projects_;
    size_t recent_limit_ = 10;

    // Callbacks
    ProjectCallback on_opened_;
    ProjectCallback on_closed_;
    ProjectCallback on_venv_ready_;
    CloseGuard close_guard_;

    mutable std::mutex python_env_mutex_;
    PythonEnvSetupStatus python_env_status_;
};

// Re-points a project virtual environment whose base interpreter no longer
// exists - for example the bundled Python of a base folder replaced by an
// upgrade - at the current interpreter (python -m venv --upgrade), keeping
// installed packages. Returns true when the environment is usable; false
// with the reason in *message when it cannot be repaired safely.
bool RepairProjectVenvBase(const std::string& venv_interpreter,
                           std::string* message = nullptr);

} // namespace cyxwiz
