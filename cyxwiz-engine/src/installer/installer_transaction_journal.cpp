#include "installer_transaction_journal.h"

#include "../core/atomic_json_file.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <system_error>

namespace cyxwiz::installer {
namespace {

std::string PathText(const std::filesystem::path &path) {
  const auto value = path.u8string();
  return {reinterpret_cast<const char *>(value.data()), value.size()};
}

// Each writer owns its staging file even if two helpers share the journal.
bool PublishReceipt(const std::filesystem::path &path,
                    const std::string &payload, std::string &error) {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  std::error_code ec;
  std::filesystem::path stage;
  for (int attempt = 0; attempt < 8; ++attempt) {
    const auto candidate = path.parent_path() /
                           (".journal-" + std::to_string(stamp) + "-" +
                            std::to_string(attempt));
    if (std::filesystem::create_directory(candidate, ec)) {
      stage = candidate;
      break;
    }
    if (ec) {
      break;
    }
  }
  if (stage.empty()) {
    error = "Cannot stage the installer transaction journal";
    if (ec) {
      error += ": " + ec.message();
    }
    return false;
  }

  const auto next = stage / "receipt.json";
  std::ofstream output(next, std::ios::binary | std::ios::trunc);
  if (!output) {
    error = "Cannot open the installer transaction journal";
  } else {
    output << payload << '\n';
    output.flush();
    output.close();
    if (!output) {
      error = "Cannot write the installer transaction journal";
    } else if (!cyxwiz::ReplaceFileAtomically(next, path)) {
      error = "Cannot publish the installer transaction journal";
    }
  }
  if (!error.empty()) {
    std::filesystem::remove(next, ec);
  }
  std::filesystem::remove(stage, ec);
  return error.empty();
}

} // namespace

std::filesystem::path DefaultInstallerTransactionJournalPath() {
#ifdef _WIN32
  if (const char *local = std::getenv("LOCALAPPDATA")) {
    return std::filesystem::path(local) / "CyxWiz" / "Installer" /
           "last-transaction.json";
  }
#elif defined(__APPLE__)
  if (const char *home = std::getenv("HOME")) {
    return std::filesystem::path(home) / "Library" / "Logs" / "CyxWiz" /
           "Installer" / "last-transaction.json";
  }
#else
  if (const char *state = std::getenv("XDG_STATE_HOME")) {
    return std::filesystem::path(state) / "cyxwiz" / "installer" /
           "last-transaction.json";
  }
  if (const char *home = std::getenv("HOME")) {
    return std::filesystem::path(home) / ".local" / "state" / "cyxwiz" /
           "installer" / "last-transaction.json";
  }
#endif
  std::error_code error;
  const auto temporary = std::filesystem::temp_directory_path(error);
  return error ? std::filesystem::path{}
               : temporary / "CyxWiz" / "Installer" /
                     "last-transaction.json";
}

std::string CurrentInstallerTransactionUtc() {
  const auto now = std::chrono::system_clock::to_time_t(
      std::chrono::system_clock::now());
  std::tm utc{};
#ifdef _WIN32
  gmtime_s(&utc, &now);
#else
  gmtime_r(&now, &utc);
#endif
  std::ostringstream output;
  output << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
  return output.str();
}

bool WriteInstallerTransactionJournal(
    const std::filesystem::path &path,
    const InstallerTransactionRecord &record,
    std::string &error) {
  error.clear();
  if (!path.is_absolute() || record.transaction_id.empty() ||
      !record.runtime_root.is_absolute() || record.status.empty()) {
    error = "Installer transaction journal requires absolute bounded state";
    return false;
  }
  std::error_code filesystem_error;
  std::filesystem::create_directories(path.parent_path(), filesystem_error);
  if (filesystem_error) {
    error = "Cannot create the installer journal directory: " +
            filesystem_error.message();
    return false;
  }
  const nlohmann::json value = {
      {"schema_version", 1},
      {"kind", "cyxwiz-installer-transaction"},
      {"transaction_id", record.transaction_id},
      {"started_utc", record.started_utc},
      {"completed_utc", record.completed_utc.empty()
                            ? nlohmann::json(nullptr)
                            : nlohmann::json(record.completed_utc)},
      {"status", record.status},
      {"message", record.message},
      {"runtime_root", PathText(record.runtime_root)},
      {"scope", record.scope == CyxWizInstallScope::AllUsers
                    ? "all_users"
                    : "current_user"},
      {"plan",
       {{"install_base", record.plan.install_base},
        {"update_base", record.plan.update_base},
        {"base_pack_id", record.plan.base_pack_id},
        {"install_pack_ids", record.plan.pack_ids},
        {"install_plugin_pack_ids", record.plan.plugin_pack_ids},
        {"remove_pack_ids", record.plan.remove_pack_ids},
        {"deactivate_backends", record.plan.deactivate_backends}}}};
  try {
    return PublishReceipt(path, value.dump(2), error);
  } catch (const nlohmann::json::exception &ex) {
    error = "Cannot encode the installer transaction journal: " +
            std::string(ex.what());
    return false;
  }
}

} // namespace cyxwiz::installer
