// Session query engine (TOFIX134 P3 foundation, commit 2): restricted
// DuckDB, read-only SQL, bound parameters, Arrow and Parquet attachment,
// row limit, cancellation.

#include "../src/core/async_task_manager.h"
#include "../src/core/session_query_engine.h"
#include "../src/core/session_query_service.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <signal.h>
#include <unistd.h>
#endif

namespace cyxwiz {
struct SessionQueryServiceTestAccess {
    static std::unique_ptr<SessionQueryService> Create(const std::filesystem::path& base) {
        return std::unique_ptr<SessionQueryService>(new SessionQueryService(base));
    }
    static bool Ready(const SessionQueryService& service) { return service.engine_->Ready(); }
};
}  // namespace cyxwiz

using namespace cyxwiz;
namespace fs = std::filesystem;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::shared_ptr<arrow::Table> Tracks() {
    arrow::StringBuilder type;
    arrow::Int64Builder pop;
    const char* types[] = {"album", "album", "single", "compilation", "single", "album"};
    const int64_t pops[] = {60, 50, 40, 30, 50, 70};
    for (int i = 0; i < 6; ++i) {
        (void)type.Append(types[i]);
        (void)pop.Append(pops[i]);
    }
    std::shared_ptr<arrow::Array> a, b;
    (void)type.Finish(&a);
    (void)pop.Finish(&b);
    return arrow::Table::Make(arrow::schema({arrow::field("album_type", arrow::utf8()), arrow::field("popularity", arrow::int64())}), {a, b});
}

int64_t IntAt(const std::shared_ptr<arrow::Table>& t, int col, int64_t row) {
    auto s = t->column(col)->GetScalar(row);
    return std::static_pointer_cast<arrow::Int64Scalar>(*s)->value;
}

// Exercise the real service startup against an exclusively owned temporary
// root. No service singleton or shared query_sessions directory is touched.
// QueryEditor and the schema pickers clear their busy state in Done. A
// cancelled query needs that delivery even when it never got a worker.
void CheckQueuedQueryDelivery(SessionQueryService& service) {
    using namespace std::chrono_literals;
    auto& manager = AsyncTaskManager::Instance();
    manager.Initialize(1);
    const auto ui_thread = std::this_thread::get_id();
    std::promise<void> started, release;
    auto ready = started.get_future();
    auto gate = release.get_future().share();
    manager.RunAsync("hold query worker", [&](LambdaTask&) {
        started.set_value();
        gate.wait_for(10s);
    });
    Check(ready.wait_for(5s) == std::future_status::ready, "one busy query worker");

    auto owner = std::make_shared<int>(1);
    std::weak_ptr<const void> expired = owner;
    owner.reset();
    owner = std::make_shared<int>(2);
    QueryRequest request;
    request.sql = "SELECT 1::BIGINT AS value";
    int cancelled = 0, completed = 0, failed = 0, stale = 0;
    const auto id = service.Submit(request, [&](const QueryResult& r) {
        Check(std::this_thread::get_id() == ui_thread && !r.ok && r.cancelled && !r.error.empty() && !r.table,
              "one cancelled result on UI thread");
        ++cancelled;
    }, owner);
    service.Cancel(id);
    Check(service.Submit(request, [&](const QueryResult&) { ++stale; }, expired) == 0,
          "a stale query owner is refused before dispatch");
    auto closing = std::make_shared<int>(3);
    service.Submit(request, [&](const QueryResult&) { ++stale; }, closing);
    closing.reset();
    service.Submit(request, [&](const QueryResult& r) {
        Check(std::this_thread::get_id() == ui_thread && r.ok && r.table && IntAt(r.table, 0, 0) == 1,
              "next query delivers its table on UI thread");
        ++completed;
    });
    request.sql = "SELECT * FROM no_such_query_table";
    service.Submit(request, [&](const QueryResult& r) {
        Check(!r.ok && !r.cancelled && !r.error.empty(), "failed query keeps its diagnostic");
        ++failed;
    });
    release.set_value();
    const auto end = std::chrono::steady_clock::now() + 10s;
    while (manager.HasActiveTasks() && std::chrono::steady_clock::now() < end)
        std::this_thread::sleep_for(1ms);
    // A worker posts its completion after leaving the active list. A final
    // barrier proves all four posts are settled before counting deliveries.
    std::promise<void> settled;
    auto barrier = settled.get_future();
    manager.RunAsync("query delivery barrier", [&](LambdaTask&) { settled.set_value(); });
    Check(barrier.wait_for(5s) == std::future_status::ready, "query deliveries queued");
    manager.ProcessCompletedCallbacks();
    Check(manager.Shutdown(5s).drained, "query worker retired");
    Check(cancelled == 1, "cancelling a queued query clears the editor's busy state exactly once");
    Check(stale == 0, "an expired owner never receives query results");
    Check(completed == 1 && failed == 1, "success and failure each deliver once");
}

void CheckSessionFolderCleanup() {
    const auto require = [](bool ok, const std::string& message) {
        if (!ok) throw std::runtime_error(message);
    };
#ifdef _WIN32
    using ProcessId = DWORD;
    const ProcessId current_pid = ::GetCurrentProcessId();
#else
    using ProcessId = pid_t;
    const ProcessId current_pid = ::getpid();
#endif
    struct OwnedDirectory {
        fs::path path;
        ~OwnedDirectory() {
            if (!path.empty()) { std::error_code ec; fs::remove_all(path, ec); }
        }
    } owned;
    const fs::path parent = fs::absolute(fs::temp_directory_path()).lexically_normal();
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    for (int attempt = 0; attempt < 32 && owned.path.empty(); ++attempt) {
        const fs::path candidate = parent / ("cyxwiz_query_cleanup_" + std::to_string(current_pid) +
            "_" + std::to_string(stamp) + "_" + std::to_string(attempt));
        // Remove only a directory this fixture successfully created itself.
        if (fs::create_directory(candidate)) owned.path = candidate;
    }
    require(!owned.path.empty(), "create an exclusive query-service fixture directory");
    const fs::path base = owned.path / "query_sessions";
    fs::create_directory(base);
    const fs::path outside = owned.path / "outside.txt";
    const auto marker = [&](const fs::path& file) {
        std::ofstream stream(file);
        stream << "keep";
        require(stream.good(), "write fixture marker: " + file.string());
    };
    marker(outside);
    const auto folder = [&](const std::string& name) {
        const auto path = base / name;
        fs::create_directories(path);
        marker(path / "marker.txt");
        return path;
    };
    const fs::path live = folder(std::to_string(current_pid));
    const std::vector<std::string> invalid = {
        "0", "-1", "+1", "abc", "123suffix", "10000000000",
        "4294967296", "9999999999",
        std::to_string(static_cast<uint64_t>(std::numeric_limits<ProcessId>::max()) + 1)
    };
    for (const auto& name : invalid) folder(name);

    ProcessId absent = 0;
    for (int offset = 0; offset < 64 && absent == 0; ++offset) {
        const ProcessId candidate = std::numeric_limits<ProcessId>::max() - offset;
#ifdef _WIN32
        HANDLE process = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, candidate);
        if (process) ::CloseHandle(process);
        else if (::GetLastError() == ERROR_INVALID_PARAMETER) absent = candidate;
#else
        if (::kill(candidate, 0) != 0 && errno == ESRCH) absent = candidate;
#endif
    }
    require(absent != 0, "find a confirmed absent positive PID with a bounded read-only probe");
    const fs::path stale = folder(std::to_string(absent));
    {
        auto service = SessionQueryServiceTestAccess::Create(base);
        require(SessionQueryServiceTestAccess::Ready(*service), "query service starts with invalid PID folders");
        CheckQueuedQueryDelivery(*service);
        QueryRequest request;
        request.sql = "SELECT 1::BIGINT AS value";
        const auto result = service->RunNow(request);
        require(result.ok && result.table && result.table->num_rows() == 1 &&
                    IntAt(result.table, 0, 0) == 1, "query service runs after cleanup: " + result.error);
        require(fs::is_regular_file(live / "marker.txt"), "a live session's files survive startup");
        require(!fs::exists(stale), "the confirmed stale session is removed");
        for (const auto& name : invalid)
            require(!fs::exists(base / name), "invalid PID folder is cleaned without throwing: " + name);
        require(fs::is_regular_file(outside), "cleanup leaves files outside the session base untouched");
    }
    std::cout << "session query service: bounded PID parsing, isolated stale-folder cleanup and startup. OK\n";
}
}  // namespace

int main() {
    try {
        CheckSessionFolderCleanup();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: session folder cleanup: " << error.what() << '\n';
        return 1;
    }
    const fs::path root = fs::temp_directory_path() / "cyxwiz_test_session_query";
    std::error_code ec;
    fs::remove_all(root, ec);
    {
        SessionQueryEngine engine((root / "attach").string());
        Check(engine.Ready(), "engine starts");

        // Attach an in-memory table and query it by its real name (spaces allowed).
        std::string error;
        auto t = Tracks();
        Check(engine.AttachArrow("Spotify tracks", 1, t, &error), "attach Arrow: " + error);
        QueryRequest q;
        q.sql = "SELECT album_type, count(*) AS n, avg(popularity) AS pop FROM \"Spotify tracks\" GROUP BY album_type ORDER BY n DESC, album_type;";
        QueryResult r = engine.Run(q);
        Check(r.ok && r.table && r.table->num_rows() == 3 && IntAt(r.table, 1, 0) == 3, "group by: " + r.error);
        Check(r.inputs.size() == 1 && r.inputs[0] == "Spotify tracks" && r.rows_in_inputs == 6, "the tables the SQL reads, with their rows");
        Check(engine.AttachArrow("Spotify tracks", 1, t, &error), "same version: no work");
        {
            std::stop_source stop;
            stop.request_stop();
            Check(!engine.AttachArrow("Spotify tracks", 2, t, &error, stop.get_token()) &&
                      error == "Cancelled." && engine.IsAttached("Spotify tracks", 1),
                  "a stopped attachment preserves the previous version");
            error.clear();
            std::stop_source active;
            arrow::Int64Builder values;
            constexpr int64_t rows = 128 * 1024 + 3;
            Check(values.Reserve(rows).ok(), "reserve two groups");
            for (int64_t i = 0; i < rows; ++i) values.UnsafeAppend(i);
            std::shared_ptr<arrow::Array> data;
            Check(values.Finish(&data).ok(), "build two groups");
            auto two = arrow::Table::Make(arrow::schema({arrow::field("x", arrow::int64())}), {data});
            Check(engine.AttachArrow("multi", 1, two, &error, active.get_token()), "attach two groups: " + error);
            QueryRequest count;
            count.sql = "SELECT count(*), min(x), max(x) FROM multi";
            auto seen = engine.Run(count);
            Check(seen.ok && seen.table && seen.table->num_rows() == 1 && seen.table->num_columns() == 3 &&
                      IntAt(seen.table, 0, 0) == rows && IntAt(seen.table, 1, 0) == 0 &&
                      IntAt(seen.table, 2, 0) == rows - 1, "last partial row group preserved");
            engine.Detach("multi");
        }

        // Parameters are bound, never pasted into the text.
        q.sql = "SELECT count(*) AS n FROM \"Spotify tracks\" WHERE album_type = ? AND popularity >= ?";
        q.params = {QueryParam::Of(std::string("single")), QueryParam::Of(int64_t{45})};
        r = engine.Run(q);
        Check(r.ok && IntAt(r.table, 0, 0) == 1, "parameters: " + r.error);
        q.params = {QueryParam::Of(std::string("x' OR '1'='1")), QueryParam::Of(int64_t{0})};
        r = engine.Run(q);
        Check(r.ok && IntAt(r.table, 0, 0) == 0, "a parameter is a value, not SQL");
        q.params.clear();

        // Read-only and restricted.
        q.sql = "DELETE FROM \"Spotify tracks\"";
        r = engine.Run(q);
        Check(!r.ok && r.error.find("Only reading is allowed") != std::string::npos, "no changes: " + r.error);
        q.sql = "SELECT 1; SELECT 2";
        Check(engine.Run(q).error == "Run one statement at a time.", "one statement");
        const fs::path outside = root / "outside.csv";
        std::ofstream(outside) << "a\n1\n";
        q.sql = "SELECT * FROM read_csv('" + outside.generic_string() + "')";
        r = engine.Run(q);
        Check(!r.ok, "files outside the engine's folders cannot be read: " + r.error);
        q.sql = "SELECT * FROM read_parquet('" + (root / "attach" / "*.parquet").generic_string() + "') LIMIT 1";
        r = engine.Run(q);
        Check(r.ok, "the engine's own folder is readable (its copies): " + r.error);
        q.sql = "SET enable_external_access = true";
        Check(!engine.Run(q).ok, "the configuration cannot be changed");

        // Row limit: cut and said so.
        q.sql = "SELECT * FROM \"Spotify tracks\"";
        q.row_limit = 4;
        r = engine.Run(q);
        Check(r.ok && r.table->num_rows() == 4 && r.truncated, "row limit cut and flagged");
        q.row_limit = 10;
        r = engine.Run(q);
        Check(r.ok && r.table->num_rows() == 6 && !r.truncated, "under the limit: not truncated");
        q.row_limit = 0;

        // A new version replaces the view (and its copy).
        auto t2 = t->Slice(0, 2);
        Check(engine.AttachArrow("Spotify tracks", 2, t2, &error) && engine.IsAttached("Spotify tracks", 2), "re-attach a new version");
        r = engine.Run(q);
        Check(r.ok && r.table->num_rows() == 2, "the new version is read");

        // A disk-backed Parquet dataset in another folder: viewed from its file.
        const fs::path cache = root / "cache";
        fs::create_directories(cache);
        const fs::path pq = cache / "mnist_small.parquet";
        {
            auto out = arrow::io::FileOutputStream::Open(pq.string());
            Check(out.ok() && parquet::arrow::WriteTable(*t, arrow::default_memory_pool(), *out, 1024).ok() && (*out)->Close().ok(), "write a cache file");
        }
        Check(engine.AttachParquet("MNIST", 7, pq.string(), 6, &error), "attach Parquet: " + error);
        q.sql = "SELECT count(*) FROM MNIST m JOIN \"Spotify tracks\" s USING (album_type)";
        r = engine.Run(q);
        Check(r.ok && r.inputs.size() == 2, "join a Parquet dataset with an attached table (reopened with its folder): " + r.error);
        Check(engine.IsAttached("Spotify tracks", 2), "views survive the reopen");

        // A query exported to Parquet by DuckDB itself (export_path, the
        // Dashboard's words table): a new folder, list columns kept, the inner
        // SQL still read-only, the result is the row count.
        const fs::path exported = root / "exported" / "words.parquet";
        q.sql = "SELECT album_type, string_split(album_type, '_') AS parts FROM MNIST";
        q.export_path = exported.string();
        r = engine.Run(q);
        Check(r.ok && fs::is_regular_file(exported) && r.table && r.table->num_rows() == 1, "exported to Parquet: " + r.error);
        q.export_path.clear();
        Check(engine.AttachParquet("Words", 1, exported.string(), 6, &error), "attach the export: " + error);
        q.sql = "SELECT sum(len(parts)) AS n FROM Words";
        r = engine.Run(q);
        Check(r.ok && r.table->num_rows() == 1, "the exported list column reads back as a list: " + r.error);
        q.sql = "DROP TABLE MNIST";
        q.export_path = (root / "exported" / "no.parquet").string();
        r = engine.Run(q);
        Check(!r.ok && !fs::exists(root / "exported" / "no.parquet"), "an export runs only a SELECT: " + r.error);
        q.export_path.clear();

        // Cancellation from another thread.
        q.sql = "SELECT count(*) FROM range(100000000000) a";
        std::thread stopper([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            engine.Interrupt();
        });
        r = engine.Run(q);
        stopper.join();
        Check(!r.ok && r.cancelled && r.error == "Cancelled.", "cancelled: " + r.error);
        q.sql = "SELECT 42 AS answer";
        r = engine.Run(q);
        Check(r.ok && r.table->num_rows() == 1, "runs again after a cancel: " + r.error);

        // Queries side by side: a long one does not hold up short ones, and
        // its token stops only it.
        {
            QueryToken long_token;
            QueryRequest slow;
            slow.sql = "SELECT count(*) FROM range(100000000000) a";
            QueryResult slow_r;
            std::thread runner([&] { slow_r = engine.Run(slow, &long_token); });
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> quick;
            std::vector<QueryResult> quick_r(4);
            for (size_t i = 0; i < quick_r.size(); ++i)
                quick.emplace_back([&, i] {
                    QueryRequest qq;
                    qq.sql = "SELECT count(*) AS n FROM \"Spotify tracks\"";
                    quick_r[i] = engine.Run(qq);
                });
            for (auto& th : quick) th.join();
            const double quick_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            bool all_ok = true;
            for (const auto& x : quick_r) all_ok = all_ok && x.ok && x.table->num_rows() == 1;
            Check(all_ok, "short queries run while a long one runs");
            Check(quick_ms < 5000, "short queries do not wait for the long one (" + std::to_string(quick_ms) + " ms)");
            engine.Interrupt(long_token);
            runner.join();
            Check(!slow_r.ok && slow_r.cancelled, "its token stops the long query: " + slow_r.error);
            // A token stopped before its query starts: the query never runs.
            QueryToken early;
            engine.Interrupt(early);
            const auto t1 = std::chrono::steady_clock::now();
            QueryResult e = engine.Run(slow, &early);
            const double early_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            Check(!e.ok && e.cancelled && early_ms < 1000, "a stopped token's query does not start");
            q.sql = "SELECT 42 AS answer";
            Check(engine.Run(q).ok, "runs after the side-by-side queries");
        }

        engine.Detach("Spotify tracks");
        q.sql = "SELECT * FROM \"Spotify tracks\"";
        Check(!engine.Run(q).ok, "detached");
        Check(SessionQueryEngine::QuoteIdentifier("a\"b") == "\"a\"\"b\"", "identifier quoting");
    }
    fs::remove_all(root, ec);
    std::cout << "session query engine: read-only, restricted files and settings, bound parameters, Arrow and Parquet attachment, export to Parquet, "
                 "versions, joins, row limit, cancellation, queries side by side with per-query stop. OK\n";
    return 0;
}
