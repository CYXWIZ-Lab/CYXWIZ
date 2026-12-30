#include "core/debug_run_paths.h"
#include "core/update_history.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace cyxwiz::update_history;
namespace {
void Check(bool condition, const char* why) {
    if (!condition) throw std::runtime_error(why);
}

void ExpectBad(const std::string& run, int epoch) {
    try {
        (void)Load(run, epoch);
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Invalid optimizer history was accepted");
}

void Test() {
    Step s;
    s.run = "update-test";
    s.epoch = s.batch = s.last_batch = s.accumulated = s.after_step = 1;
    s.total_batches = 2;
    s.optimizer = "Adam";
    s.lr = 0.01;
    s.revision = 78;
    Parameter p;
    p.name = "layer0.weight";
    p.module = 0;
    p.node = 8;
    p.shape = {1, 2};
    p.before = {0, 2};
    p.after = {-0.01f, 2.01f};
    p.gradient = p.applied = {0.1f, -1};
    p.first = p.second = {0, 0};
    p.step = 1;
    s.parameters.push_back(p);
    auto& a = s.branches[p.name];
    a.module = 0;
    a.node = 8;
    a.shape = p.shape;
    Branch h;
    h.node = 9;
    h.pin = 10;
    h.source = 8;
    h.output = 11;
    h.loss = 12;
    h.gradient = p.gradient;
    h.reduced = 1.25;
    h.has_reduced = h.mean = true;
    a.heads.push_back(h);
    h.node = 13;
    h.pin = 14;
    h.loss = 15;
    h.gradient = {0, 0};
    a.heads.push_back(h);
    Check(!Load(s.run, 1), "An old run should have no update history");
    Check(Save(s), "Write failed");
    auto read = Load(s.run, 1);
    Check(read && read->parameters.at(0).after == p.after && read->revision == s.revision &&
          read->branches.at(p.name).heads.at(0).reduced == h.reduced, "Round trip lost values");
    Step bad = s;
    bad.run = "../escape";
    Check(!Save(bad) && !Load(bad.run, 1), "Unsafe path");
    bad = s;
    bad.after_step = 7;
    Check(!Save(bad), "Cursor mismatch");
    bad = s;
    bad.parameters[0].shape = {std::numeric_limits<size_t>::max(), 2};
    Check(!Save(bad), "Overflowing shape");
    bad = s;
    bad.branches.at(p.name).node++;
    Check(!Save(bad), "Wrong branch owner");
    bad = s;
    bad.branches.at(p.name).heads[0].loss = h.loss;
    Check(!Save(bad), "Duplicate loss");
    bad = s;
    bad.branches.at(p.name).heads[0].gradient.pop_back();
    Check(!Save(bad), "Truncated branch");
    bad = s;
    bad.parameters[0].call++;
    Check(!Save(bad), "Unsupported call");
    bad = s;
    bad.parameters[0].frozen = true;
    Check(!Save(bad), "Frozen parameter marked as stepped");
    bad = s;
    bad.accumulated = bad.last_batch = 2;
    Check(!Save(bad), "Single-batch evidence on an accumulated update");
    bad.branches.clear();
    bad.parameters[0].batches = {{1, 8, p.gradient}, {2, 4, p.gradient}};
    bad.epoch = 2;
    Check(Save(bad), "Save accumulated update");
    read = Load(s.run, 2);
    Check(read && read->parameters.at(0).batches.at(1).weight == 4, "Batch weights");
    bad.parameters[0].batches[1].gradient.pop_back();
    Check(!Save(bad), "Truncated batch");
    bad = s;
    bad.parameters[0].before.resize(kValues + 1);
    Check(!Save(bad), "Unbounded prefix");
    bad = s;
    bad.run = "nonfinite";
    bad.parameters[0].after[0] = std::numeric_limits<float>::infinity();
    Check(Save(bad), "Missing nonfinite endpoint");
    read = Load(bad.run, 1);
    Check(read && read->parameters.at(0).after.at(0) == std::numeric_limits<float>::infinity(),
          "Nonfinite endpoint changed");
    auto root = cyxwiz::GetDebugRunStoreRoot();
    auto dir = root / s.run / "layers";
    auto file = dir / "update-1.cbor";
    fs::copy_file(file, dir / "update-3.cbor");
    ExpectBad(s.run, 3);
    auto other = root / "other" / "layers";
    fs::create_directories(other);
    fs::copy_file(file, other / file.filename());
    ExpectBad("other", 1);
    fs::resize_file(file, 2);
    ExpectBad(s.run, 1);
    fs::resize_file(file, 513 * 1024);
    ExpectBad(s.run, 1);
}
}  // namespace

int main() {
    const auto root = fs::temp_directory_path() / ("cyxwiz-update-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(root)) return 1;
    cyxwiz::ScopedDebugRunRootOverrideForTesting override_root(root);
    int code = 0;
    try {
        Test();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        code = 1;
    }
    fs::remove_all(root);
    return code;
}
