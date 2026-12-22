#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz::backward_history { struct Pass; }
namespace cyxwiz::training_difference {

enum class Kind { Outputs, Gradients, History };

struct Request {
    std::string a, b;
    std::filesystem::path project;
    int epoch = 0;
    double absolute = 1e-6, relative = 1e-5;
    Kind kind = Kind::Outputs;
};
struct Error {
    double absolute, relative, allowed;
    bool outside;
};
Error Measure(double a, double b, const Request& request);
std::string Coordinate(const std::vector<size_t>& shape, size_t offset);

enum class Status { Match, Unknown, Block };
struct Check {
    std::string label, detail;
    Status status;
};
struct Row {
    int epoch = 0, node = -1, pin = -1;
    size_t call = 0;
    std::string name, output, gap;
    std::vector<size_t> shape;
    std::vector<double> a, b;
    std::vector<uint32_t> hits;
    size_t module = 0;
    int other_order = 0;
    bool partial = false;
};
// Consecutive named gradients belonging to one module in one epoch.
struct ModuleGroup {
    int begin, end, target;
    size_t paired, hits;
};
struct Position {
    int row = -1;
    size_t offset = 0;
};
struct Report {
    std::vector<Check> checks;
    std::vector<int> epochs;
    std::vector<Row> rows;
    size_t values = 0, hits = 0, gaps = 0;
    bool blocked = false, uncertain = false;
    int update_epoch = 0, update = 0;
    Position first;
    std::vector<ModuleGroup> modules;
    size_t gradient_tensors = 0, paired_gradients = 0;
    std::shared_ptr<backward_history::Pass> history;
    size_t partial = 0;
    bool reordered = false, observed_only = false;
    Position Next(Position from, bool backwards) const;
};
Report Compare(const Request& request);

}  // namespace cyxwiz::training_difference
