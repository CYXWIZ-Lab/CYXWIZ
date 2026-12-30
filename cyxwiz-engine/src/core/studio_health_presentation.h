#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::health {
constexpr size_t kPoints = 256, kUnits = 4096, kRows = 512, kWindow = 64,
                 kElements = 1048576;
enum class Kind { Shift, Gradient, Relu };
struct Target {
  Kind kind = Kind::Shift;
  int node = -1, pin = -1, call = 1;
  size_t layer = size_t(-1);
  std::string name;
  bool operator==(const Target &) const = default;
};
struct Rule {
  double limit = 0.8;
  int window = 3, minimum = 16, reference = 0;
  bool enabled = false;
};
inline Rule Defaults(Kind k) {
  Rule r;
  r.limit = k == Kind::Gradient ? 0.001 : k == Kind::Relu ? 20. : 0.8;
  return r;
}
struct Point {
  int epoch = 0, batch = 0;
  std::vector<size_t> shape;
  std::string reason;
  std::array<double, 5> stats{}; // mean, population deviation, P10, median, P90
  double raw = 0, scale = 0;
  std::vector<uint16_t> silent;
  std::vector<unsigned> coverage; // distinct rows by trailing window length
  uint32_t bytes = 0;
  double ms = 0;
};
struct Series {
  Target target;
  Rule rule;
  std::vector<Point> points;
};
struct History {
  std::string run;
  uint64_t revision = 0;
  std::vector<Series> streams;
  bool full = false;
  std::string message;
};
struct Result {
  std::optional<double> score;
  int span = 0, consecutive = 0, driver = -1;
  unsigned rows = 0;
  bool warning = false;
  std::string reason;
  std::vector<uint16_t> common;
};
const char *Name(Kind kind);
const char *Status(const Result &result, const Rule &rule);
std::vector<Result> Assess(const Series &series);
size_t Retained(const History &history);
} // namespace cyxwiz::health
