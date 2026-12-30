#include "studio_health_presentation.h"
#include <algorithm>
#include <cmath>
#include <iterator>

namespace cyxwiz::health {
const char *Name(Kind k) {
  return k == Kind::Gradient ? "Vanishing gradients"
         : k == Kind::Relu   ? "Inactive ReLU units"
                             : "Activation shift";
}
const char *Status(const Result &x, const Rule &r) {
  if (!r.enabled)
    return "Muted";
  if (x.warning)
    return "Warning";
  if (!x.reason.empty())
    return x.reason == "Reference" ? "Reference" : "Insufficient data";
  if (x.span < r.window)
    return "Collecting";
  if (x.rows < unsigned(r.minimum))
    return "Insufficient data";
  return x.consecutive ? "Watching" : "Within limit";
}
std::vector<Result> Assess(const Series &series) {
  const auto &r = series.rule;
  const auto &points = series.points;
  const auto k = series.target.kind;
  std::vector<Result> results;
  if (points.size() > kPoints || r.window < 2 || r.window > int(kWindow) ||
      r.minimum < 1 || !std::isfinite(r.limit) || r.limit <= 0)
    return results;
  results.reserve(points.size());
  // Process each silent unit once per observation, even in a 64-batch
  // window. A missing point, a response or a shape change ends the streak.
  struct Streak {
    int last = -1, length = 0;
  };
  std::vector<Streak> units;
  const auto base = size_t(r.reference);
  const auto *ref = base < points.size() ? &points[base] : nullptr;
  for (size_t i = 0; i < points.size(); ++i) {
    const auto &p = points[i];
    auto &x = results.emplace_back();
    x.reason = p.reason;
    if (!x.reason.empty())
      continue;
    if (p.shape.empty()) {
      x.reason = "Missing shape";
      continue;
    }
    if (k == Kind::Shift) {
      if (!ref || !ref->reason.empty() || ref->shape != p.shape) {
        x.reason = "Choose a comparable reference.";
        continue;
      }
      if (!(ref->stats[1] > 0)) {
        x.reason = "Reference has no spread. Choose another observation.";
        continue;
      }
      if (i <= base) {
        x.reason = i == base ? "Reference" : "Before the reference";
        continue;
      }
      for (int m = 0; m < 5; ++m) {
        double delta = std::abs(p.stats[m] - ref->stats[m]) / ref->stats[1];
        if (!x.score || delta > *x.score) {
          x.score = delta;
          x.driver = m;
        }
      }
    } else if (k == Kind::Gradient) {
      if (!(p.scale > 0)) {
        x.reason = "Loss scale unverified. No gradient verdict.";
        continue;
      }
      x.score = p.raw / p.scale;
    } else if (p.shape.size() != 2 || !p.shape.back() ||
               p.shape.back() > kUnits) {
      x.reason = "Requires a rank-two ReLU output with a known unit axis.";
      continue;
    }
    if (x.score && !std::isfinite(*x.score)) {
      x.reason = "Nonfinite observation";
      x.score.reset();
      continue;
    }
    const bool adjacent = i && points[i - 1].shape == p.shape;
    x.span = std::min(r.window, 1 + (adjacent ? results[i - 1].span : 0));
    if (p.coverage.size() >= size_t(x.span))
      x.rows = p.coverage[x.span - 1];
    if (k == Kind::Relu) {
      if (x.span == 1)
        units.assign(p.shape.back(), {});
      for (auto id : p.silent) {
        if (id >= units.size())
          continue;
        auto &unit = units[id];
        unit.length = unit.last + 1 == int(i) ? unit.length + 1 : 1;
        unit.last = int(i);
        if (unit.length >= r.window)
          x.common.push_back(id);
      }
      if (x.span < r.window)
        continue;
      x.score = 100.0 * x.common.size() / p.shape.back();
      if (*x.score >= r.limit)
        x.consecutive = x.span;
    } else if (k == Kind::Gradient ? *x.score < r.limit : *x.score > r.limit) {
      x.consecutive =
          std::min(r.window, 1 + (adjacent ? results[i - 1].consecutive : 0));
    }
    x.warning =
        r.enabled && x.consecutive == r.window && x.rows >= unsigned(r.minimum);
  }
  return results;
}
size_t Retained(const History &h) {
  size_t bytes = sizeof(h) + h.run.capacity() + h.message.capacity() +
                 h.streams.capacity() * sizeof(Series);
  for (const auto &s : h.streams) {
    bytes += s.target.name.capacity() + s.points.capacity() * sizeof(Point);
    for (const auto &p : s.points)
      bytes += p.reason.capacity() + p.shape.capacity() * sizeof(size_t) +
               p.silent.capacity() * sizeof(uint16_t) +
               p.coverage.capacity() * sizeof(unsigned);
  }
  return bytes;
}
} // namespace cyxwiz::health
