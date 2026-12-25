#include "pair_scores_chart.h"

#include "class_part_counts.h"
#include "compiled_node_presentation.h"

#include <algorithm>
#include <cstdint>

namespace cyxwiz {

PairScoresChart PairScoresChartOf(const PairScores& scores) {
    PairScoresChart chart;
    const size_t steps = std::min(scores.same.size(), scores.other.size());
    if (steps == 0 || !(scores.to > scores.from)) return chart;
    const ClassWords words = ClassWordsFor(scores.people);
    chart.title = "Scores of the Test pairs";
    chart.other_name = std::string("different ") + words.many;
    chart.same_name = std::string("the same ") + words.one;
    chart.axis = scores.cosine ? "cosine" : "distance";
    chart.from = scores.from;
    chart.to = scores.to;
    chart.threshold = scores.threshold;
    const auto tallest = [](const std::vector<uint64_t>& n) {
        return static_cast<double>(std::max<uint64_t>(*std::max_element(n.begin(), n.end()), 1));
    };
    const double same_top = tallest(scores.same), other_top = tallest(scores.other);
    const double width = (scores.to - scores.from) / static_cast<double>(steps);
    for (size_t i = 0; i < steps; ++i) {
        chart.at.push_back(scores.from + (static_cast<double>(i) + 0.5) * width);
        chart.same.push_back(static_cast<double>(scores.same[i]) / same_top);
        chart.other.push_back(static_cast<double>(scores.other[i]) / other_top);
    }
    chart.help = FormatCompiledCount(static_cast<long long>(scores.same_pairs)) + " pairs of the same " + words.one +
                 " and " + FormatCompiledCount(static_cast<long long>(scores.other_pairs)) + " of different " + words.many +
                 ", each drawn to its own height. The less they overlap, the better the model tells " + words.many +
                 " apart.";
    return chart;
}

}  // namespace cyxwiz
