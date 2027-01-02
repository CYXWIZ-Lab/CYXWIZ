#include "one_vs_rest_curves.h"

#include <cmath>
#include <limits>
#include <utility>

namespace cyxwiz {

OneVsRestCurves ComputeOneVsRestCurves(const std::vector<int>& ground_truth, const std::vector<float>& scores,
                                       size_t classes, const std::vector<std::string>& class_names) {
    OneVsRestCurves out;
    const size_t samples = ground_truth.size();
    const auto max_count = static_cast<size_t>((std::numeric_limits<int>::max)());
    if (classes < 2 || classes > max_count || samples == 0 || samples > max_count ||
        scores.size() % classes != 0 || scores.size() / classes != samples) {
        out.roc.error_message = out.pr.error_message = "ROC / PR need class scores for every test sample";
        return out;
    }

    // A one-vs-rest curve of class c depends only on the labels and column c,
    // so the classes the test set has no sample of are dropped and the rest
    // renumbered for ModelEvaluation, then mapped back.
    std::vector<bool> present(classes, false);
    for (const int label : ground_truth) {
        if (label < 0 || static_cast<size_t>(label) >= classes) {
            out.roc.error_message = out.pr.error_message = "ROC / PR label is outside the score columns";
            return out;
        }
        present[static_cast<size_t>(label)] = true;
    }
    std::vector<size_t> scored;      // new index -> class
    std::vector<int> renumber(classes, -1);
    std::string skipped_names;
    for (size_t c = 0; c < classes; ++c) {
        if (present[c]) {
            renumber[c] = static_cast<int>(scored.size());
            scored.push_back(c);
            continue;
        }
        out.skipped.push_back(c);
        const std::string name =
            c < class_names.size() && !class_names[c].empty() ? class_names[c] : "class " + std::to_string(c);
        skipped_names += (skipped_names.empty() ? "" : ", ") + name;
    }
    if (scored.size() < 2) {
        out.roc.error_message = out.pr.error_message = "ROC / PR need test samples of at least two classes";
        return out;
    }

    std::vector<int> labels(samples);
    std::vector<std::vector<double>> rows(samples, std::vector<double>(scored.size()));
    for (size_t i = 0; i < samples; ++i) {
        labels[i] = renumber[static_cast<size_t>(ground_truth[i])];
        for (size_t k = 0; k < scored.size(); ++k) {
            const float score = scores[i * classes + scored[k]];
            if (!std::isfinite(score)) {
                out.roc.error_message = out.pr.error_message = "ROC / PR need finite class scores";
                return out;
            }
            rows[i][k] = score;
        }
    }
    out.roc = ModelEvaluation::ComputeMulticlassROC(labels, rows);
    if (out.roc.success) out.pr = ModelEvaluation::ComputeMulticlassPRCurve(labels, rows);
    if (!out.roc.success || !out.pr.success) {
        const std::string error = !out.roc.success ? out.roc.error_message : out.pr.error_message;
        out.roc = {};
        out.pr = {};
        out.roc.error_message = out.pr.error_message = error;
        return out;
    }

    // Restore original columns in place. Each destination is at or above
    // its source, so descending moves never overwrite an unread curve.
    if (out.skipped.empty()) return out;
    const auto restore = [&](auto& columns) {
        columns.resize(classes);
        for (size_t k = scored.size(); k-- > 0;) {
            if (scored[k] != k) columns[scored[k]] = std::exchange(columns[k], {});
        }
    };
    restore(out.roc.class_fpr);
    restore(out.roc.class_tpr);
    restore(out.roc.class_thresholds);
    restore(out.roc.class_auc);
    restore(out.pr.class_precision);
    restore(out.pr.class_recall);
    restore(out.pr.class_thresholds);
    restore(out.pr.class_ap);
    out.note = "No curve for " + skipped_names + ": the test set has no sample of " +
               (out.skipped.size() == 1 ? "it" : "them") + ". AUC and AP average the other " +
               std::to_string(scored.size()) + " classes.";
    return out;
}

}  // namespace cyxwiz
