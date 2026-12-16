// Per-sequence log-probabilities for the preference step (DPO): the sums and
// the scaled gradient against a CPU reference on a small [2, 3, 4] batch with
// an ignored position and a whole ignored sequence tail.
#include <cyxwiz/losses/classification.h>
#include <cyxwiz/tensor.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace cyxwiz;

namespace {

int failures = 0;

void Require(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

bool Near(float a, float b, float tol = 1e-4f) { return std::fabs(a - b) <= tol * (1.0f + std::fabs(b)); }

}  // namespace

int main() {
    const size_t B = 2, T = 3, V = 4;
    const std::vector<float> logits = {
        4.0f, 0.0f, 0.0f, 0.0f,   // b0 t0
        0.0f, 4.0f, 0.0f, 0.0f,   // b0 t1
        0.0f, 0.0f, 4.0f, 0.0f,   // b0 t2 (ignored)
        0.0f, 0.0f, 0.0f, 4.0f,   // b1 t0
        1.0f, 0.0f, 0.0f, 0.0f,   // b1 t1
        0.0f, 1.0f, 0.0f, 0.0f,   // b1 t2
    };
    const std::vector<int64_t> targets = {0, 1, -100, 3, 0, 2};
    const std::vector<float> scale = {-0.3f, 0.7f};

    // CPU reference.
    std::vector<float> ref_sums(B, 0.0f), ref_counts(B, 0.0f), ref_grad(B * T * V, 0.0f);
    for (size_t b = 0; b < B; ++b) {
        for (size_t t = 0; t < T; ++t) {
            const int64_t target = targets[b * T + t];
            const float* row = &logits[(b * T + t) * V];
            float mx = row[0];
            for (size_t v = 1; v < V; ++v) mx = std::max(mx, row[v]);
            float denom = 0.0f;
            for (size_t v = 0; v < V; ++v) denom += std::exp(row[v] - mx);
            const float lse = mx + std::log(denom);
            if (target < 0) continue;
            ref_sums[b] += row[target] - lse;
            ref_counts[b] += 1.0f;
            for (size_t v = 0; v < V; ++v) {
                const float softmax = std::exp(row[v] - lse);
                ref_grad[(b * T + t) * V + v] = scale[b] * ((static_cast<int64_t>(v) == target ? 1.0f : 0.0f) - softmax);
            }
        }
    }

    Tensor logit_tensor({B, T, V}, logits.data(), DataType::Float32);
    Tensor target_tensor({B, T}, targets.data(), DataType::Int64);
    Tensor scale_tensor({B}, scale.data(), DataType::Float32);

    SequenceTargetLogProb got = SequenceTargetLogProbSums(logit_tensor, target_tensor, -100);
    Require(got.sums.NumElements() == B, "sums has one entry per sequence");
    Require(got.counts.NumElements() == B, "counts has one entry per sequence");
    const float* sums = got.sums.Data<float>();
    const float* counts = got.counts.Data<float>();
    for (size_t b = 0; b < B; ++b) {
        Require(Near(sums[b], ref_sums[b]), "sum matches the CPU reference");
        Require(Near(counts[b], ref_counts[b]), "count matches the CPU reference");
    }
    Require(Near(counts[0], 2.0f) && Near(counts[1], 3.0f), "the ignored position is not counted");
    Require(sums[0] < 0.0f && sums[1] < 0.0f, "log-probabilities are negative");

    Tensor grad = ScaledTokenLogProbGradient(logit_tensor, target_tensor, scale_tensor, -100);
    Require(grad.Shape() == logit_tensor.Shape(), "gradient has the logits' shape");
    const float* g = grad.Data<float>();
    bool all_near = true;
    for (size_t i = 0; i < B * T * V; ++i) {
        if (!Near(g[i], ref_grad[i], 1e-4f)) {
            all_near = false;
            std::cerr << "  grad[" << i << "] = " << g[i] << " expected " << ref_grad[i] << "\n";
        }
    }
    Require(all_near, "scaled gradient matches the CPU reference");
    for (size_t v = 0; v < V; ++v) Require(g[(0 * T + 2) * V + v] == 0.0f, "ignored position has zero gradient");

    // Finite-difference check of one entry: d(sum_b scale[b] * sums[b]) / d logit[1, 1, 0].
    const size_t idx = (1 * T + 1) * V + 0;
    const float eps = 1e-2f;
    auto objective = [&](float delta) {
        std::vector<float> moved = logits;
        moved[idx] += delta;
        Tensor moved_tensor({B, T, V}, moved.data(), DataType::Float32);
        SequenceTargetLogProb r = SequenceTargetLogProbSums(moved_tensor, target_tensor, -100);
        const float* s = r.sums.Data<float>();
        return scale[0] * s[0] + scale[1] * s[1];
    };
    const float numeric = (objective(eps) - objective(-eps)) / (2.0f * eps);
    Require(Near(numeric, g[idx], 2e-3f), "gradient agrees with the finite difference");

    if (failures == 0) {
        std::cout << "Sequence log-probability test passed\n";
        return EXIT_SUCCESS;
    }
    std::cerr << failures << " failure(s)\n";
    return EXIT_FAILURE;
}
