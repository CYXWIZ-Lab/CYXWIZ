// How long the SVM classifier takes to fit (TOFIX253 D-b): the decision
// boundary example's two sets, moons (320 rows, 2 classes) and customer
// segments (186 rows, 5 measures standardized on the training rows, 5
// classes), each fitted as the example's SVM (rbf, gamma scale, with the
// probability fit), with the time of the fit, of the probability fit and the
// solver's iterations. Not a check: it prints, for the ticket.
//   bench_svm_classifier <examples/cyxgraph/decision_boundary>
// The device: CYXWIZ_TEST_ARRAYFIRE_BACKEND (cpu when unset), as every test.

#include <cyxwiz/classic_ml.h>

#include <arrayfire.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace cyxwiz;

namespace {

double Seconds(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The number columns of a CSV as rows, and the `label` column's values as class numbers.
void ReadCsv(const std::string& path, const std::string& label, ClassicMatrix& x, std::vector<int>& y, int& classes) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    std::vector<std::string> names;
    {
        std::stringstream ss(line);
        for (std::string cell; std::getline(ss, cell, ',');) names.push_back(cell);
    }
    std::map<std::string, int> class_of;
    std::vector<std::string> raw;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::vector<double> row;
        std::string cell;
        for (size_t c = 0; c < names.size() && std::getline(ss, cell, ','); ++c) {
            if (names[c] == label) raw.push_back(cell);
            else row.push_back(std::strtod(cell.c_str(), nullptr));
        }
        x.push_back(row);
    }
    for (const auto& r : raw) class_of.emplace(r, 0);
    int next = 0;
    for (auto& [name, number] : class_of) number = next++;
    for (const auto& r : raw) y.push_back(class_of[r]);
    classes = next;
}

void Standardize(ClassicMatrix& x) {
    const size_t d = x.front().size();
    for (size_t f = 0; f < d; ++f) {
        double mean = 0, var = 0;
        for (const auto& r : x) mean += r[f];
        mean /= static_cast<double>(x.size());
        for (const auto& r : x) var += (r[f] - mean) * (r[f] - mean);
        const double sd = std::sqrt(var / static_cast<double>(x.size()));
        for (auto& r : x) r[f] = (r[f] - mean) / sd;
    }
}

void Run(const std::string& what, const ClassicMatrix& x, const std::vector<int>& y, int classes, double C) {
    const double gamma = ClassicML::ResolveSVMGamma(x, "scale");
    auto t0 = std::chrono::steady_clock::now();
    SVMModel model = ClassicML::FitSVC(x, y, classes, C, "rbf", gamma, 3, 0.0, 1e-3);
    const double fit = Seconds(t0);
    const int iterations = model.iterations;
    t0 = std::chrono::steady_clock::now();
    std::string error;
    const bool ok = ClassicML::FitSVCProbability(model, x, y, C, 1e-3, ClassicML::SVCProbabilitySeed(0), &error);
    const double probability = Seconds(t0);
    std::cout << what << ": " << x.size() << " rows, " << classes << " classes, " << model.support_vectors.size()
              << " support vectors; fit " << fit << " s (" << iterations << " iterations, "
              << (iterations ? 1e3 * fit / iterations : 0.0) << " ms each); probability fit " << probability << " s"
              << (ok ? "" : " FAILED: " + error) << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: bench_svm_classifier <examples/cyxgraph/decision_boundary>\n";
        return 2;
    }
    const std::string folder = argv[1];
    std::cout << af::infoString() << "\n";
    ClassicMatrix moons, segments;
    std::vector<int> moons_y, segments_y;
    int moons_k = 0, segments_k = 0;
    ReadCsv(folder + "/moons_train.csv", "label", moons, moons_y, moons_k);
    ReadCsv(folder + "/segments_train.csv", "segment", segments, segments_y, segments_k);
    Standardize(segments);
    Run("warm-up", moons, moons_y, moons_k, 3.0);
    Run("moons (C 3)", moons, moons_y, moons_k, 3.0);
    Run("segments, scaled (C 1)", segments, segments_y, segments_k, 1.0);
    return 0;
}
