// Data Studio's Explore tabs Groups and Projection (TOFIX129 D5), against
// scikit-learn and scipy on the Palmer penguins table
// (fixtures/generate_groups_fixtures.py): rows missing a value left out, the
// standardised columns, the four methods' groups and scores, what each group
// is, the comparison with a column (adjusted Rand), how many groups (elbow,
// silhouette by cut, BIC, the k-distance knee with each metric), the top of
// the dendrogram, PCA, the t-SNE / UMAP row cap, and the words.

#include "../src/core/groups_explore.h"
#include "../src/core/tsne_learning_rate.h"
#include "../src/core/groups_presentation.h"
#include "../src/core/node_executors/clustering_operators.h"
#include "../src/core/node_executors/feature_rows.h"
#include "../src/core/node_executors/pca_operator.h"
#include "../src/core/node_executors/projection_operators.h"
#include "../src/core/session_query_engine.h"
#include "computation_truth/test_device_selection.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace cyxwiz;
using nlohmann::json;
namespace fs = std::filesystem;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

void Near(double a, double b, double tol, const std::string& what) {
    Check(std::fabs(a - b) <= tol * (1.0 + std::fabs(b)), what + ": " + std::to_string(a) + " vs " + std::to_string(b));
}

// Distances, PCA and the mixture run on the device: in float32 (a GPU without
// float64) they agree to float32 precision, within 2e-6 on an Intel Iris Xe.
double DeviceFine() { return cyxwiz::test::DeviceTolerance(1e-9, 5e-5); }
double DeviceClose() { return cyxwiz::test::DeviceTolerance(1e-6, 5e-5); }

void Contains(const std::string& text, const std::string& part, const std::string& what) {
    Check(text.find(part) != std::string::npos, what + ": \"" + part + "\" not in \"" + text + "\"");
}

std::shared_ptr<arrow::Table> Penguins(const json& f) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto& c : f["columns"]) {
        arrow::DoubleBuilder b;
        for (const auto& v : f["table"][c.get<std::string>()]) {
            if (v.is_null()) (void)b.AppendNull();
            else (void)b.Append(v.get<double>());
        }
        std::shared_ptr<arrow::Array> a;
        (void)b.Finish(&a);
        fields.push_back(arrow::field(c.get<std::string>(), arrow::float64()));
        arrays.push_back(a);
    }
    arrow::StringBuilder s;
    for (const auto& v : f["table"]["species"]) (void)s.Append(v.get<std::string>());
    std::shared_ptr<arrow::Array> a;
    (void)s.Finish(&a);
    fields.push_back(arrow::field("species", arrow::utf8()));
    arrays.push_back(a);
    return arrow::Table::Make(arrow::schema(fields), arrays);
}

// Our labels -> scikit-learn's, when the two partitions are the same (else empty).
std::map<int, int> SamePartition(const std::vector<int>& ours, const std::vector<int>& theirs) {
    std::map<int, int> to, from;
    if (ours.size() != theirs.size()) return {};
    for (size_t i = 0; i < ours.size(); ++i) {
        const auto [a, inserted_a] = to.emplace(ours[i], theirs[i]);
        const auto [b, inserted_b] = from.emplace(theirs[i], ours[i]);
        if (a->second != theirs[i] || b->second != ours[i]) return {};
    }
    return to;
}

void CheckChunkedFeatures() {
    arrow::DoubleBuilder a;
    Check(a.AppendValues({-1.0, 10.0, 20.0, std::numeric_limits<double>::quiet_NaN(), 40.0, 50.0}).ok(),
          "build sliced feature");
    auto x = a.Finish().ValueOrDie();
    arrow::Int32Builder b;
    Check(b.AppendValues({-1, 1}).ok() && b.AppendNull().ok() && b.AppendValues({3, 4, 5}).ok(),
          "build cast feature");
    auto y = b.Finish().ValueOrDie();
    auto table = arrow::Table::Make(
        arrow::schema({arrow::field("x", arrow::float64()), arrow::field("y", arrow::int32())}),
        arrow::ChunkedArrayVector{
            std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{x->Slice(1, 2), x->Slice(3, 0), x->Slice(3)}),
            std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{y->Slice(1, 1), y->Slice(2)})});
    FeatureRows fit;
    Check(ReadFeatureRows(table, {"y", "x"}, "groups", false, fit).ok() && fit.total == 5 &&
              fit.rows == std::vector<int64_t>({0, 3, 4}) &&
              fit.data == std::vector<std::vector<double>>({{1, 10}, {4, 40}, {5, 50}}),
          "independent chunk offsets, nulls, NaN, selected feature order and original row positions");
    Check(ReadFeatureRows(table, {"x", "y"}, "groups", true, fit).ok(), "standardise complete rows across chunks");
    Near(fit.data[0][0], -7.0 / std::sqrt(26.0), 1e-12, "global mean and population deviation");
    Check(ReadFeatureRows(table, {"x", "y"}, "groups", false, fit, [] { return true; }).IsCancelled() &&
              fit.rows.empty(), "cancellation before casting the first feature block");

    arrow::Int32Builder many;
    for (int i = 0; i < 4100; ++i) Check(many.Append(i).ok(), "build long feature");
    auto wide = arrow::Table::Make(arrow::schema({arrow::field("x", arrow::int32())}),
                                   arrow::ArrayVector{many.Finish().ValueOrDie()});
    Check(ReadFeatureRows(wide, {"x"}, "groups", false, fit).ok() && fit.rows.size() == 4100 &&
              fit.rows.back() == 4099 && fit.data.back()[0] == 4099.0, "short final feature block");
    int polls = 0;
    Check(ReadFeatureRows(wide, {"x"}, "groups", false, fit, [&] { return ++polls == 2; }).IsCancelled(),
          "a single large chunk polls cancellation between blocks");

    // Retain the checked Int64 cast while smaller numeric types widen directly.
    arrow::Int64Builder ints;
    for (int i = 0; i < 4100; ++i) Check(ints.Append(2 * i).ok(), "build checked feature");
    auto values = ints.Finish().ValueOrDie();
    arrow::ArrayVector pieces;
    auto other = wide->column(0)->chunk(0);
    for (int i = 0; i < 4100; i += 31) pieces.push_back(other->Slice(i, 31));
    auto staggered = arrow::Table::Make(
        arrow::schema({arrow::field("a", arrow::int64()), arrow::field("b", arrow::int32())}),
        arrow::ChunkedArrayVector{std::make_shared<arrow::ChunkedArray>(values),
                                  std::make_shared<arrow::ChunkedArray>(pieces)});
    Check(ReadFeatureRows(staggered, {"a", "b"}, "groups", false, fit).ok() && fit.rows.size() == 4100,
          "independently chunked coefficients");
    for (int i = 0; i < 4100; ++i)
        Check(fit.rows[i] == i && fit.data[i][0] == 2 * i && fit.data[i][1] == i,
              "checked casts and direct reads stay aligned across chunks");

    Check(ints.Append(9007199254740993LL).ok(), "build inexact integer");
    auto inexact = arrow::Table::Make(arrow::schema({arrow::field("x", arrow::int64())}),
                                      arrow::ArrayVector{ints.Finish().ValueOrDie()});
    Check(!ReadFeatureRows(inexact, {"x"}, "groups", false, fit).ok(), "reject a lossy integer conversion");
}

std::vector<int> Ints(const json& j) { return j.get<std::vector<int>>(); }
std::vector<double> Doubles(const json& j) { return j.get<std::vector<double>>(); }
}  // namespace

int main() {
    CheckChunkedFeatures();
    std::ifstream in(CYXWIZ_GROUPS_FIXTURE);
    Check(in.good(), std::string("cannot open ") + CYXWIZ_GROUPS_FIXTURE);
    const json f = json::parse(in);
    const auto columns = f["columns"].get<std::vector<std::string>>();

    const fs::path root = fs::temp_directory_path() / "cyxwiz_test_groups_explore";
    std::error_code ec;
    fs::remove_all(root, ec);
    SessionQueryEngine engine(root.string());
    std::string error;
    Check(engine.AttachArrow("penguins", 1, Penguins(f), &error), "attach: " + error);
    const QueryRunner run = [&](const QueryRequest& r) { return engine.Run(r); };
    const int64_t used = f["used"].get<int64_t>();

    // ---- pure helpers
    for (const auto& c : f["ari"]) Near(groups::AdjustedRand(Ints(c["a"]), Ints(c["b"])), c["ari"].get<double>(), 1e-12, "adjusted Rand");
    Check(std::isnan(groups::AdjustedRand({0, 1}, {0})), "adjusted Rand of different lengths is NaN");
    Check(std::isnan(groups::KneeOf({1.0, 2.0})), "no knee below 3 points");
    Check(groups::ElbowOf({2, 3}, {5.0, 4.0}) == 0, "no elbow below 3 points");
    Check(groups::ElbowOf(Ints(f["elbow"]["ks"]), Doubles(f["elbow"]["inertia"])) == f["elbow"]["elbow"].get<int>(),
          "elbow of scikit-learn's inertias");

    // ---- K-Means, k = 3, compared with species
    groups::GroupsRequest km;
    km.columns = columns;
    km.compare = "species";
    const auto a = groups::RunGroups("penguins", km, run, {});
    Check(a.ok(), "K-Means: " + a.error);
    Check(a.rows == 344 && a.used == used, "K-Means rows " + std::to_string(a.rows) + " used " + std::to_string(a.used));
    const auto& sk = f["kmeans"];
    const auto map = SamePartition(a.labels, Ints(sk["labels"]));
    Check(map.size() == 3, "K-Means groups are scikit-learn's");
    Near(a.inertia, sk["inertia"].get<double>(), 1e-6, "inertia");
    Check(a.scored, "K-Means scored");
    Near(a.silhouette, sk["silhouette"].get<double>(), 1e-6, "silhouette");
    Near(a.davies_bouldin, sk["davies_bouldin"].get<double>(), 1e-6, "Davies-Bouldin");
    Near(a.calinski_harabasz, sk["calinski_harabasz"].get<double>(), 1e-6, "Calinski-Harabasz");
    Check(a.groups.size() == 3, "three groups");
    for (size_t j = 0; j < columns.size(); ++j) {
        Near(a.overall_means[j], sk["overall_means"][j].get<double>(), 1e-12, "overall mean");
        Near(a.overall_sds[j], sk["overall_sds"][j].get<double>(), 1e-12, "overall sd (population)");
    }
    for (const auto& g : a.groups) {
        const int theirs = map.at(g.label);
        Near(g.silhouette, sk["group_silhouette"][theirs].get<double>(), 1e-6, "group silhouette");
        for (size_t j = 0; j < columns.size(); ++j) Near(g.means[j], sk["means"][theirs][j].get<double>(), 1e-12, "group mean");
        int64_t rows = 0;
        for (const int l : Ints(sk["labels"])) rows += l == theirs;
        Check(g.rows == rows, "group rows");
    }
    Check(a.compare_values == sk["species"].get<std::vector<std::string>>(), "species values sorted");
    for (const auto& g : a.groups)
        for (size_t v = 0; v < a.compare_values.size(); ++v)
            Check(a.crosstab[static_cast<size_t>(&g - a.groups.data())][v] == sk["crosstab"][map.at(g.label)][v].get<int64_t>(), "crosstab");
    Near(a.adjusted_rand, sk["adjusted_rand"].get<double>(), 1e-12, "adjusted Rand with species");
    Check(a.x.size() == static_cast<size_t>(used) && a.y.size() == a.x.size(), "scatter has every row");
    for (size_t i = 0; i < a.x.size(); ++i) {
        Near(a.x[i], f["pca"]["x"][i].get<double>(), 1e-6, "scatter x is component 1");
        Near(a.y[i], f["pca"]["y"][i].get<double>(), 1e-6, "scatter y is component 2");
    }
    Near(a.x_ratio, f["pca"]["ratio"][0].get<double>(), DeviceFine(), "component 1 share");

    // The same seed, the same groups; scaling off reads the raw units.
    Check(groups::RunGroups("penguins", km, run, {}).labels == a.labels, "a run repeats");
    groups::GroupsRequest raw = km;
    raw.standardise = false;
    const auto r = groups::RunGroups("penguins", raw, run, {});
    Check(r.ok() && r.inertia > 1e6, "unscaled K-Means is dominated by body_mass_g (inertia " + std::to_string(r.inertia) + ")");

    // Words.
    Check(groups_view::Summary(a) == "3 groups of " + std::to_string(a.groups[0].rows) + ", " + std::to_string(a.groups[1].rows) +
                                         " and " + std::to_string(a.groups[2].rows) + " rows; silhouette " +
                                         groups_view::Score(sk["silhouette"].get<double>()) + ": weak structure.",
          "summary: " + groups_view::Summary(a));
    Check(groups_view::LeftOut(a.rows, a.used) == "2 rows have a missing value and are left out.", "left out");
    Contains(groups_view::MethodLine(a), "inertia 379.4 after", "method line");
    const size_t gentoo = static_cast<size_t>(std::find(a.compare_values.begin(), a.compare_values.end(), "Gentoo") - a.compare_values.begin());
    for (size_t g = 0; g < a.groups.size(); ++g)
        if (a.crosstab[g][gentoo] > 100) {
            Contains(groups_view::Profile(a, g), "high flipper_length_mm", "the Gentoo group's profile");
            Contains(groups_view::Profile(a, g), "low bill_depth_mm", "the Gentoo group's profile");
            Contains(groups_view::CompareSentence(a), groups_view::GroupName(a.groups[g].label) + " is all Gentoo (123).", "compare");
        }
    Contains(groups_view::CompareSentence(a), "Agreement with species (adjusted Rand) 0.793: close.", "agreement");
    const std::string csv = groups_view::GroupsCsv(a);
    Contains(csv, "group,rows,silhouette,mean bill_length_mm", "CSV header");
    Check(std::count(csv.begin(), csv.end(), '\n') >= used + 5, "CSV has a row per row used");

    // ---- DBSCAN, eps 0.6
    groups::GroupsRequest dbs = km;
    dbs.method = groups::Method::DBSCAN;
    dbs.eps = 0.6;
    dbs.min_samples = 5;
    const auto d = groups::RunGroups("penguins", dbs, run, {});
    Check(d.ok(), "DBSCAN: " + d.error);
    Check(d.labels == Ints(f["dbscan"]["labels"]), "DBSCAN labels are scikit-learn's");
    int noise = 0;
    for (const int l : d.labels) noise += l == -1;
    Check(d.noise == noise && d.groups.size() == 2, "DBSCAN: 2 groups and its noise");
    Contains(groups_view::Summary(d), "2 groups and " + std::to_string(noise) + " rows of noise", "DBSCAN summary");

    for (const std::string metric : {"euclidean", "manhattan", "cosine"}) {
        groups::HowManyRequest h;
        h.base = dbs;
        h.base.metric = metric;
        const auto k = groups::RunHowMany("penguins", h, run, {});
        Check(k.ok(), "k-distances " + metric + ": " + k.error);
        const auto truth = Doubles(f["dbscan"]["kdistances"][metric]["curve"]);
        Check(k.kdistances.size() == truth.size(), "k-distance curve length " + metric);
        for (size_t i = 0; i < truth.size(); ++i) Near(k.kdistances[i], truth[i], DeviceFine(), "k-distance " + metric);
        Near(k.knee, f["dbscan"]["kdistances"][metric]["knee"].get<double>(), DeviceFine(), "knee " + metric);
        if (metric == "euclidean") Contains(groups_view::HowManySentence(k), "The knee of the curve (Kneedle) is at", "knee words");
    }

    // ---- Hierarchical, ward
    groups::GroupsRequest ward = km;
    ward.method = groups::Method::Hierarchical;
    const auto w = groups::RunGroups("penguins", ward, run, {});
    Check(w.ok(), "ward: " + w.error);
    Check(SamePartition(w.labels, Ints(f["ward"]["labels"])).size() == 3, "ward groups are scipy's");
    Near(w.cophenetic, f["ward"]["cophenetic"].get<double>(), DeviceFine(), "cophenetic");
    Contains(groups_view::MethodLine(w), "the tree keeps the rows' distances well", "cophenetic words");
    ward.metric = "manhattan";
    Contains(groups::RunGroups("penguins", ward, run, {}).error, "Ward linkage measures euclidean", "ward refuses manhattan");
    ward.metric = "euclidean";

    groups::HowManyRequest hw;
    hw.base = ward;
    const auto wh = groups::RunHowMany("penguins", hw, run, {});
    Check(wh.ok(), "ward how many: " + wh.error);
    const auto Z = f["ward"]["linkage"].get<std::vector<std::vector<double>>>();
    Check(wh.linkage.size() == Z.size(), "linkage size");
    // In float32 two merges at nearly the same height can come in the other order,
    // which renumbers the clusters formed after them; the heights and sizes still
    // agree, and so do the groups, the cophenetic correlation and the dendrogram.
    const size_t first_column = cyxwiz::test::DeviceComputesInDouble() ? 0 : 2;
    for (size_t i = 0; i < Z.size(); ++i)
        for (size_t c = first_column; c < 4; ++c) Near(wh.linkage[i][c], Z[i][c], DeviceFine(), "linkage");
    const auto cut = Doubles(f["ward"]["silhouette"]);
    for (size_t i = 0; i < cut.size(); ++i) Near(wh.silhouette[i], cut[i], 1e-6, "silhouette of the cut into " + std::to_string(wh.ks[i]));
    const auto top = groups::TopOfTree(Z, used, 12);
    const auto ic = f["ward"]["icoord"], dc = f["ward"]["dcoord"];
    Check(top.xs.size() == ic.size() && top.xs.size() == 11, "dendrogram: 11 links");
    for (size_t l = 0; l < ic.size(); ++l)
        for (size_t c = 0; c < 4; ++c) {
            Near(top.xs[l][c], ic[l][c].get<double>(), 1e-12, "dendrogram x");
            Near(top.ys[l][c], dc[l][c].get<double>(), 1e-12, "dendrogram y");
        }
    Check(top.leaf_rows == f["ward"]["leaf_rows"].get<std::vector<int64_t>>(), "dendrogram leaf sizes");

    // ---- How many: K-Means and Gaussian mixture
    groups::HowManyRequest hk;
    hk.base = km;
    const auto e = groups::RunHowMany("penguins", hk, run, {});
    Check(e.ok() && e.ks == Ints(f["elbow"]["ks"]), "K-Means how many: " + e.error);
    for (size_t i = 0; i < e.ks.size(); ++i) {
        Near(e.inertia[i], f["elbow"]["inertia"][i].get<double>(), 2e-2, "inertia at " + std::to_string(e.ks[i]));
        Near(e.silhouette[i], f["elbow"]["silhouette"][i].get<double>(), 5e-2, "silhouette at " + std::to_string(e.ks[i]));
    }
    Check(e.suggested == f["elbow"]["elbow"].get<int>(), "the elbow is scikit-learn's");
    Contains(groups_view::HowManySentence(e), "The elbow bends at 3 (inertia falls 33% from 2 to 3)", "elbow words");
    Contains(groups_view::HowManySentence(e), "the silhouette is highest at 2", "elbow words");

    groups::HowManyRequest hg;
    hg.base = km;
    hg.base.method = groups::Method::Mixture;
    hg.to = 6;
    const auto g = groups::RunHowMany("penguins", hg, run, {});
    Check(g.ok() && g.ks == Ints(f["gmm"]["ks"]), "mixture how many: " + g.error);
    for (size_t i = 0; i < g.ks.size(); ++i) Near(g.bic[i], f["gmm"]["bic"][i].get<double>(), 2e-2, "BIC at " + std::to_string(g.ks[i]));
    Check(g.suggested == 3, "BIC is lowest at 3 components");
    Contains(groups_view::HowManySentence(g), "BIC is lowest at 3 components", "BIC words");

    groups::GroupsRequest mix = km;
    mix.method = groups::Method::Mixture;
    const auto m = groups::RunGroups("penguins", mix, run, {});
    Check(m.ok() && m.probabilities.size() == static_cast<size_t>(used), "mixture probabilities per row: " + m.error);
    for (const auto& p : m.probabilities) {
        double sum = 0.0;
        for (const double v : p) sum += v;
        Near(sum, 1.0, cyxwiz::test::DeviceTolerance(1e-9, 1e-6), "probabilities sum to 1");
    }

    // ---- Projection
    groups::ProjectionRequest pr;
    pr.columns = columns;
    pr.colour = "species";
    const auto p = groups::RunProjection("penguins", pr, run, {});
    Check(p.ok(), "PCA: " + p.error);
    const auto ratio = Doubles(f["pca"]["ratio"]);
    Check(p.ratio.size() == ratio.size(), "every component's share");
    for (size_t i = 0; i < ratio.size(); ++i) Near(p.ratio[i], ratio[i], DeviceFine(), "explained variance ratio");
    for (size_t c = 0; c < 2; ++c)
        for (size_t j = 0; j < columns.size(); ++j) Near(p.loadings[c][j], f["pca"]["components"][c][j].get<double>(), DeviceFine(), "loading");
    Check(p.colour.size() == p.x.size() && p.colour[0] == "Adelie" && !p.colour_numeric, "coloured by species");
    Check(groups_view::AxisTitle(p, 0) == "component 1 (68.8%)", "axis title " + groups_view::AxisTitle(p, 0));
    Contains(groups_view::ProjectionSentence(p), "Two components keep 88% of the variation.", "PCA words");
    Contains(groups_view::ProjectionSentence(p),
             "Component 1: flipper_length_mm, body_mass_g and bill_length_mm together, against bill_depth_mm.", "component 1 words");
    Contains(groups_view::ProjectionSentence(p), "Component 2: bill_depth_mm and bill_length_mm together.", "component 2 words");

    pr.method = groups::ProjectionMethod::TSNE;
    pr.max_rows = 120;
    pr.iterations = 300;
    const auto t = groups::RunProjection("penguins", pr, run, {});
    Check(t.ok() && t.sampled && t.x.size() == 120 && t.colour.size() == 120, "t-SNE on a sample of 120: " + t.error);
    const auto t2 = groups::RunProjection("penguins", pr, run, {});
    Check(t2.x == t.x && t2.colour == t.colour, "the sample and t-SNE repeat");
    Contains(groups_view::ProjectionSentence(t), "a seeded sample of 120 of 342 rows", "sample words");
    Check(t.used_rows.size() == 120 && std::is_sorted(t.used_rows.begin(), t.used_rows.end()) && t.used_rows.back() < used,
          "each point keeps its row, in table order");
    // Cancel: t-SNE stops at its next report.
    int reports = 0;
    groups::ProjectionHooks hooks;
    hooks.progress = [&](float, const std::string&) { ++reports; };
    hooks.should_stop = [&] { return reports >= 1; };
    const auto stopped = groups::RunProjection("penguins", pr, run, {}, hooks);
    Check(stopped.error == "Cancelled." && reports == 1, "t-SNE stops when asked: " + stopped.error + " after " + std::to_string(reports));
    pr.perplexity = 500;
    Contains(groups::RunProjection("penguins", pr, run, {}).error, "Perplexity must be", "perplexity refused");

    pr.method = groups::ProjectionMethod::UMAP;
    pr.max_rows = 5000;
    const auto u = groups::RunProjection("penguins", pr, run, {});
    Check(u.ok() && !u.sampled && u.x.size() == static_cast<size_t>(used), "UMAP on every row: " + u.error);
    for (size_t i = 0; i < u.x.size(); ++i) Check(std::isfinite(u.x[i]) && std::isfinite(u.y[i]), "UMAP finite");

    // ---- point colours
    {
        const auto c = groups_view::ColourPoints({"b", "a", "", "b"}, false);
        Check(c.index == std::vector<int>({1, 0, -1, 1}) && c.legend.size() == 2 && c.legend[1].first == "b" && c.legend[1].second == 2,
              "text colours: sorted values, missing -1");
        std::vector<std::string> many;
        for (int i = 0; i < 20; ++i) many.push_back("v" + std::to_string(100 + i));
        many.push_back("v100");
        const auto o = groups_view::ColourPoints(many, false);
        Check(o.legend.size() == 18 && o.legend.back().first == "other" && o.legend.back().second == 3 && o.index[0] == 0,
              "beyond 18 values: 17 most frequent and other");
        const auto n = groups_view::ColourPoints({"1", "2", "3", "4", "5", "6", "7", "8"}, true);
        Check(n.legend.size() == 4 && n.index.front() == 0 && n.index.back() == 3, "numbers: four quartile bins");
        const auto gc = groups_view::ColourGroups({1, 0, -1, 1});
        Check(gc.legend.size() == 3 && gc.legend[0].first == "Group 1" && gc.legend[2].first == "noise", "group colours");
    }

    // ---- the nodes Add as a step puts in the graph: the tab's groups and projection
    {
        const auto table = Penguins(f);
        const std::string features = "bill_length_mm,bill_depth_mm,flipper_length_mm,body_mass_g";
        const auto int_column = [](const std::shared_ptr<arrow::Table>& t, const std::string& name) {
            auto joined = arrow::Concatenate(t->GetColumnByName(name)->chunks()).ValueOrDie();
            return std::static_pointer_cast<arrow::Int32Array>(joined);
        };
        const auto double_column = [](const std::shared_ptr<arrow::Table>& t, const std::string& name) {
            auto joined = arrow::Concatenate(t->GetColumnByName(name)->chunks()).ValueOrDie();
            return std::static_pointer_cast<arrow::DoubleArray>(joined);
        };
        std::string configure_error;

        // A column whose name has a comma is quoted in the step's list.
        {
            auto odd = km;
            odd.columns = {"income, net", "age"};
            Check(groups::NodeParameters(odd).at("feature_cols") == "\"income, net\",age",
                  "a name with a comma is quoted in feature_cols: " + groups::NodeParameters(odd).at("feature_cols"));
        }

        KMeansOperator kmeans;
        Check(kmeans.Configure(groups::NodeParameters(km), configure_error),
              "K-Means node configures: " + configure_error);
        const auto clustered = kmeans.Apply(table);
        Check(clustered.ok(), "K-Means node runs: " + clustered.status().ToString());
        Check((*clustered)->num_rows() == 344 && (*clustered)->num_columns() == table->num_columns() + 1, "K-Means node keeps every row and column");
        const auto ids = int_column(*clustered, "cluster_id");
        std::vector<int> node_labels;
        for (int64_t row = 0; row < ids->length(); ++row)
            if (ids->IsValid(row)) node_labels.push_back(ids->Value(row));
        Check(ids->null_count() == 2 && node_labels == a.labels, "K-Means node: the tab's groups, null where a feature is missing");

        DBSCANOperator dbscan_node;
        Check(dbscan_node.Configure(groups::NodeParameters(dbs), configure_error),
              "DBSCAN node configures: " + configure_error);
        const auto dense = dbscan_node.Apply(table);
        Check(dense.ok(), "DBSCAN node runs: " + dense.status().ToString());
        const auto dense_ids = int_column(*dense, "cluster_id");
        std::vector<int> dense_labels;
        for (int64_t row = 0; row < dense_ids->length(); ++row)
            if (dense_ids->IsValid(row)) dense_labels.push_back(dense_ids->Value(row));
        Check(dense_labels == Ints(f["dbscan"]["labels"]), "DBSCAN node: scikit-learn's labels");

        GMMOperator mixture;
        Check(mixture.Configure(groups::NodeParameters(mix), configure_error),
              "mixture node configures: " + configure_error);
        const auto mixed = mixture.Apply(table);
        Check(mixed.ok(), "mixture node runs: " + mixed.status().ToString());
        const auto p0 = double_column(*mixed, "probability_0"), p1 = double_column(*mixed, "probability_1"),
                   p2 = double_column(*mixed, "probability_2");
        Check(p0->null_count() == 2, "probabilities null where a feature is missing");
        for (int64_t row = 0; row < p0->length(); ++row)
            if (p0->IsValid(row)) Near(p0->Value(row) + p1->Value(row) + p2->Value(row), 1.0, cyxwiz::test::DeviceTolerance(1e-9, 1e-6), "node probabilities sum to 1");
        Check(!mixture.Configure({{"probabilities", "maybe"}}, configure_error) && configure_error.find("probabilities") != std::string::npos,
              "probabilities must be true or false");

        PCAOperator pca_node;
        groups::ProjectionRequest pca_request;
        pca_request.columns = columns;
        Check(pca_node.Configure(groups::NodeParameters(pca_request), configure_error),
              "PCA node configures: " + configure_error);
        const auto projected = pca_node.Apply(table);
        Check(projected.ok(), "PCA node runs: " + projected.status().ToString());
        Check((*projected)->num_columns() == table->num_columns() + 2 && (*projected)->GetColumnByName("species"), "PCA node keeps the input columns");
        const auto pc0 = double_column(*projected, "pc_0"), pc1 = double_column(*projected, "pc_1");
        Check(pc0->null_count() == 2, "pc_0 null where a feature is missing");
        size_t at = 0;
        for (int64_t row = 0; row < pc0->length(); ++row) {
            if (!pc0->IsValid(row)) continue;
            Near(pc0->Value(row), f["pca"]["x"][at].get<double>(), DeviceClose(), "PCA node pc_0 is scikit-learn's");
            Near(pc1->Value(row), f["pca"]["y"][at].get<double>(), DeviceClose(), "PCA node pc_1 is scikit-learn's");
            ++at;
        }

        TSNEOperator tsne_node;
        Check(tsne_node.Configure({{"feature_cols", features}, {"iterations", "250"}}, configure_error), "t-SNE node configures: " + configure_error);
        const auto embedded = tsne_node.Apply(table);
        Check(embedded.ok(), "t-SNE node runs: " + embedded.status().ToString());
        Check((*embedded)->num_columns() == table->num_columns() + 2 && double_column(*embedded, "tsne_1")->null_count() == 2,
              "t-SNE node adds tsne_0, tsne_1 beside the input");
        Check(!tsne_node.Configure({{"iterations", "100"}}, configure_error) && configure_error.find("250") != std::string::npos,
              "t-SNE refuses fewer than 250 iterations");
        // learning_rate 0 (the default): scikit-learn's auto, rows / 48 and at least 50; a typed rate wins.
        Check(TsneLearningRate(0.0, 120) == 50.0 && TsneLearningRate(0.0, 4800) == 100.0 && TsneLearningRate(200.0, 4800) == 200.0,
              "t-SNE auto learning rate");
        Check(tsne_node.Configure({{"feature_cols", features}, {"learning_rate", "0"}}, configure_error), "t-SNE learning_rate 0 is auto");
        Check(!tsne_node.Configure({{"feature_cols", features}, {"learning_rate", "-1"}}, configure_error), "t-SNE refuses a negative learning rate");
        Check(tsne_node.Configure({{"feature_cols", features}, {"iterations", "250"}}, configure_error), "t-SNE node configures again");
        TSNEOperator stopped_node;
        Check(stopped_node.Configure({{"feature_cols", features}, {"iterations", "5000"}}, configure_error), "t-SNE node configures");
        // The first ask is while reading the rows; the next is t-SNE's first report.
        auto asked = std::make_shared<int>(0);
        PipelineOperatorExecutionContext context;
        context.cancellation_requested = [asked] { return ++*asked > 1; };
        stopped_node.SetExecutionContext(context);
        const auto stopped_run = stopped_node.Apply(table);
        Check(!stopped_run.ok() && stopped_run.status().IsCancelled(), "a cancelled run stops t-SNE: " + stopped_run.status().ToString());
        Check(*asked == 2, "t-SNE stopped at its first report");

        UMAPOperator umap_node;
        Check(umap_node.Configure({{"feature_cols", features}, {"keep_columns", "false"}}, configure_error), "UMAP node configures: " + configure_error);
        const auto umapped = umap_node.Apply(table);
        Check(umapped.ok(), "UMAP node runs: " + umapped.status().ToString());
        Check((*umapped)->num_columns() == 2 && (*umapped)->num_rows() == used, "UMAP node alone: umap_0, umap_1 for the rows used");
        Check(!umap_node.Configure({{"n_components", "4"}}, configure_error), "n_components must be 2 or 3");
    }

    // ---- refusals
    groups::GroupsRequest none;
    Contains(groups::RunGroups("penguins", none, run, {}).error, "Add the number columns", "no columns");
    groups::GroupsRequest many = km;
    many.k = 1;
    Contains(groups::RunGroups("penguins", many, run, {}).error, "2 to 50", "k below 2");

    fs::remove_all(root, ec);
    std::cout << "test_groups_explore: all checks passed\n";
    return 0;
}
