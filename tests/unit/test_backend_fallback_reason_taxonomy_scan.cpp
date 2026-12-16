#include <catch2/catch_test_macros.hpp>

#include <cyxwiz/backend_fallback_reason.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct TaxonomyHit {
    std::string path;
    size_t line_number;
    std::string needle;
    std::string line;
};

fs::path FindRepoRoot() {
    auto dir = fs::current_path();
    while (!dir.empty()) {
        if (fs::exists(dir / "cyxwiz-backend" / "src" / "algorithms") &&
            fs::exists(dir / "tests" / "CMakeLists.txt")) {
            return dir;
        }
        const auto parent = dir.parent_path();
        if (parent == dir) {
            break;
        }
        dir = parent;
    }
    return fs::current_path();
}

bool IsSourceFile(const fs::path& path) {
    const std::string ext = path.extension().string();
    return ext == ".cpp" || ext == ".h" || ext == ".hpp";
}

bool IsAllowedTaxonomyHit(const std::string& relative_path,
                          const std::string& line) {
    // RouteFailureCategory is the route-qualification schema's own failure
    // taxonomy; it coincidentally shares the "unsupported_operation" spelling
    // but is a different domain with its own persisted schema. It must not be
    // coupled to BackendFallbackReason.
    return relative_path ==
               "cyxwiz-engine/src/core/route_qualification_snapshot.cpp" &&
           line.find("RouteFailureCategory") != std::string::npos;
}

std::string FormatHits(const std::vector<TaxonomyHit>& hits) {
    std::ostringstream out;
    for (const auto& hit : hits) {
        out << "\n" << hit.path << ":" << hit.line_number
            << ": matched " << hit.needle << ": " << hit.line;
    }
    return out.str();
}

const std::vector<cyxwiz::BackendFallbackReason>& AllReasons() {
    static const std::vector<cyxwiz::BackendFallbackReason> reasons = {
        cyxwiz::BackendFallbackReason::BackendUnavailable,
        cyxwiz::BackendFallbackReason::GpuBackendException,
        cyxwiz::BackendFallbackReason::ArrayFireJitCompileFailure,
        cyxwiz::BackendFallbackReason::CudaJitParamOverflow,
        cyxwiz::BackendFallbackReason::GpuOutOfMemory,
        cyxwiz::BackendFallbackReason::UnsupportedDtype,
        cyxwiz::BackendFallbackReason::UnsupportedShape,
        cyxwiz::BackendFallbackReason::UnsupportedOperation,
        cyxwiz::BackendFallbackReason::BackendCompileTimeout,
        cyxwiz::BackendFallbackReason::BackendInternalError,
        cyxwiz::BackendFallbackReason::NvidiaProviderUnavailable,
        cyxwiz::BackendFallbackReason::NvidiaProviderUnsupportedContract,
        cyxwiz::BackendFallbackReason::NvidiaProviderWorkspaceExhausted,
        cyxwiz::BackendFallbackReason::NvidiaProviderExecutionFailed,
        cyxwiz::BackendFallbackReason::OpenclProviderUnavailable,
        cyxwiz::BackendFallbackReason::OpenclProviderUnsupportedContract,
        cyxwiz::BackendFallbackReason::OpenclProviderWorkspaceExhausted,
        cyxwiz::BackendFallbackReason::OpenclProviderExecutionFailed,
        cyxwiz::BackendFallbackReason::OpenclProviderBelowRetentionFloor,
        cyxwiz::BackendFallbackReason::OneapiProviderUnavailable,
        cyxwiz::BackendFallbackReason::OneapiProviderUnsupportedContract,
        cyxwiz::BackendFallbackReason::OneapiProviderExecutionFailed,
        cyxwiz::BackendFallbackReason::ProviderNotBuilt,
        cyxwiz::BackendFallbackReason::ProviderNotInstalled,
        cyxwiz::BackendFallbackReason::ProviderAbiMismatch,
        cyxwiz::BackendFallbackReason::ProviderDisabled,
        cyxwiz::BackendFallbackReason::ProviderNotOffered,
        cyxwiz::BackendFallbackReason::TargetMismatch,
        cyxwiz::BackendFallbackReason::ProviderLatched,
        cyxwiz::BackendFallbackReason::ProviderFailedVerification,
        cyxwiz::BackendFallbackReason::ProviderLoadFailed,
        cyxwiz::BackendFallbackReason::OneapiProviderBelowRetentionFloor,
        cyxwiz::BackendFallbackReason::OpenclProviderAboveRetentionCeiling,
        cyxwiz::BackendFallbackReason::DenseChainAboveCeiling,
    };
    return reasons;
}

} // namespace

TEST_CASE("Backend fallback reason names pin the persisted taxonomy contract",
          "[arrayfire][fallback][taxonomy]") {
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::BackendFallbackReasonName;

    // These strings are persisted in placement caches and support bundles;
    // renaming one silently invalidates prior evidence. Change requires a
    // schema/migration decision, not a refactor.
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::BackendUnavailable)) ==
          "backend_unavailable");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::GpuBackendException)) ==
          "gpu_backend_exception");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::ArrayFireJitCompileFailure)) ==
          "arrayfire_jit_compile_failure");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::CudaJitParamOverflow)) ==
          "cuda_jit_param_overflow");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::GpuOutOfMemory)) ==
          "gpu_out_of_memory");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::UnsupportedDtype)) ==
          "unsupported_dtype");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::UnsupportedShape)) ==
          "unsupported_shape");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::UnsupportedOperation)) ==
          "unsupported_operation");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::BackendCompileTimeout)) ==
          "backend_compile_timeout");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::BackendInternalError)) ==
          "backend_internal_error");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::NvidiaProviderUnavailable)) ==
          "nvidia_provider_unavailable");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::NvidiaProviderUnsupportedContract)) ==
          "nvidia_provider_unsupported_contract");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::NvidiaProviderWorkspaceExhausted)) ==
          "nvidia_provider_workspace_exhausted");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::NvidiaProviderExecutionFailed)) ==
          "nvidia_provider_execution_failed");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OpenclProviderUnavailable)) ==
          "opencl_provider_unavailable");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OpenclProviderUnsupportedContract)) ==
          "opencl_provider_unsupported_contract");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OpenclProviderWorkspaceExhausted)) ==
          "opencl_provider_workspace_exhausted");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OpenclProviderExecutionFailed)) ==
          "opencl_provider_execution_failed");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OpenclProviderBelowRetentionFloor)) ==
          "opencl_provider_below_retention_floor");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OneapiProviderUnavailable)) ==
          "oneapi_provider_unavailable");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OneapiProviderUnsupportedContract)) ==
          "oneapi_provider_unsupported_contract");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OneapiProviderExecutionFailed)) ==
          "oneapi_provider_execution_failed");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::ProviderNotBuilt)) ==
          "provider_not_built");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::ProviderNotInstalled)) ==
          "provider_not_installed");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::ProviderAbiMismatch)) ==
          "provider_abi_mismatch");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::ProviderDisabled)) ==
          "provider_disabled");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::ProviderNotOffered)) ==
          "provider_not_offered");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::TargetMismatch)) ==
          "target_mismatch");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::ProviderLatched)) ==
          "provider_latched");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::ProviderFailedVerification)) ==
          "provider_failed_verification");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::ProviderLoadFailed)) ==
          "provider_load_failed");
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OneapiProviderBelowRetentionFloor)) ==
          "oneapi_provider_below_retention_floor");
    // Appended after the earlier reasons: plugins compiled against an earlier
    // header keep their values
    CHECK(static_cast<int>(BackendFallbackReason::OneapiProviderBelowRetentionFloor) ==
          static_cast<int>(BackendFallbackReason::ProviderLoadFailed) + 1);
    CHECK(std::string(BackendFallbackReasonName(
              BackendFallbackReason::OpenclProviderAboveRetentionCeiling)) ==
          "opencl_provider_above_retention_ceiling");
    CHECK(static_cast<int>(BackendFallbackReason::OpenclProviderAboveRetentionCeiling) ==
          static_cast<int>(BackendFallbackReason::OneapiProviderBelowRetentionFloor) + 1);
    CHECK(std::string(BackendFallbackReasonName(BackendFallbackReason::DenseChainAboveCeiling)) ==
          "dense_chain_above_ceiling");
    CHECK(static_cast<int>(BackendFallbackReason::DenseChainAboveCeiling) ==
          static_cast<int>(BackendFallbackReason::OpenclProviderAboveRetentionCeiling) + 1);
}

TEST_CASE("Device-only ArrayFire exception handlers report the device error",
          "[arrayfire][fallback][taxonomy][source_scan]") {
    // LSTM / GRU / RNN, the linear algebra API, the data transforms, the statistical tests (TOFIX129 D3), clustering and dimensionality reduction run only on ArrayFire
    // (TOFIX140): there is no native CPU path to fall back to, so every
    // ArrayFire handler in these sources reports the error instead.
    const fs::path repo_root = FindRepoRoot();
    for (const char* relative_path :
         {"cyxwiz-backend/src/algorithms/layers/lstm.cpp",
          "cyxwiz-backend/src/algorithms/layers/lstm_backward.cpp",
          "cyxwiz-backend/src/algorithms/layers/lstm_initialization.cpp",
          "cyxwiz-backend/src/algorithms/layers/gru.cpp",
          "cyxwiz-backend/src/algorithms/layers/gru_backward.cpp",
          "cyxwiz-backend/src/algorithms/layers/rnn.cpp",
          "cyxwiz-backend/src/algorithms/layers/layer_recurrent_utils.cpp",
          "cyxwiz-backend/src/algorithms/linear_algebra.cpp",
          "cyxwiz-backend/src/algorithms/linear_algebra_tensor.cpp",
          "cyxwiz-backend/src/algorithms/data_transform.cpp",
          "cyxwiz-backend/src/algorithms/statistical_tests.cpp",
          "cyxwiz-backend/src/algorithms/clustering_kmeans.cpp",
          "cyxwiz-backend/src/algorithms/clustering_dbscan.cpp",
          "cyxwiz-backend/src/algorithms/clustering_hierarchical.cpp",
          "cyxwiz-backend/src/algorithms/clustering_gmm.cpp",
          "cyxwiz-backend/src/algorithms/clustering_evaluation.cpp",
          "cyxwiz-backend/src/algorithms/dimensionality_reduction.cpp"}) {
        std::ifstream in(repo_root / relative_path);
        REQUIRE(in.is_open());
        std::vector<std::string> lines;
        for (std::string line; std::getline(in, line);) lines.push_back(line);
        size_t handlers = 0;
        for (size_t i = 0; i < lines.size(); ++i) {
            INFO(relative_path << ":" << (i + 1));
            if (lines[i].find("catch (const af::exception") == std::string::npos) continue;
            ++handlers;
            bool reports = false;
            for (size_t j = i; j < std::min(lines.size(), i + 4); ++j) {
                reports = reports ||
                          lines[j].find("failed on the ArrayFire device") != std::string::npos ||
                          lines[j].find("DeviceError(") != std::string::npos;
            }
            CHECK(reports);
        }
        INFO(relative_path << " must keep its ArrayFire handlers");
        CHECK(handlers > 0);
    }
}

TEST_CASE("Backend fallback reason strings have exactly one defining header",
          "[arrayfire][fallback][taxonomy][source_scan]") {
    const fs::path repo_root = FindRepoRoot();
    const std::string authority =
        "cyxwiz-backend/include/cyxwiz/backend_fallback_reason.h";

    const std::vector<fs::path> scan_roots = {
        repo_root / "cyxwiz-backend" / "src",
        repo_root / "cyxwiz-backend" / "include",
        repo_root / "cyxwiz-engine" / "src",
    };

    std::vector<std::string> needles;
    for (const auto reason : AllReasons()) {
        needles.push_back(
            "\"" + std::string(cyxwiz::BackendFallbackReasonName(reason)) +
            "\"");
    }

    std::vector<TaxonomyHit> unexpected_hits;
    for (const auto& root : scan_roots) {
        REQUIRE(fs::exists(root));
        for (const auto& entry : fs::recursive_directory_iterator(root)) {
            if (!entry.is_regular_file() || !IsSourceFile(entry.path())) {
                continue;
            }
            const std::string relative_path =
                fs::relative(entry.path(), repo_root).generic_string();
            if (relative_path == authority) {
                continue;
            }
            std::ifstream in(entry.path());
            REQUIRE(in.is_open());
            std::string line;
            size_t line_number = 0;
            while (std::getline(in, line)) {
                ++line_number;
                for (const auto& needle : needles) {
                    if (line.find(needle) != std::string::npos &&
                        !IsAllowedTaxonomyHit(relative_path, line)) {
                        unexpected_hits.push_back(TaxonomyHit{
                            relative_path, line_number, needle, line});
                    }
                }
            }
        }
    }

    INFO("Reason-code string literals outside the authority header "
         "(derive them via BackendFallbackReasonName instead):" +
         FormatHits(unexpected_hits));
    REQUIRE(unexpected_hits.empty());
}
