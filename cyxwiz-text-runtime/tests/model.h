#pragma once

// A runtime of a module file with the few steps every test needs.

#include "cases.h"
#include "module_file.h"
#include "plan.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct Said {
    int status = -1;
    std::string words;
};

// The words a function wrote, in a buffer larger than any of them.
inline constexpr uint64_t kWords = 4096;

using Weights = std::map<std::string, std::vector<float>>;

cyxwiz_text_runtime_options Options(uint64_t positions, uint64_t longest_part = 0, uint32_t threads = 2);

// The weights a plan names, filled by the rule. A weight without a fill of its own takes `usual`.
Weights FillWeights(const cyxwiz::text_runtime::Plan& plan, uint64_t seed, const std::map<std::string, Fill>& fills, const Fill& usual = {});

// Owns a runtime. The module file must outlive it.
class Model {
public:
    explicit Model(const ModuleFile& file) : file_(file) {}
    ~Model() { file_.destroy(runtime_); }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    Said Create(const std::string& plan, const cyxwiz_text_runtime_options& options);
    Said Give(const std::string& name, const std::vector<uint64_t>& shape, const std::vector<float>& numbers);
    Said GiveAll(const cyxwiz::text_runtime::Plan& plan, const Weights& weights);
    Said Ready();
    // Create, every weight, ready: checked.
    bool Start(const std::string& plan, const Weights& weights, const cyxwiz_text_runtime_options& options);

    Said Next(const std::vector<int64_t>& tokens, uint64_t at, std::vector<float>& scores, cyxwiz_text_runtime_cancel cancel = nullptr,
              void* user = nullptr);
    uint64_t Held() const { return file_.held(runtime_); }
    void Clear() { file_.clear(runtime_); }
    cyxwiz_text_runtime_facts Facts() const;
    cyxwiz_text_runtime* Raw() const { return runtime_; }

private:
    const ModuleFile& file_;
    cyxwiz_text_runtime* runtime_ = nullptr;
};
