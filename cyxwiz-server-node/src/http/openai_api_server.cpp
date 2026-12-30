// openai_api_server.cpp - HTTP API through which the owner's programs ask the served models
#include "openai_api_server.h"
#include "../core/grpc_listen.h"
#include "../deployment_manager.h"
#include "../model_tensors.h"
#include "inference/local_http.h"

#include <cyxwiz/tensor.h>
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <chrono>
#include <ctime>
#include <stdexcept>
#include <vector>

namespace cyxwiz::servernode {

namespace {

using json = nlohmann::json;
using local_http::FloatJson;

// A request that is answered with an error
struct Problem {
    int status;
    const char* code;
    std::string message;
};

template <class Json>
void Give(httplib::Response& res, const Json& body) {
    // PowerShell reads what does not say its letters as Latin-1
    res.set_content(body.dump(-1, ' ', false, Json::error_handler_t::replace), "application/json; charset=utf-8");
}

void Refuse(httplib::Response& res, const Problem& problem) {
    res.status = problem.status;
    Give(res, json{{"error",
                    {{"message", problem.message},
                     {"type", problem.status < 500 ? "invalid_request_error" : "server_error"},
                     {"code", problem.code}}}});
}

[[noreturn]] void WrongRequest(std::string message) { throw Problem{400, "invalid_request", std::move(message)}; }

json Body(const httplib::Request& req) {
    auto body = json::parse(req.body, nullptr, false);
    if (!body.is_object()) WrongRequest("The request is not a JSON object.");
    return body;
}

std::string Text(const json& body, const char* key) {
    const auto found = body.find(key);
    if (found == body.end()) return {};
    if (!found->is_string()) WrongRequest(std::string("\"") + key + "\" is not a text.");
    return found->get<std::string>();
}

double Number(const json& body, const char* key, double usual) {
    const auto found = body.find(key);
    if (found == body.end() || found->is_null()) return usual;
    if (!found->is_number()) WrongRequest(std::string("\"") + key + "\" is not a number.");
    return found->get<double>();
}

// Its id or its name
std::string ModelAsked(const json& body) {
    auto model = Text(body, "model");
    if (model.empty()) model = Text(body, "deployment_id");
    if (model.empty()) WrongRequest("Say which model is asked: \"model\", with its name or its id.");
    return model;
}

ModelAnswer Ask(DeploymentManager& models, const httplib::Request& req, const std::string& model, Tensors inputs) {
    auto answer = models.Run(model, std::move(inputs), req.is_connection_closed);
    switch (answer.kind) {
        case ModelAnswer::Kind::Given: return answer;
        case ModelAnswer::Kind::NoSuchModel: throw Problem{404, "model_not_found", answer.problem};
        case ModelAnswer::Kind::NotReady: throw Problem{503, "model_not_ready", answer.problem};
        case ModelAnswer::Kind::WrongRequest: throw Problem{400, "invalid_input", answer.problem};
        case ModelAnswer::Kind::Failed: break;
    }
    throw Problem{500, "inference_error", answer.problem};
}

// ---- numbers -------------------------------------------------------------

constexpr size_t kMostDimensions = 8;
constexpr size_t kLargestRequest = 256u * 1024 * 1024;

void Append(const json& level, const std::vector<size_t>& shape, size_t depth, std::vector<float>& values) {
    if (depth == shape.size()) {
        if (!level.is_number()) WrongRequest("\"input\" holds something that is not a number.");
        values.push_back(level.get<float>());
        return;
    }
    if (!level.is_array() || level.size() != shape[depth]) WrongRequest("The rows of \"input\" are not all of one size.");
    for (const auto& next : level) Append(next, shape, depth + 1, values);
}

// Numbers nested as the model takes them, or in one row with their shape beside them
cyxwiz::Tensor NumbersOf(const json& input, const json& given_shape) {
    std::vector<size_t> shape;
    for (const json* level = &input; level->is_array(); level = &level->front()) {
        if (level->empty()) WrongRequest("\"input\" has an empty row.");
        if (shape.size() == kMostDimensions) WrongRequest("\"input\" has more than 8 dimensions.");
        shape.push_back(level->size());
    }
    if (shape.empty()) WrongRequest("\"input\" is not an array of numbers.");
    std::vector<float> values;
    Append(input, shape, 0, values);
    if (!given_shape.is_null()) {
        shape.clear();
        size_t left = values.size();
        if (!given_shape.is_array() || given_shape.empty() || given_shape.size() > kMostDimensions) {
            WrongRequest("\"shape\" is not an array of up to 8 sizes.");
        }
        for (const auto& size : given_shape) {
            const auto wanted = size.is_number_unsigned() ? size.get<uint64_t>() : 0;
            if (wanted == 0 || left % wanted != 0) WrongRequest("\"shape\" does not fit the numbers of \"input\".");
            shape.push_back(static_cast<size_t>(wanted));
            left /= static_cast<size_t>(wanted);
        }
        if (left != 1) WrongRequest("\"shape\" does not fit the numbers of \"input\".");
    }
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

// The first of its outputs, as the model lists them. One that was given tokens has another than for a text.
const cyxwiz::Tensor& FirstOutput(const ModelAnswer& answer) {
    const auto listed = answer.outputs.find(answer.first_output);
    return listed != answer.outputs.end() ? listed->second : answer.outputs.begin()->second;
}

// Not a copy, as value() gives: that of lists in lists without end needs more stack than there is
const json& Part(const json& object, const char* key) {
    static const json none;
    const auto found = object.find(key);
    return found != object.end() ? *found : none;
}

Tensors InputsOf(const json& body) {
    static const json none;
    Tensors inputs;
    if (const auto several = body.find("inputs"); several != body.end()) {
        if (!several->is_object() || several->empty()) WrongRequest("\"inputs\" is not an object with the inputs by name.");
        for (const auto& [name, input] : several->items()) {
            const bool with_shape = input.is_object();
            inputs.emplace(name, NumbersOf(with_shape ? Part(input, "values") : input,
                                           with_shape ? Part(input, "shape") : none));
        }
    } else if (const auto one = body.find("input"); one != body.end()) {
        inputs.emplace("input", NumbersOf(*one, Part(body, "shape")));
    } else {
        WrongRequest("The request has no \"input\".");
    }
    return inputs;
}

// ---- text ----------------------------------------------------------------

cyxwiz::Tensor TextTensor(const std::string& text) {
    if (text.empty()) WrongRequest("The text is empty.");
    return cyxwiz::Tensor({text.size()}, text.data(), cyxwiz::DataType::UInt8);
}

struct Completion {
    ModelAnswer answer;
    std::string text;
    json usage;
    const char* finish_reason = "stop";
};

Completion Complete(DeploymentManager& models, const httplib::Request& req, const json& body, const std::string& prompt) {
    if (const auto stream = body.find("stream"); stream != body.end() && *stream == true) {
        WrongRequest("The node answers in one piece: leave out \"stream\".");
    }
    Tensors inputs;
    inputs.emplace("prompt", TextTensor(prompt));
    for (const char* setting : {"max_tokens", "temperature"}) {
        const auto value = static_cast<float>(Number(body, setting, -1));
        if (value >= 0) inputs.emplace(setting, cyxwiz::Tensor({1}, &value, cyxwiz::DataType::Float32));
    }
    Completion made;
    made.answer = Ask(models, req, ModelAsked(body), std::move(inputs));
    const auto text = made.answer.outputs.find("completion");
    if (text == made.answer.outputs.end()) throw Problem{400, "invalid_input", "This model does not write text."};
    made.text.assign(static_cast<const char*>(text->second.ReadData()), text->second.NumElements());
    const auto* tokens = made.answer.outputs.at("tokens").ReadData<int32_t>();
    made.usage = {{"prompt_tokens", tokens[0]}, {"completion_tokens", tokens[1]}, {"total_tokens", tokens[0] + tokens[1]}};
    if (tokens[2]) made.finish_reason = "length";
    return made;
}

// In the ChatML form
std::string PromptOf(const json& body) {
    const auto messages = body.find("messages");
    if (messages == body.end() || !messages->is_array() || messages->empty()) WrongRequest("The request has no \"messages\".");
    std::string prompt;
    for (const auto& message : *messages) {
        if (!message.is_object()) WrongRequest("A message is not a JSON object.");
        const auto role = Text(message, "role");
        if (role != "system" && role != "user" && role != "assistant") {
            WrongRequest("The role of a message is \"system\", \"user\" or \"assistant\".");
        }
        prompt += "<|im_start|>" + role + "\n" + Text(message, "content") + "<|im_end|>\n";
    }
    return prompt + "<|im_start|>assistant\n";
}

// ---- the list ------------------------------------------------------------

json Specs(const std::vector<TensorSpec>& specs) {
    auto list = json::array();
    for (const auto& spec : specs) list.push_back({{"name", spec.name}, {"shape", spec.shape}, {"dtype", spec.dtype}});
    return list;
}

json Details(const ServedModelInfo& info) {
    json details = {{"id", info.model.id},
                    {"name", info.model.name},
                    {"format", info.model.format},
                    {"status", info.state == ModelState::Answers   ? "answers"
                               : info.state == ModelState::Loading ? "loading"
                                                                   : "failed"},
                    {"requests", info.requests}};
    if (!info.problem.empty()) details["problem"] = info.problem;
    if (info.state != ModelState::Answers) return details;
    details["runs_on"] = info.runs_on;
    details["memory_bytes"] = info.memory;
    details["since"] = info.since;
    details["input_specs"] = Specs(info.inputs);
    details["output_specs"] = Specs(info.outputs);
    if (info.rows_at_once > 0) details["rows_at_once"] = info.rows_at_once;
    if (info.requests > 0) {
        details["last_request"] = info.last_request;
        details["average_ms"] = info.mean_ms;
    }
    return details;
}

}  // namespace

OpenAIAPIServer::OpenAIAPIServer(std::string address, int port, DeploymentManager& models)
    : address_(std::move(address)), port_(port), models_(models) {}

OpenAIAPIServer::~OpenAIAPIServer() { Stop(); }

bool OpenAIAPIServer::Start() {
    if (!listeners_.empty()) return true;
    const bool both = address_ == "127.0.0.1" || address_ == "localhost";
    if (!Listen(both ? "127.0.0.1" : address_) || (both && local_http::HasIPv6() && !Listen("::1"))) {
        spdlog::error("The HTTP API cannot listen on {}:{}. Does another program use the port?", address_, port_);
        Stop();
        return false;
    }
    spdlog::info("The HTTP API listens on {}:{}", address_, port_);
    return true;
}

bool OpenAIAPIServer::Listen(const std::string& address) {
    auto server = std::make_unique<httplib::Server>();
    server->set_payload_max_length(kLargestRequest);
    local_http::OwnThePort(*server);
    RegisterRoutes(*server);
    const int port = port_ == 0 ? server->bind_to_any_port(address) : server->bind_to_port(address, port_) ? port_ : -1;
    if (port < 0) return false;
    port_ = port;
    auto* listens = server.get();
    listeners_.push_back({std::move(server), std::thread([listens] { listens->listen_after_bind(); })});
    listens->wait_until_ready();
    return true;
}

void OpenAIAPIServer::Stop() {
    for (auto& listener : listeners_) {
        listener.server->stop();
        listener.thread.join();
    }
    listeners_.clear();
}

void OpenAIAPIServer::RegisterRoutes(httplib::Server& server) {
    // Asked once a request is read: one that is turned away unread gets no answer on Windows
    server.set_pre_request_handler([only_this_machine = core::OnlyThisMachine(address_)](const auto& req, auto& res) {
        if (!local_http::FromAWebsite(req, only_this_machine)) return httplib::Server::HandlerResponse::Unhandled;
        Refuse(res, Problem{403, "not_a_program", "The node answers programs, not websites."});
        return httplib::Server::HandlerResponse::Handled;
    });
    server.set_exception_handler([](const auto&, auto& res, std::exception_ptr thrown) {
        try {
            std::rethrow_exception(thrown);
        } catch (const Problem& problem) {
            Refuse(res, problem);
        } catch (const std::exception& e) {
            Refuse(res, Problem{500, "inference_error", e.what()});
        }
    });

    server.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        Give(res, json{{"status", "healthy"}, {"server_type", "cyxwiz-server-node"}, {"active_deployments", models_.Answering()}});
    });

    server.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
        auto data = json::array();
        for (const auto& info : models_.List()) {
            if (info.state != ModelState::Answers) continue;
            data.push_back({{"id", info.model.id}, {"object", "model"}, {"created", info.since}, {"owned_by", "cyxwiz"},
                            {"name", info.model.name}});
        }
        Give(res, json{{"object", "list"}, {"data", std::move(data)}});
    });

    server.Get("/v1/deployments", [this](const httplib::Request&, httplib::Response& res) {
        auto list = json::array();
        for (const auto& info : models_.List()) list.push_back(Details(info));
        Give(res, json{{"count", list.size()}, {"deployments", list}});
    });

    server.Get("/v1/deployments/:id", [this](const httplib::Request& req, httplib::Response& res) {
        const auto& id = req.path_params.at("id");
        for (const auto& info : models_.List()) {
            if (info.model.id == id || info.model.name == id) return Give(res, Details(info));
        }
        throw Problem{404, "model_not_found", "No model \"" + id + "\" is served here."};
    });

    server.Post("/v1/predict", [this](const httplib::Request& req, httplib::Response& res) {
        const auto start = std::chrono::steady_clock::now();
        const auto body = Body(req);
        const auto model = ModelAsked(body);
        const auto answer = Ask(models_, req, model, InputsOf(body));
        const auto& output = FirstOutput(answer);
        Give(res, FloatJson{{"deployment_id", answer.id},
                            {"model", answer.name},
                            {"latency_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()},
                            {"output", AsFloats(output)},
                            {"shape", output.Shape()}});
    });

    server.Post("/v1/completions", [this](const httplib::Request& req, httplib::Response& res) {
        const auto body = Body(req);
        const auto made = Complete(models_, req, body, Text(body, "prompt"));
        Give(res, json{{"id", "cmpl-" + made.answer.id.substr(4)},
                       {"object", "text_completion"},
                       {"created", std::time(nullptr)},
                       {"model", made.answer.name},
                       {"choices", json::array({{{"text", made.text},
                                                 {"index", 0},
                                                 {"logprobs", nullptr},
                                                 {"finish_reason", made.finish_reason}}})},
                       {"usage", made.usage}});
    });

    server.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        const auto body = Body(req);
        const auto made = Complete(models_, req, body, PromptOf(body));
        Give(res, json{{"id", "chatcmpl-" + made.answer.id.substr(4)},
                       {"object", "chat.completion"},
                       {"created", std::time(nullptr)},
                       {"model", made.answer.name},
                       {"choices", json::array({{{"index", 0},
                                                 {"message", {{"role", "assistant"}, {"content", made.text}}},
                                                 {"finish_reason", made.finish_reason}}})},
                       {"usage", made.usage}});
    });

    server.Post("/v1/embeddings", [this](const httplib::Request& req, httplib::Response& res) {
        const auto body = Body(req);
        const auto model = ModelAsked(body);
        const auto& input = Part(body, "input");
        const auto one = input.is_string() ? json::array({input}) : json();
        const auto& texts = input.is_string() ? one : input;
        if (!texts.is_array() || texts.empty()) WrongRequest("\"input\" is not a text, nor an array of texts.");
        auto data = FloatJson::array();
        std::string name;
        for (const auto& text : texts) {
            if (!text.is_string()) WrongRequest("\"input\" is not a text, nor an array of texts.");
            Tensors inputs;
            inputs.emplace("text", TextTensor(text.get<std::string>()));
            const auto answer = Ask(models_, req, model, std::move(inputs));
            const auto vector = answer.outputs.find("embedding");
            if (vector == answer.outputs.end()) throw Problem{400, "invalid_input", "This model makes no embeddings."};
            data.push_back({{"object", "embedding"}, {"index", data.size()}, {"embedding", AsFloats(vector->second)}});
            name = answer.name;
        }
        Give(res, FloatJson{{"object", "list"}, {"data", std::move(data)}, {"model", name}});
    });
}

} // namespace cyxwiz::servernode
