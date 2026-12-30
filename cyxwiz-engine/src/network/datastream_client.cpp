#include "datastream_client.h"
#include "common/server_address.h"
#include "../core/one_line_text.h"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <ctime>
#include <chrono>
#include <unordered_set>
#include <utility>

namespace network {
namespace {

using cyxwiz::OneLineText;
// Avoid touching the owner's thread handle from an early or concurrent callback.
thread_local DataStreamClient* batch_worker = nullptr;

CloudProblem ProblemOf(grpc::StatusCode code) {
    switch (code) {
        case grpc::StatusCode::OK: return CloudProblem::None;
        case grpc::StatusCode::UNAUTHENTICATED: return CloudProblem::SignIn;
        case grpc::StatusCode::UNIMPLEMENTED: return CloudProblem::Unsupported;
        case grpc::StatusCode::UNAVAILABLE:
        case grpc::StatusCode::DEADLINE_EXCEEDED:
        case grpc::StatusCode::CANCELLED: return CloudProblem::Unreachable;
        case grpc::StatusCode::INVALID_ARGUMENT:
        case grpc::StatusCode::NOT_FOUND:
        case grpc::StatusCode::ALREADY_EXISTS:
        case grpc::StatusCode::PERMISSION_DENIED:
        case grpc::StatusCode::RESOURCE_EXHAUSTED:
        case grpc::StatusCode::FAILED_PRECONDITION: return CloudProblem::Refused;
        default: return CloudProblem::Other;
    }
}
}  // namespace

void CallCanceller::Cancel() {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_ = true;
    for (grpc::ClientContext* call : running_) call->TryCancel();
}

// Helper: format bytes as human-readable
static std::string FormatBytes(int64_t bytes) {
    const char* units[] = {"B", "KB", "MB", "GB", "TB"};
    int unit = 0;
    double size = static_cast<double>(bytes);
    while (size >= 1024.0 && unit < 4) {
        size /= 1024.0;
        unit++;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1) << size << " " << units[unit];
    return oss.str();
}

// Helper: format timestamp
static std::string FormatTimestamp(int64_t timestamp) {
    if (timestamp == 0) return "Unknown";
    std::time_t time = static_cast<std::time_t>(timestamp);
    std::tm* tm = std::localtime(&time);
    if (!tm) return "Invalid";
    std::ostringstream oss;
    oss << std::put_time(tm, "%Y-%m-%d %H:%M");
    return oss.str();
}

std::string CloudDatasetInfo::GetSizeString() const {
    return FormatBytes(total_size_bytes);
}

std::string CloudDatasetInfo::GetTrustLevelString() const {
    switch (trust_level) {
        case TrustLevel::Self: return "Self";
        case TrustLevel::Signed: return "Signed";
        case TrustLevel::Verified: return "Verified";
        case TrustLevel::Attested: return "Attested";
        case TrustLevel::Untrusted: return "Untrusted";
        default: return "Unknown";
    }
}

std::string CloudDatasetInfo::GetCreatedAtString() const {
    return FormatTimestamp(created_at);
}

DataStreamClient::DataStreamClient() = default;

DataStreamClient::~DataStreamClient() {
    Disconnect();
}

bool DataStreamClient::Connect(const std::string& gateway_address) {
    if (batch_worker == this) return false;
    if (connected_ && gateway_address_ == gateway_address) {
        return true;
    }

    Disconnect();

    try {
        grpc::ChannelArguments args;
        args.SetMaxReceiveMessageSize(100 * 1024 * 1024);  // 100 MB for large batches
        args.SetMaxSendMessageSize(100 * 1024 * 1024);

        channel_ = cyxwiz::protocol::CreateServerChannel(gateway_address, args);

        if (!channel_) {
            SetLastError("Failed to create channel");
            return false;
        }

        std::shared_ptr<Stub> stub = cyxcloud::datastream::DataStreamService::NewStub(channel_);
        if (!stub) {
            SetLastError("Failed to create stub");
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stub_ = std::move(stub);
        }

        gateway_address_ = gateway_address;
        connected_ = true;
        return true;
    } catch (const std::exception& e) {
        SetLastError(std::string("Connection error: ") + e.what());
        return false;
    }
}

void DataStreamClient::Disconnect() {
    StopStreaming();
    if (batch_worker == this) return;
    connected_ = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stub_.reset();
    }
    channel_.reset();
    gateway_address_.clear();
}

void DataStreamClient::AddAuthMetadata(grpc::ClientContext& context) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!auth_token_.empty()) {
        context.AddMetadata("authorization", "Bearer " + auth_token_);
    }
}

void DataStreamClient::SetLastError(std::string text) {
    std::lock_guard<std::mutex> lock(mutex_);
    last_error_ = OneLineText(text);
}

template <typename Request, typename Response>
CloudResult DataStreamClient::Call(const char* name, Limit limit,
                                   grpc::Status (Stub::*method)(grpc::ClientContext*, const Request&, Response*),
                                   const Request& request, Response& response, CallCanceller* canceller) {
    std::shared_ptr<Stub> stub;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stub = stub_;
    }
    if (!connected_ || !stub) {
        SetLastError("Not connected");
        return {CloudProblem::Unreachable, "Not connected"};
    }

    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(limit.seconds));
    AddAuthMetadata(context);
    if (canceller) {
        std::lock_guard<std::mutex> lock(canceller->mutex_);
        if (canceller->cancelled_) return {CloudProblem::Unreachable, "Cancelled"};
        canceller->running_.insert(&context);
    }
    const grpc::Status status = (stub.get()->*method)(&context, request, &response);
    if (canceller) {
        std::lock_guard<std::mutex> lock(canceller->mutex_);
        canceller->running_.erase(&context);
    }
    if (status.ok()) return {};
    SetLastError(std::string(name) + " failed: " + status.error_message());
    // Out of time, or the connection was lost: the change may have arrived.
    const CloudProblem problem = ProblemOf(status.error_code());
    const bool unsure = limit.change && problem == CloudProblem::Unreachable;
    return {unsure ? CloudProblem::MayBeDone : problem, OneLineText(status.error_message())};
}

TrustLevel DataStreamClient::ConvertTrustLevel(cyxcloud::datastream::TrustLevel proto) {
    switch (proto) {
        case cyxcloud::datastream::TRUST_SELF: return TrustLevel::Self;
        case cyxcloud::datastream::TRUST_SIGNED: return TrustLevel::Signed;
        case cyxcloud::datastream::TRUST_VERIFIED: return TrustLevel::Verified;
        case cyxcloud::datastream::TRUST_ATTESTED: return TrustLevel::Attested;
        case cyxcloud::datastream::TRUST_UNTRUSTED: return TrustLevel::Untrusted;
        default: return TrustLevel::Untrusted;
    }
}

// What people typed goes to the screen, the log and the project: these
// conversions make one line of it, whatever the server let through. An id
// stays as it came: it is sent back to the server.

CloudDatasetInfo DataStreamClient::ConvertDatasetInfo(const cyxcloud::datastream::DatasetInfo& proto) {
    CloudDatasetInfo info;
    info.id = proto.id();
    info.name = OneLineText(proto.name());
    info.owner_id = proto.owner_id();
    info.description = OneLineText(proto.description());
    info.total_size_bytes = proto.total_size_bytes();
    info.file_count = proto.file_count();
    info.trust_level = ConvertTrustLevel(proto.trust_level());
    info.version = proto.version();
    info.created_at = proto.created_at();
    info.updated_at = proto.updated_at();
    info.schema_json = proto.schema_json();
    info.visibility = proto.visibility();
    info.license = OneLineText(proto.license());
    info.undo_until = proto.undo_until();
    info.published_by = OneLineText(proto.published_by());
    info.share_count = proto.share_count();
    info.owned = proto.owned();
    info.source_path = OneLineText(proto.source_path());

    if (!proto.content_hash().empty()) {
        info.content_hash.assign(proto.content_hash().begin(), proto.content_hash().end());
    }

    return info;
}

CloudFileInfo DataStreamClient::ConvertFileInfo(const cyxcloud::datastream::DatasetFileInfo& proto) {
    CloudFileInfo info;
    info.id = proto.id();
    info.path = OneLineText(proto.path_in_dataset());
    info.size_bytes = proto.size_bytes();
    info.file_index = proto.file_index();

    if (!proto.content_hash().empty()) {
        info.content_hash.assign(proto.content_hash().begin(), proto.content_hash().end());
    }

    return info;
}

PublicDatasetInfo DataStreamClient::ConvertPublicDatasetInfo(const cyxcloud::datastream::PublicDatasetInfo& proto) {
    PublicDatasetInfo info;
    info.id = proto.id();
    info.name = OneLineText(proto.name());
    info.version = OneLineText(proto.version());
    info.official_url = OneLineText(proto.official_url());
    info.paper_url = OneLineText(proto.paper_url());
    info.license = OneLineText(proto.license());
    info.cached = proto.cached();
    info.cached_dataset_id = proto.cached_dataset_id();
    info.description = OneLineText(proto.description());
    info.total_size_bytes = proto.total_size_bytes();
    info.file_count = proto.file_count();
    info.published_by = OneLineText(proto.published_by());

    for (const auto& v : proto.verified_by()) {
        info.verified_by.push_back(OneLineText(v));
    }

    return info;
}

// ============================================================================
// Dataset Browsing
// ============================================================================

CloudResult DataStreamClient::ListDatasets(AccountDatasets& out, CallCanceller* canceller) {
    out = {};
    std::unordered_set<std::string> seen;  // a list that changes between two pages repeats a dataset
    int total = 0;
    for (int offset = 0; offset == 0 || (offset < total && out.datasets.size() < AccountDatasets::kMost);) {
        cyxcloud::datastream::ListDatasetsRequest request;
        request.set_limit(0);  // all that are left; an older gateway answers 100 of them
        request.set_offset(offset);
        request.set_include_shared(true);
        request.set_max_trust_level(static_cast<int32_t>(TrustLevel::Untrusted));  // every level

        cyxcloud::datastream::ListDatasetsResponse response;
        const CloudResult result = Call("ListDatasets", kList, &Stub::ListDatasets, request, response, canceller);
        if (!result) return result;
        total = response.total_count();
        out.storage = {response.storage_used_bytes(), response.storage_limit_bytes()};
        if (response.datasets().empty()) break;
        offset += response.datasets_size();
        for (const auto& dataset : response.datasets())
            if (seen.insert(dataset.id()).second) out.datasets.push_back(ConvertDatasetInfo(dataset));
    }
    if (const CloudResult result = FindOwned(out.datasets, canceller); !result) return result;
    if (out.datasets.size() > AccountDatasets::kMost) {
        OwnFirst(out.datasets);
        out.datasets.resize(AccountDatasets::kMost);
    }
    const size_t listed = out.datasets.size();
    if (listed == AccountDatasets::kMost && static_cast<size_t>(total) > listed)
        out.left_out = static_cast<size_t>(total) - listed;
    return {};
}

CloudResult DataStreamClient::FindOwned(std::span<CloudDatasetInfo> datasets, CallCanceller* canceller) {
    if (datasets.empty() || !datasets.front().visibility.empty()) return {};
    // An older gateway names every dataset's owner: one dataset of the
    // caller's own tells which name is theirs.
    cyxcloud::datastream::ListDatasetsRequest request;
    request.set_limit(1);
    request.set_include_shared(false);
    request.set_max_trust_level(static_cast<int32_t>(TrustLevel::Untrusted));
    cyxcloud::datastream::ListDatasetsResponse own;
    const CloudResult result = Call("ListDatasets", kList, &Stub::ListDatasets, request, own, canceller);
    for (auto& dataset : datasets)
        dataset.owned = own.datasets_size() > 0 && dataset.owner_id == own.datasets(0).owner_id();
    return result;
}

CloudResult DataStreamClient::GetDatasetInfo(const std::string& dataset_id,
                                             CloudDatasetInfo& out_info,
                                             std::vector<CloudFileInfo>& out_files,
                                             CallCanceller* canceller) {
    cyxcloud::datastream::GetDatasetInfoRequest request;
    request.set_dataset_id(dataset_id);

    cyxcloud::datastream::DatasetInfoResponse response;
    const CloudResult result = Call("GetDatasetInfo", kList, &Stub::GetDatasetInfo, request, response, canceller);
    if (!result) return result;

    out_info = ConvertDatasetInfo(response.dataset());

    out_files.clear();
    out_files.reserve(response.files_size());
    for (const auto& f : response.files()) {
        out_files.push_back(ConvertFileInfo(f));
    }
    return FindOwned({&out_info, 1}, canceller);
}

CloudResult DataStreamClient::ListPublicDatasets(std::vector<PublicDatasetInfo>& out_datasets,
                                                 const std::string& name_filter,
                                                 CallCanceller* canceller) {
    cyxcloud::datastream::ListPublicDatasetsRequest request;
    request.set_name_filter(name_filter);

    cyxcloud::datastream::ListPublicDatasetsResponse response;
    const CloudResult result =
        Call("ListPublicDatasets", kList, &Stub::ListPublicDatasets, request, response, canceller);
    if (!result) return result;

    out_datasets.clear();
    out_datasets.reserve(response.datasets_size());

    for (const auto& ds : response.datasets()) {
        out_datasets.push_back(ConvertPublicDatasetInfo(ds));
    }
    return result;
}

// ============================================================================
// Dataset Management
// ============================================================================

bool DataStreamClient::CreateDataset(const std::string& name,
                                      const std::string& description,
                                      const std::vector<std::string>& file_ids,
                                      const std::string& schema_json,
                                      CloudDatasetInfo& out_dataset) {
    if (!connected_ || !stub_) {
        SetLastError("Not connected");
        return false;
    }

    grpc::ClientContext context;
    AddAuthMetadata(context);

    cyxcloud::datastream::CreateDatasetRequest request;
    request.set_name(name);
    request.set_description(description);
    for (const auto& id : file_ids) {
        request.add_file_ids(id);
    }
    request.set_schema_json(schema_json);

    cyxcloud::datastream::CreateDatasetResponse response;
    grpc::Status status = stub_->CreateDataset(&context, request, &response);

    if (!status.ok()) {
        SetLastError("CreateDataset failed: " + status.error_message());
        return false;
    }

    out_dataset = ConvertDatasetInfo(response.dataset());
    return true;
}

CloudResult DataStreamClient::DeleteDataset(const std::string& dataset_id, bool& out_still_public,
                                            CallCanceller* canceller) {
    cyxcloud::datastream::DeleteDatasetRequest request;
    request.set_dataset_id(dataset_id);

    cyxcloud::datastream::DeleteDatasetResponse response;
    const CloudResult result = Call("DeleteDataset", kDelete, &Stub::DeleteDataset, request, response, canceller);
    if (!result) return result;
    if (!response.success()) {
        SetLastError(response.error());
        return {CloudProblem::Refused, OneLineText(response.error())};
    }
    out_still_public = response.still_public();
    return result;
}

CloudResult DataStreamClient::PublishDataset(const std::string& dataset_id, const std::string& description,
                                             const std::string& license, bool rights_confirmed,
                                             CloudDatasetInfo& out_dataset, CallCanceller* canceller) {
    cyxcloud::datastream::SetDatasetVisibilityRequest request;
    request.set_dataset_id(dataset_id);
    request.set_make_public(true);
    request.set_description(description);
    request.set_license(license);
    request.set_rights_confirmed(rights_confirmed);

    cyxcloud::datastream::SetDatasetVisibilityResponse response;
    const CloudResult result =
        Call("SetDatasetVisibility", kChange, &Stub::SetDatasetVisibility, request, response, canceller);
    if (result) out_dataset = ConvertDatasetInfo(response.dataset());
    return result;
}

CloudResult DataStreamClient::UnpublishDataset(const std::string& dataset_id, CloudDatasetInfo& out_dataset,
                                               CallCanceller* canceller) {
    cyxcloud::datastream::SetDatasetVisibilityRequest request;
    request.set_dataset_id(dataset_id);
    request.set_make_public(false);

    cyxcloud::datastream::SetDatasetVisibilityResponse response;
    const CloudResult result =
        Call("SetDatasetVisibility", kChange, &Stub::SetDatasetVisibility, request, response, canceller);
    if (result) out_dataset = ConvertDatasetInfo(response.dataset());
    return result;
}

CloudResult DataStreamClient::ShareDataset(const std::string& dataset_id, const std::string& share_with_user_id,
                                           const std::vector<std::string>& permissions, const std::string& label,
                                           CallCanceller* canceller) {
    cyxcloud::datastream::ShareDatasetRequest request;
    request.set_dataset_id(dataset_id);
    request.set_share_with_user_id(share_with_user_id);
    for (const auto& p : permissions) {
        request.add_permissions(p);
    }
    request.set_label(label);

    cyxcloud::datastream::ShareDatasetResponse response;
    const CloudResult result = Call("ShareDataset", kChange, &Stub::ShareDataset, request, response, canceller);
    if (result && !response.success()) return {CloudProblem::Refused, {}};
    return result;
}

CloudResult DataStreamClient::ListDatasetShares(const std::string& dataset_id, std::vector<DatasetShare>& out_shares,
                                                CallCanceller* canceller) {
    cyxcloud::datastream::ListDatasetSharesRequest request;
    request.set_dataset_id(dataset_id);

    cyxcloud::datastream::ListDatasetSharesResponse response;
    const CloudResult result =
        Call("ListDatasetShares", kList, &Stub::ListDatasetShares, request, response, canceller);
    if (!result) return result;

    out_shares.clear();
    out_shares.reserve(response.shares_size());
    for (const auto& s : response.shares()) {
        out_shares.push_back({s.share_id(), OneLineText(s.label()), {s.permissions().begin(), s.permissions().end()},
                              s.created_at()});
    }
    return result;
}

CloudResult DataStreamClient::RemoveDatasetShare(const std::string& dataset_id, const std::string& share_id,
                                                 CallCanceller* canceller) {
    cyxcloud::datastream::RemoveDatasetShareRequest request;
    request.set_dataset_id(dataset_id);
    request.set_share_id(share_id);

    cyxcloud::datastream::RemoveDatasetShareResponse response;
    const CloudResult result =
        Call("RemoveDatasetShare", kChange, &Stub::RemoveDatasetShare, request, response, canceller);
    if (result && !response.success()) return {CloudProblem::Refused, {}};
    return result;
}

CloudResult DataStreamClient::ReportDataset(const std::string& dataset_id, const std::string& reason,
                                            CallCanceller* canceller) {
    cyxcloud::datastream::ReportDatasetRequest request;
    request.set_dataset_id(dataset_id);
    request.set_reason(reason);

    cyxcloud::datastream::ReportDatasetResponse response;
    const CloudResult result = Call("ReportDataset", kReport, &Stub::ReportDataset, request, response, canceller);
    if (result && !response.success()) return {CloudProblem::Refused, {}};
    return result;
}

// ============================================================================
// File Upload
// ============================================================================

bool DataStreamClient::UploadFile(const std::string& filepath,
                                   std::string& out_file_id,
                                   UploadProgressCallback progress_callback) {
    // Read file
    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file) {
        SetLastError("Failed to open file: " + filepath);
        return false;
    }

    int64_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<uint8_t> data(size);
    if (!file.read(reinterpret_cast<char*>(data.data()), size)) {
        SetLastError("Failed to read file: " + filepath);
        return false;
    }

    // Extract filename from path
    std::string filename = filepath;
    size_t pos = filepath.find_last_of("/\\");
    if (pos != std::string::npos) {
        filename = filepath.substr(pos + 1);
    }

    // Determine content type (simple heuristic)
    std::string content_type = "application/octet-stream";
    size_t ext_pos = filename.rfind('.');
    if (ext_pos != std::string::npos) {
        std::string ext = filename.substr(ext_pos);
        if (ext == ".jpg" || ext == ".jpeg") content_type = "image/jpeg";
        else if (ext == ".png") content_type = "image/png";
        else if (ext == ".csv") content_type = "text/csv";
        else if (ext == ".json") content_type = "application/json";
        else if (ext == ".gz") content_type = "application/gzip";
        else if (ext == ".zip") content_type = "application/zip";
    }

    return UploadFileData(filename, data, content_type, out_file_id, progress_callback);
}

bool DataStreamClient::UploadFileData(const std::string& filename,
                                       const std::vector<uint8_t>& data,
                                       const std::string& content_type,
                                       std::string& out_file_id,
                                       UploadProgressCallback progress_callback) {
    if (!connected_ || !stub_) {
        SetLastError("Not connected");
        return false;
    }

    grpc::ClientContext context;
    AddAuthMetadata(context);

    cyxcloud::datastream::UploadFileResponse response;
    auto writer = stub_->UploadFile(&context, &response);
    if (!writer) {
        SetLastError("Failed to create upload stream");
        return false;
    }

    // Send metadata first
    cyxcloud::datastream::UploadFileRequest meta_request;
    auto* metadata = meta_request.mutable_metadata();
    metadata->set_filename(filename);
    metadata->set_size_bytes(static_cast<int64_t>(data.size()));
    metadata->set_content_type(content_type);
    // TODO: Compute Blake3 hash

    if (!writer->Write(meta_request)) {
        SetLastError("Failed to send metadata");
        return false;
    }

    // Send data chunks
    const size_t chunk_size = 64 * 1024;  // 64 KB chunks
    int64_t bytes_sent = 0;

    for (size_t offset = 0; offset < data.size(); offset += chunk_size) {
        size_t remaining = data.size() - offset;
        size_t this_chunk = std::min(chunk_size, remaining);

        cyxcloud::datastream::UploadFileRequest chunk_request;
        chunk_request.set_chunk(data.data() + offset, this_chunk);

        if (!writer->Write(chunk_request)) {
            SetLastError("Failed to send chunk");
            return false;
        }

        bytes_sent += static_cast<int64_t>(this_chunk);

        if (progress_callback) {
            progress_callback(bytes_sent, static_cast<int64_t>(data.size()));
        }
    }

    writer->WritesDone();
    grpc::Status status = writer->Finish();

    if (!status.ok()) {
        SetLastError("Upload failed: " + status.error_message());
        return false;
    }

    if (!response.success()) {
        SetLastError(response.error());
        return false;
    }

    out_file_id = response.file_id();
    return true;
}

// ============================================================================
// Verification
// ============================================================================

CloudResult DataStreamClient::VerifyDataset(const std::string& dataset_id,
                                            DatasetVerificationResult& out_result,
                                            bool check_public_registry,
                                            bool full_verification,
                                            CallCanceller* canceller) {
    cyxcloud::datastream::VerifyDatasetRequest request;
    request.set_dataset_id(dataset_id);
    request.set_check_public_registry(check_public_registry);
    request.set_full_verification(full_verification);

    cyxcloud::datastream::VerificationResult response;
    const CloudResult result = Call("VerifyDataset", kVerify, &Stub::VerifyDataset, request, response, canceller);
    if (!result) return result;

    out_result = {};
    out_result.dataset_id = response.dataset_id();
    out_result.manifest_valid = response.manifest_valid();
    out_result.all_files_valid = response.all_files_valid();
    out_result.computed_trust_level = ConvertTrustLevel(response.computed_trust_level());
    out_result.message = OneLineText(response.message());

    if (response.has_public_match()) {
        out_result.public_match_name = OneLineText(response.public_match().name());
        out_result.public_match_confidence = response.public_match().confidence();
    }
    return result;
}

// ============================================================================
// Access Tokens
// ============================================================================

// Token calls run on the UI thread (sending and ending a job): a gateway
// that does not answer gives up after this, not never.
constexpr int kTokenCallSeconds = 5;

bool DataStreamClient::CreateAccessToken(const std::string& dataset_id,
                                          DataStreamAccessToken& out_token,
                                          const std::string& node_id,
                                          int64_t ttl_seconds) {
    if (!connected_ || !stub_) {
        SetLastError("Not connected");
        return false;
    }

    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(kTokenCallSeconds));
    AddAuthMetadata(context);

    cyxcloud::datastream::CreateAccessTokenRequest request;
    request.set_dataset_id(dataset_id);
    if (!node_id.empty()) {
        request.set_node_id(node_id);
    }
    request.add_scopes("read");
    request.add_scopes("stream");
    request.set_ttl_seconds(ttl_seconds);

    cyxcloud::datastream::AccessTokenResponse response;
    grpc::Status status = stub_->CreateAccessToken(&context, request, &response);

    if (!status.ok()) {
        SetLastError("CreateAccessToken failed: " + status.error_message());
        return false;
    }

    out_token.token = response.token();
    out_token.token_id = response.token_id();
    out_token.expires_at = response.expires_at();
    out_token.scopes.clear();
    for (const auto& s : response.scopes()) {
        out_token.scopes.push_back(s);
    }

    return true;
}

bool DataStreamClient::RevokeAccessToken(const std::string& token_id) {
    if (!connected_ || !stub_) {
        SetLastError("Not connected");
        return false;
    }

    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(kTokenCallSeconds));
    AddAuthMetadata(context);

    cyxcloud::datastream::RevokeAccessTokenRequest request;
    request.set_token_id(token_id);

    cyxcloud::datastream::RevokeAccessTokenResponse response;
    grpc::Status status = stub_->RevokeAccessToken(&context, request, &response);

    if (!status.ok()) {
        SetLastError("RevokeAccessToken failed: " + status.error_message());
        return false;
    }

    return response.success();
}

// ============================================================================
// Batch Streaming
// ============================================================================

bool DataStreamClient::StartStreaming(const std::string& dataset_id,
                                       int32_t batch_size,
                                       BatchCallback on_batch,
                                       StreamErrorCallback on_error,
                                       StreamCompleteCallback on_complete,
                                       int64_t start_index,
                                       int32_t prefetch_batches,
                                       TrustLevel max_trust_level,
                                       bool shuffle,
                                       int64_t seed,
                                       const std::string& access_token) {
    if (batch_worker == this) return false;
    if (!connected_ || !stub_) {
        SetLastError("Not connected");
        return false;
    }

    // A finished stream still owns a joinable worker after EOF or RPC failure.
    StopStreaming();
    should_stop_ = false;
    current_batch_ = 0;
    total_batches_ = 0;
    try {
        // Even an immediate stop can now cancel the first blocking read.
        stream_context_ = std::make_unique<grpc::ClientContext>();
        AddAuthMetadata(*stream_context_);
        streaming_ = true;
        streaming_thread_ = std::thread(
            &DataStreamClient::StreamingThread, this, dataset_id, batch_size,
            std::move(on_batch), std::move(on_error), std::move(on_complete),
            start_index, prefetch_batches, max_trust_level, shuffle, seed, access_token);
    } catch (const std::exception& e) {
        streaming_ = false;
        stream_context_.reset();
        SetLastError(e.what());
        return false;
    }
    return true;
}

void DataStreamClient::StopStreaming() {
    should_stop_ = true;
    if (stream_context_) stream_context_->TryCancel();
    if (batch_worker == this) return;

    if (streaming_thread_.joinable()) streaming_thread_.join();
    stream_context_.reset();
    streaming_ = false;
}

float DataStreamClient::GetStreamingProgress() const {
    uint64_t total = total_batches_.load();
    if (total == 0) return 0.0f;
    return static_cast<float>(current_batch_.load()) / static_cast<float>(total);
}

void DataStreamClient::StreamingThread(const std::string& dataset_id,
                                         int32_t batch_size,
                                         BatchCallback on_batch,
                                         StreamErrorCallback on_error,
                                         StreamCompleteCallback on_complete,
                                         int64_t start_index,
                                         int32_t prefetch_batches,
                                         TrustLevel max_trust_level,
                                         bool shuffle,
                                         int64_t seed,
                                         const std::string& access_token) {
    batch_worker = this;
    cyxcloud::datastream::StreamBatchesRequest request;
    request.set_dataset_id(dataset_id);
    if (!access_token.empty()) {
        request.set_access_token(access_token);
    }
    request.set_batch_size(batch_size);
    request.set_start_index(start_index);
    request.set_prefetch_batches(prefetch_batches);
    request.set_max_trust_level(static_cast<int32_t>(max_trust_level));
    request.set_shuffle(shuffle);
    request.set_seed(seed);

    auto reader = stub_->StreamBatches(stream_context_.get(), request);
    if (!reader) {
        if (!should_stop_ && on_error) {
            on_error("Failed to create stream reader");
        }
        streaming_.store(false);
        return;
    }

    cyxcloud::datastream::BatchResponse proto_batch;
    while (!should_stop_ && reader->Read(&proto_batch) && !should_stop_) {
        // Update progress
        current_batch_.store(proto_batch.batch_index() + 1);
        total_batches_.store(proto_batch.total_batches());

        // Convert batch
        StreamingBatch batch;
        batch.batch_index = proto_batch.batch_index();
        batch.total_batches = proto_batch.total_batches();
        batch.is_last = proto_batch.is_last();

        batch.items.reserve(proto_batch.items_size());
        for (const auto& item : proto_batch.items()) {
            batch.items.emplace_back(item.begin(), item.end());
        }

        batch.item_hashes.reserve(proto_batch.item_hashes_size());
        for (const auto& hash : proto_batch.item_hashes()) {
            batch.item_hashes.emplace_back(hash.begin(), hash.end());
        }

        if (!proto_batch.batch_hash().empty()) {
            batch.batch_hash.assign(proto_batch.batch_hash().begin(),
                                    proto_batch.batch_hash().end());
        }

        // Invoke callback
        if (on_batch) {
            on_batch(batch);
        }

        if (batch.is_last) {
            break;
        }
    }

    grpc::Status status = reader->Finish();
    const bool cancelled = should_stop_.load();
    streaming_.store(false);
    if (cancelled) return;

    if (!status.ok()) {
        if (on_error) {
            on_error(OneLineText(status.error_message()));
        }
    } else if (on_complete) {
        on_complete(total_batches_.load());
    }
}

} // namespace network
