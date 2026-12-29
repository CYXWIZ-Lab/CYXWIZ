#include "job_messages.h"

namespace cyxwiz::servernode::ipc {

namespace {

using core::JobPhase;

constexpr struct {
    JobPhase phase;
    cyxwiz::daemon::JobStatus status;
} kStatus[] = {
    {JobPhase::Waiting, cyxwiz::daemon::JOB_STATUS_PENDING},
    {JobPhase::LoadingData, cyxwiz::daemon::JOB_STATUS_LOADING_DATA},
    {JobPhase::Training, cyxwiz::daemon::JOB_STATUS_RUNNING},
    {JobPhase::Paused, cyxwiz::daemon::JOB_STATUS_PAUSED},
    {JobPhase::Finished, cyxwiz::daemon::JOB_STATUS_COMPLETED},
    {JobPhase::Stopped, cyxwiz::daemon::JOB_STATUS_CANCELLED},
    {JobPhase::Failed, cyxwiz::daemon::JOB_STATUS_FAILED},
};

// A message's text must be valid UTF-8; a reason can hold a file name that is not.
std::string Utf8(const std::string& text) {
    std::string valid;
    for (std::size_t i = 0; i < text.size();) {
        const auto lead = static_cast<unsigned char>(text[i]);
        const std::size_t length = lead < 0x80 ? 1 : lead >= 0xC2 && lead < 0xE0 ? 2 : (lead & 0xF0) == 0xE0 ? 3
                                 : lead >= 0xF0 && lead < 0xF5 ? 4 : 0;
        bool whole = length > 0 && i + length <= text.size();
        for (std::size_t k = 1; whole && k < length; ++k) whole = (static_cast<unsigned char>(text[i + k]) & 0xC0) == 0x80;
        if (whole && length > 2) {
            const auto second = static_cast<unsigned char>(text[i + 1]);
            whole = !(lead == 0xE0 && second < 0xA0) && !(lead == 0xED && second > 0x9F) &&
                    !(lead == 0xF0 && second < 0x90) && !(lead == 0xF4 && second > 0x8F);
        }
        if (whole) valid.append(text, i, length);
        else valid += '?';
        i += whole ? length : 1;
    }
    return valid;
}

}  // namespace

void FillJobInfo(const core::NodeJob& job, bool with_curve, cyxwiz::daemon::JobInfo& message) {
    message.set_id(Utf8(job.id));
    message.set_type("training");
    for (const auto& entry : kStatus) {
        if (entry.phase == job.phase) message.set_status(entry.status);
    }
    message.set_progress(static_cast<float>(job.progress));
    message.set_current_epoch(job.last.epoch);
    message.set_total_epochs(job.epochs);
    message.set_loss(static_cast<float>(job.last.loss));
    message.set_accuracy(static_cast<float>(job.last.accuracy));
    message.set_validation_loss(static_cast<float>(job.last.validation_loss));
    message.set_validation_accuracy(static_cast<float>(job.last.validation_accuracy));
    message.set_received_at(job.received_at);
    message.set_started_at(job.started_at);
    message.set_ended_at(job.ended_at);
    message.set_data_seconds(job.data_seconds);
    message.set_model_name(Utf8(job.name));
    message.set_submitter_id(Utf8(job.sender));
    message.set_reservation_id(Utf8(job.reservation));
    message.set_device(Utf8(job.device));
    message.set_compute_path(Utf8(job.path));
    message.set_reason_code(job.reason_code);
    message.set_reason(Utf8(job.reason));
    message.clear_loss_history();
    if (with_curve) {
        message.mutable_loss_history()->Add(job.losses.begin(), job.losses.end());
        message.set_loss_history_from(job.losses_from);
        message.set_loss_history_step(job.losses_step);
    }
}

core::NodeJob ReadJobInfo(const cyxwiz::daemon::JobInfo& message) {
    core::NodeJob job;
    job.id = message.id();
    for (const auto& entry : kStatus) {
        if (entry.status == message.status()) job.phase = entry.phase;
    }
    job.progress = message.progress();
    job.last = {message.current_epoch(), message.loss(), message.accuracy(), message.validation_loss(),
                message.validation_accuracy()};
    job.epochs = message.total_epochs();
    job.received_at = message.received_at();
    job.started_at = message.started_at();
    job.ended_at = message.ended_at();
    job.data_seconds = message.data_seconds();
    job.name = message.model_name();
    job.sender = message.submitter_id();
    job.reservation = message.reservation_id();
    job.device = message.device();
    job.path = message.compute_path();
    job.reason_code = message.reason_code();
    job.reason = message.reason();
    job.losses.assign(message.loss_history().begin(), message.loss_history().end());
    job.losses_from = message.loss_history_from();
    job.losses_step = message.loss_history_step();
    return job;
}

core::NodeStatus ReadNodeStatus(const cyxwiz::daemon::NodeStatus& message) {
    core::NodeStatus status;
    if (message.state() == cyxwiz::daemon::NODE_STATE_UNSPECIFIED) {
        status.state = core::NodeState::NeedsAttention;
        status.title = "Older version";
        status.text = "The node that runs is an older version than this program and does not say how it is doing.";
        status.next_step = "Restart the node.";
        return status;
    }
    status.state = static_cast<core::NodeState>(static_cast<int>(message.state()) - 1);
    status.title = message.title();
    status.text = message.text();
    status.next_step = message.next_step();
    status.since = message.since();
    status.step = static_cast<core::NodeStep>(message.step());
    status.reserved_until = message.reserved_until();
    status.offline = message.offline();
    return status;
}

}  // namespace cyxwiz::servernode::ipc
