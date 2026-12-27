// sign_in_presentation.cpp - words and states for the Server Node sign-in
// screen (TOFIX139). See sign_in_presentation.h.
#include "core/sign_in_presentation.h"

#include <algorithm>
#include <cctype>

namespace cyxwiz::servernode::core {

namespace {

std::string Trim(const std::string& text) {
    const auto begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    const auto end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
}

std::string Lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool Contains(const std::string& text, const std::string& part) {
    return Lower(text).find(Lower(part)) != std::string::npos;
}

// scheme://host[:port][/path] -> scheme, host:port, path
struct UrlParts {
    std::string scheme;
    std::string host_port;
    std::string path;
};

UrlParts SplitUrl(const std::string& url) {
    UrlParts parts;
    std::string rest = url;
    const auto scheme_end = rest.find("://");
    if (scheme_end != std::string::npos) {
        parts.scheme = Lower(rest.substr(0, scheme_end));
        rest = rest.substr(scheme_end + 3);
    }
    const auto slash = rest.find('/');
    if (slash != std::string::npos) {
        parts.path = rest.substr(slash);
        rest = rest.substr(0, slash);
    }
    parts.host_port = rest;
    return parts;
}

const char* kTitle = "CyxWiz Server Node";
const char* kSubtitle = "Sign in to lend this machine to the network";

SignInMessage MessageFor(const SignInInputs& in) {
    SignInMessage m;
    m.shown = in.problem != SignInProblem::None;
    if (!m.shown) return m;
    switch (in.problem) {
        case SignInProblem::Unreachable:
            m.title = "Can't reach the CyxWiz service at " + ServiceHost(in.service_url);
            m.body = "Check that the service is running and that this address is right.";
            m.actions = {SignInAction::TryAgain, SignInAction::ChangeService};
            break;
        case SignInProblem::WrongPassword:
            m.title = "That password doesn't match this email";
            m.body = "Try again, or reset it on the website.";
            m.caps_lock_hint = in.caps_lock;
            break;
        case SignInProblem::NoAccount:
            m.title = "No account with that email";
            m.body = "Check the spelling, or create an account on the website.";
            m.link_word = "create an account";
            m.actions = {SignInAction::CreateAccount};
            break;
        case SignInProblem::Suspended:
            m.title = "This account is suspended";
            m.body = "Sign-in is not possible until it is restored. Contact support on the website.";
            break;
        case SignInProblem::TooManyAttempts:
            m.title = "Too many sign-in attempts";
            m.body = "Wait a minute, then try again.";
            break;
        case SignInProblem::ServiceError:
            m.title = "The CyxWiz service had a problem" +
                      (in.http_status > 0 ? " (HTTP " + std::to_string(in.http_status) + ")" : std::string());
            m.body = "Try again in a moment. If it keeps happening, the node's log has the details.";
            m.actions = {SignInAction::TryAgain};
            break;
        case SignInProblem::Expired:
            m.tone = MessageTone::Info;
            m.title = "Your sign-in expired";
            m.body = "Sign in again to keep lending this machine. Jobs already running were not affected.";
            break;
        case SignInProblem::NodeSignedOut:
            m.tone = MessageTone::Info;
            m.title = "This node is signed out";
            m.body = in.problem_detail + " Sign in again to lend it.";
            break;
        case SignInProblem::Other:
            m.title = "Couldn't sign in";
            m.body = "Try again. The node's log has the details.";
            m.actions = {SignInAction::TryAgain};
            break;
        case SignInProblem::None:
            break;
    }
    return m;
}

const char* ProblemName(SignInProblem problem) {
    switch (problem) {
        case SignInProblem::Unreachable: return "service unreachable";
        case SignInProblem::WrongPassword: return "wrong password";
        case SignInProblem::NoAccount: return "no account";
        case SignInProblem::Suspended: return "account suspended";
        case SignInProblem::TooManyAttempts: return "too many attempts";
        case SignInProblem::ServiceError: return "service error";
        case SignInProblem::Expired: return "session expired";
        case SignInProblem::NodeSignedOut: return "the node is signed out";
        case SignInProblem::Other: return "sign-in failed";
        case SignInProblem::None: break;
    }
    return "";
}

}  // namespace

SignInCard BuildSignInCard(const SignInInputs& in) {
    SignInCard card;
    const bool busy = in.phase == SignInPhase::SigningIn;
    card.title = kTitle;
    card.subtitle = kSubtitle;
    card.service_prefix = "Signing in to";
    card.service_host = ServiceHost(in.service_url);
    card.change_label = "Change";
    card.change_enabled = !busy;
    card.email_label = "Email";
    card.email_placeholder = "you@example.com";
    card.password_label = "Password";
    card.fields_enabled = !busy;
    card.button_busy = busy;
    card.button_label = busy ? "Signing in..." : "Sign in";  // "..." : the node font has no ellipsis glyph
    card.button_enabled = !busy && !Trim(in.email).empty() && in.password_filled;
    if (busy) card.busy_note = "Checking your password with the CyxWiz service. This takes a few seconds.";
    card.create_prefix = "New to CyxWiz?";
    card.create_link = "Create an account";
    card.create_enabled = !busy;
    card.offline_link = "Work offline";
    card.offline_note = "Local training only. Nothing is lent and no one can reserve this machine.";
    card.offline_enabled = !busy;
    card.footer = std::string(kTitle) + (in.version.empty() ? "" : " " + in.version) +
                  (in.daemon_connected ? " \xC2\xB7 the daemon is connected" : " \xC2\xB7 the daemon is not running");
    card.message = busy ? SignInMessage{} : MessageFor(in);
    if (!busy) card.focus = Trim(in.email).empty() ? SignInFocus::Email : SignInFocus::Password;
    if (in.problem != SignInProblem::None) {
        card.log_line = std::string("Sign-in: ") + ProblemName(in.problem);
        if (in.http_status > 0) card.log_line += " (HTTP " + std::to_string(in.http_status) + ")";
        if (!in.problem_detail.empty()) card.log_line += ": " + in.problem_detail;
    }
    return card;
}

SignInProblem ClassifySignInError(int http_status, const std::string& error_text) {
    if (Contains(error_text, "session expired") || Contains(error_text, "sign-in expired")) {
        return SignInProblem::Expired;
    }
    if (http_status == 0) {
        return error_text.empty() ? SignInProblem::None : SignInProblem::Unreachable;
    }
    if (http_status == 401) {
        return Contains(error_text, "no account") || Contains(error_text, "not found") ? SignInProblem::NoAccount
                                                                                          : SignInProblem::WrongPassword;
    }
    if (http_status == 404) return SignInProblem::NoAccount;
    if (http_status == 403) return SignInProblem::Suspended;
    if (http_status == 429) return SignInProblem::TooManyAttempts;
    if (http_status >= 500) return SignInProblem::ServiceError;
    if (http_status >= 200 && http_status < 300) return SignInProblem::None;
    return SignInProblem::Other;
}

std::string ServiceHost(const std::string& api_url) {
    const auto parts = SplitUrl(Trim(api_url));
    if (parts.host_port.empty()) return Trim(api_url);
    // Default ports are not worth showing.
    const std::string& hp = parts.host_port;
    if (parts.scheme == "https" && hp.size() > 4 && hp.compare(hp.size() - 4, 4, ":443") == 0) {
        return hp.substr(0, hp.size() - 4);
    }
    if (parts.scheme == "http" && hp.size() > 3 && hp.compare(hp.size() - 3, 3, ":80") == 0) {
        return hp.substr(0, hp.size() - 3);
    }
    return hp;
}

std::string WebsiteOf(const std::string& api_url) {
    const auto parts = SplitUrl(Trim(api_url));
    if (parts.host_port.empty()) return {};
    return (parts.scheme.empty() ? std::string("http") : parts.scheme) + "://" + parts.host_port;
}

ServiceDialog BuildServiceDialog(const std::string& typed_address, const cyxwiz::protocol::ServerReach& reach) {
    namespace proto = cyxwiz::protocol;
    ServiceDialog dialog;
    dialog.title = "CyxWiz server";
    dialog.explanation =
        "Where this node signs in and the central server it reports to. One address for both.";
    dialog.address_label = "Address";
    for (const auto& example : proto::ServerAddressExamples()) {
        dialog.examples.emplace_back(example.label, example.value);
    }
    dialog.view = proto::DescribeServerAddress(typed_address, proto::ServiceSet::NodeServices);
    if (dialog.view.blank) {
        dialog.address_problem = "Enter the server address, for example http://localhost:8000.";
    } else {
        dialog.address_problem = dialog.view.problem;
    }
    if (dialog.view.usable) proto::ApplyReach(dialog.view, reach);
    dialog.note =
        "\"Create an account\" opens this server's website. Saved in the node's config; the daemon uses it to renew "
        "the sign-in and to report to central.";
    dialog.cancel_label = "Cancel";
    dialog.use_label = "Use this server";
    dialog.use_enabled = dialog.view.usable;
    return dialog;
}

OfflineConfirm BuildOfflineConfirm() {
    OfflineConfirm confirm;
    confirm.title = "Work offline?";
    confirm.lines = {"You can train on this machine from the local Engine and manage its models.",
                     "Nothing is lent: no one can reserve it, it earns nothing, and it does not appear in the "
                     "network's node list.",
                     "Sign in later from Account to go online."};
    confirm.back_label = "Back to sign-in";
    confirm.confirm_label = "Work offline";
    return confirm;
}

ProgressCard BuildProgressCard(const ProgressInputs& in) {
    constexpr const char* kContinue = "Continue to the dashboard";
    ProgressCard card;
    const std::string who = !in.user_name.empty() ? in.user_name : (!in.user_email.empty() ? in.user_email : "back");
    card.title = "Welcome, " + who;
    card.subtitle = "Getting this machine onto the network";

    ProgressStep signed_in;
    signed_in.state = StepState::Done;
    signed_in.title = "Signed in";
    signed_in.detail = (in.user_email.empty() ? std::string() : in.user_email + " \xC2\xB7 ") +
                       "stays signed in; renewed in the background";

    ProgressStep registering;
    registering.title = "Registering this machine";
    if (!in.node_answers || !in.problem.empty()) {
        registering.state = StepState::Failed;
        registering.detail = "Not registered yet";
    } else if (in.machine_known) {
        registering.state = StepState::Done;
        registering.detail = "Listed with your account";
    } else {
        registering.state = StepState::Running;
        registering.detail = "Listing its devices with your account";
    }

    ProgressStep choose;
    choose.state = StepState::Pending;
    choose.title = "Choose what to lend";
    choose.detail = "Opens the Allocation page: pick devices, memory and cores, then Apply to go live";

    card.steps = {signed_in, registering, choose};
    card.footnote = "This card shows for a few seconds, then the dashboard opens.";

    if (registering.state == StepState::Failed) {
        card.failed = true;
        card.failure_title = in.node_answers ? "Couldn't register this machine" : "The server node doesn't answer";
        card.failure_detail = in.node_answers ? in.problem : "It lists this machine with your account once it runs.";
        card.continue_label = kContinue;
        card.failure_note = "You stay signed in; the node tries again by itself while it runs.";
        card.footnote.clear();
    } else if (registering.state == StepState::Running && in.waited_seconds >= 10) {
        // Also a node of an older version, which never says that it is done
        card.continue_label = kContinue;
        card.footnote = "This takes longer than usual. It goes on by itself in the background.";
    }
    return card;
}

}  // namespace cyxwiz::servernode::core
