#pragma once

#include <string>

namespace scripting {

class IScriptOutputSink {
public:
  virtual ~IScriptOutputSink() = default;

  virtual void AppendScriptOutput(const std::string &source,
                                  const std::string &text,
                                  bool is_error = false) = 0;

  // A script run named `source` finished after its output. Sinks that group
  // a run's output show its outcome and duration; the default ignores it.
  virtual void EndScriptOutput(const std::string & /*source*/, bool /*success*/,
                               bool /*cancelled*/, double /*seconds*/) {}

  // Even a single diagnostic opens a console entry. A rejected request has
  // no worker completion to close it before the next run of this source.
  void ReportScriptRejected(const std::string &source, const std::string &message) {
    AppendScriptOutput(source, message, true);
    EndScriptOutput(source, false, false, 0.0);
  }
};

} // namespace scripting
