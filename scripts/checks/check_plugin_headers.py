"""Keeps a released plugin from being read wrongly (ctest: plugin_headers_check).

    python check_plugin_headers.py <source root>
    python check_plugin_headers.py <source root> --release <engine version> <git tag>
    python check_plugin_headers.py <source root> --harmless <header> [<header> ...]

A C++ plugin with nodes, panels or data shares C++ classes with the Engine:
their members and virtual functions must be the same in both. When one changes
after a release, kFingerprintOldestApiMinor (plugin/plugin_fingerprint.h) must
rise above the released plugin API, so that a plugin built with the release is
refused with "rebuild" instead of misread. This check compares the declarations
of the shared headers with those of the last release, kept as hashes in
plugin_headers.json, and fails when they differ while such a plugin would still
load.

plugin/environment_api.h and plugin/environment_state_api.h are another matter:
they are frozen, and their declarations must never change at all.

--release records a release (run it when one is published). --harmless says of
a changed header that no layout changed, for example when a function that is
not virtual was added; it holds until the header changes again.

Comments, blank space and the list of built-in node types do not count: a node
type is only ever added at the end of its enum.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

RECORD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plugin_headers.json")
FROZEN = ("plugin/environment_api.h", "plugin/environment_state_api.h")
FINGERPRINT = "cyxwiz-engine/src/plugin/plugin_fingerprint.h"
# Compiled into the plugin, and nothing of them reaches the Engine (plugin/environment_plugin.h)
AUTHOR_SIDE = {"plugin/environment_plugin.h", "plugin/environment_text.h",
               "plugin/interfaces/i_environment_provider.h", "plugin/interfaces/i_environment_batch_state.h",
               "plugin/interfaces/i_environment_rules_provider.h",
               "plugin/interfaces/i_environment_evaluation_provider.h", "plugin/interfaces/i_task_provider.h"}


def declarations_hash(text):
    text = re.sub(r'/\*.*?\*/|//[^\n]*|("(?:\\.|[^"\\\n])*")', lambda m: m.group(1) or " ", text, flags=re.S)
    text = re.sub(r"(enum class NodeType\b[^{]*\{)[^}]*", r"\1", text)
    text = re.sub(r"\s+", " ", re.sub(r"\s*([^\w\s])\s*", r"\1", text))
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def shared_headers(read, files):
    """{header as a plugin includes it: hash}; read(path) gives a file's text, files its paths, from the source root."""
    listed = re.search(r"set\(CYXWIZ_PLUGIN_SDK_HEADERS(.*?)\)", read("cyxwiz-engine/CMakeLists.txt"), flags=re.S)
    found = {name: "cyxwiz-engine/src/" + name for name in listed.group(1).split() if name not in AUTHOR_SIDE}
    backend = "cyxwiz-backend/include/"
    found.update({path[len(backend):]: path for path in files
                  if path.startswith(backend + "cyxwiz/") and path.endswith(".h") and "/distributed/" not in path})
    # Its numbers are the versions themselves
    return {name: declarations_hash(read(path)) for name, path in sorted(found.items())
            if name not in ("plugin/plugin_fingerprint.h", "cyxwiz/version.h")}


def oldest_minor(text):
    return int(re.search(r"kFingerprintOldestApiMinor\s*=\s*(\d+)", text).group(1))


def problems(record, now, oldest):
    released, found = record["release"], []
    for name in FROZEN:
        if now.get(name) != record["frozen"].get(name):
            found.append(name + " is frozen: its declarations must not change. Add a key to a description, a "
                         "question, a field at the end of CyxwizEnvironmentStep or an extension instead "
                         "(plugin/environment_api.h says how).")
    if oldest > released["api_minor"]:
        return found
    for name, before in released["headers"].items():
        if name not in FROZEN and now.get(name) not in (before, record["harmless"].get(name)):
            found.append("{} changed since CyxWiz {} (plugin API 1.{}), and a plugin built for that release still "
                         "loads. If a class or struct in it changed its members or its virtual functions, raise "
                         "kFingerprintOldestApiMinor and the plugin API's minor to 1.{}. If not, run this check with "
                         "--harmless {}.".format(name, released["engine"], released["api_minor"],
                                                 released["api_minor"] + 1, name)
                         if name in now else name + " is gone since CyxWiz " + released["engine"] + ".")
    return found


def main(arguments):
    root = os.path.abspath(arguments[0])

    def read(path):
        with open(os.path.join(root, path), encoding="utf-8") as file:
            return file.read()

    def git(*command):
        return subprocess.run(["git", "-C", root, *command], check=True, capture_output=True,
                              encoding="utf-8").stdout

    record = {"release": {"headers": {}}, "harmless": {}, "frozen": {}}
    if os.path.exists(RECORD):
        with open(RECORD, encoding="utf-8") as file:
            record = json.load(file)
    files = [os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
             for folder, _, names in os.walk(os.path.join(root, "cyxwiz-backend", "include")) for name in names]
    now = shared_headers(read, files)
    mode = arguments[1] if len(arguments) > 1 else ""
    if mode == "--release":
        engine, tag = arguments[2:4]

        def released(path):
            return git("show", tag + ":" + path)

        listed = git("ls-tree", "-r", "--name-only", tag, "cyxwiz-backend/include").splitlines()
        api = re.search(r"kFingerprintApiMinor\s*=\s*(\d+)", released(FINGERPRINT))
        record["release"] = {"engine": engine, "api_minor": int(api.group(1)), "headers": shared_headers(released, listed)}
        record["harmless"] = {}
    elif mode == "--harmless":
        for name in arguments[2:]:
            if name not in record["release"]["headers"] or name in FROZEN:
                sys.exit(name + " is not a header a released plugin shares with the Engine.")
            record["harmless"][name] = now[name]
    elif mode:
        sys.exit(__doc__)
    if mode:
        for name in FROZEN:
            record["frozen"].setdefault(name, now[name])
        with open(RECORD, "w", encoding="utf-8", newline="\n") as file:
            json.dump(record, file, indent=1)
            file.write("\n")
        print("recorded in " + RECORD)

    found = problems(record, now, oldest_minor(read(FINGERPRINT)))
    for problem in found:
        print("FAIL " + problem)
    if not found:
        print("The {} headers a plugin shares with the Engine agree with what it loads.".format(len(now)))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) if len(sys.argv) > 1 else __doc__)
