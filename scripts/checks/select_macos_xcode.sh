#!/usr/bin/env bash
# Probe the library as well as the compiler. The macOS 15 runner defaults
# to Xcode 16.4, whose libc++ does not expose C++20 thread cancellation.
set -euo pipefail

probe_dir="$(mktemp -d)"
trap 'rm -f "$probe_dir/check" "$probe_dir/check.cpp" "$probe_dir/compiler.log"; rmdir "$probe_dir"' EXIT
cat > "$probe_dir/check.cpp" <<'CPP'
#include <stop_token>
#include <thread>

int main() {
    std::stop_source source;
    std::jthread worker([](std::stop_token) {});
    worker.request_stop();
    return source.request_stop() ? 0 : 1;
}
CPP

for developer in "$(xcode-select -p)" /Applications/Xcode_26*.app/Contents/Developer; do
    [[ -d "$developer" ]] || continue
    export DEVELOPER_DIR="$developer"
    if xcrun --sdk macosx clang++ -std=c++20 "$probe_dir/check.cpp" -o "$probe_dir/check" \
        2>"$probe_dir/compiler.log" && "$probe_dir/check"; then
        echo "DEVELOPER_DIR=$developer" >> "$GITHUB_ENV"
        xcodebuild -version
        exit 0
    fi
done

echo "No installed Xcode passed the C++20 jthread and stop_token check." >&2
cat "$probe_dir/compiler.log" >&2
exit 1
