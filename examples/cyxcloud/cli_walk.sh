#!/usr/bin/env bash
# Upload, list, download, check and remove a small dataset with the cyxcloud CLI.
#
# Usage:  CYXCLOUD_SERVER=https://cloud.example.com bash cli_walk.sh
#
# Needs: cyxcloud on PATH (or CYXCLOUD=/path/to/cyxcloud), Python 3, and a
# CyxCloud with at least one storage node online. If you are not signed in,
# `cyxcloud login` asks for your email and password.
set -euo pipefail

CYXCLOUD="${CYXCLOUD:-cyxcloud}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="cyxcloud-example-$(date +%s)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PY=python3
"$PY" -c '' 2>/dev/null || PY=python

# 1. Sign in, unless already signed in.
if ! "$CYXCLOUD" whoami >/dev/null 2>&1; then
    if [ -n "${CYXCLOUD_SERVER:-}" ]; then
        "$CYXCLOUD" login --server "$CYXCLOUD_SERVER"
    else
        "$CYXCLOUD" login
    fi
fi
"$CYXCLOUD" whoami

# 2. Make the mock files.
"$PY" "$HERE/make_sample_files.py" "$WORK/upload"

# 3. Upload them as one dataset.
"$CYXCLOUD" dataset put "$WORK/upload" --name "$NAME" --description "CyxCloud example (mock data)"

# 4. List and show it.
"$CYXCLOUD" dataset ls --filter "$NAME"
"$CYXCLOUD" dataset info "$NAME"

# 5. Download it (each file is SHA-256 checked by the CLI) and compare.
"$CYXCLOUD" dataset get "$NAME" -o "$WORK/download"
for f in "$WORK"/upload/*; do
    cmp "$f" "$WORK/download/$(basename "$f")"
done
echo "round trip ok: the downloaded files match the uploaded ones"

# 6. Remove the dataset.
"$CYXCLOUD" dataset rm "$NAME" --force
