#!/usr/bin/env bash
# The CyxCloud HTTP API with curl: find your bucket, upload, list, download,
# compare and delete one small mock file.
#
# Usage:  CYXCLOUD_URL=https://cloud.example.com bash http_walk.sh
#
# CYXCLOUD_URL is a front door (https://HOST) or a gateway's HTTP port
# (http://HOST:8180). The token is CYXCLOUD_TOKEN when set, else the
# access_token that `cyxcloud login` saved in ~/.cyxcloud/credentials.json.
# CYXCLOUD_CA_CERT names a private CA (PEM) when the server needs one.
# Needs curl and Python 3 (python3 or python, to read JSON).
set -euo pipefail

BASE="${CYXCLOUD_URL:?set CYXCLOUD_URL, for example https://cloud.example.com}"
BASE="${BASE%/}"
PY=python3
"$PY" -c '' 2>/dev/null || PY=python
if [ -z "${CYXCLOUD_TOKEN:-}" ]; then
    CYXCLOUD_TOKEN="$("$PY" -c 'import json, pathlib; print(json.loads((pathlib.Path.home() / ".cyxcloud" / "credentials.json").read_text())["access_token"])')"
fi
AUTH="Authorization: Bearer $CYXCLOUD_TOKEN"
CURL=(curl -fsS)
if [ -n "${CYXCLOUD_CA_CERT:-}" ]; then
    CURL+=(--cacert "$CYXCLOUD_CA_CERT")
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
printf 'hello from http_walk.sh\nmock data, safe to delete\n' > "$WORK/hello.txt"

# 1. Your bucket is user-<your user id>.
USER_ID="$("${CURL[@]}" -H "$AUTH" "$BASE/api/v1/auth/me" | "$PY" -c 'import json, sys; print(json.load(sys.stdin)["user_id"])')"
BUCKET="user-$USER_ID"
echo "bucket: $BUCKET"

# 2. Create it when it is missing (HEAD answers 404; PUT answers 409 if it appeared meanwhile).
CODE="$(curl -sS -o /dev/null -w '%{http_code}' -I ${CYXCLOUD_CA_CERT:+--cacert "$CYXCLOUD_CA_CERT"} -H "$AUTH" "$BASE/s3/$BUCKET")"
if [ "$CODE" = "404" ]; then
    curl -sS -o /dev/null ${CYXCLOUD_CA_CERT:+--cacert "$CYXCLOUD_CA_CERT"} -X PUT -H "$AUTH" "$BASE/s3/$BUCKET"
elif [ "$CODE" != "200" ]; then
    echo "HEAD $BUCKET answered $CODE" >&2
    exit 1
fi

KEY="cyxcloud-example-$(date +%s)/hello.txt"

# 3. Upload.
"${CURL[@]}" -X PUT -H "$AUTH" -H "Content-Type: text/plain" --data-binary @"$WORK/hello.txt" "$BASE/s3/$BUCKET/$KEY"
echo "put  $KEY"

# 4. List everything under the prefix (ListObjectsV2 XML).
"${CURL[@]}" -H "$AUTH" "$BASE/s3/$BUCKET?list-type=2&prefix=${KEY%/*}/"
echo

# 5. Download and compare.
"${CURL[@]}" -H "$AUTH" -o "$WORK/hello-copy.txt" "$BASE/s3/$BUCKET/$KEY"
cmp "$WORK/hello.txt" "$WORK/hello-copy.txt"
echo "get  the downloaded file matches"

# 6. Delete.
"${CURL[@]}" -X DELETE -H "$AUTH" "$BASE/s3/$BUCKET/$KEY"
echo "deleted $KEY"
