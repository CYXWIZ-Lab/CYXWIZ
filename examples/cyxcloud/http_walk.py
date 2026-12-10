#!/usr/bin/env python3
"""Walk the CyxCloud HTTP API (the S3-shaped routes under /s3/) with a bearer token.

Usage:
  python http_walk.py --url https://cloud.example.com
  python http_walk.py --url http://localhost:8180 --keep

--url is a front door (https://HOST) or a gateway's HTTP port (http://HOST:8180);
both serve /s3/ and /api/v1/auth/ at the same paths.

The token is CYXCLOUD_TOKEN when set (a sign-in token or an API key), else the
access_token that `cyxcloud login` saved in ~/.cyxcloud/credentials.json.

What it does, with three small mock files it makes itself:
  1. GET /api/v1/auth/me for your user id; your bucket is user-<id>
  2. HEAD the bucket; PUT it when it is missing
  3. PUT the files under cyxcloud-example-<time>/
  4. GET the listing for that prefix and check every key is in it
  5. GET each file back and compare the bytes; GET a byte range; HEAD one
  6. DELETE the files (skipped with --keep)

CyxCloud does not accept AWS Signature Version 4, so this uses plain HTTP
(Python's standard library only), not boto3.
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def load_token() -> str:
    token = os.environ.get("CYXCLOUD_TOKEN", "").strip()
    if token:
        return token
    creds = Path.home() / ".cyxcloud" / "credentials.json"
    try:
        return json.loads(creds.read_text(encoding="utf-8"))["access_token"]
    except (OSError, KeyError, ValueError):
        sys.exit("No token: set CYXCLOUD_TOKEN, or sign in with `cyxcloud login` first.")


class Gateway:
    """A few HTTP calls to the gateway, each with the bearer token."""

    def __init__(self, base: str, token: str, ca_cert: str | None) -> None:
        self.base = base.rstrip("/")
        self.token = token
        self.ssl = ssl.create_default_context(cafile=ca_cert) if ca_cert else None

    def call(self, method: str, path: str, body: bytes | None = None,
             headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
        req = urllib.request.Request(self.base + path, data=body, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        for name, value in (headers or {}).items():
            req.add_header(name, value)
        try:
            with urllib.request.urlopen(req, context=self.ssl, timeout=60) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as err:
            return err.code, dict(err.headers), err.read()

    def expect(self, wanted: tuple[int, ...], method: str, path: str, **kw) -> tuple[dict[str, str], bytes]:
        status, headers, data = self.call(method, path, **kw)
        if status not in wanted:
            sys.exit(f"{method} {path} answered {status}: {data.decode('utf-8', 'replace').strip()}")
        return headers, data


def mock_files(prefix: str) -> dict[str, tuple[bytes, str]]:
    """key -> (bytes, content type). Generated here; no real data."""
    rows = "\n".join(f"{i},{i * i}" for i in range(10))
    return {
        f"{prefix}readme.txt": (b"CyxCloud HTTP example. Safe to delete.\n", "text/plain"),
        f"{prefix}squares.csv": (f"n,n_squared\n{rows}\n".encode(), "text/csv"),
        f"{prefix}notes/hello.txt": (b"hello from http_walk.py\n", "text/plain"),
    }


def quote(key: str) -> str:
    return urllib.parse.quote(key, safe="/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="https://HOST (front door) or http://HOST:8180 (gateway)")
    parser.add_argument("--ca-cert", help="the server's private CA (PEM), when no public authority signed it")
    parser.add_argument("--keep", action="store_true", help="leave the files in your bucket")
    args = parser.parse_args()

    gw = Gateway(args.url, load_token(), args.ca_cert)

    # 1. Who am I, and which bucket is mine.
    _, me = gw.expect((200,), "GET", "/api/v1/auth/me")
    bucket = "user-" + json.loads(me)["user_id"]
    print(f"bucket: {bucket}")

    # 2. Make sure the bucket exists (409: another request made it first).
    status, _, _ = gw.call("HEAD", f"/s3/{bucket}")
    if status == 404:
        gw.expect((200, 409), "PUT", f"/s3/{bucket}")
        print("bucket created")
    elif status != 200:
        sys.exit(f"HEAD /s3/{bucket} answered {status}")

    # 3. Upload.
    prefix = f"cyxcloud-example-{int(time.time())}/"
    files = mock_files(prefix)
    for key, (data, content_type) in files.items():
        headers, _ = gw.expect((200,), "PUT", f"/s3/{bucket}/{quote(key)}", body=data,
                               headers={"Content-Type": content_type})
        print(f"put  {key} ({len(data)} bytes) ETag {headers.get('ETag', '?')}")

    # 4. List (flat: every key under the prefix, at most 1000).
    query = urllib.parse.urlencode({"list-type": "2", "prefix": prefix})
    _, xml = gw.expect((200,), "GET", f"/s3/{bucket}?{query}")
    listed = {el.findtext(f"{S3_NS}Key"): int(el.findtext(f"{S3_NS}Size") or 0)
              for el in ET.fromstring(xml).iter(f"{S3_NS}Contents")}
    missing = set(files) - set(listed)
    if missing:
        sys.exit(f"not in the listing: {sorted(missing)}")
    print(f"list {len(listed)} key(s) under {prefix}")

    # 5. Download and compare; a byte range; the metadata of one file.
    for key, (data, _) in files.items():
        _, back = gw.expect((200,), "GET", f"/s3/{bucket}/{quote(key)}")
        if back != data:
            sys.exit(f"{key} came back different")
    print("get  every file matches what was uploaded")

    csv_key = f"{prefix}squares.csv"
    _, part = gw.expect((206,), "GET", f"/s3/{bucket}/{quote(csv_key)}", headers={"Range": "bytes=0-9"})
    if part != files[csv_key][0][:10]:
        sys.exit("the range read returned other bytes")
    print(f"range bytes 0-9 of squares.csv: {part!r}")

    headers, _ = gw.expect((200,), "HEAD", f"/s3/{bucket}/{quote(csv_key)}")
    print(f"head squares.csv: {headers.get('Content-Length')} bytes, {headers.get('Content-Type')}")

    # 6. Clean up.
    if args.keep:
        print(f"kept the files under {prefix}")
        return 0
    for key in files:
        gw.expect((204,), "DELETE", f"/s3/{bucket}/{quote(key)}")
    print("deleted the example files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
