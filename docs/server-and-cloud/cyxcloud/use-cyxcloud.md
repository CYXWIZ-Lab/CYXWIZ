---
title: Use CyxCloud
description: Store, list, fetch and delete files in CyxCloud from the website Drive, the cyxcloud CLI, plain HTTP and the Engine.
type: how-to
area: server-and-cloud
audience: user
status: experimental
since: 1.0.8
owner: server-and-cloud
last_reviewed: 2026-12-26
related:
  - why-cyxcloud.md
  - cli.md
  - ../../distributed-training/cloud-datasets.md
  - ../../distributed-training/cloud-browser.md
  - architecture.md
  - front-door.md
---

Use this when you want to put files into CyxCloud and get them back. There
are four ways in, and they reach two separate stores:

| Way in | Stores | Also seen by |
| --- | --- | --- |
| The website's **Drive** | Files and folders | The HTTP API |
| The HTTP API (`/s3/`) | Files (objects) | Drive |
| `cyxcloud dataset` commands | Datasets | The Engine, server nodes |
| The Engine's Cloud Browser | Datasets | The CLI, server nodes |

A file in Drive is not a dataset. The Engine and `cyxcloud dataset ls` do
not show Drive files, and Drive does not show dataset files. To train from a
file in Drive, download it and upload it as a dataset.

Runnable versions of every walk on this page are in
[`examples/cyxcloud`](../../../examples/cyxcloud/README.md).

## Before you start

- A CyxWiz account.
- The address of the CyxCloud server. This page uses
  `https://cloud.example.com`, a [front door](front-door.md) with TLS.
  Without a front door, the HTTP routes are on the gateway's port 8180
  (`http://HOST:8180`); see [The cyxcloud CLI](cli.md#server-and-sign-in).
- At least one storage node online in that CyxCloud. Without one, uploads
  fail.

## Store files from the website Drive

1. On the CyxWiz website, sign in and open **Dashboard > Drive**.
2. Optional: select **New Folder**, type a name, and select **Create**. A
   name cannot contain `< > : " / \ | ? *`.
3. Select **Upload Files** and choose files, or drag files onto the list or
   onto a folder. Files go into the folder that is open.
4. Click a folder to open it. To get a file back, open its **...** menu and
   select **Download**.
5. To delete a file or a folder, open its **...** menu and select
   **Delete**. Drive deletes at once, without asking. Deleting a folder
   deletes everything in it.

The **Current Plan** card shows your **Storage Limit**. The free plan holds
1 GB. An upload larger than the space left is refused with "Insufficient
storage".

## Use the cyxcloud CLI

Get `cyxcloud` from a CyxCloud release (repository `CYXWIZ-Lab/cyxcloud`),
or build it from a clone with Rust and `protoc`:

```bash
cargo build --release -p cyxcloud-cli
```

The program is `target/release/cyxcloud` (`cyxcloud.exe` on Windows).

1. In a terminal, sign in. It asks for your email and password and
   remembers the server:

   ```bash
   cyxcloud login --server https://cloud.example.com
   ```

   For scripts, add `--email <your email> --password-file <file>`. For a
   server with a private CA, add `--ca-cert ca.crt`.
2. Check the sign-in and the path to the server:

   ```bash
   cyxcloud whoami
   cyxcloud doctor
   ```

3. Upload a folder as one dataset. Every file directly in the folder is
   uploaded; subfolders are not:

   ```bash
   cyxcloud dataset put ./notes --name example-notes --description "Small text files"
   ```

   It prints the dataset's name, short id, file count and size, then
   `In the Engine: Data Input > CyxCloud > example-notes`.
4. List your datasets, and look at one:

   ```bash
   cyxcloud dataset ls --filter example
   cyxcloud dataset info example-notes
   ```

5. Download it. Each file is checked against the gateway's SHA-256 before
   it is written:

   ```bash
   cyxcloud dataset get example-notes -o ./downloaded
   ```

6. Remove it. In a terminal it asks first; scripts pass `--force`:

   ```bash
   cyxcloud dataset rm example-notes
   ```

Every command and exit code is on [The cyxcloud CLI](cli.md).

## Use the HTTP API

The gateway serves files under `/s3/` with paths, methods and XML listings
shaped like Amazon S3's REST API. The website's Drive uses it.

> **Not a drop-in S3 replacement.** Every request needs a CyxWiz token in
> `Authorization: Bearer <token>`. AWS Signature Version 4, which the AWS
> CLI, boto3 and other S3 SDKs send, is not accepted, and there are no
> access key and secret key pairs. Those tools get `401 Unauthenticated`.
> Use plain HTTP: curl, or Python's `urllib` or `requests`.

| Request | What it does |
| --- | --- |
| `PUT /s3/{bucket}` | Creates your bucket (409 when it exists) |
| `HEAD /s3/{bucket}` | 200 when your bucket exists, 404 when not |
| `GET /s3/{bucket}?list-type=2&prefix=P` | Lists objects, at most 1000 (`max-keys` lowers it) |
| `DELETE /s3/{bucket}` | Deletes your bucket when it is empty |
| `PUT /s3/{bucket}/{key}` | Uploads the request body; keeps `Content-Type`; answers `ETag` |
| `GET /s3/{bucket}/{key}` | Downloads; `Range: bytes=A-B` answers 206 with that part |
| `HEAD /s3/{bucket}/{key}` | Size, `Content-Type`, `ETag`, `Last-Modified` |
| `DELETE /s3/{bucket}/{key}` | Deletes; 204 also when the key is not there |

- **Your bucket** is `user-<your user id>`, and it is the only one you can
  reach. Any other bucket answers `403 AccessDenied`.
  `GET /api/v1/auth/me` returns your `user_id`. Drive creates the bucket on
  your first visit.
- **Keys** are 1 to 1024 characters, with no `..`, no leading `/` and no
  control characters. Folders are a naming habit: Drive makes a folder as an
  empty object whose key ends in `/`. A listing with `delimiter=/` returns
  the keys at one level and the folders below it as `CommonPrefixes`.
- **Not there:** multipart upload, copy, presigned URLs, versioning, ACLs,
  listing all buckets and continuation tokens (a listing returns at most
  1000 keys and never a next page).
- **Size:** at most 256 MB per request.

### Get a token

- After `cyxcloud login`, your sign-in token is `access_token` in
  `~/.cyxcloud/credentials.json`. It works until the sign-in expires.
- For a script, create an API key with that token. Name only the
  permissions the script needs: `storage:read` (GET, HEAD),
  `storage:write` (PUT), `storage:delete` (DELETE). `expires_in_days` is 1
  to 365 (default 90).

  ```bash
  curl -fsS -X POST https://cloud.example.com/api/v1/auth/api-keys \
    -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    -d '{"name":"drive-script","permissions":["storage:read","storage:write"],"expires_in_days":30}'
  ```

  The answer's `api_key` is the key. Keep it secret.
  `POST /api/v1/auth/logout` with the key revokes it.

### Upload, list, download and delete with curl

```bash
BASE=https://cloud.example.com
AUTH="Authorization: Bearer $TOKEN"
USER_ID=$(curl -fsS -H "$AUTH" "$BASE/api/v1/auth/me" | python3 -c "import json,sys; print(json.load(sys.stdin)['user_id'])")
BUCKET="user-$USER_ID"

curl -fsS -X PUT -H "$AUTH" -H "Content-Type: text/plain" --data-binary @hello.txt "$BASE/s3/$BUCKET/examples/hello.txt"
curl -fsS -H "$AUTH" "$BASE/s3/$BUCKET?list-type=2&prefix=examples/"
curl -fsS -H "$AUTH" -o hello-copy.txt "$BASE/s3/$BUCKET/examples/hello.txt"
curl -fsS -X DELETE -H "$AUTH" "$BASE/s3/$BUCKET/examples/hello.txt"
```

`$TOKEN` is your sign-in token or API key. Objects you upload this way are
in the same bucket as your Drive files.

## Train from a dataset in the Engine

Datasets are what the Engine and server nodes read. In the Engine, sign in
(**Account**, top right), open the Cloud Browser (sidebar, **Network**
group) and select **Use** on a dataset's row. A Data Input
then names a file in the dataset, and the server node you train on streams
it from the gateway with an access token scoped to that dataset. Remote
training reads Arrow IPC or Parquet files. The full steps are on
[Train from a CyxCloud dataset](../../distributed-training/cloud-datasets.md);
the calls behind it are on [Dataset services](datasets.md).

The Cloud Browser also shows who can read each dataset, shares one with a
person by email address, makes it public and deletes it: see
[See and share your cloud datasets](../../distributed-training/cloud-browser.md).

For a node you start yourself, `cyxcloud token create example-notes --ttl 2h`
prints a dataset access token (1 minute to 30 days).

## Limits in this build

- CyxCloud is experimental.
- At most 256 MB per file, from every way in.
- With fewer than four storage nodes, losing one node makes files
  unreadable until it returns (`DATA_LOSS: not enough shards are held by
  online nodes`). See [How CyxCloud fits together](architecture.md#known-limits).
- Traffic between the gateway and storage nodes is not encrypted, and files
  are not encrypted before they are split. Storage node owners hold pieces
  of your files (never a whole file). Do not store secrets in CyxCloud yet.
- Every byte passes through the one gateway.
- Deleting a dataset, also with `cyxcloud dataset rm`, erases its files from
  every storage node. Two cases differ: data public for longer than 24 hours
  stays public, and files that came from your Drive stay in Drive. An older
  server removes only the dataset and its access tokens and keeps the files.

## If something goes wrong

**`401` `Unauthenticated` "Sign in first: the request has no valid CyxWiz
token"**: the token is missing, expired or revoked, or the request is
AWS-signed. Sign in again, or send `Authorization: Bearer`.

**`403` `AccessDenied`**: the bucket is not `user-<your user id>`, or the API
key lacks the permission for that method.

**`404` `NoSuchBucket`**: your bucket does not exist yet. Send
`PUT /s3/user-<your user id>`, or open Drive once.

**`500` `InternalError` on an upload**: often no storage node is online.
Run `cyxcloud doctor`, or ask the server's operator.

## Related

- [Why CyxCloud](why-cyxcloud.md)
- [The cyxcloud CLI](cli.md)
- [Run a storage node](storage-node.md)
