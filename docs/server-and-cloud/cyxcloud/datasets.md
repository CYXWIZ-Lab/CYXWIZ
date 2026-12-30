---
title: Dataset services
description: "The CyxCloud gRPC calls behind datasets: who may call them, uploading and making a dataset, access tokens, and streaming a file to a node."
type: reference
area: server-and-cloud
audience: plugin-developer
status: experimental
since: 1.0.8
owner: server-and-cloud
last_reviewed: 2026-12-26
related:
  - architecture.md
  - cli.md
  - ../server-node/cloud-datasets.md
  - ../../distributed-training/cloud-datasets.md
  - ../../distributed-training/cloud-browser.md
redirect_from:
  - ../../usage/cloud_datasets.md
---

How a CyxWiz account puts files into CyxCloud, makes them a dataset, and
lets a training node stream them. The Engine and the `cyxcloud` CLI use
these calls; the `.proto` files are `datastream.proto` (package
`cyxcloud.datastream`) and `data.proto` (package `cyxcloud.data`) in the
CyxCloud repository. The Engine compiles verbatim copies of both.

## Who the caller is

A client signs in to the CyxWiz API and presents that token to the gateway
as `authorization: Bearer <token>`. The gateway maps the account to one
stable user id and creates the user on first sight, so the same account owns
the same buckets and datasets whether it arrives from the website, the
Engine or a node.

Only two methods run without a sign-in:

| Method | Why |
| --- | --- |
| `cyxcloud.node.NodeService/RegisterNode` | A storage node's first call (signed with the node's key instead) |
| `cyxcloud.data.DataService/StreamData` | Its credential is the dataset access token in the request |

Everything else fails with `UNAUTHENTICATED` without a valid token.

## Upload, then make a dataset

1. `DataStreamService.UploadFile` (client stream). The first message carries
   `UploadFileMetadata`: `filename` (one plain file name), `size_bytes`,
   optional `content_type`, optional 32-byte BLAKE3 `content_hash`. Every
   following message carries a `chunk`. The gateway accepts the file only
   when the bytes add up to exactly `size_bytes` (and match the hash when
   given); at most 256 MB per file. The file lands in the caller's own
   bucket and the reply carries its `file_id`.
   - `UNAVAILABLE` "no storage node is online to hold the file": start a
     storage node; the gateway stores shards on nodes, not on itself.
   - `FAILED_PRECONDITION` when the gateway runs `--memory-only`: memory
     objects cannot become datasets.
2. `DataStreamService.CreateDataset` with those `file_ids` makes the
   dataset.
3. `DataStreamService.CreateAccessToken` (scope `stream`) makes the token a
   training node presents to `DataService.StreamData`. It lives at most 24
   hours.

## Who can read a dataset

A dataset starts **private**: only its owner, and the accounts it is shared
with, learn that it exists. Everyone else gets `NOT_FOUND`. A **public**
dataset can be listed, read and streamed by every signed-in account.

| Call | What it does |
| --- | --- |
| `SetDatasetVisibility` | `make_public = true` publishes; it needs a `description` of 1 to 500 characters, a `license` (`CC0`, `CC BY 4.0`, `CC BY-NC 4.0` or `MIT`) and `rights_confirmed`. A dataset that is already public is refused and keeps its description and license. `make_public = false` makes it private again, within 24 hours |
| `ListPublicDatasets` | The newest public datasets, at most 500. The answer does not say whether there are more: 500 rows mean that there may be. `name_filter` searches all public datasets, in the name, the description and the publisher's username |
| `ShareDataset` | Shares with one account id. `permissions`: `read`, `stream`; none means both. `label` is what the owner typed (an email address) |
| `ListDatasetShares`, `RemoveDatasetShare` | The people a dataset is shared with, for its owner only, and ending one share |
| `ReportDataset` | Reports a public dataset to the administrators, with an optional `reason` of up to 500 characters. A private dataset cannot be reported |
| `DeleteDataset` | Private, or public for less than 24 hours: erased from every storage node. Public for longer: it leaves the owner's list, stays public and still counts towards the owner's storage (`still_public = true`) |

- `DatasetInfo` carries `visibility` (`private` or `public`), `license`,
  `undo_until` (Unix time; 0 when it cannot be made private again, or is not
  public), `published_by` (a username, never an email address), `owned`,
  and for the owner only `owner_id`, `share_count` and `source_path`.
- `source_path` is set when the data was made from files in the owner's
  Drive. Deleting such a dataset leaves the files in Drive. `/` means that
  the folder was not recorded: some of the files are in Drive, and deleting
  the dataset erases the others.
- `ListDatasets` with `limit` 0 answers all of the caller's datasets, the
  newest first. An older gateway answers 100 of them; `total_count` says how
  many there are, and `offset` asks for the next ones.
- `schema_json` is empty in a list. `GetDatasetInfo` has it.
- `ListDatasetsResponse` carries what the account stores and may store:
  `storage_used_bytes` and `storage_limit_bytes` (0: no limit).
- An account can have 1,000 datasets, and 100 of them can be public. Whoever
  runs the gateway can set other limits. An account's own list is never cut.
- Names, descriptions, labels, reasons and file paths hold no control
  characters. Line breaks and tabs in a description or a reason become
  spaces before the characters are counted; anything else is refused.
- A refusal says why in one sentence: `INVALID_ARGUMENT` (something is
  missing or not allowed), `FAILED_PRECONDITION` (the 24 hours are over, the
  data is already public, or the files are encrypted with the owner's own
  key), `NOT_FOUND`, `ALREADY_EXISTS` (the name is in use).
- A gateway from before these calls answers `UNIMPLEMENTED` and leaves
  `visibility` empty.
- A file's path inside a dataset starts with the first folder or the file
  name. An older gateway puts the bucket's name in front.

The Engine finds the account id for `ShareDataset` by email address, through
the CyxWiz API (`POST /users/find`), see
[Privacy](../../about/privacy.md).

## Stream a file to a node

`DataService.StreamData` sends one stored file, in order, in chunks:

- **A token is required.** `StreamDataRequest.access_token` holds a dataset
  access token. The gateway checks that it exists, is not revoked or
  expired, carries the `stream` or `read` scope, and that its dataset holds
  the requested file. No token: `UNAUTHENTICATED`; a token for another
  dataset: `PERMISSION_DENIED`.
- **No silent skips.** A chunk with no storage location, or one no storage
  node can serve, ends the stream with `DATA_LOSS` naming the chunk ("chunk
  3 of 7 could not be served: ..."). Nothing is marked complete.
- **The bytes are checked twice.** The gateway compares the BLAKE3 hash of
  what it assembled with the file's stored hash before the last chunk; a
  mismatch is `DATA_LOSS`. The last chunk (`is_last = true`) carries
  `stream_sha256` (hex) and `total_bytes`, which the node checks before it
  uses the file.
- `shuffle` is refused (`INVALID_ARGUMENT`): a file stream is ordered.
  `batch_size` (KB) only sets how many bytes travel per message.

What the server node does with the stream is on
[Datasets from CyxCloud on a node](../server-node/cloud-datasets.md).
